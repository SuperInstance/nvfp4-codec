//! # nvfp4-codec
//!
//! Zero-dependency Rust encode/decode for the narrow floating-point formats the
//! Jetson Thor tensor cores actually read:
//!
//! - **NVFP4**: E2M1 4-bit elements with per-16-element UE4M3 block scales and an
//!   f32 global scale (the TensorRT / ModelOpt NVFP4 layout, as produced and
//!   consumed by this fleet's `dory2_gemm` cuBLASLt harness).
//! - **FP8-E4M3** (the block-scale code space, `__NV_SATFINITE` semantics).
//! - **FP6 E2M3 / E3M2** with the fleet-proven *exact* embedding into FP8-E4M3
//!   (all 64 codes of each format round-trip bit-exactly — [PROVEN-ENUMERATIVE]).
//! - The **cuBLASLt blocked-scale swizzle** (`VEC16_UE4M3`, 128x4-tile layout)
//!   so downstream code never has to re-derive the index formula.
//! - **GGML container block** pack/unpack sizes for GGUF interop
//!   (`ggml_type 40` nvfp4: 64 elems / 36 B; `ggml_type 39` mxfp4: 32 elems / 17 B).
//!
//! Everything is bit-twiddling and table lookups: `core`-only arithmetic, no
//! libm, no `unsafe`, caller-provided buffers, no allocation in the hot path.
//! The crate is `no_std` by default-build with `--no-default-features`; the
//! `std` feature (default) adds the hand-rolled `nvfp4-codec/v1` JSON reports.
//!
//! ## Rounding stance (read this before writing certificates)
//!
//! The only encoder rounding mode in 0.1.0 is [`Rounding::MidpointUp`], which
//! mirrors the fleet harness rule bit-for-bit: element magnitudes are assigned
//! by threshold scan and **ties at a midpoint go to the larger magnitude**
//! (it is *not* round-to-nearest-even). This fidelity is deliberate: the fleet
//! certificate chain was measured through this exact quantizer. A `Rne` mode
//! with its own independent golden vector set arrives in 0.2.0 so the two can
//! never be conflated. See `PROVENANCE.md` and the CHANGELOG.
//!
//! ```
//! use nvfp4_codec::{e2m1, Rounding};
//! // E2M1 positive grid (F1 of the fleet design doc)
//! assert_eq!(e2m1::GRID, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
//! // exhaustive: every code decodes onto the grid; every nonzero code
//! // re-encodes to itself (`-0.0` folds to `0x0`, harness C parity)
//! for code in 0u8..16 {
//!     let v = e2m1::decode(code);
//!     let e = e2m1::encode(v, Rounding::MidpointUp);
//!     assert!(e == code || code == 8 && e == 0);
//! }
//! // midpoint ties go to the larger magnitude (1.25 -> 1.5, not 1.0)
//! assert_eq!(e2m1::decode(e2m1::encode(1.25, Rounding::MidpointUp)), 1.5);
//! ```
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod block;
pub mod e2m1;
pub mod e4m3;
pub mod fp6;
pub mod swizzle;
pub mod tensor;

#[cfg(feature = "std")]
pub mod report;

#[cfg(feature = "std")]
mod sha256;

/// Element rounding mode. 0.1.0 ships exactly one variant, the fleet harness
/// rule ([`Rounding::MidpointUp`]); `Rne` is a 0.2.0 item by design.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// Threshold scan with ties at a grid midpoint resolved to the **larger**
    /// magnitude (matches `dory2_gemm.cu:33` exactly; not RNE).
    MidpointUp,
}

/// Crate error type (core-only; `std::error::Error` is implemented under `std`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A buffer length did not match the shape implied by the tensor dims.
    SizeMismatch {
        /// Required length (bytes or elements).
        want: usize,
        /// Length supplied.
        got: usize,
    },
    /// `quantize` refuses non-finite inputs (NaN / +-inf).
    NonFinite,
    /// `k` is not a multiple of 16 (NVFP4 block size) or `n * k / 2` overflows.
    DimsNotBlocked,
    /// Scale column count `S` is not a multiple of 4 (128x4 swizzle tile).
    ScaleColsNotDivisibleBy4,
    /// A code outside the format's code space was supplied.
    InvalidCode {
        /// The offending code.
        code: u32,
    },
    /// Feature intentionally not implemented in 0.1.0 (see CHANGELOG).
    Unsupported(&'static str),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::SizeMismatch { want, got } => {
                write!(
                    f,
                    "buffer size mismatch: want {want} bytes/elems, got {got}"
                )
            }
            Error::NonFinite => write!(f, "non-finite input element (NaN or infinity)"),
            Error::DimsNotBlocked => {
                write!(
                    f,
                    "tensor dims are not NVFP4-blockable (k must be a multiple of 16)"
                )
            }
            Error::ScaleColsNotDivisibleBy4 => {
                write!(
                    f,
                    "scale column count must be a multiple of 4 for the 128x4 swizzle tile"
                )
            }
            Error::InvalidCode { code } => write!(f, "invalid code for this format: {code}"),
            Error::Unsupported(what) => write!(f, "not supported in 0.1.0: {what}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

/// Crate-wide `Result` alias.
pub type Result<T> = core::result::Result<T, Error>;

/// Magnitude of an f32 without `f32::abs` (which is std-only at the fleet MSRV
/// 1.74; float math moved into core in Rust 1.85). Bit trick = sign-bit mask.
#[inline]
pub(crate) fn abs_bits(v: f32) -> u32 {
    v.to_bits() & 0x7fff_ffff
}

/// Rebuild an f32 from magnitude bits.
#[inline]
pub(crate) fn from_mag(mag_bits: u32) -> f32 {
    f32::from_bits(mag_bits)
}

/// True if the f32 bits are NaN or +-inf, without float methods.
#[inline]
pub(crate) fn is_nonfinite_bits(mag_bits: u32) -> bool {
    (mag_bits & 0x7f80_0000) == 0x7f80_0000
}
