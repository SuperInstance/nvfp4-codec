//! GGML container blocks for GGUF interop (fact F8, sizes verified by
//! compiling ggml's own `static_assert` formulas in the sibling `gguf-mmap`
//! crate, `dtype.rs:53-54,58,131-132`):
//!
//! - `ggml_type 40` (`nvfp4`): 64 elements per block, 36 bytes = 4 UE4M3
//!   scale bytes + 32 packed E2M1 nibble bytes.
//! - `ggml_type 39` (`mxfp4`): 32 elements, 17 bytes = 1 E8M0 scale byte +
//!   16 nibble bytes. E8M0 decode lands in 0.1 -> **0.2.0**; 0.1.0 ships the
//!   size/shape constants and an explicit `Unsupported` stub.
//! - `ggml_type 43` (`f8_e4m3`): 1 element, 1 byte.
//!
//! Block pack semantics mirror [`crate::tensor::quantize`] (facts F2/F3/F4):
//! each 16-element sub-block stores the raw UE4M3 code of `amax/6`, with the
//! `amax == 0` and `decode == 0` fallbacks resolved to the byte that decodes
//! to `1.0` (`0x38`). This is the fleet's pinned clean-room choice — no
//! reference-written nvfp4(40) GGUF exists on disk to cross-validate against
//! yet (design doc §1.10 risk); agreement with an external writer is a 0.2.0
//! golden item.

use crate::{e2m1, e4m3, Error, Result, Rounding};

/// `ggml_type` code for nvfp4 blocks.
pub const GGML_TYPE_NVFP4: u32 = 40;
/// `ggml_type` code for mxfp4 blocks.
pub const GGML_TYPE_MXFP4: u32 = 39;
/// `ggml_type` code for single-value f8_e4m3.
pub const GGML_TYPE_F8_E4M3: u32 = 43;

/// Elements per nvfp4 GGML block.
pub const NVFP4_BLOCK_ELEMS: usize = 64;
/// Bytes per nvfp4 GGML block (4 scale bytes + 32 nibble bytes).
pub const NVFP4_BLOCK_BYTES: usize = 36;
/// Elements per mxfp4 GGML block.
pub const MXFP4_BLOCK_ELEMS: usize = 32;
/// Bytes per mxfp4 GGML block (1 E8M0 scale byte + 16 nibble bytes).
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// Unpack a 36-byte nvfp4 block into 64 f32 values: sub-block `b` (16
/// elements) uses scale byte `bytes[b]` decoded through [`e4m3::decode`],
/// elements use F4 nibble order (even index -> low nibble).
pub fn unpack_nvfp4_block(bytes: &[u8; NVFP4_BLOCK_BYTES], out: &mut [f32; NVFP4_BLOCK_ELEMS]) {
    for b in 0..4 {
        let s = e4m3::decode(bytes[b]);
        for j in 0..16 {
            let i = b * 16 + j;
            let byte = bytes[4 + i / 2];
            let code = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            out[i] = e2m1::decode(code) * s;
        }
    }
}

/// Pack 64 f32 values into a 36-byte nvfp4 block (fleet F3 rule, raw scale
/// bytes). See the module docs for the zero-block / underflow byte choice.
pub fn pack_nvfp4_block(vals: &[f32; NVFP4_BLOCK_ELEMS], out: &mut [u8; NVFP4_BLOCK_BYTES]) {
    for b in 0..4 {
        let blk = &vals[b * 16..b * 16 + 16];
        let mut amax = 0u32;
        for w in blk {
            let m = crate::abs_bits(*w);
            if m > amax {
                amax = m;
            }
        }
        let (byte, dec) = if amax == 0 {
            (0x38u8, 1.0f32) // enc/dec consistent with F3's dec = 1.0
        } else {
            let enc = e4m3::encode_scale(crate::from_mag(amax) / 6.0);
            let d = e4m3::decode(enc);
            if d == 0.0 {
                // F3 underflow fallback: the harness uses e4m3_decode(byte 1)
                (0x01u8, e4m3::decode(1))
            } else {
                (enc, d)
            }
        };
        out[b] = byte;
        for (j, w) in blk.iter().enumerate() {
            let i = b * 16 + j;
            let code = e2m1::encode(w / dec, Rounding::MidpointUp);
            let slot = &mut out[4 + i / 2];
            if i % 2 == 0 {
                *slot = (*slot & 0xf0) | code;
            } else {
                *slot = (*slot & 0x0f) | (code << 4);
            }
        }
    }
}

/// MXFP4 block unpack — **0.1.0 stub**. The E8M0 scale decode itself is a
/// 0.2.0 deliverable (design doc §1.2 / §1.10): this fleet has not yet
/// measured an E8M0 path, and shipping unvalidated scale semantics in a
/// certificate-adjacent codec is exactly what the milestone split prevents.
/// Returns [`Error::Unsupported`] and leaves `out` untouched.
pub fn unpack_mxfp4_block(
    _bytes: &[u8; MXFP4_BLOCK_BYTES],
    _out: &mut [f32; MXFP4_BLOCK_ELEMS],
) -> Result<()> {
    Err(Error::Unsupported(
        "mxfp4 E8M0 scale decode (0.2.0 milestone)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_sizes_match_f8() {
        // fact F8 (gguf-mmap dtype.rs:53-54): (elems, bytes)
        assert_eq!((NVFP4_BLOCK_ELEMS, NVFP4_BLOCK_BYTES), (64, 36));
        assert_eq!((MXFP4_BLOCK_ELEMS, MXFP4_BLOCK_BYTES), (32, 17));
    }

    #[test]
    fn pack_unpack_roundtrip_is_fixed_point() {
        // A block built from real element codes and canonical scale bytes
        // (each sub-block contains a +-6 element, so amax = 6 * dec and the
        // F3 rule is a fixed point): pack -> unpack -> pack is byte-identical
        // and unpack is bit-exact. (Code 8 is excluded here: the -0 sign fold
        // is separately characterized in KAT-5 semantics; see tests/.)
        use crate::e2m1;
        let scale_bytes = [0x30u8, 0x38, 0x40, 0x50]; // 0.5, 1.0, 2.0, 8.0
        let codes: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 7];
        let mut vals = [0f32; 64];
        for (b, sb) in scale_bytes.iter().enumerate() {
            let d = e4m3::decode(*sb);
            for j in 0..16 {
                vals[b * 16 + j] = e2m1::decode(codes[j]) * d;
            }
        }
        let mut blk = [0u8; 36];
        pack_nvfp4_block(&vals, &mut blk);
        assert_eq!(
            &blk[..4],
            &scale_bytes[..],
            "canonical scale bytes preserved"
        );
        let mut back = [0f32; 64];
        unpack_nvfp4_block(&blk, &mut back);
        for i in 0..64 {
            assert_eq!(vals[i].to_bits(), back[i].to_bits(), "elem {i}");
        }
        let mut blk2 = [0u8; 36];
        pack_nvfp4_block(&back, &mut blk2);
        assert_eq!(blk, blk2, "requantization fixed point");
    }

    #[test]
    fn hand_computed_block_golden() {
        // 4 sub-blocks, each [0.5, 1.2, -3.0, 6.0, 0.0, 2.4, -0.5, -1.5,
        //                    3.0, -6.0, 1.0, -2.0, 0.75, 1.75, 4.0, -4.0]
        // amax 6 -> scale byte 0x38 (1.0); codes as in tensor::hand_computed
        let sub = [
            0.5f32, 1.2, -3.0, 6.0, 0.0, 2.4, -0.5, -1.5, 3.0, -6.0, 1.0, -2.0, 0.75, 1.75, 4.0,
            -4.0,
        ];
        let mut vals = [0f32; 64];
        for b in 0..4 {
            vals[b * 16..b * 16 + 16].copy_from_slice(&sub);
        }
        let mut blk = [0u8; 36];
        pack_nvfp4_block(&vals, &mut blk);
        assert_eq!(&blk[..4], &[0x38, 0x38, 0x38, 0x38]);
        let want = [0x21u8, 0x7d, 0x40, 0xb9, 0xf5, 0xc2, 0x42, 0xe6];
        assert_eq!(&blk[4..12], &want[..]); // sub-block 0 bytes (same pattern repeats)
        let mut back = [0f32; 64];
        unpack_nvfp4_block(&blk, &mut back);
        assert_eq!(back[2], -3.0);
        assert_eq!(back[12], 1.0); // 0.75 tie -> 1.0
    }

    #[test]
    fn zero_subblock_byte() {
        let vals = [0f32; 64];
        let mut blk = [7u8; 36];
        pack_nvfp4_block(&vals, &mut blk);
        assert_eq!(&blk[..4], &[0x38; 4]); // zero-block scale byte -> 1.0 (pinned)
        assert_eq!(&blk[4..], &[0u8; 32]);
    }

    #[test]
    fn mxfp4_stub_errors() {
        let mut out = [0f32; 32];
        let r = unpack_mxfp4_block(&[0u8; 17], &mut out);
        assert!(matches!(r, Err(Error::Unsupported(_))));
    }
}
