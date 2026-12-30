//! The cuBLASLt `VEC16_UE4M3` blocked-scale layout (fact F5).
//!
//! For a plain row-major scale matrix `[R x S]` (typically `S = K / 16`), the
//! buffer cuBLASLt reads is `Rp * S` bytes with `Rp = ceil(R / 128) * 128`
//! (rows zero-padded to a multiple of 128) and the element `(r, s)` lands at
//!
//! ```text
//! idx = (a * (S / 4) + d) * 512 + 16 * c + 4 * b + e
//! where a = r / 128, b = (r % 128) / 32, c = r % 32, d = s / 4, e = s % 4
//! ```
//!
//! Empirically recovered and cross-checked against CUTLASS `SfKMajorAtom`
//! (`dory2_gemm.cu:5-6,38-44`), validated on the cuBLASLt 131100 / sm_110a /
//! `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` stack measured on this fleet.
//! Validity of the formula is stack-tied — pin the stack tuple alongside any
//! golden produced with this module.

use crate::{e4m3, Error, Result};

/// Number of plain scale rows per tile band (128-row tile).
pub const TILE_ROWS: usize = 128;
/// Bytes spanned by one 128-row x 4-scale-column tile atom.
pub const TILE_BYTES: usize = 512;

/// Exposed F5 index formula. `s` is the scale column in `0..s_cols`,
/// `r` the scale row. Requires `s_cols % 4 == 0`. Callers use this to place
/// plain scales into the blocked operand buffer without re-deriving it.
pub fn index(r: usize, s: usize, s_cols: usize) -> usize {
    let a = r / TILE_ROWS;
    let b = (r % TILE_ROWS) / 32;
    let c = r % 32;
    let d = s / 4;
    let e = s % 4;
    (a * (s_cols / 4) + d) * TILE_BYTES + 16 * c + 4 * b + e
}

/// Pad row count: `ceil(r / 128) * 128`.
pub fn padded_rows(r: usize) -> usize {
    r.div_ceil(TILE_ROWS) * TILE_ROWS
}

/// Required blocked-buffer length for `(r, s)`.
pub fn blocked_len(r: usize, s: usize) -> usize {
    padded_rows(r) * s
}

/// Encode plain row-major scales (`r x s`, f32) into the blocked UE4M3 tile
/// layout. `out.len()` must equal `blocked_len(r, s)`; pad bytes are written
/// as zero, so the output is deterministic even from an uninitialized-looking
/// buffer. Scale values are encoded through [`e4m3::encode_scale`] (positive
/// domain, saturating), exactly as `block_scales` in the harness does.
pub fn blocked_scale_encode(plain: &[f32], r: usize, s: usize, out: &mut [u8]) -> Result<()> {
    if s == 0 || s % 4 != 0 {
        return Err(Error::ScaleColsNotDivisibleBy4);
    }
    if plain.len() != r * s {
        return Err(Error::SizeMismatch {
            want: r * s,
            got: plain.len(),
        });
    }
    let want = blocked_len(r, s);
    if out.len() != want {
        return Err(Error::SizeMismatch {
            want,
            got: out.len(),
        });
    }
    for b in out.iter_mut() {
        *b = 0;
    }
    for rr in 0..r {
        for ss in 0..s {
            let v = e4m3::encode_scale(plain[rr * s + ss]);
            out[index(rr, ss, s)] = v;
        }
    }
    Ok(())
}

/// Inverse of [`blocked_scale_encode`]: blocked UE4M3 bytes -> plain f32
/// (`r x s`), dropping the row pad. This is exactly what cuBLASLt multiplies
/// the E2M1 elements by internally, so dequant consumers can rebuild scale
/// streams from a blocked operand.
pub fn blocked_scale_decode(blocked: &[u8], r: usize, s: usize, out: &mut [f32]) -> Result<()> {
    if s == 0 || s % 4 != 0 {
        return Err(Error::ScaleColsNotDivisibleBy4);
    }
    let want = blocked_len(r, s);
    if blocked.len() != want {
        return Err(Error::SizeMismatch {
            want,
            got: blocked.len(),
        });
    }
    if out.len() != r * s {
        return Err(Error::SizeMismatch {
            want: r * s,
            got: out.len(),
        });
    }
    for rr in 0..r {
        for ss in 0..s {
            out[rr * s + ss] = e4m3::decode(blocked[index(rr, ss, s)]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_index_goldens() {
        // F5, hand-derived from (a*(S/4)+d)*512+16*c+4*b+e
        assert_eq!(index(0, 0, 4), 0);
        assert_eq!(index(0, 1, 4), 1);
        assert_eq!(index(0, 3, 4), 3);
        assert_eq!(index(1, 0, 4), 16); // c=1 -> 16
        assert_eq!(index(32, 0, 4), 4); // b=1 -> 4
        assert_eq!(index(33, 0, 4), 20); // b=1,c=1 -> 16+4
        assert_eq!(index(127, 0, 4), 16 * 31 + 4 * 3); // c=31,b=3 -> 508
        assert_eq!(index(128, 0, 4), 512); // a=1
        assert_eq!(index(0, 4, 8), 512); // d=1 with S=8
        assert_eq!(index(5, 7, 8), 512 + 16 * 5 + 3); // a=0,d=1,e=3,c=5,b=0
    }

    #[test]
    fn tile_is_a_bijection() {
        // One full 128x4 tile uses each of its 512 slots exactly once.
        let mut seen = [false; 512];
        for r in 0..128 {
            for s in 0..4 {
                let i = index(r, s, 4);
                assert!(!seen[i], "slot {i} double-written");
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|x| *x));
    }

    #[test]
    fn encode_decode_roundtrip_exact_for_grid_values() {
        // For every legal scale byte, encode(decode(byte)) round-trips the
        // layout bit-exactly (the F5 map plus the positive E4M3 encoder are
        // inverses on grid values).
        let (r, s) = (130usize, 8usize);
        let mut plain = vec![0f32; r * s];
        for (i, p) in plain.iter_mut().enumerate() {
            *p = e4m3::decode(((i % 0x7f) as u8) & 0x7e);
        }
        let mut blocked = vec![0u8; blocked_len(r, s)];
        blocked_scale_encode(&plain, r, s, &mut blocked).unwrap();
        // pads are zero
        for rr in r..padded_rows(r) {
            for ss in 0..s {
                assert_eq!(blocked[index(rr, ss, s)], 0);
            }
        }
        let mut back = vec![0f32; r * s];
        blocked_scale_decode(&blocked, r, s, &mut back).unwrap();
        for i in 0..plain.len() {
            assert_eq!(plain[i].to_bits(), back[i].to_bits(), "elem {i}");
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        let mut out = [0u8; 64];
        assert_eq!(
            blocked_scale_encode(&[1.0; 6], 1, 6, &mut out),
            Err(Error::ScaleColsNotDivisibleBy4)
        );
        assert_eq!(
            blocked_scale_encode(&[1.0; 4], 1, 4, &mut out[..8]),
            Err(Error::SizeMismatch { want: 512, got: 8 })
        );
    }
}
