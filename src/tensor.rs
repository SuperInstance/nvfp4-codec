//! Tensor-level NVFP4 quantize/dequantize for row-major `[N, K]` f32.
//!
//! Encodes facts F2/F3/F4/F9 of the fleet design doc — the exact rules the
//! harness `quantize_rows` (`dory2_gemm.cu:47-59`) applies, so a caller can
//! reproduce cuBLASLt operands bit-for-bit from checkpoint or activation
//! data. All buffers are caller-provided; no allocation happens here.

use crate::{e2m1, e4m3, swizzle, Error, Result, Rounding};

/// Elements per block scale (fact F3).
pub const BLOCK: usize = 16;

/// NVFP4-quantize a row-major `[n, k]` f32 tensor.
///
/// - `packed`: length `n * k / 2`; nibble order per F4 — even element index
///   goes to the LOW nibble, odd to the HIGH nibble (`dory2_gemm.cu:55`).
/// - `scale_plain`: length `n * k / 16`; stores the DECODED f32 scale, per
///   F3: `amax = max|w|` over the 16-element block; `amax == 0 -> 1.0`; else
///   `enc = e4m3::encode_scale(amax / 6)`, `dec = e4m3::decode(enc)`, and if
///   `dec == 0` the fallback is `e4m3::decode(1)` — the decode of byte 0x01,
///   i.e. `2^-9` — exactly as `dory2_gemm.cu:52` does. Element codes are
///   `e2m1::encode(w / dec)`.
/// - Non-finite inputs are rejected ([`Error::NonFinite`]) — the C harness
///   never sees them because activations/weights on this fleet are finite.
///
/// The global scale (F9) is NOT applied here: it enters GEMM via `alpha` or
/// is folded into the scale stream by the consumer; see [`dequant`] and
/// [`to_blocked_operand`].
pub fn quantize(
    src: &[f32],
    n: usize,
    k: usize,
    packed: &mut [u8],
    scale_plain: &mut [f32],
    mode: Rounding,
) -> Result<()> {
    if k % BLOCK != 0 || k == 0 {
        return Err(Error::DimsNotBlocked);
    }
    let want_p = n * k / 2;
    let want_s = n * k / BLOCK;
    if src.len() != n * k {
        return Err(Error::SizeMismatch {
            want: n * k,
            got: src.len(),
        });
    }
    if packed.len() != want_p {
        return Err(Error::SizeMismatch {
            want: want_p,
            got: packed.len(),
        });
    }
    if scale_plain.len() != want_s {
        return Err(Error::SizeMismatch {
            want: want_s,
            got: scale_plain.len(),
        });
    }
    for v in src.iter() {
        if crate::is_nonfinite_bits(crate::abs_bits(*v)) {
            return Err(Error::NonFinite);
        }
    }
    for b in packed.iter_mut() {
        *b = 0;
    }
    let kb = k / BLOCK;
    for r in 0..n {
        let row = &src[r * k..r * k + k];
        for b in 0..kb {
            let blk = &row[b * BLOCK..b * BLOCK + BLOCK];
            let mut amax = 0u32; // compare magnitudes in u32 bit-space (exact, ordered for non-neg f32)
            for w in blk {
                let m = crate::abs_bits(*w);
                if m > amax {
                    amax = m;
                }
            }
            let dec = if amax == 0 {
                1.0f32
            } else {
                let enc = e4m3::encode_scale(crate::from_mag(amax) / 6.0);
                let d = e4m3::decode(enc);
                if d == 0.0 {
                    e4m3::decode(1)
                } else {
                    d
                }
            };
            scale_plain[r * kb + b] = dec;
            for (j, w) in blk.iter().enumerate() {
                let kk = b * BLOCK + j;
                let code = e2m1::encode(w / dec, mode);
                let by = r * (k / 2) + kk / 2;
                if kk % 2 == 0 {
                    packed[by] = (packed[by] & 0xf0) | code;
                } else {
                    packed[by] = (packed[by] & 0x0f) | (code << 4);
                }
            }
        }
    }
    Ok(())
}

/// Dequantize `packed` nibbles + `scale_plain` (decoded f32 scales) into an
/// f32 `[n, k]` buffer, multiplying by `global_scale` (F3 x F9 product).
///
/// The product is computed as `(decoded_elem * scale) * global_scale`. The
/// harness folds the global scale into the scale stream instead
/// (`bg[i] = scale_plain[i] * gscale`, `dory2_gemm.cu:138-139`); to reproduce
/// that path bit-exactly, pass the pre-folded stream with `global_scale = 1.0`.
/// Element codes decode per F1/F4 (low nibble = even index).
pub fn dequant(
    packed: &[u8],
    scale_plain: &[f32],
    global_scale: f32,
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<()> {
    if k % BLOCK != 0 || k == 0 {
        return Err(Error::DimsNotBlocked);
    }
    let want_p = n * k / 2;
    let want_s = n * k / BLOCK;
    if packed.len() != want_p {
        return Err(Error::SizeMismatch {
            want: want_p,
            got: packed.len(),
        });
    }
    if scale_plain.len() != want_s {
        return Err(Error::SizeMismatch {
            want: want_s,
            got: scale_plain.len(),
        });
    }
    if out.len() != n * k {
        return Err(Error::SizeMismatch {
            want: n * k,
            got: out.len(),
        });
    }
    let kb = k / BLOCK;
    for r in 0..n {
        for kk in 0..k {
            let byte = packed[r * (k / 2) + kk / 2];
            let code = if kk % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            let d = e2m1::decode(code);
            out[r * k + kk] = d * scale_plain[r * kb + kk / BLOCK] * global_scale;
        }
    }
    Ok(())
}

/// Checkpoint triple (`packed`, `scale_plain`, dims) -> blocked cuBLASLt
/// operand scales (quantize step F3 already done by the checkpoint; this
/// performs the F5 swizzle of the decoded scale stream). `blocked_out` must
/// be `swizzle::blocked_len(n, k / 16)` bytes; pad rows are zeroed.
pub fn to_blocked_operand(
    packed: &[u8],
    scale_plain: &[f32],
    n: usize,
    k: usize,
    blocked_out: &mut [u8],
) -> Result<()> {
    if k % BLOCK != 0 || k == 0 {
        return Err(Error::DimsNotBlocked);
    }
    let want_p = n * k / 2;
    if packed.len() != want_p {
        return Err(Error::SizeMismatch {
            want: want_p,
            got: packed.len(),
        });
    }
    let s = k / BLOCK;
    if scale_plain.len() != n * s {
        return Err(Error::SizeMismatch {
            want: n * s,
            got: scale_plain.len(),
        });
    }
    swizzle::blocked_scale_encode(scale_plain, n, s, blocked_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-computed golden for one 16-element block (math-derived KAT).
    /// w = [0.5, 1.2, -3.0, 6.0, 0.0, 2.4, -0.5, -1.5, 3.0, -6.0, 1.0, -2.0,
    ///      0.75, 1.75, 4.0, -4.0]
    /// amax = 6.0 -> enc(1.0) = 0x38 -> dec = 1.0
    /// codes (MidpointUp): 0.5->1, 1.2->2, -3.0->D, 6.0->7, 0->0, 2.4->4,
    ///   -0.5->9, -1.5->B, 3.0->5, -6.0->F, 1.0->2, -2.0->A,
    ///   0.75 tie->3 (1.25? no: 0.75 is a midpoint -> larger magnitude 1.0 = code 2? see below),
    ///   1.75 tie->4? -> larger 2.0 = code 4, 4.0->6, -4.0->E
    /// Exact expected nibbles asserted numerically below.
    fn sample_block() -> [f32; 16] {
        [
            0.5, 1.2, -3.0, 6.0, 0.0, 2.4, -0.5, -1.5, 3.0, -6.0, 1.0, -2.0, 0.75, 1.75, 4.0, -4.0,
        ]
    }

    #[test]
    fn hand_computed_single_block() {
        let w = sample_block();
        let mut packed = [0u8; 8];
        let mut scales = [0f32; 1];
        quantize(&w, 1, 16, &mut packed, &mut scales, Rounding::MidpointUp).unwrap();
        assert_eq!(scales[0], 1.0); // enc(6/6=1.0)=0x38, dec=1.0
                                    // midpoints: 0.75 -> tie -> 1.0 (code 2); 1.75 -> tie -> 2.0 (code 4)
        let want = [1u8, 2, 0xd, 7, 0, 4, 9, 0xb, 5, 0xf, 2, 0xc, 2, 4, 6, 0xe];
        for (i, got) in want.iter().enumerate() {
            assert_eq!(e2m1::encode(w[i], Rounding::MidpointUp), *got, "elem {i}");
        }
        for (i, byte) in packed.iter().enumerate() {
            let lo = want[2 * i];
            let hi = want[2 * i + 1] << 4;
            assert_eq!(*byte, lo | hi, "byte {i}"); // F4: even -> low nibble
        }
        // dequant round-trip equals grid values x 1.0 x 1.0
        let mut out = [0f32; 16];
        dequant(&packed, &scales, 1.0, 1, 16, &mut out).unwrap();
        let want_dec = [
            0.5, 1.0, -3.0, 6.0, 0.0, 2.0, -0.5, -1.5, 3.0, -6.0, 1.0, -2.0, 1.0, 2.0, 4.0, -4.0,
        ];
        for i in 0..16 {
            assert_eq!(out[i], want_dec[i], "deq {i}");
        }
    }

    #[test]
    fn zero_block_f3_rule() {
        let w = [0f32; 16];
        let mut packed = [9u8; 8];
        let mut scales = [9f32; 1];
        quantize(&w, 1, 16, &mut packed, &mut scales, Rounding::MidpointUp).unwrap();
        assert_eq!(packed, [0u8; 8]);
        assert_eq!(scales[0], 1.0); // amax == 0 -> dec = 1.0
    }

    #[test]
    fn tinyscale_block_falls_back() {
        // amax so small that amax/6 encodes to denorm below 2^-9? amax=6e-12:
        let w = [6e-12f32; 16];
        let mut packed = [0u8; 8];
        let mut scales = [0f32; 1];
        quantize(&w, 1, 16, &mut packed, &mut scales, Rounding::MidpointUp).unwrap();
        let enc = e4m3::encode_scale(6e-12f32 / 6.0);
        if e4m3::decode(enc) == 0.0 {
            assert_eq!(scales[0], e4m3::decode(1)); // fallback path taken
            assert_eq!(packed, [0u8; 8]);
        } else {
            // amax/6 = 1e-12 > 2^-10: encodes nonzero
            assert!(scales[0] > 0.0);
        }
    }

    #[test]
    fn rejects_bad_input() {
        let mut p = [0u8; 8];
        let mut s = [0f32; 1];
        let mut w = sample_block();
        w[3] = f32::NAN;
        assert_eq!(
            quantize(&w, 1, 16, &mut p, &mut s, Rounding::MidpointUp),
            Err(Error::NonFinite)
        );
        let w = sample_block();
        assert_eq!(
            quantize(&w, 1, 8, &mut p, &mut s, Rounding::MidpointUp),
            Err(Error::DimsNotBlocked)
        );
        assert_eq!(
            quantize(&w, 1, 16, &mut p[..4], &mut s, Rounding::MidpointUp),
            Err(Error::SizeMismatch { want: 8, got: 4 })
        );
    }

    #[test]
    fn multi_block_dims_and_global_scale() {
        // 2 rows x 32 cols, global 2.0
        let w = vec![3.0f32; 64];
        let mut p = vec![0u8; 32];
        let mut s = vec![0f32; 4];
        quantize(&w, 2, 32, &mut p, &mut s, Rounding::MidpointUp).unwrap();
        // amax 3 -> 3/6 = 0.5 -> enc(0.5) = 0x30 ((1+0/8)*2^-1) -> dec = 0.5
        assert_eq!(s, [0.5; 4]);
        let mut out = vec![0f32; 64];
        dequant(&p, &s, 0.5, 2, 32, &mut out).unwrap();
        // each element: 6.0 code? w/dec = 3/0.5 = 6 -> code 7 -> dequant 6*0.5*0.5 = 1.5
        assert_eq!(out, vec![1.5; 64]);
    }

    #[test]
    fn to_blocked_operand_matches_swizzle() {
        let n = 1usize;
        let k = 64usize; // S = k/16 = 4, tile-divisible
        let scales = [1.0f32, 0.5, 0.5, 0.5];
        let mut blocked = [0u8; 512];
        to_blocked_operand(&[0u8; 32], &scales, n, k, &mut blocked).unwrap();
        assert_eq!(blocked[swizzle::index(0, 0, 4)], 0x38);
        assert_eq!(blocked[swizzle::index(0, 1, 4)], 0x30);
    }
}
