//! E2M1: the NVFP4 4-bit element format.
//!
//! Code bits `[3]=sign, [2..1]=exp, [0]=mant` over the positive grid
//! `{0, .5, 1, 1.5, 2, 3, 4, 6}` (8 magnitudes x 2 signs = 16 codes).
//! Grounded in `dory2_gemm.cu:32` (`kE2M1`) — see `PROVENANCE.md`.

use crate::Rounding;

/// The 8 positive E2M1 magnitudes, index = code magnitude bits (`code & 7`).
/// Compile-time mirror of `kE2M1` in the fleet harness.
pub const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Midpoints between consecutive positive grid values, `MID[i]` = midpoint
/// between `GRID[i]` and `GRID[i + 1]`. Mirror of `mid[]` at `dory2_gemm.cu:33`.
pub const MIDPOINTS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

/// Decode one of the 16 E2M1 codes. Codes above 15 use `code & 0xF`
/// semantics (mirrors `dec4` in the harness kernel, `dory2_gemm.cu:120`).
/// Code 8 decodes to `-0.0`, matching the harness float table.
#[inline]
pub fn decode(code: u8) -> f32 {
    let m = GRID[(code & 7) as usize];
    if code & 8 != 0 {
        -m
    } else {
        m
    }
}

/// Encode an f32 to an E2M1 code using the fleet harness rule (fact F2):
/// magnitude threshold scan, **ties at a midpoint go to the larger
/// magnitude** — this is deliberately *not* round-to-nearest-even.
///
/// Non-finite behavior mirrors the C source exactly: `NaN` compares false
/// against every midpoint and is not `< 0.0`, so it maps to code `7` (+6.0);
/// `+/-inf` saturate to `+/-6.0`; `-0.0` encodes to `0x0` (the C `v < 0`
/// test is false for `-0.0`).
///
/// Note on the fleet rounding finding (groundbreaking-experiments.md §2):
/// "up-rounding lethal at N=13" is a statement about *accumulator-side*
/// rounding in iterative certificate walks, not about this element quantizer.
/// Element quantization must match the harness that produced the measured
/// certificates; that is why `MidpointUp` is the only mode in 0.1.0.
#[inline]
pub fn encode(v: f32, mode: Rounding) -> u8 {
    match mode {
        Rounding::MidpointUp => {
            let sign = if v < 0.0 { 8u8 } else { 0u8 };
            let a = crate::from_mag(crate::abs_bits(v));
            let mut code = 7u8;
            for i in (0..7).rev() {
                if a < MIDPOINTS[i] {
                    code = i as u8;
                }
            }
            sign | code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rounding;

    #[test]
    fn grid_is_f1() {
        assert_eq!(GRID, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
    }

    #[test]
    fn exhaustive_decode_all_16_codes() {
        let want = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        for c in 0u8..16 {
            let got = decode(c);
            assert_eq!(got.to_bits(), want[c as usize].to_bits(), "code {c}");
        }
        // sign zero preserved
        assert!(decode(8).is_sign_negative());
        assert!(!decode(0).is_sign_negative());
    }

    #[test]
    fn exhaustive_roundtrip_on_grid() {
        for c in 0u8..16 {
            let v = decode(c);
            let e = encode(v, Rounding::MidpointUp);
            assert_eq!(e & 7, c & 7, "magnitude of {c}");
            if c == 8 {
                // -0.0 is not < 0.0 (C parity): the harness maps it to code 0.
                assert_eq!(e, 0, "sign fold of {c}");
            } else {
                assert_eq!(e & 8, c & 8, "sign of {c}");
            }
        }
    }

    #[test]
    fn property_twice_is_integer() {
        // xhw/exact_fp16_check.py:3 — EA table is exactly 2 * GRID.
        for c in 0u8..16 {
            let d = 2.0 * decode(c);
            assert_eq!(d, ((d as i32) as f32), "2*e2m1({c}) must be integral");
        }
    }

    #[test]
    fn midpoint_ties_go_to_larger_magnitude() {
        // F2: NOT RNE. Every midpoint resolves upward in magnitude.
        let cases = [
            (0.25f32, 0.5f32),
            (0.75, 1.0),
            (1.25, 1.5),
            (1.75, 2.0),
            (2.5, 3.0),
            (3.5, 4.0),
            (5.0, 6.0),
        ];
        for (x, want) in cases {
            assert_eq!(decode(encode(x, Rounding::MidpointUp)), want, "tie at {x}");
            assert_eq!(
                decode(encode(-x, Rounding::MidpointUp)),
                -want,
                "tie at -{x}"
            );
        }
        // just below a midpoint -> the smaller magnitude
        assert_eq!(decode(encode(0.249_023_44, Rounding::MidpointUp)), 0.0);
        assert_eq!(decode(encode(1.249_023_4, Rounding::MidpointUp)), 1.0);
        // saturating beyond 5.0
        assert_eq!(decode(encode(10.0, Rounding::MidpointUp)), 6.0);
    }

    #[test]
    fn monotone_in_magnitude() {
        let mut prev = 0u8;
        for i in 0..200 {
            let x = i as f32 * 0.05;
            let c = encode(x, Rounding::MidpointUp);
            assert!(c >= prev, "non-monotone at {x}");
            prev = c;
        }
    }

    #[test]
    fn nonfinite_matches_harness_c_semantics() {
        let nan = f32::NAN;
        assert_eq!(encode(nan, Rounding::MidpointUp), 7); // C: not <0, all cmps false -> code 7
        assert_eq!(encode(f32::INFINITY, Rounding::MidpointUp), 7);
        assert_eq!(encode(f32::NEG_INFINITY, Rounding::MidpointUp), 8 | 7);
        assert_eq!(encode(-0.0, Rounding::MidpointUp), 0); // -0.0 < 0 is false in C and Rust
    }
}
