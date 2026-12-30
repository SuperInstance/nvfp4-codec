//! FP8-E4M3: the NVFP4 block-scale code space (UE4M3 when the sign bit is
//! unused, which is the case for scales: `e4m3_encode_pos` masks the sign at
//! `dory2_gemm.cu:34`).
//!
//! Decode formula (fact F6, `extract_weights.py::e4m3_dec` — reproduced
//! bit-for-bit on the real Dory2 scale streams, see `tests/fixtures_kat245.rs`):
//! denorm `m/8 * 2^-6`, normal `(1 + m/8) * 2^(e-7)`; byte `0x7F` is the NaN
//! slot (`-0` = `0x80`). Encode is round-half-even with `__NV_SATFINITE`
//! saturation to +-448.

/// Decode any of the 256 E4M3 bytes. `0x7F` -> NaN, `0xFF` -> NaN with the
/// sign bit set; `0x80` -> `-0.0`. Every finite decode is an exact dyadic
/// (`512 * v` is an integer), which is what the xhw checker relies on.
#[inline]
pub fn decode(byte: u8) -> f32 {
    let mag = byte & 0x7f;
    let sign = ((byte as u32) & 0x80) << 24;
    let e = mag >> 3;
    let m = mag & 7;
    if mag == 0x7f {
        return f32::from_bits(sign | 0x7fc0_0000); // NaN slot
    }
    if e == 0 {
        // denorm: m * 2^-9 (m in 0..=7). Built from bits — no float methods.
        if m == 0 {
            return f32::from_bits(sign);
        }
        let k = 7 - m.leading_zeros(); // floor(log2 m), m >= 1 (u32)
        let exp_field = k + 127 - 9;
        let frac = (m as u32) - (1u32 << k);
        let mant = frac << (23 - k);
        f32::from_bits(sign | (exp_field << 23) | mant)
    } else {
        // normal: (1 + m/8) * 2^(e-7) -> f32 bits directly (exact).
        f32::from_bits(sign | ((e as u32 + 120) << 23) | ((m as u32) << 20))
    }
}

/// Encode magnitude f32 bits (sign already masked) with round-half-even +
/// saturate-finite semantics matching `__nv_cvt_float_to_fp8(_, __NV_SATFINITE)`.
fn encode_mag(mag: u32) -> u8 {
    if mag >= 0x7f80_0000 {
        // inf -> max finite (SATFINITE); NaN -> NaN byte.
        return if mag > 0x7f80_0000 { 0x7f } else { 0x7e };
    }
    if mag < (127 - 6) << 23 {
        // |v| < 2^-6 (or zero): denorm band, quantum 2^-9.
        if mag == 0 {
            return 0;
        }
        let e = (mag >> 23) as i32 - 127; // unbiased exponent of a normal f32
        let m24 = (mag & 0x007f_ffff) | 0x0080_0000; // 24-bit significand
        let shift = 14 - e; // n = m24 * 2^(e-23) / 2^-9 = m24 >> (14 - e)
        if shift >= 25 {
            return 0; // farther below the half-step than any tie
        }
        let base = m24 >> shift;
        let dropped = m24 & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let n = if dropped > half || (dropped == half && (base & 1) == 1) {
            base + 1
        } else {
            base
        };
        // n in 0..=8; n == 8 rounds up to the smallest normal (byte 0x08).
        return if n > 7 { 0x08 } else { n as u8 };
    }
    // normal band: e in -6..=8 handled here; >8 or the NaN slot saturates.
    let efield = mag >> 23; // biased exponent (>= 121 here)
    let mant = mag & 0x007f_ffff;
    let r = mant >> 20; // top 3 mantissa bits
    let dropped = mant & 0x000f_ffff;
    let half = 1u32 << 19;
    let (r, ef) = if dropped > half || (dropped == half && (r & 1) == 1) {
        let rr = r + 1;
        if rr == 8 {
            (0u32, efield + 1)
        } else {
            (rr, efield)
        }
    } else {
        (r, efield)
    };
    let be = ef as i32 - (127 - 7); // biased E4M3 exponent
    if be > 15 {
        return 0x7e; // above the representable band -> saturate
    }
    if be == 15 && r == 7 {
        return 0x7e; // NaN slot saturates to 448 (SATFINITE)
    }
    if be < 1 {
        // unreachable: this branch is entered only for |v| >= 2^-6, and the
        // carry bump only raises `ef`. Defensive saturate to smallest normal.
        return 0x08;
    }
    ((be as u8) << 3) | r as u8
}

/// Encode any f32 to E4M3: round-half-even, saturating-finite (fact F6).
/// `NaN` maps to `0x7F`; `+-inf` maps to `+-448` (`0x7E`/`0xFE`).
#[inline]
pub fn encode(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    sign | encode_mag(bits & 0x7fff_ffff)
}

/// The positive-domain scale path (`e4m3_encode_pos`, `dory2_gemm.cu:34`):
/// sign bit is masked off (negative inputs encode as their magnitude) and the
/// result never carries the NaN byte — non-finite magnitudes saturate to
/// `0x7E` (448). For every finite non-negative input the result is bit-identical
/// to `encode`.
#[inline]
pub fn encode_scale(amax_over6: f32) -> u8 {
    let mag = amax_over6.to_bits() & 0x7fff_ffff;
    if mag >= 0x7f80_0000 {
        return 0x7e; // saturate instead of the NaN byte: scale path stays finite
    }
    encode_mag(mag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_formula_matches_independent_table() {
        // Independent (f64 float-math) model of F6, cross-checked against the
        // Python mirror extract_weights.py::e4m3_dec used on real tensors.
        let model = |b: u8| -> f32 {
            let s = b & 0x7f;
            let e = (s >> 3) & 0xf;
            let m = s & 7;
            if s == 0x7f {
                f32::NAN
            } else if e == 0 {
                (m as f32 / 8.0) * (2.0f32).powi(-6)
            } else {
                (1.0 + m as f32 / 8.0) * (2.0f32).powi(e as i32 - 7)
            }
        };
        for b in 0u8..=255 {
            let g = decode(b);
            let w = model(b);
            if b & 0x7f == 0x7f {
                assert!(g.is_nan() && g.is_sign_negative() == ((b & 0x80) != 0));
            } else {
                let w = if b & 0x80 != 0 { -w } else { w };
                assert_eq!(g.to_bits(), w.to_bits(), "byte {b:02X}");
            }
        }
        // hand-pinned anchors
        assert_eq!(decode(0x38), 1.0);
        assert_eq!(decode(0x7e), 448.0);
        assert_eq!(decode(0x08), 0.015625); // 2^-6
        assert_eq!(decode(0x01), 0.001953125); // 2^-9 smallest denorm
        assert_eq!(decode(0x80).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn property_512x_is_integer_for_all_finite() {
        // xhw/exact_fp16_check.py:3-4 — 512 * e4m3_decode(byte) in Z.
        for b in 0u8..=254 {
            if b & 0x7f == 0x7f {
                continue; // NaN slot
            }
            let d = 512.0 * decode(b);
            assert_eq!(d, d.trunc(), "byte {b:02X}");
        }
    }

    #[test]
    fn encode_decode_grid_bit_exact_all_bytes() {
        // round-half-even self-consistency: encode of a decoded grid value is
        // the same byte (0x7F excluded: NaN; -0 excluded: masked magnitudes).
        for b in 0u8..=0x7e {
            assert_eq!(encode(decode(b)), b, "byte {b:02X}");
        }
        assert_eq!(encode(-0.0), 0x80);
        assert_eq!(encode(-448.0), 0xfe);
        assert!(encode(f32::NAN) == 0x7f);
    }

    #[test]
    fn encode_hand_computed_boundaries() {
        // RNE in the denorm band (quantum 2^-9):
        assert_eq!(encode(0.0004882812), 0x00); // 0.25 * 2^-9 -> 0 (nearest)
        assert_eq!(encode(0.0009765625), 0x00); // exactly 0.5 * 2^-9 -> tie to even (0)
        assert_eq!(encode(0.001953125), 0x01); // 1 * 2^-9
        assert_eq!(encode(0.0029296875), 0x02); // 1.5 * 2^-9 -> tie to even (2)
        assert_eq!(encode(0.0014648438), 0x01); // 0.75 * 2^-9 -> 1
                                                // normal band + saturation:
        assert_eq!(encode(0.5), 0x30);
        assert_eq!(encode(1.5), 0x3c);
        assert_eq!(encode(448.0), 0x7e);
        assert_eq!(encode(464.0), 0x7e); // tie at NaN-slot edge -> even byte 0x7e
        assert_eq!(encode(480.0), 0x7e); // rounds to 0x7F slot -> SATFINITE clamps
        assert_eq!(encode(1.0e30), 0x7e);
        assert_eq!(encode(f32::INFINITY), 0x7e);
        assert_eq!(encode(f32::NEG_INFINITY), 0xfe);
        assert_eq!(encode(452.0), 0x7e); // 448..464 rounds down to 448
        assert_eq!(encode(0.015625), 0x08); // 2^-6
        assert_eq!(encode(0.0078125), 0x04); // denorm 4 * 2^-9
    }

    #[test]
    fn encode_scale_is_positive_saturating() {
        assert_eq!(encode_scale(-2.0), encode_scale(2.0)); // sign masked like e4m3_encode_pos
        assert_eq!(encode_scale(f32::NAN), 0x7e); // never returns the NaN byte
        assert_eq!(encode_scale(f32::INFINITY), 0x7e);
        assert_eq!(encode_scale(1.0), 0x38);
        for b in 0u8..=0x7e {
            assert_eq!(encode_scale(decode(b)), b);
        }
    }
}
