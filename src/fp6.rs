//! FP6 E2M3 / E3M2 formats and their fleet-proven *exact* embedding into
//! FP8-E4M3 (fact F7: all 64 codes of each format round-trip bit-exactly
//! through E4M3, 0 failures over 128 codes, `+0`/`-0` preserved; the NVIDIA
//! `cuda_fp6.h` decoder agrees 64/64 and the quantizer matches
//! `__nv_cvt_float_to_fp6` on 2,000,000/2,000,000 random floats —
//! groundbreaking-experiments.md §10, fp6-via-fp8.md §1 [PROVEN-ENUMERATIVE]).
//!
//! Bit layout `[5]=sign, [4..mbits]=exp, [mbits-1..0]=mant`, bias values
//! verified in the fleet experiment:
//! - E2M3: bias 1, min denorm 2^-3, min normal 1.0, max 7.5, all 64 codes finite.
//! - E3M2: bias 3, min denorm 2^-4, min normal 0.25, max 28, all 64 codes finite.

/// E2M3 code -> E4M3 byte, exact embedding (64 entries). Generated offline
/// from the bit formula and spot-checked against the full 128-row table of the
/// fleet's fp6 experiment (`embed_proof.csv` rows quoted in fp6-via-fp8.md §1:
/// `0x01->0x20, 0x08->0x38, 0x1f->0x4f, 0x20->0x80` for E2M3 and
/// `0x01->0x18, 0x1c->0x58, 0x1f->0x5e, 0x20->0x80` for E3M2). The test
/// `embed_tables_match_formula` re-derives every entry from `e4m3::encode(decode(c))`,
/// so a wrong literal cannot survive the suite.
pub const E2M3_TO_E4M3: [u8; 64] = [
    0x00, 0x20, 0x28, 0x2c, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f,
    0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f,
    0x80, 0xa0, 0xa8, 0xac, 0xb0, 0xb2, 0xb4, 0xb6, 0xb8, 0xb9, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf,
    0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf,
];

/// E3M2 code -> E4M3 byte, exact embedding (64 entries). Same provenance as
/// [`E2M3_TO_E4M3`].
pub const E3M2_TO_E4M3: [u8; 64] = [
    0x00, 0x18, 0x20, 0x24, 0x28, 0x2a, 0x2c, 0x2e, 0x30, 0x32, 0x34, 0x36, 0x38, 0x3a, 0x3c, 0x3e,
    0x40, 0x42, 0x44, 0x46, 0x48, 0x4a, 0x4c, 0x4e, 0x50, 0x52, 0x54, 0x56, 0x58, 0x5a, 0x5c, 0x5e,
    0x80, 0x98, 0xa0, 0xa4, 0xa8, 0xaa, 0xac, 0xae, 0xb0, 0xb2, 0xb4, 0xb6, 0xb8, 0xba, 0xbc, 0xbe,
    0xc0, 0xc2, 0xc4, 0xc6, 0xc8, 0xca, 0xcc, 0xce, 0xd0, 0xd2, 0xd4, 0xd6, 0xd8, 0xda, 0xdc, 0xde,
];

/// Shared decoder. All 64 codes finite (no Inf/NaN; all-ones exponent is the
/// max-norm code). Codes >= 64 use `code & 0x3F`.
fn decode_gen(code: u8, mbits: u32, bias: i32, ebits: u32) -> f32 {
    let c = code & 0x3f;
    let sign_neg = (c & 0x20) != 0;
    let e = (c >> mbits) & ((1u8 << ebits) - 1);
    let m = c & ((1u8 << mbits) - 1);
    let bits: u32 = if e == 0 {
        // denorm: m * 2^(1 - bias - mbits)
        if m == 0 {
            0
        } else {
            let k = 7 - m.leading_zeros(); // floor(log2 m), u32
            let q = k as i32 + 1 - bias - mbits as i32;
            ((q + 127) as u32) << 23 | (((m as u32) - (1u32 << k)) << (23 - k))
        }
    } else {
        // normal: (1 + m / 2^mbits) * 2^(e - bias)
        let q = e as i32 - bias;
        (((q + 127) as u32) << 23) | ((m as u32) << (23 - mbits))
    };
    let v = f32::from_bits(bits);
    if sign_neg {
        -v
    } else {
        v
    }
}

/// Round `x * 2^e` to an integer with round-half-to-even (ties to even LSB of
/// the result). Pure bit ops; no float involved.
fn round_pow2(x: u32, e: i32) -> u32 {
    if e >= 0 {
        return x << e;
    }
    let sh = (-e) as u32;
    if sh >= 32 {
        return 0;
    }
    let base = x >> sh;
    let dropped = x & ((1u32 << sh) - 1);
    let half = 1u32 << (sh - 1);
    if dropped > half || (dropped == half && (base & 1) == 1) {
        base + 1
    } else {
        base
    }
}

/// Shared saturating RNE encoder. FP6 has no Inf/NaN slots, so `NaN` and
/// `+-inf` saturate to `+-max_norm` (SATFINITE behavior of the conversion
/// path the fleet validated). Exponent overflow saturates to `max_norm`.
fn encode_gen(v: f32, mbits: u32, bias: i32, ebits: u32) -> u8 {
    let bits = v.to_bits();
    let sign = if bits & 0x8000_0000 != 0 { 0x20u8 } else { 0u8 };
    let max_code = sign | (((((1u32 << ebits) - 1) << mbits) | ((1u32 << mbits) - 1)) as u8);
    let mag = bits & 0x7fff_ffff;
    if mag >= 0x7f80_0000 {
        return max_code; // inf / NaN -> saturate to +-max_norm
    }
    if mag == 0 {
        return sign; // +-0
    }
    let mut q = (mag >> 23) as i32 - 127; // true exponent of a normal f32
    let m24 = (mag & 0x007f_ffff) | 0x0080_0000;
    if q < 1 - bias {
        // denorm band: lattice quantum 2^(1-bias-mbits); n = m24 * 2^(q+bias+mbits-24)
        let n = round_pow2(m24, q + bias + mbits as i32 - 24);
        if n >= 1 << mbits {
            // rounded up into the smallest normal (e=1, m=0)
            sign | (1u8 << mbits)
        } else {
            sign | n as u8
        }
    } else {
        // normal band with unbiased exponent q: quantum 2^(q-mbits);
        // n = m24 * 2^(mbits-23) (mantissa re-reduction, RNE on code parity)
        let mut n = round_pow2(m24, mbits as i32 - 23);
        if n >= 2 << mbits {
            n >>= 1;
            q += 1;
        }
        let ef = q + bias;
        if ef > (1i32 << ebits) - 1 {
            return max_code;
        }
        sign | (((ef as u32) << mbits) | (n - (1 << mbits))) as u8
    }
}

/// Decode any of the 64 E2M3 codes. All finite; max magnitude 7.5.
#[inline]
pub fn e2m3_decode(code: u8) -> f32 {
    decode_gen(code, 3, 1, 2)
}

/// Decode any of the 64 E3M2 codes. All finite; max magnitude 28.
#[inline]
pub fn e3m2_decode(code: u8) -> f32 {
    decode_gen(code, 2, 3, 3)
}

/// Encode to E2M3 (RNE, saturating at +-7.5; NaN/inf -> +-7.5).
#[inline]
pub fn e2m3_encode(v: f32) -> u8 {
    encode_gen(v, 3, 1, 2)
}

/// Encode to E3M2 (RNE, saturating at +-28; NaN/inf -> +-28).
#[inline]
pub fn e3m2_encode(v: f32) -> u8 {
    encode_gen(v, 2, 3, 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e4m3;

    #[test]
    fn decode_golden_rows_from_experiment_report() {
        // fp6-via-fp8.md §1 table rows (independent Python cross-check):
        assert_eq!(e2m3_decode(0x00), 0.0);
        assert_eq!(e2m3_decode(0x01), 0.125);
        assert_eq!(e2m3_decode(0x08), 1.0);
        assert_eq!(e2m3_decode(0x10), 2.0);
        assert_eq!(e2m3_decode(0x1f), 7.5);
        assert_eq!(e2m3_decode(0x20).to_bits(), (-0.0f32).to_bits());
        assert_eq!(e3m2_decode(0x01), 0.0625);
        assert_eq!(e3m2_decode(0x08), 0.5);
        assert_eq!(e3m2_decode(0x10), 2.0);
        assert_eq!(e3m2_decode(0x1c), 16.0);
        assert_eq!(e3m2_decode(0x1f), 28.0);
        assert_eq!(e3m2_decode(0x20).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn exhaustive_rt_all_64_each() {
        // F7: all 64 codes round-trip through the encoder, both formats.
        for c in 0u8..64 {
            assert_eq!(e2m3_encode(e2m3_decode(c)), c, "E2M3 rt {c}");
            assert_eq!(e3m2_encode(e3m2_decode(c)), c, "E3M2 rt {c}");
        }
    }

    #[test]
    fn embed_tables_match_formula() {
        // Proof of exactness by enumeration: the E4M3 encode of every FP6
        // magnitude equals the const table entry, decode of it returns the
        // same value, and re-decoding the E4M3 byte into FP6 yields the
        // original code (64/64 + 64/64, mirrors [PROVEN-ENUMERATIVE]).
        for c in 0u8..64 {
            let v = e2m3_decode(c);
            let av = f32::from_bits(v.to_bits() & 0x7fff_ffff);
            let mag = e4m3::encode(av);
            let sb = ((v.to_bits() >> 24) & 0x80) as u8;
            assert_eq!(E2M3_TO_E4M3[c as usize], mag | sb, "E2M3 embed {c:02X}");
            assert_eq!(
                e4m3::decode(E2M3_TO_E4M3[c as usize]).to_bits(),
                v.to_bits(),
                "E2M3 embed decode {c:02X}"
            );
            assert_eq!(
                e2m3_encode(e4m3::decode(E2M3_TO_E4M3[c as usize])),
                c,
                "E2M3 rt-code {c:02X}"
            );

            let v = e3m2_decode(c);
            let av = f32::from_bits(v.to_bits() & 0x7fff_ffff);
            let mag = e4m3::encode(av);
            let sb = ((v.to_bits() >> 24) & 0x80) as u8;
            assert_eq!(E3M2_TO_E4M3[c as usize], mag | sb, "E3M2 embed {c:02X}");
            assert_eq!(
                e4m3::decode(E3M2_TO_E4M3[c as usize]).to_bits(),
                v.to_bits(),
                "E3M2 embed decode {c:02X}"
            );
            assert_eq!(
                e3m2_encode(e4m3::decode(E3M2_TO_E4M3[c as usize])),
                c,
                "E3M2 rt-code {c:02X}"
            );
        }
        assert_eq!(E2M3_TO_E4M3[0x20], 0x80);
        assert_eq!(E3M2_TO_E4M3[0x20], 0x80); // -0 preserved
    }

    #[test]
    fn values_are_dyadic_lattice() {
        // every FP6 value is a multiple of 2^-3 (E2M3) / 2^-4 (E3M2)
        for c in 0u8..64 {
            let v = e2m3_decode(c) * 8.0;
            assert_eq!(v, v.trunc());
            let v = e3m2_decode(c) * 16.0;
            assert_eq!(v, v.trunc());
        }
    }

    #[test]
    fn saturating_and_midpoint_behavior() {
        assert_eq!(e2m3_encode(100.0), 0x1f); // > 7.5 -> maxnorm
        assert_eq!(e2m3_encode(f32::INFINITY), 0x1f);
        assert_eq!(e2m3_encode(f32::NAN), 0x1f); // no NaN slot: saturate
        assert_eq!(e2m3_encode(-1e30), 0x3f);
        assert_eq!(e3m2_encode(1e9), 0x1f);
        assert!(e3m2_encode(-0.0) & 0x20 != 0); // -0 sign kept
                                                // RNE between grid neighbours: 0.1875 is exactly between E2M3 denorms
                                                // 0.125 (code 1) and 0.25 (code 2) -> tie to even code 2
        assert_eq!(e2m3_encode(0.1875), 2);
        // 0.4375 between 0.375 (3) and 0.5 (4) -> even -> 4
        assert_eq!(e2m3_encode(0.4375), 4);
        // non-tie: 0.19 is above the 0.1875 midpoint -> 0.25 (code 2);
        // 0.18 is below -> 0.125 (code 1)
        assert_eq!(e2m3_encode(0.19), 2);
        assert_eq!(e2m3_encode(0.18), 1);
    }
}
