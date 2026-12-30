//! `nvfp4-codec/v1` JSON reports (std only). Hand-rolled, no serde — same
//! convention as `weight-diff/v1` and `box-state/v1` in the sibling crates.
//!
//! Schema invariants for quilt cells: `"schema"` is always the first key,
//! sha256s are lowercase hex, global scales are emitted as raw f32 bits
//! (`global_scale_bits`) rather than decimal floats where bits suffice, and
//! all changes forward of v1 are additive.

use crate::sha256;
use alloc::string::String;

extern crate alloc;

/// The operation a report describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Tensor-level encode.
    Encode,
    /// Tensor-level decode.
    Decode,
    /// Swizzle of a scale stream.
    Swizzle,
    /// Known-answer-test summary.
    Kat,
}

impl Op {
    /// Stable schema token.
    pub fn as_str(self) -> &'static str {
        match self {
            Op::Encode => "encode",
            Op::Decode => "decode",
            Op::Swizzle => "swizzle",
            Op::Kat => "kat",
        }
    }
}

/// One content-addressed stream in a report.
#[derive(Debug, Clone)]
pub struct StreamInfo {
    /// Byte length of the stream.
    pub bytes: usize,
    /// Lowercase hex sha256 of the stream bytes.
    pub sha256: String,
}

impl StreamInfo {
    /// Digest a byte stream into schema-ready form.
    pub fn of(data: &[u8]) -> Self {
        StreamInfo {
            bytes: data.len(),
            sha256: sha256::sha256_hex(data),
        }
    }
}

/// Statistics block (design §1.6).
#[derive(Debug, Clone)]
pub struct Stats {
    /// Largest decoded block scale (f32 rendered via Debug).
    pub scale_amax: f32,
    /// Fraction of encoded elements whose code is +/-0.
    pub zero_frac: f64,
    /// Self-consistency statistic from re-encoding dequantized data
    /// (1.0 = fixed point; see KAT-5).
    pub requant_agreement: f64,
}

/// One tensor operation, per `nvfp4-codec/v1`.
#[derive(Debug, Clone)]
pub struct TensorReport {
    /// The operation performed.
    pub op: Op,
    /// Tensor name (opaque label; JSON-escaped on output).
    pub name: String,
    /// Rows.
    pub n: usize,
    /// Cols (must be a multiple of 16 for NVFP4).
    pub k: usize,
    /// Raw bits of the f32 global scale (F9); emitted as `0x%08x`.
    pub global_scale_bits: u32,
    /// Packed-nibble stream digest (present for encode/kat reports).
    pub packed: Option<StreamInfo>,
    /// Plain/RAW scale-stream digest.
    pub scale_raw: Option<StreamInfo>,
    /// Blocked operand stream digest (post-swizzle).
    pub blocked: Option<StreamInfo>,
    /// Stats block.
    pub stats: Stats,
    /// Optional box-state label (fleet rule: the box's state beside every
    /// published number); `schema_ref` points at `box-state/v1`.
    pub box_label: Option<String>,
}

impl TensorReport {
    /// Render as a single-line `nvfp4-codec/v1` JSON object (byte-stable:
    /// fixed key order, no whitespace beyond the documented form).
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(512);
        s.push_str("{\"schema\":\"nvfp4-codec/v1\"");
        s.push_str(",\"op\":\"");
        s.push_str(self.op.as_str());
        s.push_str("\",\"codec_version\":\"");
        s.push_str(env!("CARGO_PKG_VERSION"));
        s.push_str("\",\"rounding\":\"midpoint-up\"");
        s.push_str(",\"tensor\":{\"name\":\"");
        json_escape(&self.name, &mut s);
        core::fmt::write(
            &mut s,
            format_args!(
                "\",\"n\":{n},\"k\":{k},\"global_scale_bits\":\"0x{g:08x}\"}}",
                n = self.n,
                k = self.k,
                g = self.global_scale_bits
            ),
        )
        .ok();
        s.push_str(",\"streams\":{");
        let mut first = true;
        for (key, si) in [
            ("packed", &self.packed),
            ("scale_raw", &self.scale_raw),
            ("blocked", &self.blocked),
        ] {
            if let Some(si) = si {
                if !first {
                    s.push(',');
                }
                first = false;
                core::fmt::write(
                    &mut s,
                    format_args!(
                        "\"{key}\":{{\"bytes\":{b},\"sha256\":\"{h}\"}}",
                        b = si.bytes,
                        h = si.sha256
                    ),
                )
                .ok();
            }
        }
        s.push('}');
        core::fmt::write(
            &mut s,
            format_args!(
                ",\"stats\":{{\"elements\":{el},\"blocks\":{bl},\"scale_amax\":{sa:?},\"zero_frac\":{zf:?},\"requant_agreement\":{ra:?}}}",
                el = self.n * self.k,
                bl = self.n * self.k / 16,
                sa = self.stats.scale_amax,
                zf = self.stats.zero_frac,
                ra = self.stats.requant_agreement
            ),
        )
        .ok();
        s.push_str(",\"box\":{\"schema_ref\":\"box-state/v1\"");
        if let Some(label) = &self.box_label {
            s.push_str(",\"label\":\"");
            json_escape(label, &mut s);
            s.push('"');
        }
        s.push('}'); // close box
        s.push('}'); // close root
        s
    }
}

/// Build a report for a quantized tensor: `global_scale` bits verbatim,
/// streams digested, scale_amax = max decoded block scale, zero_frac over
/// packed nibbles' magnitude bits, and `requant_agreement` supplied by the
/// caller (measured via `tensor::quantize` re-run, KAT-5 style).
#[allow(clippy::too_many_arguments)] // fixed v1 schema field order; callers pass all streams
pub fn summarize(
    op: Op,
    name: &str,
    n: usize,
    k: usize,
    global_scale: f32,
    packed: &[u8],
    scale_raw: &[u8],
    blocked: Option<&[u8]>,
    requant_agreement: f64,
) -> TensorReport {
    use crate::e4m3;
    let mut scale_amax = 0f32;
    for &b in scale_raw {
        let d = e4m3::decode(b);
        if d > scale_amax {
            scale_amax = d;
        }
    }
    let elems = n * k;
    let zeros = packed.iter().filter(|&&b| b & 0x0f == 0).count()
        + packed.iter().filter(|&&b| b >> 4 == 0).count();
    TensorReport {
        op,
        name: String::from(name),
        n,
        k,
        global_scale_bits: global_scale.to_bits(),
        packed: Some(StreamInfo::of(packed)),
        scale_raw: Some(StreamInfo::of(scale_raw)),
        blocked: blocked.map(StreamInfo::of),
        stats: Stats {
            scale_amax,
            zero_frac: zeros as f64 / elems.max(1) as f64,
            requant_agreement,
        },
        box_label: None,
    }
}

fn json_escape(src: &str, out: &mut String) {
    for c in src.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                core::fmt::write(out, format_args!("\\u{:04x}", c as u32)).ok();
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_shape_smoke() {
        let packed = [0x21u8, 0x7d, 0x40, 0xb9, 0xa5, 0xf2, 0x42, 0xe6];
        let scale_raw = [0x38u8];
        let r = summarize(
            Op::Encode,
            "synthetic/q_proj",
            1,
            16,
            f32::from_bits(0x38d8_6186),
            &packed,
            &scale_raw,
            None,
            1.0,
        );
        let j = r.to_json();
        // key order and schema invariants
        assert!(j.starts_with("{\"schema\":\"nvfp4-codec/v1\",\"op\":\"encode\""));
        assert!(j.contains("\"codec_version\":\"0.1.0\""));
        assert!(j.contains("\"rounding\":\"midpoint-up\""));
        assert!(j.contains("\"global_scale_bits\":\"0x38d86186\""));
        assert!(j.contains("\"elements\":16,\"blocks\":1"));
        assert!(j.ends_with("\"box\":{\"schema_ref\":\"box-state/v1\"}}"));
        // lowercase hex sha256
        let si = r.packed.clone().unwrap();
        assert_eq!(si.sha256.len(), 64);
        assert!(si
            .sha256
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        // exact digest agreement with the system tool is verified in
        // tests/report_smoke.rs against `sha256sum` output on the box.
        let _ = &j;
    }

    #[test]
    fn escaping() {
        let mut r = summarize(Op::Kat, "we\"ird\\name", 1, 16, 1.0, &[], &[], None, 0.5);
        r.name = String::from("a\"b\\c");
        let j = r.to_json();
        assert!(j.contains("\"name\":\"a\\\"b\\\\c\""), "{j}");
    }
}
