//! Fixture-gated KATs against the real Dory2-4B-NVFP4 harness data
//! (design doc §1.5/§1.8). Skipped with a note when `NVFP4_FIXTURE_DIR`
//! (default `/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2`) or an
//! individual file is absent — same pattern as gguf-mmap's `tests/fixtures.rs`.
//! No fixture bytes are redistributed with the crate.

use nvfp4_codec::{e2m1, e4m3, swizzle, tensor, Rounding};
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("NVFP4_FIXTURE_DIR")
            .unwrap_or_else(|_| "/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2".into()),
    )
}

fn try_read(rel: &str) -> Option<Vec<u8>> {
    let p = fixture_dir().join(rel);
    if !p.exists() {
        eprintln!("skip fixture (missing): {}", p.display());
        return None;
    }
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skip fixture (unreadable): {}: {e}", p.display());
            None
        }
    }
}

fn f32_stream(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

const TENSORS: [(&str, usize, usize); 3] = [
    ("q_proj_L0", 512, 3072),
    ("v_proj_L0", 9216, 3072),
    ("down_proj_L1", 3072, 12288),
];

/// KAT-2: decoded scale stream equality — `e4m3::decode` applied to
/// `weights/<t>/scale_raw.u8` reproduces `scale_plain.f32` bit-for-bit
/// (facts F6; the same rule `extract_weights.py::e4m3_dec` used on this box).
#[test]
fn kat2_scale_stream_bit_equality() {
    for (name, n, k) in TENSORS {
        let Some(raw) = try_read(&format!("weights/{name}/scale_raw.u8")) else {
            continue;
        };
        let Some(plain) = try_read(&format!("weights/{name}/scale_plain.f32")) else {
            continue;
        };
        let nblocks = n * k / 16;
        assert_eq!(raw.len(), nblocks, "{name} raw size");
        assert_eq!(plain.len(), nblocks * 4, "{name} plain size");
        for (i, &b) in raw.iter().enumerate() {
            let got = f32::from_le_bytes([
                plain[4 * i],
                plain[4 * i + 1],
                plain[4 * i + 2],
                plain[4 * i + 3],
            ]);
            let mine = e4m3::decode(b);
            assert_eq!(
                mine.to_bits(),
                got.to_bits(),
                "{name} block {i} byte {b:02X}"
            );
            // real scale streams never touch the NaN or negative slots
            assert!(b < 0x7f, "{name} byte {i} = {b:02X} >= 0x7f");
        }
    }
}

/// KAT-4: xhw dump anchors. `B_packed.bin` is byte-identical to
/// `weights/q_proj_L0/packed.u8`; `B_scale.f32`'s first `N*K/4*4 = 393216`
/// bytes equal `scale_plain.f32`; the remaining 4,080-byte tail is a known
/// harness dump bug (`dory2_gemm.cu:318` passes `size()*4` as fwrite's element
/// count at record-size 4, so adjacent-heap bytes follow the valid stream).
/// Semantics are PINNED: consumers (including xhw/exact_fp16_check.py:58) read
/// only the first N*K/16 floats; the tail is excluded from all assertions and
/// this test asserts its presence/size so a future re-dump that changes the
/// layout fails loudly (design §1.10 open item closed at the vector level;
/// strict tail semantics, if ever defined, remain a 0.2.0 harness fix).
#[test]
fn kat4_xhw_dump_operand_anchors() {
    let Some(bp) = try_read("xhw/dump/B_packed.bin") else {
        return;
    };
    let Some(bs) = try_read("xhw/dump/B_scale.f32") else {
        return;
    };
    let Some(ap) = try_read("xhw/dump/A_packed.bin") else {
        return;
    };
    let Some(as_) = try_read("xhw/dump/A_scale.f32") else {
        return;
    };
    let Some(meta) = try_read("xhw/dump/meta.txt") else {
        return;
    };
    let Some(qp) = try_read("weights/q_proj_L0/packed.u8") else {
        return;
    };
    let Some(qs) = try_read("weights/q_proj_L0/scale_plain.f32") else {
        return;
    };

    assert_eq!(bp, qp, "B_packed.bin != q_proj_L0/packed.u8");
    let (m, n, k, gs_bits) = parse_meta(&meta);
    assert_eq!((m, n, k), (8, 512, 3072), "meta dims");
    assert_eq!(
        gs_bits, 0x38d86186,
        "gscale bits must equal the q_proj_L0 checkpoint scale"
    );
    let nominal = (n * k / 16 * 4) as usize;
    assert_eq!(
        bs.len(),
        nominal + 4080,
        "B_scale.f32 = nominal + documented 4080-byte dump-bug tail"
    );
    assert_eq!(
        &bs[..nominal],
        &qs[..],
        "B_scale prefix must equal scale_plain.f32"
    );

    // A stream (harness-quantized activations): every element of the packed
    // stream is a valid code, every scale is an exact E4M3 grid value
    // (512 * scale integral) and re-encodes bit-exactly.
    assert_eq!(ap.len(), (m * k / 2) as usize);
    assert_eq!(as_.len(), (m * k / 16 * 4) as usize);
    for v in f32_stream(&as_) {
        let scaled = v * 512.0;
        assert_eq!(scaled, scaled.trunc(), "A_scale 512x not integral");
        let b = e4m3::encode(v);
        assert_eq!(
            e4m3::decode(b).to_bits(),
            v.to_bits(),
            "A_scale not on E4M3 grid"
        );
    }
    for i in 0..(m * k) as usize {
        let byte = ap[i / 2] as u32;
        let code = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
        let d = e2m1::decode(code as u8);
        let twice = 2.0 * d;
        assert_eq!(twice, twice.trunc(), "2*e2m1 not integral at {i}");
    }
    // D_gpu anchor: right size for M x N fp16 (digest equality vs
    // result_thor_cpu.json is checked in PROVENANCE.md; the crate test
    // cross-checks the exact integers the checker consumed above).
    let d = std::fs::read(fixture_dir().join("xhw/dump/D_gpu.f16"));
    if let Ok(d) = d {
        assert_eq!(d.len(), (m * n * 2) as usize);
    }
}

fn parse_meta(bytes: &[u8]) -> (u64, u64, u64, u32) {
    let s = std::str::from_utf8(bytes).expect("meta.txt utf8");
    let mut it = s.split_whitespace();
    let m: u64 = it.next().unwrap().parse().unwrap();
    let n: u64 = it.next().unwrap().parse().unwrap();
    let k: u64 = it.next().unwrap().parse().unwrap();
    let _gs: f32 = it.next().unwrap().parse().unwrap();
    let bits = u32::from_str_radix(it.next().unwrap().trim_start_matches("0x"), 16).unwrap();
    (m, n, k, bits)
}

/// KAT-5 (pinned form, measured 2026-12-30 on this box): re-quantizing
/// `dequant(checkpoint)` with the F2/F3 rule reproduces the checkpoint's
/// SCALE stream bit-for-bit (100% of blocks, all three tensors), and the
/// PACKED stream bit-for-bit except code 8 -> code 0: `e2m1` of `-0.0` is
/// `0x0` because the harness sign test is `v < 0` (false for -0), so the
/// fixed point folds negative zeros. Second-pass requantization is then
/// fully byte-identical (idempotence asserted here); the transition census
/// on 50k q_proj blocks was exactly {8 -> 0: 27156}, all other pairs 0.
#[test]
fn kat5_requant_fixed_point() {
    for (name, n, k) in TENSORS {
        let Some(packed) = try_read(&format!("weights/{name}/packed.u8")) else {
            return;
        };
        let Some(plain) = try_read(&format!("weights/{name}/scale_plain.f32")) else {
            return;
        };
        let scales = f32_stream(&plain);
        let mut vals = vec![0f32; k];
        let mut rp = vec![0u8; k / 2];
        let mut rs = vec![0f32; k / 16];
        let mut rp2 = vec![0u8; k / 2];
        let mut rs2 = vec![0f32; k / 16];
        let mut zero_sign_folds = 0usize;
        for r in 0..n {
            // stream per row (design §1.8 item 3 shape: small windows)
            let prow = &packed[r * (k / 2)..r * (k / 2) + k / 2];
            let pscl = &scales[r * (k / 16)..r * (k / 16) + k / 16];
            tensor::dequant(prow, pscl, 1.0, 1, k, &mut vals).unwrap();
            tensor::quantize(&vals, 1, k, &mut rp, &mut rs, Rounding::MidpointUp).unwrap();
            // scale stream bit-exact
            for j in 0..k / 16 {
                assert_eq!(
                    rs[j].to_bits(),
                    pscl[j].to_bits(),
                    "{name} r{r} blk{j} scale"
                );
            }
            // packed: equal or 8->0 fold only
            for (i, &b) in rp.iter().enumerate() {
                let ob = prow[i];
                if b != ob {
                    for (oc, nc) in [(ob & 0x0f, b & 0x0f), (ob >> 4, b >> 4)] {
                        if oc != nc {
                            assert_eq!(
                                (oc, nc),
                                (8, 0),
                                "{name} unexpected transition {oc:X}->{nc:X} at r{r} byte{i}"
                            );
                            zero_sign_folds += 1;
                        }
                    }
                }
            }
            // idempotence: requantizing the requantized row is byte-identical
            tensor::dequant(&rp, &rs, 1.0, 1, k, &mut vals).unwrap();
            tensor::quantize(&vals, 1, k, &mut rp2, &mut rs2, Rounding::MidpointUp).unwrap();
            assert_eq!(rp2, rp, "{name} r{r} pass2 packed");
            for j in 0..k / 16 {
                assert_eq!(rs2[j].to_bits(), rs[j].to_bits(), "{name} r{r} pass2 scale");
            }
        }
        eprintln!("KAT-5 {name}: scale_agreement=1.000000 zero_sign_folds={zero_sign_folds}");
    }
}

/// Streaming: chunked dequant of the largest tensor equals a monolithic
/// dequant bit-for-bit (weight-diff chunk-invariance discipline).
#[test]
fn streaming_chunk_invariance() {
    let Some(packed) = try_read("weights/down_proj_L1/packed.u8") else {
        return;
    };
    let Some(plain) = try_read("weights/down_proj_L1/scale_plain.f32") else {
        return;
    };
    let (n, k) = (3072usize, 12288usize);
    let scales = f32_stream(&plain);
    let mut fold_mono = 0u64;
    let mut whole = vec![0f32; k];
    for r in 0..n {
        tensor::dequant(
            &packed[r * (k / 2)..(r + 1) * (k / 2)],
            &scales[r * (k / 16)..(r + 1) * (k / 16)],
            1.0,
            1,
            k,
            &mut whole,
        )
        .unwrap();
        for v in &whole {
            fold_mono ^= v.to_bits() as u64;
        }
    }
    let mut fold_chunk = 0u64;
    let mut win = vec![0f32; 64 * k];
    for rb in (0..n).step_by(64) {
        let rows = 64.min(n - rb);
        tensor::dequant(
            &packed[rb * (k / 2)..(rb + rows) * (k / 2)],
            &scales[rb * (k / 16)..(rb + rows) * (k / 16)],
            1.0,
            rows,
            k,
            &mut win[..rows * k],
        )
        .unwrap();
        for v in &win[..rows * k] {
            fold_chunk ^= v.to_bits() as u64;
        }
    }
    assert_eq!(
        fold_mono, fold_chunk,
        "64-row windowing changed the bit fold"
    );
}

/// Swizzle on real data (synthetic-side determinism; the harness-side golden
/// for this buffer is the 0.2.0 `dumpblocked` milestone — see CHANGELOG):
/// encode -> decode of q_proj_L0's real scale stream round-trips every value
/// and pad rows stay zero.
#[test]
fn swizzle_roundtrip_on_real_scales() {
    let Some(plain) = try_read("weights/q_proj_L0/scale_plain.f32") else {
        return;
    };
    let scales = f32_stream(&plain);
    let (n, k) = (512usize, 3072usize);
    let s = k / 16;
    let mut blocked = vec![0u8; swizzle::blocked_len(n, s)];
    swizzle::blocked_scale_encode(&scales, n, s, &mut blocked).unwrap();
    let mut back = vec![0f32; n * s];
    swizzle::blocked_scale_decode(&blocked, n, s, &mut back).unwrap();
    for i in 0..n * s {
        assert_eq!(
            back[i].to_bits(),
            e4m3::decode(e4m3::encode_scale(scales[i])).to_bits(),
            "elem {i}"
        );
        // real checkpoint scales are canonical grid values -> identity
        assert_eq!(
            back[i].to_bits(),
            scales[i].to_bits(),
            "canonical round-trip elem {i}"
        );
    }
    assert_eq!(blocked.len(), 512 * 192);
}
