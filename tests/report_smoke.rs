//! Schema smoke: `nvfp4-codec/v1` reports are byte-stable, first key =
//! schema, lowercase-hex digests, and the internal SHA-256 agrees with the
//! system `sha256sum` on a multi-KB pseudo-random stream (skips if the tool
//! is absent). Extends the in-module unit tests.

use nvfp4_codec::report::{summarize, Op};

fn prng_stream(len: usize) -> Vec<u8> {
    let mut x = 0x1234_5678u32;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 24) as u8
        })
        .collect()
}

#[test]
fn json_shape_and_digest_crosscheck() {
    let packed = prng_stream(5000);
    let scales = prng_stream(313);
    let rep = summarize(
        Op::Encode,
        "smoke/tensor",
        1252,
        16,
        f32::from_bits(0x38d8_6186),
        &packed,
        &scales,
        None,
        1.0,
    );
    let j = rep.to_json();
    assert!(j.starts_with(
        "{\"schema\":\"nvfp4-codec/v1\",\"op\":\"encode\",\"codec_version\":\"0.1.0\""
    ));
    assert!(j.contains("\"rounding\":\"midpoint-up\""));
    assert!(j.contains("\"blocks\":1252"));
    assert!(j.ends_with("\"box\":{\"schema_ref\":\"box-state/v1\"}}"));
    // external digest cross-check (streaming-boundary discipline, cf. the
    // gguf-mmap 0.1.1 Sha256 padding bug class)
    let tmp = std::env::temp_dir().join(format!("nvfp4codec-smoke-{}", std::process::id()));
    std::fs::write(&tmp, &packed).unwrap();
    let ok = std::process::Command::new("sha256sum")
        .arg(&tmp)
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_string()
        });
    std::fs::remove_file(&tmp).ok();
    match ok {
        Ok(ext) => {
            let mine = rep.packed.clone().unwrap().sha256;
            assert_eq!(
                mine,
                ext,
                "internal sha256 != sha256sum at len {}",
                packed.len()
            );
        }
        Err(_) => eprintln!("skip external sha256sum cross-check (tool unavailable)"),
    }
}
