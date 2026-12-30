//! One-shot generator for the fleet-local blocked-scale KAT anchor
//! (design §1.5 KAT-3 / §1.8 item 4). Writes
//! `$NVFP4_KAT_OUT/blocked_q_proj_L0.u8` — the crate's F5 swizzle of the real
//! q_proj_L0 scale stream — plus a sidecar `.sha256` produced by the shell.
//! This is a CRATE-GENERATED determinism anchor: when the harness `dumpblocked`
//! mode lands (0.2.0), byte-equality against the harness buffer upgrades it to
//! a true golden. Not run by `cargo test`; fixtures stay out of the package.

use nvfp4_codec::swizzle;

fn main() -> std::process::ExitCode {
    let fx = std::env::var("NVFP4_FIXTURE_DIR")
        .unwrap_or_else(|_| "/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2".into());
    let out = std::env::var("NVFP4_KAT_OUT")
        .unwrap_or_else(|_| "/home/caseydigennaro/fleet-handoff/data/nvfp4-codec-kats".into());
    let plain_path = format!("{fx}/weights/q_proj_L0/scale_plain.f32");
    let Ok(bytes) = std::fs::read(&plain_path) else {
        eprintln!("missing fixture {plain_path}");
        return std::process::ExitCode::FAILURE;
    };
    let scales: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (n, k) = (512usize, 3072usize);
    let s = k / 16;
    let mut blocked = vec![0u8; swizzle::blocked_len(n, s)];
    swizzle::blocked_scale_encode(&scales, n, s, &mut blocked).expect("swizzle");
    std::fs::create_dir_all(&out).expect("mkdir");
    let dst = format!("{out}/blocked_q_proj_L0.u8");
    std::fs::write(&dst, &blocked).expect("write");
    println!("wrote {dst} ({} bytes)", blocked.len());
    std::process::ExitCode::SUCCESS
}
