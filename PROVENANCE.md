# PROVENANCE

## What this crate is

A clean-room Rust implementation, written 2026-12-30 on a Jetson Thor
(aarch64, Ubuntu 24.04.5), of the NVFP4 / FP8-E4M3 / FP6 codec rules this
fleet measured with its own cuBLASLt harness. Format semantics come from:

1. **This fleet's own code and data** (all fleet-authored, not third-party):
   - `~/fleet-handoff/data/nvfp4-gemm-dory2/dory2_gemm.cu` — E2M1 grid +
     midpoint rule (`:32-33`), scale rule (`:47-56`), nibble order (`:54-55`),
     swizzle formula (`:38-44`, header `:5-6`), `VEC16_UE4M3` mode (`:94`),
     dequant kernel (`:120-124`), global-scale folding (`:127,138-139`),
     `dump` mode (`:309-326`).
   - `~/fleet-handoff/data/nvfp4-gemm-dory2/extract_weights.py` — E4M3 decode
     formula (`e4m3_dec`), checkpoint stream layout.
   - `~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/exact_fp16_check.py` — the
     integer-lattice properties (`2*e2m1 ∈ Z`, `512*scale ∈ Z`) now mirrored
     as property tests, and the xhw dump semantics.
   - Fleet reports: `groundbreaking-experiments.md` §0/§2/§3/§10,
     `fp6-via-fp8.md` §1 (full 128-row embedding table, `embed_proof.csv`),
     `crate-next-phase-design.md` (this crate's design authority),
     `nvfp4-gemm-dory2.md`.
   - Sibling crate `gguf-mmap` `src/dtype.rs:53-54,58,131-132` for the GGML
     block sizes (F8) — those sizes were themselves extracted by compiling
     llama.cpp's public `static_assert` size formulas (facts, not code).
2. **Published format specifications** as background (OCP FP8/MX documents,
   ggml GGUF docs). NVIDIA's `cuda_fp4.h`/`cuda_fp6.h`/`cuda_fp8.h` are cited
   only as **behavioral references the fleet verified against** (64/64 decoder
   agreement, 2,000,000/2,000,000 quantizer agreement in fp6-via-fp8.md §1);
   no NVIDIA header or ModelOpt source was read into this crate's code.
   The embedding tables are proven by exhaustive enumeration in
   `tests`/unit tests instead — the same [PROVEN-ENUMERATIVE] standard as the
   fp6 experiment.

If a future version translates third-party code directly, that version will
say so (policy carried from `weight-diff`'s provenance).

## Derived tables

- `fp6::E2M3_TO_E4M3` / `fp6::E3M2_TO_E4M3` (64 entries each): generated
  offline 2026-12-30 on this box from the bit formulas in the fleet's own
  fp6 experiment (independent Python implementation), spot-checked against
  the report's quoted `embed_proof.csv` rows, and re-derived entry-by-entry
  at test time from `e4m3::encode(decode(c))` — a wrong literal fails the
  suite.
- SHA-256 (`src/sha256.rs`, private): standard FIPS 180-4 implementation;
  the round constants were regenerated from the spec's cube roots of the
  first 64 primes at authoring time; output cross-checked against system
  `sha256sum` (tests/report_smoke.rs) and the four public known answers.

## Fixture content addresses (real Dory2 data; NOT shipped in the crate)

Verified on this box 2026-12-30 (`sha256sum`), under
`~/fleet-handoff/data/nvfp4-gemm-dory2/`:

| stream | sha256 | notes |
|---|---|---|
| `weights/q_proj_L0/packed.u8` | `36f24e35266896d9dd3a91435e421b2befc65b60653ec2782d025531100f31c1` | manifest anchor; equals `xhw/dump/B_packed.bin` byte-for-byte (asserted in KAT-4) |
| `weights/v_proj_L0/packed.u8` | `09e09f3ecac6386ca284ae7c428b4e415b01d6adc69ce3cabc5052a1bd8d03b2` | manifest anchor |
| `weights/down_proj_L1/packed.u8` | `13d955432ac3f1e92dfa9536a81af207e04389f3eda92fc9b9c8c842c80c7603` | manifest anchor |
| `xhw/dump/A_packed.bin` | `bee857dba7fc10885030f8e908399578b7e64fce5513b23dcfb9deffd6f53c6d` | harness-quantized activations (M=8, K=3072) |
| `xhw/dump/A_scale.f32` | `b2c8dcaa0b3f0ecceeafaf7ec49a973f64c15a2de7718770a624f931ad95f036` | all values on the E4M3 grid (asserted) |
| `xhw/dump/B_scale.f32` | `5d541180bd8878cefdae7cd9817ed949eacc05946239178bd564b84f1143d5ec` | **397,296 B = 393,216 nominal + 4,080 tail.** Cause pinned: `dory2_gemm.cu:318` passes `W.scale_plain.size()*4` as fwrite's element count at record size 4, so adjacent-heap bytes follow the valid stream. Consumers read only the first `N*K/16` floats (`exact_fp16_check.py:58`). The tail carries no semantics; KAT-4 asserts the prefix bit-exact and the total size, so a corrected re-dump fails loudly. Strict tail semantics (or a fixed dump) is a 0.2.0 item. |
| `xhw/dump/D_gpu.f16` | `5a0fa4040a4f96b4e2db98839f73c28f2b7cfcbc801160b5382fb4aaac0f838f` | equals `sha256_D_gpu` in BOTH `xhw/result_thor_cpu.json` and `xhw/board/xhw_result.json` (cross-machine anchor); `sha256_D_exact=296de0d00a2a55dc05d673c07d312da007ce1756a2b716ff556dfd35dff222a7`, `bit_mismatches=1, max_ulp_fp16=1` |
| q_proj_L0 global scale | bits `0x38d86186` (= 1.031784777296707e-4) | identical in `weights/q_proj_L0/meta.json`, `xhw/dump/meta.txt`, and both xhw result JSONs |
| `~/fleet-handoff/data/nvfp4-codec-kats/blocked_q_proj_L0.u8` | `6141563e0c8c7d9ac188b343dd080d48f51ff23fc905f4265c0ada0fcb38343e` | crate-GENERATED F5 swizzle of the real q_proj_L0 scale stream (98,304 B) via `cargo run --example gen_blocked_anchor`; a determinism anchor awaiting the harness `dumpblocked` golden (0.2.0) |

## Measured KAT outcomes (this box, 2026-12-30)

- KAT-2: `e4m3::decode` of all three real `scale_raw.u8` streams equals
  `scale_plain.f32` bit-for-bit (4,113,792 blocks total).
- KAT-5 (pinned): requantizing dequantized checkpoint tensors reproduces the
  scale stream at agreement 1.000000 and the packed stream exactly except
  `-0` sign-folds (code 8 -> 0; counts 53,677 / 969,168 / 1,328,038 for
  q_proj_L0 / v_proj_L0 / down_proj_L1). Transition census on a 50,000-block
  q_proj sample: {(8 -> 0): 27,156}, all other transitions 0. Second-pass
  requantization byte-identical (asserted for all blocks of all three
  tensors).
- Scale-byte census across all three streams: values 0x4D..0x7E, no NaN slot,
  no sign bit (consistent with `e4m3_encode_pos` masking).

## No model weights, no binaries shipped

`exclude = ["tests/fixtures/**"]` follows the gguf-mmap pattern; the crate
package contains source and docs only. Fixture files stay on this fleet box
(content-addressed above); integration tests skip cleanly when absent.

## Authorship

Written by the SuperInstance fleet build agent (MiniMax Code) on Casey
Digennaro's Jetson Thor, from the fleet artifacts cited above.
