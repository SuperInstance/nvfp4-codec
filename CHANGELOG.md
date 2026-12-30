# Changelog

## 0.1.0 — 2026-12-30

First release. `#![no_std]` core (verified on `thumbv7em-none-eabihf`),
zero dependencies, MSRV 1.74 (verified with rustc 1.74.1 on aarch64).

- E2M1 (NVFP4 element, facts F1/F2/F4), E4M3 scale codes (F6, SATFINITE RNE
  encode + bit-exact decode incl. `-0`/NaN slot), FP6 E2M3/E3M2 decode/encode
  and the enumeration-proven `E2M3_TO_E4M3` / `E3M2_TO_E4M3` embedding tables
  (F7).
- Tensor-level NVFP4 `quantize`/`dequant`/`to_blocked_operand` (F3/F9 rules
  pinned to the harness semantics, incl. the measured `-0 -> +0` requant
  sign-fold and idempotence of the second pass).
- The cuBLASLt `VEC16_UE4M3` 128x4 blocked-scale swizzle (F5) with the
  `index()` formula exposed, bijection and pad-zero tests.
- GGML container blocks: nvfp4(40) 64/36 pack/unpack; mxfp4(39) sizes with an
  explicit `Unsupported` stub (E8M0 decode deferred by design, see below).
- `nvfp4-codec/v1` JSON report under the default `std` feature (no serde,
  hand-rolled SHA-256 cross-checked against system `sha256sum`).
- KAT strategy: math-derived exhaustive suites ship in-crate; real-tensor
  KAT-2/KAT-4/KAT-5 run fixture-gated (`NVFP4_FIXTURE_DIR`) against the
  Dory2.0-4B-NVFP4 harness data on this fleet box and skip when absent.
  The `B_scale.f32` dump tail (4,080 bytes beyond nominal, caused by the
  harness `fwrite` count bug at `dory2_gemm.cu:318`) is documented and
  **excluded from assertions**; prefix bytes are asserted bit-exact.

### Deferred to 0.2.0 (milestones from the design doc)

- **KAT-3 real-tensor swizzle golden**: the harness computes but never
  persists its blocked scale buffer (`dory2_gemm.cu:76` has no dump call;
  the existing `dump` mode emits only plain scales — verified on this box
  2026-12-30). A fleet-owned `dumpblocked` harness mode freezes
  `blocked_*.u8` goldens; until then the crate ships a determinism anchor
  (`blocked_q_proj_L0.u8`, sha256 `6141563e0c8c7d9ac188b343dd080d48f51ff23f
  c905f4265c0ada0fcb38343e`, stored in fleet data, not the crate) plus
  synthetic goldens for the F5 formula.
- Strict semantics for the `B_scale.f32` tail (fix the harness dump first).
- MXFP4 E8M0 scale decode (and encode), `Rounding::Rne` with an independent
  vector set, GGUF `dtype==40` bridge to `gguf-mmap`, streaming iterator
  API, optional thin CLI (`nvfp4-inspect`-style smoke remains unscoped).
- ModelOpt cross-encoder agreement: reported statistic only, never a hard
  gate (tie-breaking of the upstream encoder is unverified territory).
