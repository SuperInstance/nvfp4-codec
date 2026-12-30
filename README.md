# nvfp4-codec

Zero-dependency Rust encode/decode for the narrow floating-point formats the
Jetson Thor tensor cores actually read: **NVFP4** (E2M1 elements + per-16-element
UE4M3 block scales + f32 global scale, the TensorRT/ModelOpt layout),
**FP8-E4M3**, **FP6 E2M3/E3M2** through their fleet-proven exact FP8 embedding,
the **cuBLASLt blocked-scale swizzle**, and the **GGML nvfp4(40) container
block** sizes for GGUF interop.

Golden vectors derive from real Dory2.0-4B-NVFP4 checkpoint tensors processed
by this fleet's `dory2_gemm` cuBLASLt harness on the box — see
[`PROVENANCE.md`](PROVENANCE.md). No third-party codec code was read or
translated; tables are proven by enumeration.

- `#![no_std]` core (verified by `cargo build --no-default-features` and a
  `thumbv7em-none-eabihf` compile), `std` feature (default) adds hand-rolled
  `nvfp4-codec/v1` JSON reports — same no-serde convention as the sibling
  crates `gguf-mmap`, `weight-diff`, `box-state`.
- `#![forbid(unsafe_code)]`, zero dependencies, caller-provided buffers,
  bit-ops-only math (no libm, no `f32::abs` — MSRV 1.74 predates core float
  methods; magnitude is a sign-bit mask).
- MSRV 1.74 (`rust-version`), verified with `rustc 1.74.1` on aarch64 and CI.

## Formats & rules encoded

| Fact | Rule |
|------|------|
| F1 | E2M1 positive grid `{0, .5, 1, 1.5, 2, 3, 4, 6}`, code bits `[3]=sign [2..1]=exp [0]=mant` |
| F2 | E2M1 encode: midpoint-threshold scan; **ties go to the larger magnitude** (not RNE) |
| F3 | Block scale: `amax=max\|w\|` over 16; `amax==0 -> 1.0`; else decode of `e4m3_encode(amax/6)`, `0 -> e4m3_decode(byte 1)` |
| F4 | Nibble order: even element index -> low nibble |
| F5 | Blocked scale layout: `idx=(a*(S/4)+d)*512+16*c+4*b+e`, rows padded to 128 |
| F6 | E4M3: round-half-even encode, `__NV_SATFINITE` saturate to 448; exact bit decode |
| F7 | FP6 E2M3/E3M2 embed into E4M3 exactly, 64/64 both ways (enumeration-proven) |
| F8 | GGML blocks: nvfp4 = 64 elems/36 B (4 UE4M3 + 32 nibbles), mxfp4 = 32/17 |
| F9 | Global scale is a plain f32 (alpha / folded); the crate keeps both routes explicit |

The swizzle diagram (F5): a 128-row x 4-col scale tile occupies 512 contiguous
bytes; inside the tile, scale column `s` sits at `4*(s/4) + (s%4)` and row `r`
contributes `16*(r%32) + 4*((r%128)/32)`; tile index `= a*(S/4) + s/4`.

```text
 idx ─► ┌──────────── tile a, col-group d ────────────┐ 512 B
        │ row-band b=0        b=1        b=2      b=3 │
        │ [c0 s0..3][c1 s0..3]…[c31 s0..3] per band   │ 16 B per (band,c)
        └──────────────────────────────────────────────┘
```

Validity note: F5 was recovered empirically on cuBLASLt 131100 / sm_110a /
`VEC16_UE4M3` and cross-checked against CUTLASS `SfKMajorAtom`. Pin that stack
tuple next to any golden you produce with this module.

## Rounding & fleet-safety context

0.1.0 ships exactly one rounding mode, `Rounding::MidpointUp`, mirroring the
harness bit-for-bit. Element ties resolve to the **larger** magnitude. This is
intentional and separate from the fleet's accumulation-side finding
(groundbreaking-experiments.md §2: up-rounded *accumulator updates* are lethal
around N=13 steps; down/nearest are safe) — that result constrains iterative
certificate arithmetic, not the element quantizer the measured certificates
were produced with. A `Rne` element mode with its own independent golden set
lands in 0.2.0 so the two regimes can never be conflated in certs.

One pinned asymmetry (measured on the real checkpoint, all 3 tensors):
`decode` emits `-0.0` for E2M1 code 8, and `encode(-0.0)` is `0x0` (the C sign
test is `v < 0`). Requantizing dequantized NVFP4 data therefore reproduces the
scale stream bit-for-bit and the packed stream exactly **except code 8 -> 0**;
the second pass is fully byte-identical (idempotent).

## API tour

```rust
use nvfp4_codec::{e2m1, e4m3, fp6, swizzle, tensor, block, Rounding};

// code-level
assert_eq!(e2m1::decode(e2m1::encode(1.25, Rounding::MidpointUp)), 1.5); // tie -> larger
assert_eq!(e4m3::decode(0x7e), 448.0);
assert_eq!(fp6::E2M3_TO_E4M3[0x1f], 0x4f); // 7.5 embeds exactly

// tensor-level row-major [N, K]
let w = [0.5f32, 1.2, -3.0, 6.0, 0.0, 2.4, -0.5, -1.5,
         3.0, -6.0, 1.0, -2.0, 0.75, 1.75, 4.0, -4.0];
let mut packed = [0u8; 8];
let mut scales = [0f32; 1];
tensor::quantize(&w, 1, 16, &mut packed, &mut scales, Rounding::MidpointUp).unwrap();
let mut back = vec![0f32; 16];
tensor::dequant(&packed, &scales, 1.0, 1, 16, &mut back).unwrap();
```

Modules: `e2m1`, `e4m3`, `fp6`, `swizzle`, `tensor`, `block`, and
`report` (std). The `report::nvfp4-codec/v1` JSON schema keeps `"schema"` as
the first key, lowercase-hex sha256 content addresses, and bit-exact
`global_scale_bits` instead of decimal floats where bits suffice.

## Tests

- `cargo test --release` — exhaustive code-space suites (all 16 E2M1, all 256
  E4M3, all 64+64 FP6 codes), hand-computed goldens, property tests
  (`2*e2m1 ∈ Z`, `512*e4m3 ∈ Z`), SHA-256 known answers.
- Fixture-gated integration tests (`tests/kat_real_data.rs`) run against real
  Dory2 tensors when `NVFP4_FIXTURE_DIR` (default
  `~/fleet-handoff/data/nvfp4-gemm-dory2`) exists, and skip with a note
  otherwise — crates.io users get the math-derived suite, which is
  self-sufficient. The harness `dumpblocked` swizzle golden and a strict
  `B_scale.f32` tail definition are 0.2.0 items (see CHANGELOG).

## License

MIT OR Apache-2.0, matching the sibling crates. Clean-room lineage and the
fixture content addresses are in [`PROVENANCE.md`](PROVENANCE.md).
