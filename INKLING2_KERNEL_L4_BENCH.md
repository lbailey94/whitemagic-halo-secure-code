# Live CUDA Benchmark — Fused Triton `Inkling2SoftcappedSwiGLU` (`NVIDIA L4`)

- **Timestamp (UTC):** `2026-11-27T02:04:35.511352+00:00` · **PyTorch:** `2.14.1+cu130`
- **Geometry:** Inkling-2-Small expert FFN width `M=2304` (`gate_softcap=4.0`, `up_softcap=25.0`)
- **FP32 Parity:** fwd max_diff `7.63e-06` · bwd max_diff `5.72e-06` (`passed=True`)
- **BF16 Parity:** fwd max_diff `0.0078125` · bwd max_diff `0.03125` (`passed=True`)

| Routed Tokens (`N`) | Eager Fwd (`ms`) | Triton Fwd (`ms`) | Fwd Speedup | Eager F+B (`ms`) | Triton F+B (`ms`) | F+B Speedup | Eager Peak (`MiB`) | Triton Peak (`MiB`) | Peak VRAM Saved |
| ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `256` | `0.149` | `0.086` | **`1.74x`** | `0.691` | `0.363` | **`1.90x`** | `19.1` | `3.4` | **`82.3%`** |
| `2048` | `1.067` | `0.075` | **`14.22x`** | `2.640` | `0.374` | **`7.07x`** | `153.0` | `27.0` | **`82.4%`** |
| `8192` | `6.974` | `0.494` | **`14.11x`** | `18.087` | `1.291` | **`14.01x`** | `612.0` | `108.0` | **`82.4%`** |
| `32768` | `27.872` | `1.916` | **`14.55x`** | `72.400` | `5.155` | **`14.04x`** | `2448.0` | `432.0` | **`82.4%`** |
