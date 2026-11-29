# HALO Optimization Target #4 — Fused Triton Softcapped Chunked Cross-Entropy (`Gemma 4` + `Inkling 2`, Live CUDA)

- **GPU:** `NVIDIA L4` · **PyTorch:** `2.14.1+cu130` · **Triton:** `3.8.0` · **Elapsed:** `32.66s`
- **FP32 Parity:** `loss_diff=2e-06`, `dH_max=0.0`, `dW_max=0.0`, `passed=True`
- **BF16 Parity:** `loss_diff=0.00068`, `dH_max=1.5e-05`, `dW_max=6.1e-05`, `passed=True`

## Gemma-4-26B-A4B (V=262144, D=2816, softcap=30)
| Tokens `N` | Chunk `C` | Eager F+B (ms) | **Fused Triton F+B (ms)** | Speedup | Eager Peak Extra VRAM | **Fused Peak Extra VRAM** | VRAM Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `1024` | `179.75` | **`114.54`** | **`1.57x`** | `4485.5 MiB` | **`3339.0 MiB`** | **`-25.6%`** |
| `2048` | `1024` | `333.33` | **`209.59`** | **`1.59x`** | `7563.0 MiB` | **`3350.0 MiB`** | **`-55.7%`** |
| `4096` | `1024` | **OOM** | **`405.22`** | Unlocked | **OOM** | **`3372.0 MiB`** | **OOM -> Fits** |
| `8192` | `1024` | **OOM** | **`799.81`** | Unlocked | **OOM** | **`3416.0 MiB`** | **OOM -> Fits** |

## Inkling-2 (V=131072->128256, D=2048, softcap=30)
| Tokens `N` | Chunk `C` | Eager F+B (ms) | **Fused Triton F+B (ms)** | Speedup | Eager Peak Extra VRAM | **Fused Peak Extra VRAM** | VRAM Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `1024` | `71.39` | **`42.41`** | **`1.68x`** | `2021.1 MiB` | **`1282.5 MiB`** | **`-36.5%`** |
| `2048` | `1024` | `134.1` | **`76.66`** | **`1.75x`** | `3526.0 MiB` | **`1290.5 MiB`** | **`-63.4%`** |
| `4096` | `1024` | `262.57` | **`148.65`** | **`1.77x`** | `6540.0 MiB` | **`1306.5 MiB`** | **`-80.0%`** |
| `8192` | `1024` | `520.26` | **`288.6`** | **`1.8x`** | `13484.0 MiB` | **`1338.5 MiB`** | **`-90.1%`** |

