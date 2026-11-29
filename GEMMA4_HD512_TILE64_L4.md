# Live CUDA Benchmark — Gemma 4 `global_head_dim=512` SMEM Tile Ladder (`NVIDIA L4` / `sm_89`)

- **Hardware:** `NVIDIA L4` (`sm_89`, max opt-in SMEM `99.0 KB`) · PyTorch `2.14.1+cu130`
- **Geometry:** `B=1`, `Hq=16`, `Hkv=2` (GQA `8x`), `head_dim=512`, causal BF16

| Seq Len | Mem-Eff SDPA | `default` | `64x64 s1` | `32x32 s1` | `32x16 s1` | `16x32 s1` | `16x16 s1` | Best Flex vs SDPA | Best Parity |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `0.767ms` | OOM | OOM | `0.654ms` | `0.662ms` | `0.755ms` | `0.883ms` | **`1.17x`** (`flex_32x32_s1`) | `0.003906` |
| `2048` | `2.900ms` | OOM | OOM | `3.037ms` | `2.747ms` | `3.509ms` | `4.161ms` | **`1.06x`** (`flex_32x16_s1`) | `0.007812` |
| `4096` | `11.391ms` | OOM | OOM | `10.098ms` | `10.979ms` | `12.973ms` | `15.602ms` | **`1.13x`** (`flex_32x32_s1`) | `0.007812` |
| `8192` | `43.090ms` | OOM | OOM | `38.913ms` | `41.084ms` | `51.030ms` | `61.725ms` | **`1.11x`** (`flex_32x32_s1`) | `0.003906` |

### Failure Diagnostics (at S=1024)
- `flex_default`: `InductorError: OutOfMemoryError: out of resource: triton_tem_fused_flex_attention_0 Required: 102400 Hardware limit:101376 Reducing block sizes or `num_stages` may help.`
- `flex_64x64_s1`: `InductorError: RuntimeError: No valid triton configs. OutOfMemoryError: out of resource: triton_tem_fused_flex_attention_0 Required: 139264 Hardware limit:101376 Reducing bloc`
