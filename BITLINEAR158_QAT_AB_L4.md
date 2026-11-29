# End-to-End Live CUDA QAT A/B — `BitLinear158` Group-128 vs Per-Tensor (`NVIDIA L4`)

- **Model:** `8`-layer SwiGLU Transformer (`d=512, H=8, FFN=1536, ~25.3M params`), identical init/seed/batches (`600` steps × `bs=32` × `seq=256` = `4,915,200` train tokens)
- **Held-Out Validation:** `45,766` unseen code/markdown bytes

| Arm | Effective Bits/Weight | Final Val Loss | Final Val PPL | Val Next-Token Acc | Train tok/s |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `bf16` | `16.000 bpw` | `2.5922` | **`13.359`** | **`31.43%`** | `92,200` |
| `per_tensor` | `1.585 bpw` | `2.7323` | **`15.368`** | **`29.98%`** | `59,434` |
| `group128` | `1.710 bpw` | `2.7297` | **`15.328`** | **`29.95%`** | `59,205` |

- **End-to-End Group-128 vs Per-Tensor Gain:** PPL `15.368 -> 15.328` (`-0.0393`), Acc `29.98% -> 29.95%` (`-0.03 pts`), recovering **`2.0%`** of the ternary-to-BF16 perplexity gap for `+0.125 bpw`!
