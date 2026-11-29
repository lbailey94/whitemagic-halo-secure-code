# Live CUDA Benchmark — `Gemma4TextRouter` FP32 Logit Stabilization (`NVIDIA L4`)

- **Geometry:** `30` layers × `4096` tokens · `H=3840`, `E=128`, `top_k=8` (`122,880` `(layer, token)` pairs, Gemma 4 `0.02..0.06` router logit margin regime)
- **DeepEP Compatibility:** `hidden_states` kept in `torch.bfloat16` (zero FP32 transport into DeepEP)

| Router Path | Top-k Set Mismatch vs FP32/vLLM | Top-k Ordered Mismatch | Per-Layer Latency (`ms`) | 30-Layer Delta (`ms`) |
| :--- | :---: | :---: | ---: | ---: |
| Stock BF16 (`fp32_router` no-op) | **`3.46%`** | `18.45%` | `0.2123` | `0.000` |
| **FP32 Router Hook (Proposed PR)** | **`0.00%`** | **`0.00%`** | `0.8210` | **`+18.261`** |
