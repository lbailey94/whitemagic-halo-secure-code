# Live CUDA Quantization Fidelity — `BitLinear158` Group-128 vs Per-Tensor (`NVIDIA L4`)

- **Weight Regime:** Realistic LLM FFN matrices with `1.5%` heavy-tailed outlier rows/cols (`6x–8x` magnitude)
- **Footprint:** Per-tensor `1.585 bpw` vs Group-128 FP16 scale `1.710 bpw` (`+0.125 bpw` overhead)

| Layer (`Out x In`) | Per-Tensor Out Cos | Group-128 Out Cos | Per-Tensor Rel-L2 | Group-128 Rel-L2 | Output Error Cut |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Huginn-3_FFN` (`1536x512`) | `0.6305` | **`0.7379`** | `0.7978` | **`0.7074`** | **`-11.3%`** |
| `Inkling2_Expert` (`2304x4608`) | `0.6273` | **`0.8538`** | `0.8003` | **`0.5956`** | **`-25.6%`** |
| `Gemma4_E2B_FFN` (`6144x1536`) | `0.6265` | **`0.7680`** | `0.8007` | **`0.6854`** | **`-14.4%`** |
| `Qwen3_9B_FFN` (`12288x4096`) | `0.6270` | **`0.8452`** | `0.8005` | **`0.6086`** | **`-24.0%`** |
