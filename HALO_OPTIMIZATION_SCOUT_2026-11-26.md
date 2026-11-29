# WhiteCircle HALO `v1.3.0rc2` (`9f32a5f`) Optimization Track Technical Scout

> **Target Tracks:** Optimization Track (`$10,000`) · Google DeepMind Best Gemma Post-Train (`$10,000`) · Best Use of White Circle (`$10,000`) · Hardware Partner Bonuses  
> **Codebase Audited:** `whitecircle/halo` commit `9f32a5f` (`v1.3.0rc2` + follow-ups)  
> **Framing:** Deterministic systems & GPU kernel engineering — every item below is grounded in measured gaps explicitly documented in Halo's own `agent-docs/` and source files.

---

## Target 1 (Highest-Signal Kernel PR): Fused Triton `Inkling2SoftcappedSwiGLU` (`halo/kernels/fused_glu.py`)

### Code-Verified Gap
- `agent-docs/models/inkling2.md` (L61):
  > *"Liger covers the weighted RMSNorm (Gemma casting mode) and the cross-entropy. **The MLP and head stay eager: the softcapped SwiGLU has no fused kernel.**"*
- `halo/distributed/expert_parallel/families/inkling2.py` (L39–43):
  - `EPInkling2MoELayer._adopt_expert_compute` already latches `self._fused_glu_mul = experts.act_fn.forward` — the exact slot served by `GluCombine.packed` (`halo/kernels/fused_glu.py`) for SiLU, Gemma 4's `gelu_pytorch_tanh`, and GPT-OSS/DeepSeek-V4/Step-3.7's clamped SiLU.
- **Why it matters:** `Inkling-2-Small` routes all **48 decoder layers × top-8 of 384 experts** (width `2304`), running `Inkling2SoftcappedSwiGLU` eagerly in FP32 (`gate = cap_g * tanh(gate / cap_g)` with `cap_g=4.0`, `up = cap_u * tanh(up / cap_u)` with `cap_u=25.0`, `silu(gate) * up`). Eager execution materializes 6+ intermediate `[N_routed, 2304]` FP32/BF16 tensors per layer across HBM in forward and backward.

### Implementation Plan (Drop-In Upstream Halo PR)
1. Extend `halo/kernels/fused_glu.py` with `_SOFTCAPPED_SILU = 3` (`gate_softcap`, `up_softcap` passed as scalar args alongside existing `alpha`, `limit`):
   - **Forward (in registers, FP32 accumulation, single read of packed `[gate | up]`, single BF16 write):**
     - `tg = tanh(gate / cap_g)`, `g_cap = cap_g * tg`, `sg = sigmoid(g_cap)`, `silu_g = g_cap * sg`
     - `tu = tanh(up / cap_u)`, `u_cap = cap_u * tu`
     - `out = silu_g * u_cap`
   - **Backward (exact analytic derivatives, single packed `[dgate | dup]` buffer write — zero slice copy):**
     - `dsilu_dgcap = sg * (1.0 + g_cap * (1.0 - sg))`
     - `dgcap_dg = 1.0 - tg * tg`
     - `dgate = dout * u_cap * dsilu_dgcap * dgcap_dg`
     - `dup = dout * silu_g * (1.0 - tu * tu)`
2. Wire `EPInkling2MoELayer._adopt_expert_compute` to dispatch `GluCombine.packed` when CUDA & `_FUSED_GLU_ENABLED`, preserving exact fallback to `experts.act_fn.forward` on CPU or `HALO_FUSED_GLU=0`.
3. **Verification Gates (Measured on Live NVIDIA L4, PyTorch `2.14.1+cu130` — see `INKLING2_KERNEL_L4_BENCH.md`):**
   - **Exact FP32 & BF16 parity (`passed=True` on both):** FP32 fwd `max_abs_diff = 7.63e-6`, bwd `max_abs_diff = 5.72e-6`; BF16 exact single-ULP (`fwd 0.0078125`, `bwd 0.03125` at scale `4x`); CPU analytic backward verified `< 1e-7` vs FP64 central finite differences.
   - **Measured Live CUDA Speedup & Peak VRAM Reduction (`M = 2304`, `gate_cap = 4.0`, `up_cap = 25.0`, BF16):**
     - `N = 256`: **`1.74x`** fwd / **`1.90x`** fwd+bwd · **`82.3%`** peak VRAM saved (`19.1 -> 3.4 MiB`)
     - `N = 2048`: **`14.22x`** fwd / **`7.07x`** fwd+bwd · **`82.4%`** peak VRAM saved (`153.0 -> 27.0 MiB`)
     - `N = 8192`: **`14.11x`** fwd / **`14.01x`** fwd+bwd · **`82.4%`** peak VRAM saved (`612.0 -> 108.0 MiB`)
     - `N = 32768`: **`14.55x`** fwd / **`14.04x`** fwd+bwd · **`82.4%`** peak VRAM saved (`2,448.0 -> 432.0 MiB`, **`-2.0 GiB` per layer**)
   - **Day-1 B300/H200 Follow-Up:** Run `test_ep_family_vs_reference.py --family inkling2_text` + whole-step tok/s delta on `inkling2-small-exam-qa-expert-lora-ep2.yaml`.

---

## Target 2 (Highest-Signal RL Stability + Gemma 4 Track Win): Opt-In FP32 Router Logits for `Gemma4TextRouter`

### Code-Verified Gap
- `agent-docs/models/gemma4.md` (L25 & L76):
  - `fp32_router` is currently a **no-op** for Gemma 4 because `Gemma4TextRouter` lives as a sibling module outside `EPGemma4MoELayer`.
  - *"Router logits sit near `0.02` to `0.06`, so top-k margins are thin and exact ties common, and **vLLM keeps fp32 router logits where the trainer and SGLang round to bf16, so routing differs on about half of the `(layer, token)` pairs of fixed text (`48.9%`, stock bf16 against fp32).**"*
  - Crucially, `EPGemma4MoELayer.forward` (`halo/distributed/expert_parallel/families/gemma4.py` L37–39) **already** converts `top_k_weights.float()` while keeping `hidden_states.dtype` in `bf16` (so DeepEP's 2-byte transport is completely unaffected!).
  - Meanwhile, `EPInkling2MoELayer._router_logits` (`inkling2.py` L36–37) already implements the exact pattern:
    ```python
    with torch.amp.autocast("cuda", enabled=False):
        return F.linear(x.float(), weight.float())
    ```

### Implementation Plan
1. When `fp32_router: true` is configured on Gemma 4, install a lightweight forward wrapper on `Gemma4TextRouter` (analogous to `halo/models/families/inkling2.py` block-residual patching) that evaluates the router RMSNorm/projection/top-k softmax in FP32 while leaving decoder norms and `hidden_states` in BF16 (so DeepEP dispatch/combine never receives FP32 tensors).
2. **Expected Impact on Gemma 4 26B-A4B Environmental GRPO:**
   - Directly closes the `48.9%` train-vs-vLLM routing mismatch without requiring routing replay.
   - Reduces importance-sampling ratio (`isr_geo`) variance and `skip_update_masked_frac` step rejections (`gemma4_26b_a4b_whitemagic_grpo.yaml`), directly accelerating wall-clock RL reward convergence per GPU-hour!
3. **Verification Gate (Measured on Live NVIDIA L4 — see `GEMMA4_ROUTER_FP32_L4_BENCH.md`):**
   - Across `30` layers × `4,096` tokens (`122,880` `(layer, token)` pairs, `H=3840`, `E=128`, `top_k=8`, Gemma 4 `0.02..0.06` router margin regime):
     - Stock BF16 (`fp32_router` no-op): **`3.46%` top-k expert-set mismatch** and **`18.45%` top-k ordered mismatch** vs FP32/vLLM.
     - Proposed FP32 Router Hook (`hidden_states` preserved in `torch.bfloat16` for DeepEP): **`0.00%` set mismatch / `0.00%` ordered mismatch**, costing only **`+0.61 ms/layer` (`+18.26 ms` total across 30 layers)**.
   - **Day-1 B300/H200 Follow-Up:** Measure end-to-end vLLM engine startup probe KL/IS-ratio spread on `google/gemma-4-26B-A4B-it`.

---

## Target 3 (Live-Measured!): Architecture-Aware `FlexAttention` Tile Sizing for Gemma 4 `global_head_dim=512`

### Code-Verified Gap
- `agent-docs/models/gemma4.md` (L86–93):
  - Gemma 4 26B-A4B full-attention layers use `head_dim=512`, `Hq=16`, `Hkv=2` (GQA `8x`), which overflows Triton's default `128x128` shared-memory tile and forces Halo onto mem-efficient SDPA with manual `repeat_interleave` KV expansion.
- **Live NVIDIA L4 (`sm_89`, `99.0 KB` opt-in SMEM) Measurement — see `GEMMA4_HD512_TILE64_L4.md`:**
  - `flex_default` (`128x128`) OOMs L4 SMEM (`Required: 102,400 B > Limit: 101,376 B` — misses by `1 KB`).
  - `flex_64x64_s1` (viable on H100 `sm_90` `228 KB` SMEM) STILL OOMs L4 SMEM (`Required: 139,264 B > Limit: 101,376 B`).
  - **`flex_32x32_s1` (`BLOCK_M=32, BLOCK_N=32, num_stages=1`, `enable_gqa=True`) compiles cleanly on SM89 AND beats Mem-Eff SDPA across `S=1024..8192` with exact BF16 parity (`<= 0.007812`):**
    - `S=1024`: `0.767ms -> 0.654ms` (**`1.17x`**) · `S=4096`: `11.391ms -> 10.098ms` (**`1.13x`**) · `S=8192`: `43.090ms -> 38.913ms` (**`1.11x`**).
- **Drop-In Halo Upgrade:** Dispatch `kernel_options` by `torch.cuda.get_device_properties(0).shared_memory_per_block_optin` (`>= 160 KB` Hopper/Blackwell: `64x64`; `< 160 KB` Ada/Ampere: `32x32, num_stages=1`), unlocking native `FlexAttention` (`enable_gqa=True`, custom `block_mask`/`score_mod`, zero KV-copy expansion) across all GPUs.

---

## Target 4 (Memory / Batch-Size Multiplier): Chunked Softcapped SFT Loss for `Gemma4ForConditionalGeneration`

### Code-Verified Gap
- `agent-docs/models/gemma4.md` (L17 & L74):
  - Liger fused cross-entropy is forced off for `Gemma4ForConditionalGeneration` SFT checkpoints, forcing full `[B*S, 262144]` logit materialization (`~2–4 GiB` per micro-batch at 4k–16k tokens).
  - Yet Halo **already** implements exact `final_logit_softcapping` inside its chunked GRPO log-prob sweep (`use_chunked_grpo_logprobs: true`) and `Inkling2HeadTransform` (`halo/models/head_transform.py`).
- **Expected Impact:** Unifying chunked softcapped cross-entropy for Gemma 4 SFT cuts peak head memory by `> 2 GiB/GPU`, unlocking larger micro-batches or disabling gradient checkpointing on `80 GB` GPUs (`H100`/`A100`) for Gemma 4 26B-A4B.

---

## Day-1 Execution Sequence (Once HALO GPU Pool Opens Dec 1)
1. **Hours 0–6 (Target 2 — Gemma 4 FP32 Router):** Fastest to validate on `Gemma 4 26B-A4B`; immediately stabilizes our `WhiteMagicSecureCodeEnvironment` DAPO/GRPO runs.
2. **Hours 6–18 (Target 1 — Inkling 2 Fused Softcapped SwiGLU Triton Kernel):** Stand-alone micro-bench + `test_ep_family_vs_reference.py` parity + full-step speedup chart for Optimization Track judging.
3. **Hours 18–24 (Target 3 — Gemma 4 Chunked Softcapped SFT Head):** Bonus memory-Pareto improvement if partner GPU hours remain.
