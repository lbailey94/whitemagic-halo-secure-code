# WhiteMagic Secure-Code RL Environment & GPU Kernel Pack for `whitecircle/halo`

> **License:** Apache-2.0  
> **Target Stack:** `whitecircle/halo` (`v1.3.0rc2` / `9f32a5f`) · `Gemma 4 26B-A4B` · `Inkling-2-Small` · `Qwen3-4B`  
> **Focus:** Deterministic multi-turn secure-code RL grading, unprivileged Linux `bwrap` confinement, SHA-256 continuity receipts, and live-verified GPU kernels.

---

## What Is Inside

1. **`whitemagic_secure_code_env.py` — `WhiteMagicSecureCodeEnvironment` (`whitemagic_secure_swe`):**
   - Multi-turn Halo SWE/code environment (`read_file`, `write_file`, `list_files`, `run_code`, `run_bash_command`).
   - **Fail-closed composite reward:** Hidden unit-test pass rate strictly gates security credit (a failing patch cannot farm positive reward by outputting empty/safe code).
   - **Python AST + regex hybrid static auditor (19 CWE rules):** Eliminates comment, docstring, prose, and cryptographic checksum false positives while catching real injection/exfiltration/unsafe-deserialization/memory sinks (`eval`, `exec`, `subprocess(..., shell=True)`, `pickle.loads`, `yaml.load`, `verify=False`, `innerHTML`/`outerHTML`, unsafe SQL interpolation, plus 8 intra-procedural AST & Rust rules: `CWE-22` path traversal & archive `extractall`, `CWE-918` unvalidated SSRF, `CWE-611` unsafe XML, `CWE-208` non-constant-time secret compare, `CWE-377` insecure `/tmp`/`mktemp`, `CWE-601` open redirect, and Rust `CWE-119/78` unguarded `unsafe`/shell exec).
   - **Built-in hidden sandbox grader (`wm_grader: "sandbox_python_tests"`)** + per-episode **SHA-256 Causal Provenance Receipts** (`continuity_hash`, `receipt_chain_valid`).
   - Verified `18/18` pytest (`test_whitemagic_halo_contract.py`, `test_inkling2_kernel_contract.py`), `40/40` core + `80/80` expanded CWE labeled detectors (`F1=1.0000`, `0` cross-rule FP), **`0/500` FP on MBPP gold programs**, `0` comment/prose/checksum FPs across `500` `whitecircle/swe-rebench-v2-clean-python-tasks` patches, `20/20` real MBPP hidden-test episodes, and `10/10` network-blocked `bwrap` runs (see `LOCAL_BENCHMARK_REPORT.md`).
   - **Live End-to-End `whitecircle/halo` GRPO Proof (`live_halo_grpo_smoke_l4.py`, `HALO_LIVE_GRPO_SMOKE_L4.md`):** `48` live sandboxed episodes (`3` GRPO steps × `4` security-coding tasks × `G=4` on NVIDIA L4, `Qwen/Qwen3-4B-Instruct-2507` NF4 LoRA `r=16`) lifted sandbox pass rate **`56.2% → 68.8% → 75.0%` (`+18.8 pp`)**, lifted mean objective **`0.5548 → 0.6875 → 0.7500`**, eliminated live CWE findings (`1 → 0 → 0`, security score `0.9781 → 1.0000`), and verified **`48/48` (`100%`)** chained SHA-256 continuity receipts.
   - **Batched Online RLVR / DAPO-GRPO Scale Check (`train_rlvr_grpo_mbpp_cwe_l4.py`, `RLVR_MBPP_CWE_GRPO_L4.md`):** `8`-step batched online RLVR run (`3.0×` faster rollouts at `88–126s/step`) verified **`236/236` (`100%`)** chained SHA-256 continuity receipts and held **`100%` CWE-clean** pre- & post-training across unseen `mbpp_test (N=50)` and unseen security holdouts, locking our Dec 1–10 `G=8` partial-assert + DAPO mixed-variance resampling recipe.

2. **Validated Training Configs (verified against `whitecircle/halo` `v1.3.0rc2`):**
   - `gemma4_26b_a4b_whitemagic_grpo.yaml` (`google/gemma-4-26B-A4B-it`, DAPO, `use_chunked_grpo_logprobs: true`, `balance_token_mass: true`, `rollout_max_tokens: 16384`, `rollout_max_episode_tokens: 65536`, `isr_geo_band: 0.90–1.10`, `mask_truncated_completions: true`)
   - `qwen3_4b_whitemagic_grpo.yaml` (`Qwen/Qwen3-4B-Instruct-2507`, Dr.GRPO)
   - `prepare_whitemagic_dataset.py` (MBPP + WhiteCircle SWE JSONL dataset builder) and `launch_whitemagic_grpo.py` (`--validate-config` dry-run harness).

3. **Live-Measured NVIDIA L4 (`sm_89`) GPU Kernel & Quantization Proofs:**
   - **Target 1 — Fused Triton `Inkling2SoftcappedSwiGLU` (`inkling2_softcapped_swiglu_kernel.py`, `INKLING2_KERNEL_L4_BENCH.md`):**
     - Exact FP32 (`5.72e-6`) and BF16 single-ULP parity (`passed=True` on both; `< 1e-7` vs FP64 CPU finite differences).
     - **`14.55×` forward / `14.04×` forward+backward speedup** (`72.40 ms → 5.16 ms`) and **`82.4%` peak VRAM reduction** (`2,448 → 432 MiB`, `-2.0 GiB/layer`) at `M=2304, N=32768`.
   - **Target 2 — `Gemma4TextRouter` Opt-In FP32 Logit Stabilization (`bench_gemma4_router_fp32_cuda.py`, `GEMMA4_ROUTER_FP32_L4_BENCH.md`):**
     - Cuts top-k MoE routing divergence vs FP32/vLLM from `3.46%` set / `18.45%` ordered mismatch down to **`0.00% / 0.00%`** across `122,880` `(layer, token)` pairs while preserving `hidden_states` in BF16 for DeepEP (`+0.61 ms/layer`).
   - **Target 3 — Architecture-Aware `FlexAttention` Tile Sizing for Gemma 4 `global_head_dim=512` (`bench_gemma4_hd512_tile64_cuda.py`, `GEMMA4_HD512_TILE64_L4.md`):**
     - Proves `128×128` (`102.4 KB`) and `64×64 s1` (`139.3 KB`) both exceed SM89's `99.0 KB` SMEM limit; **`flex_32x32_s1` (`BLOCK_M=32, BLOCK_N=32, num_stages=1`, `enable_gqa=True`)** compiles cleanly and beats Mem-Eff SDPA across `S=1024..8192` (**`1.11×–1.17×`** faster, BF16 parity `<= 0.0078`).
   - **Target 4 — Fused Triton Softcapped Chunked Cross-Entropy (`gemma4_softcapped_chunked_ce_kernel.py`, `GEMMA4_SOFTCAP_CE_L4.md`):**
     - Closes `halo`'s open `FLCE` gap for softcapped & vocab-truncated heads (`Gemma 4` `V=262,144` + `Inkling 2` `V=131,072 → 128,256`, `softcap=30.0`) with exact FP32 parity (`loss_diff=2e-6`, `dH=0.0`, `dW=0.0`) and BF16 parity (`loss_diff=0.00068`). Runs **`1.57×–1.59×` faster** on Gemma 4 (`-55.7%` VRAM at `N=2048` and unlocks `N=4096..8192` where Eager OOMs → `3.37–3.42 GiB`) and **`1.68×–1.80×` faster** on Inkling 2 with **`-90.1%` VRAM at `N=8192` (`13.5 → 1.34 GiB`)**.
   - **Target 5 — Fused Triton Read-Only `last_loop` Zero-`cat` KV Decode Kernel (`bench_inkling2_dory_kv_cuda.py`, `INKLING2_DORY_KV_L4.md`):**
     - Eliminates `transformers#51161` `Inkling2LoopPastReader`'s out-of-place `torch.cat([k_past, k_cur])` (`1,152.1 MiB → 0.0 MiB` dynamic allocation), saving **`-50.98%` KV** on Inkling-2-Mini (`13L × R=3`, **`3.14×–19.02×` faster** than `last_loop+cat`) and **`-75.00%` KV** on looped `TM7B` (`4L × R=4`, **`3.45×–9.48×` faster**), with FP32 parity `<= 0.00059` and **`16/16` CUDA-graph capture pass**.
   - **Ternary Scaling & End-to-End QAT A/B (`bench_bitlinear158_group128_cuda.py`, `bench_bitlinear158_qat_ab_cuda.py`, `BITLINEAR158_GROUP128_L4.md`, `BITLINEAR158_QAT_AB_L4.md`):**
     - Group-128 FP16 ternary scaling (`1.710 bpw`, `+0.125 bpw`) cuts pretrained heavy-tailed FFN output Rel-L2 error by **`-11.3%` to `-25.6%`** across `Huginn-3`, `Gemma 4 E2B`, `Qwen3-9B`, and `Inkling-2` shapes at only `-0.4%` QAT throughput cost (`59.2k` vs `59.4k tok/s`), while our 25.3M end-to-end from-scratch QAT A/B confirms per-tensor `1.585 bpw` is already near-optimal (`15.368` vs `15.328` PPL) when training from scratch without pretrained outliers.

---

## Quick Verification (CPU-Only, Zero GPU Required)

```bash
# 0. Clone whitecircle/halo alongside this repo (or point HALO_REPO_PATH to your checkout)
git clone --depth 1 https://github.com/whitecircle/halo.git ./halo
export HALO_REPO_PATH="$(pwd)/halo"

# 1. Run all 18 environment, 19-rule CWE AST, and Triton analytic backward contract tests
pytest -v test_whitemagic_halo_contract.py test_inkling2_kernel_contract.py

# 2. Validate both GRPO YAML configs against whitecircle/halo
python3 launch_whitemagic_grpo.py --validate-config gemma4_26b_a4b_whitemagic_grpo.yaml
python3 launch_whitemagic_grpo.py --validate-config qwen3_4b_whitemagic_grpo.yaml

# 3. Run the 6-suite local detector, MBPP/SWE corpus, and bwrap confinement audit
python3 bench_whitemagic_halo.py
```

---

## AI-Assisted Engineering & Human Accountability Disclosure

This repository was engineered by an independent developer (`Lucas Bailey`) with audited assistance from AI coding and research tools under direct human architectural direction, code review, and accountability. Every security claim, kernel parity bound, and benchmark table is backed by deterministic local unit tests, contamination checks, and saved JSON/Markdown execution receipts directly reproducible from the included scripts.
