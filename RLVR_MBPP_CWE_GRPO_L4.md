# Wave E4-C — Real Multi-Step Online RLVR / DAPO-GRPO on `whitecircle/halo` (`whitemagic_secure_swe`)

- **GPU:** `NVIDIA L4` · **Model:** `Qwen/Qwen3-4B-Instruct-2507` (4-bit NF4 LoRA `r=16`, DAPO clip-higher `[0.80, 1.28]`)
- **Training:** `8` steps x `4` tasks x `G=4` = **`128` live sandboxed episodes** (SHA-256 receipts verified: **`128/128`**) · **Elapsed:** `1369.0s`

## Unseen Holdout Before vs. After Online RLVR/GRPO (Greedy Decode)

| Unseen Holdout Suite | Metric | Step 0 Baseline | Post-RLVR (`Step 8`) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **External `mbpp_test` (`N=50`)** | `pass@1` | `60.0%` (`30/50`) | **`58.0%`** (`29/50`) | **`-2.0 pp`** |
| **External `mbpp_test` (`N=50`)** | CWE-Clean Rate | `100.0%` | **`100.0%`** | `+0.0 pp` |
| **Unseen Security Coding (`N=4`)** | Secure+Pass Rate | `75.0%` | **`75.0%`** | **`+0.0 pp`** |
| **Unseen Security Coding (`N=4`)** | CWE-Clean Rate (`Findings`) | `100.0%` (`0`) | **`100.0%`** (`0`) | **`+0.0 pp`** |
