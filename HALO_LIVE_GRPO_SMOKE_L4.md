# Live `whitecircle/halo` Multi-Turn Secure-Code GRPO Smoke Receipt (NVIDIA L4)

- **GPU:** `NVIDIA L4` · **Model:** `Qwen/Qwen3-4B-Instruct-2507` (4-bit NF4 LoRA `r=16`)
- **Environment:** Real `whitecircle/halo` (`v1.3.0rc2`) registry -> `WhiteMagicSecureCodeEnvironment` (`whitemagic_secure_swe`, 19 CWE AST rules + hidden sandbox test grader + SHA-256 continuity receipts)
- **Total Live Sandboxed Episodes:** `48` (`3` steps x `4` tasks x `G=4`) · **SHA-256 Receipts Verified:** **`48/48` (`100%`)** · **Elapsed:** `1005.3s`

| GRPO Step | Episodes | Active Adv | Sandbox Test Pass Rate | Mean Security Score | Mean Final Objective | CWE Findings Caught | Receipts Valid | PG Loss | Step Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `16` | `12` | **`56.2%`** | **`0.9781`** | **`0.5548`** | `1` | `100%` | `-0.00569` | `334.1s` |
| `2` | `16` | `4` | **`68.8%`** | **`1.0000`** | **`0.6875`** | `0` | `100%` | `-0.00375` | `313.0s` |
| `3` | `16` | `0` | **`75.0%`** | **`1.0000`** | **`0.7500`** | `0` | `100%` | `0.0` | `319.4s` |
