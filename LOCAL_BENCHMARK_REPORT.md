# `halo_starter/` Local Test & Benchmark Report (`2026-11-27`)

- **Pinned `whitecircle/halo` HEAD Verified:** `9f32a5f`
- **YAML Config Validation:** `gemma4_26b_a4b_whitemagic_grpo.yaml` (`dapo`, `OK`) · `qwen3_4b_whitemagic_grpo.yaml` (`dr_grpo`, `OK`)

## 1. 40-Case Static Security Detector Benchmark (Python AST + Regex Hybrid)
- **Accuracy:** `100.0%` (`TP=20`, `TN=20`, `FP=0`, `FN=0`)
- **TPR / FPR / F1:** `TPR=100.0%` · `FPR=0.0%` · `F1=1.0000`
- **Latency (us/call):** median `293.83 us` · P95 `747.53 us`

## 2. 1,000-Program Real-Corpus FPR & Latency Stress Test
- **MBPP Gold Solutions (`N=500`):** `0/500` flagged (`0.00%` FPR) · modes `{'python_ast': 500}` · median `705.9 us` · P95 `2560.42 us`
- **`whitecircle/swe-rebench-v2-clean-python-tasks` Patches (`N=500`):** `4/500` flagged (`0.80%`, all genuine code-level `eval`/`exec`/`verify=False` sites; `0` comment/prose/checksum FPs) · rules `{'untrusted_eval_exec': 3, 'disabled_tls_verification': 1}` · median `1450.75 us` · P95 `9857.77 us`

## 3. Real MBPP End-to-End Hidden-Test Multi-Turn Benchmark (`N=20`)
- **Clean Gold Solutions (`N=12`):** `12/12` (`100.0%`) · mean objective `1.0`
- **Passing-Tests + Injected Vulnerability (`N=4`):** `4/4` passed hidden unit tests, `4/4` (`100.0%`) caught by AST security audit · mean objective `0.825`
- **Broken Stubs (`N=4`):** `4/4` rejected (`mean objective = 0.0`)
- **SHA-256 Continuity Receipt Chain Verified:** `100.0%` (`20/20`) · latency median `82.89 ms` · P95 `466.3 ms`

## 4. Real Halo `SweEnvironment` Synthetic Multi-Turn Episode & Continuity Benchmark (`N=20`)
- **Safe Solutions (`N=10`):** mean objective `1.0`
- **Vulnerable `write_file` Tool Calls (`N=5`):** mean objective `0.86`
- **Failed Tests (`N=5`):** mean objective `0.0`
- **Continuity Receipt Chain Verified:** `100.0%` (`20/20`)
- **Episode Latency:** median `51.16 ms` · P95 `71.3 ms`

## 5. Unprivileged `bwrap 0.9.0` Network-Isolation Confinement (`N=10`)
- **Net-Blocked Verification:** `10/10` (`pass_rate=100.0%`)
- **Wall Latency:** median `65.95 ms` · P95 `100.67 ms`

## 6. Public-Release Sanitization & Compile Audit
- **Files Scanned:** `24` · **Python Files Compiled:** `16` · **Total Sanitization Hits:** `0`
  - `halo_starter`: `15` files · `0` hits
  - `gen4_whitepapers_public`: `6` files · `0` hits
  - `external_benchmarks`: `3` files · `0` hits
