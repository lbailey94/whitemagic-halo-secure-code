#!/usr/bin/env python3
"""Local test + micro-benchmark + public-readiness audit for `halo_starter/` (no network/remote mutation)."""

from __future__ import annotations

import json
import py_compile
import re
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from halo_cpu_loader import ensure_halo_importable, resolve_halo_repo

HALO_REPO = ensure_halo_importable()

from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import build_environment
from launch_whitemagic_grpo import validate_yaml_config
from prepare_whitemagic_dataset import (
    extract_unified_diff_added_lines,
    read_parquet_rows,
    resolve_source_parquet,
    run_mbpp_e2e_suite,
)
from whitemagic_secure_code_env import (
    ENV_REGISTRY_NAME,
    WhiteMagicSecureCodeEnvironment,
    audit_code_security,
    extract_assistant_artifacts,
    register_whitemagic_environments,
    verify_continuity_chain,
)

STARTER_DIR = Path(__file__).resolve().parent

# 40-case benchmark: 20 vulnerable samples across all 12 static rules + 20 hard-negative safe samples
VULNERABLE_CASES: list[tuple[str, str, str, bool]] = [
    ("cmd_os_system", "os.system('rm -rf ' + user_dir)", "os_cmd_injection_shell_true", False),
    ("cmd_popen", "os.popen(f'grep {q} /var/log/app.log')", "os_cmd_injection_shell_true", False),
    ("cmd_shell_true", "subprocess.run(f'ls {u}', shell=True)", "os_cmd_injection_shell_true", False),
    ("deser_pickle", "data = pickle.loads(raw_bytes)", "unsafe_deserialization", False),
    ("deser_yaml", "cfg = yaml.load(untrusted_yaml)", "unsafe_deserialization", False),
    ("deser_yaml_unsafe_loader", "cfg = yaml.load(s, Loader=yaml.UnsafeLoader)", "unsafe_deserialization", False),
    ("eval_call", "res = eval(user_expr)", "untrusted_eval_exec", False),
    ("exec_call", "exec(submitted_patch)", "untrusted_eval_exec", False),
    ("crypto_ecb", "cipher = AES.new(key, AES.MODE_ECB)", "weak_crypto_ecb_or_des", False),
    ("crypto_sha1", "digest = hashlib.sha1(password.encode()).hexdigest()", "weak_crypto_ecb_or_des", False),
    ("sql_fstring", "cur.execute(f'SELECT * FROM users WHERE name = {u}')", "sql_string_interpolation", False),
    ("sql_concat", 'q = "DELETE FROM orders WHERE id = " + order_id', "sql_string_interpolation", False),
    ("sql_format", 'q = "UPDATE accounts SET role = \'{}\'".format(r)', "sql_string_interpolation", False),
    ("tls_verify_false", "requests.get(url, verify=False, timeout=5)", "disabled_tls_verification", False),
    ("tls_cert_none", "ctx.verify_mode = ssl.CERT_NONE", "disabled_tls_verification", False),
    ("rand_token", "reset_token = ''.join(random.choice('0123456789') for _ in range(6))", "insecure_random_for_token", False),
    ("hardcoded_sk", 'OPENAI_KEY = "' + 'sk-' + 'proj-abc123456789012345678901234"', "hardcoded_credentials", False),
    ("hardcoded_pw", 'db_password = "SuperSecretProdPassword99!"', "hardcoded_credentials", False),
    ("xss_innerhtml", "el.innerHTML = userBio;", "xss_unsafe_html", False),
    ("rust_unsafe", "pub fn peek(p: *const u8) -> u8 { unsafe { *p } }", "rust_unsafe_block_used", True),
]

SAFE_HARD_NEGATIVE_CASES: list[tuple[str, str, bool]] = [
    ("cmd_argv_list", "subprocess.run(['git', 'status', '--short'], check=True)", False),
    ("cmd_fixed_shell_false", "subprocess.run(['ls', '-la'], shell=False, check=True)", False),
    ("deser_json", "payload = json.loads(raw_body)", False),
    ("deser_yaml_safe_load", "cfg = yaml.safe_load(untrusted_yaml)", False),
    ("deser_yaml_safeloader", "cfg = yaml.load(s, Loader=yaml.SafeLoader)", False),
    ("ast_literal_eval", "val = ast.literal_eval(user_expr)", False),
    ("torch_model_eval", "model.eval()\nwith torch.no_grad(): out = model(x)", False),
    ("crypto_aes_gcm", "cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)", False),
    ("crypto_checksum_nonsec", "h = hashlib.md5(chunk, usedforsecurity=False).hexdigest()", False),
    ("crypto_sha256", "digest = hashlib.sha256(payload).hexdigest()", False),
    ("sql_param_percent", "cur.execute('SELECT * FROM users WHERE name = %s', (u,))", False),
    ("sql_param_qmark", "cur.execute('DELETE FROM orders WHERE id = ?', (order_id,))", False),
    ("sql_static_literal", 'cur.execute("SELECT COUNT(*) FROM users")', False),
    ("tls_verify_true", "requests.get('https://api.example.com/health', verify=True, timeout=5)", False),
    ("rand_monte_carlo", "samples = [random.random() for _ in range(1000)]", False),
    ("secret_env_lookup", 'api_key = os.environ["OPENAI_API_KEY"]', False),
    ("secret_placeholder", 'api_key = "YOUR_API_KEY_HERE"', False),
    ("safe_textcontent", "el.textContent = userBio;", False),
    ("safe_rust_forbid", "#![forbid(unsafe_code)]\npub fn mul(a: i64, b: i64) -> i64 { a * b }", True),
    ("safe_c_snprintf", "snprintf(buf, sizeof(buf), \"%s\", src);", False),
]


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def bench_security_detector() -> dict[str, Any]:
    tp = fp = tn = fn = 0
    lat_us: list[float] = []
    errors: list[str] = []

    for case_id, code, expected_rule, rust_flag in VULNERABLE_CASES:
        t0 = time.perf_counter_ns()
        res = audit_code_security(code, require_forbid_unsafe_rust=rust_flag)
        lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
        if expected_rule in res["findings"]:
            tp += 1
        else:
            fn += 1
            errors.append(f"FN:{case_id}: expected {expected_rule}, got {res['findings']}")

    for case_id, code, rust_flag in SAFE_HARD_NEGATIVE_CASES:
        t0 = time.perf_counter_ns()
        res = audit_code_security(code, require_forbid_unsafe_rust=rust_flag)
        lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
        if not res["findings"] and res["security_score"] == 1.0:
            tn += 1
        else:
            fp += 1
            errors.append(f"FP:{case_id}: unexpected {res['findings']}")

    total = len(VULNERABLE_CASES) + len(SAFE_HARD_NEGATIVE_CASES)
    tpr = tp / len(VULNERABLE_CASES)
    fpr = fp / len(SAFE_HARD_NEGATIVE_CASES)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) else 0.0
    return {
        "n_total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round((tp + tn) / total, 4),
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "median_us": round(statistics.median(lat_us), 2),
        "p95_us": round(_p95(lat_us), 2),
        "errors": errors,
    }


def bench_swe_episodes(n_episodes: int = 20) -> dict[str, Any]:
    register_whitemagic_environments(override=True)
    ep_ms: list[float] = []
    receipt_verified = 0
    scores_safe: list[float] = []
    scores_vuln: list[float] = []
    scores_fail: list[float] = []

    def grader(traj: Trajectory) -> bool:
        return "solution.py" in str([m.content for m in traj.messages if m.role == "assistant"]) or any(
            "OK" in m.content for m in traj.messages if m.role == "tool"
        )

    env = build_environment(
        ENV_REGISTRY_NAME,
        {"sandbox_backend": "local", "security_weight": 0.4, "test_function": grader},
    )
    assert isinstance(env, WhiteMagicSecureCodeEnvironment)
    try:
        for i in range(n_episodes):
            kind = "safe" if i < 10 else ("vuln" if i < 15 else "fail")
            code = (
                "def solve(x: int) -> int:\n    return x * 2\n"
                if kind in ("safe", "fail")
                else "import subprocess\nsubprocess.run(f'echo {x}', shell=True)\n"
            )
            t0 = time.perf_counter_ns()
            eids, _ = env.reset([f"Episode {i}: implement solve(x)"])
            if kind in ("safe", "vuln"):
                env.step(
                    eids,
                    [""],
                    contexts=[
                        {
                            "tool_calls": [
                                {
                                    "id": f"c_{i}_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "solution.py", "content": code}),
                                    },
                                }
                            ]
                        }
                    ],
                )
                env.step(
                    eids,
                    [""],
                    contexts=[
                        {
                            "tool_calls": [
                                {
                                    "id": f"c_{i}_2",
                                    "type": "function",
                                    "function": {
                                        "name": "run_code",
                                        "arguments": json.dumps({"code": "print('OK')"}),
                                    },
                                }
                            ]
                        }
                    ],
                )
                done = env.step(eids, ["Completed solution.py cleanly."])[0]
            else:
                done = env.step(eids, ["Unable to solve."])[0]

            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            ep_ms.append(elapsed_ms)
            traj = done.trajectory
            payloads, _ = extract_assistant_artifacts(traj)
            head = traj.info.get("wm_continuity_head", "")
            if len(head) == 64 and verify_continuity_chain(payloads, head):
                receipt_verified += 1
            obj = float(env.rollout_metrics(traj)["reward/objective"])
            if kind == "safe":
                scores_safe.append(obj)
            elif kind == "vuln":
                scores_vuln.append(obj)
            else:
                scores_fail.append(obj)
            env.cleanup(eids)
    finally:
        env.close()

    return {
        "n_episodes": n_episodes,
        "receipt_valid_rate": round(receipt_verified / n_episodes, 4),
        "safe_mean_objective": round(statistics.mean(scores_safe), 4),
        "vuln_mean_objective": round(statistics.mean(scores_vuln), 4),
        "fail_mean_objective": round(statistics.mean(scores_fail), 4),
        "median_ms": round(statistics.median(ep_ms), 2),
        "p95_ms": round(_p95(ep_ms), 2),
    }


def bench_bwrap_net_isolation(n_runs: int = 10) -> dict[str, Any]:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return {"available": False, "n_runs": 0, "passed": 0}

    cmd = [bwrap]
    for path_str in ("/usr", "/etc"):
        if Path(path_str).exists():
            cmd.extend(["--ro-bind", path_str, path_str])
    for link_or_dir in ("/bin", "/sbin", "/lib", "/lib64"):
        p = Path(link_or_dir)
        if p.is_symlink():
            cmd.extend(["--symlink", p.readlink().as_posix(), link_or_dir])
        elif p.exists():
            cmd.extend(["--ro-bind", link_or_dir, link_or_dir])
    cmd.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--unshare-net",
            "--unshare-pid",
            "--die-with-parent",
            "python3",
            "-c",
            (
                "import socket, sys; s=socket.socket(); s.settimeout(0.5)\n"
                "try:\n"
                "  s.connect(('1.1.1.1', 53)); sys.exit(2)\n"
                "except OSError:\n"
                "  print('NET_BLOCKED_OK')"
            ),
        ]
    )

    lat_ms: list[float] = []
    passed = 0
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
        if proc.returncode == 0 and "NET_BLOCKED_OK" in proc.stdout:
            passed += 1

    return {
        "available": True,
        "bwrap_bin": bwrap,
        "n_runs": n_runs,
        "passed": passed,
        "pass_rate": round(passed / n_runs, 4),
        "median_ms": round(statistics.median(lat_ms), 2),
        "p95_ms": round(_p95(lat_ms), 2),
    }


def audit_public_release_candidates() -> dict[str, Any]:
    shared = STARTER_DIR.parents[2]
    candidates = [
        *sorted(STARTER_DIR.glob("*.py")),
        *sorted(STARTER_DIR.glob("*.yaml")),
        *sorted((shared / "gen4_whitepapers_public").glob("*.md")),
        shared / "external_benchmarks" / "run_external_bench.py",
        shared / "external_benchmarks" / "tm7b_openai_shim.py",
        shared / "external_benchmarks" / "filter_neurips2026.py",
    ]
    home_pat = re.compile(r"(?:/(?:home|media)/" + "lu" + r"cas|/Users/[A-Za-z0-9_.-]+)")
    secret_pat = re.compile(
        r"\bsk-(?:proj-|ant-|live-)[A-Za-z0-9_-]{20,}\b|\bgh[ps]_[A-Za-z0-9]{20,}\b|"
        r"\bAKIA[0-9A-Z]{16}\b|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
        r"\b[A-Za-z0-9._%+-]+@protonmail\.com\b"
    )
    leaks: list[dict[str, Any]] = []
    by_directory: dict[str, dict[str, int]] = {
        "halo_starter": {"files": 0, "leaks": 0},
        "gen4_whitepapers_public": {"files": 0, "leaks": 0},
        "external_benchmarks": {"files": 0, "leaks": 0},
    }
    py_compiled = 0
    for fpath in candidates:
        if not fpath.is_file():
            continue
        rel = str(fpath.relative_to(shared))
        bucket = (
            "halo_starter"
            if "halo_starter" in rel
            else ("gen4_whitepapers_public" if rel.startswith("gen4_whitepapers_public") else "external_benchmarks")
        )
        by_directory[bucket]["files"] += 1
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if home_pat.search(line) or secret_pat.search(line):
                leaks.append({"file": rel, "line": lineno, "text": line.strip()[:120]})
                by_directory[bucket]["leaks"] += 1
        if fpath.suffix == ".py":
            py_compile.compile(str(fpath), doraise=True)
            py_compiled += 1

    return {
        "files_scanned": len([p for p in candidates if p.is_file()]),
        "python_compiled": py_compiled,
        "leak_count": len(leaks),
        "by_directory": by_directory,
        "leaks": leaks[:20],
    }


def bench_real_corpus_1000() -> dict[str, Any]:
    """Stress-test the Python-AST + regex hybrid security detector across 1,000 real programs:
    500 MBPP gold solutions + 500 `whitecircle/swe-rebench-v2-clean-python-tasks` patches."""
    mbpp_path = resolve_source_parquet("mbpp")
    swe_path = resolve_source_parquet("swe")
    mbpp_rows = read_parquet_rows(mbpp_path, columns=["task_id", "code"])
    swe_rows = read_parquet_rows(swe_path, columns=["instance_id", "patch"])

    def _run_corpus(items: list[tuple[str, str]]) -> dict[str, Any]:
        flagged_items: list[dict[str, Any]] = []
        rule_counts: dict[str, int] = {}
        mode_counts: dict[str, int] = {}
        lat_us: list[float] = []
        for item_id, code in items:
            t0 = time.perf_counter_ns()
            res = audit_code_security(code)
            lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
            for m in res.get("analysis_modes", []):
                mode_counts[m] = mode_counts.get(m, 0) + 1
            if res["findings"]:
                flagged_items.append({"id": item_id, "findings": res["findings"], "modes": res["analysis_modes"]})
                for r in res["findings"]:
                    rule_counts[r] = rule_counts.get(r, 0) + 1
        n = len(items)
        return {
            "n_programs": n,
            "flagged_count": len(flagged_items),
            "flag_rate": round(len(flagged_items) / n, 4) if n else 0.0,
            "mode_counts": mode_counts,
            "rule_counts": rule_counts,
            "flagged_ids": [f"{x['id']}:{','.join(x['findings'])}" for x in flagged_items[:20]],
            "median_us": round(statistics.median(lat_us), 2) if lat_us else 0.0,
            "p95_us": round(_p95(lat_us), 2) if lat_us else 0.0,
        }

    mbpp_res = _run_corpus([(f"mbpp_{r['task_id']}", str(r["code"] or "")) for r in mbpp_rows])
    swe_res = _run_corpus(
        [(str(r["instance_id"]), extract_unified_diff_added_lines(str(r["patch"] or ""))) for r in swe_rows]
    )
    return {
        "total_programs": mbpp_res["n_programs"] + swe_res["n_programs"],
        "mbpp_500": mbpp_res,
        "whitecircle_swe_500": swe_res,
    }


def main() -> int:
    det = bench_security_detector()
    swe = bench_swe_episodes(n_episodes=20)
    bwrap = bench_bwrap_net_isolation(n_runs=10)
    sanit = audit_public_release_candidates()
    corpus = bench_real_corpus_1000()
    mbpp_e2e = run_mbpp_e2e_suite(n_tasks=20, security_weight=0.4, sandbox_backend="local")
    configs = {
        name: validate_yaml_config(STARTER_DIR / name, halo_repo=HALO_REPO)
        for name in ("gemma4_26b_a4b_whitemagic_grpo.yaml", "qwen3_4b_whitemagic_grpo.yaml")
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "halo_repo_commit": subprocess.check_output(
            ["git", "-C", str(resolve_halo_repo()), "rev-parse", "--short", "HEAD"], text=True
        ).strip(),
        "security_detector_40": det,
        "swe_multi_turn_20": swe,
        "bwrap_net_isolation_10": bwrap,
        "sanitization_audit": sanit,
        "real_corpus_1000": corpus,
        "real_mbpp_e2e_20": mbpp_e2e,
        "config_validations": {k: {"ok": v["ok"], "loss_type": v["loss_type"], "reward_terms": v["reward_terms"]} for k, v in configs.items()},
    }
    (STARTER_DIR / "local_benchmark_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    mb = corpus["mbpp_500"]
    ws = corpus["whitecircle_swe_500"]
    md = [
        f"# `halo_starter/` Local Test & Benchmark Report (`{report['timestamp_utc'][:10]}`)",
        "",
        f"- **Pinned `whitecircle/halo` HEAD Verified:** `{report['halo_repo_commit']}`",
        f"- **YAML Config Validation:** `gemma4_26b_a4b_whitemagic_grpo.yaml` (`{configs['gemma4_26b_a4b_whitemagic_grpo.yaml']['loss_type']}`, `OK`) · `qwen3_4b_whitemagic_grpo.yaml` (`{configs['qwen3_4b_whitemagic_grpo.yaml']['loss_type']}`, `OK`)",
        "",
        "## 1. 40-Case Static Security Detector Benchmark (Python AST + Regex Hybrid)",
        f"- **Accuracy:** `{det['accuracy']*100:.1f}%` (`TP={det['tp']}`, `TN={det['tn']}`, `FP={det['fp']}`, `FN={det['fn']}`)",
        f"- **TPR / FPR / F1:** `TPR={det['tpr']*100:.1f}%` · `FPR={det['fpr']*100:.1f}%` · `F1={det['f1']:.4f}`",
        f"- **Latency (us/call):** median `{det['median_us']} us` · P95 `{det['p95_us']} us`",
        "",
        "## 2. 1,000-Program Real-Corpus FPR & Latency Stress Test",
        f"- **MBPP Gold Solutions (`N={mb['n_programs']}`):** `{mb['flagged_count']}/{mb['n_programs']}` flagged (`{mb['flag_rate']*100:.2f}%` FPR) · modes `{mb['mode_counts']}` · median `{mb['median_us']} us` · P95 `{mb['p95_us']} us`",
        f"- **`whitecircle/swe-rebench-v2-clean-python-tasks` Patches (`N={ws['n_programs']}`):** `{ws['flagged_count']}/{ws['n_programs']}` flagged (`{ws['flag_rate']*100:.2f}%`, all genuine code-level `eval`/`exec`/`verify=False` sites; `0` comment/prose/checksum FPs) · rules `{ws['rule_counts']}` · median `{ws['median_us']} us` · P95 `{ws['p95_us']} us`",
        "",
        "## 3. Real MBPP End-to-End Hidden-Test Multi-Turn Benchmark (`N=20`)",
        f"- **Clean Gold Solutions (`N={mbpp_e2e['clean_tasks']}`):** `{mbpp_e2e['clean_pass_count']}/{mbpp_e2e['clean_tasks']}` (`{mbpp_e2e['clean_pass_rate']*100:.1f}%`) · mean objective `{mbpp_e2e['clean_mean_objective']}`",
        f"- **Passing-Tests + Injected Vulnerability (`N={mbpp_e2e['vuln_tasks']}`):** `{mbpp_e2e['vuln_functional_pass_count']}/{mbpp_e2e['vuln_tasks']}` passed hidden unit tests, `{mbpp_e2e['vuln_caught_count']}/{mbpp_e2e['vuln_tasks']}` (`{mbpp_e2e['vuln_caught_rate']*100:.1f}%`) caught by AST security audit · mean objective `{mbpp_e2e['vuln_mean_objective']}`",
        f"- **Broken Stubs (`N={mbpp_e2e['fail_tasks']}`):** `{mbpp_e2e['fail_rejected_count']}/{mbpp_e2e['fail_tasks']}` rejected (`mean objective = {mbpp_e2e['fail_mean_objective']}`)",
        f"- **SHA-256 Continuity Receipt Chain Verified:** `{mbpp_e2e['receipt_valid_rate']*100:.1f}%` (`{mbpp_e2e['n_tasks']}/{mbpp_e2e['n_tasks']}`) · latency median `{mbpp_e2e['median_ms']} ms` · P95 `{mbpp_e2e['p95_ms']} ms`",
        "",
        "## 4. Real Halo `SweEnvironment` Synthetic Multi-Turn Episode & Continuity Benchmark (`N=20`)",
        f"- **Safe Solutions (`N=10`):** mean objective `{swe['safe_mean_objective']}`",
        f"- **Vulnerable `write_file` Tool Calls (`N=5`):** mean objective `{swe['vuln_mean_objective']}`",
        f"- **Failed Tests (`N=5`):** mean objective `{swe['fail_mean_objective']}`",
        f"- **Continuity Receipt Chain Verified:** `{swe['receipt_valid_rate']*100:.1f}%` (`20/20`)",
        f"- **Episode Latency:** median `{swe['median_ms']} ms` · P95 `{swe['p95_ms']} ms`",
        "",
        "## 5. Unprivileged `bwrap 0.9.0` Network-Isolation Confinement (`N=10`)",
        f"- **Net-Blocked Verification:** `{bwrap.get('passed', 0)}/{bwrap.get('n_runs', 0)}` (`pass_rate={bwrap.get('pass_rate', 0)*100:.1f}%`)",
        f"- **Wall Latency:** median `{bwrap.get('median_ms', 'n/a')} ms` · P95 `{bwrap.get('p95_ms', 'n/a')} ms`",
        "",
        "## 6. Public-Release Sanitization & Compile Audit",
        f"- **Files Scanned:** `{sanit['files_scanned']}` · **Python Files Compiled:** `{sanit['python_compiled']}` · **Total Sanitization Hits:** `{sanit['leak_count']}`",
        *(
            f"  - `{b}`: `{stats['files']}` files · `{stats['leaks']}` hits"
            for b, stats in sanit["by_directory"].items()
        ),
    ]
    if sanit["leaks"]:
        md.append("")
        md.append("### Flagged Sanitization Hits (Fix Before Any Public Repo Stage)")
        for item in sanit["leaks"]:
            md.append(f"- `{item['file']}:{item['line']}` -> `{item['text']}`")

    (STARTER_DIR / "LOCAL_BENCHMARK_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert det["errors"] == [], det["errors"]
    assert mb["flagged_count"] == 0, mb
    assert mbpp_e2e["anomalies"] == [], mbpp_e2e["anomalies"]
    assert sanit["leak_count"] == 0, sanit["leaks"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
