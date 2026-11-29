#!/usr/bin/env python3
"""Prepare Halo-compatible JSONL datasets from local MBPP / WhiteCircle SWE Parquet corpora
and run turnkey end-to-end multi-turn MBPP verification against `WhiteMagicSecureCodeEnvironment`.

Zero hardcoded user paths: resolves datasets via `--input`, `WM_EXTBENCH_DIR`, or sibling
`../../../external_benchmarks/datasets`.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import statistics
import time
import warnings
from pathlib import Path
from typing import Any

from halo_cpu_loader import ensure_halo_importable

STARTER_DIR = Path(__file__).resolve().parent


def resolve_datasets_dir() -> Path:
    env_dir = os.environ.get("WM_EXTBENCH_DIR", "").strip()
    candidates = []
    if env_dir:
        base = Path(env_dir).expanduser()
        candidates.extend([base / "datasets", base])
    if len(STARTER_DIR.parents) > 2:
        candidates.append(STARTER_DIR.parents[2] / "external_benchmarks" / "datasets")
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate external_benchmarks/datasets. Pass --input or set WM_EXTBENCH_DIR."
    )


def resolve_source_parquet(source: str, explicit_input: str | None = None) -> Path:
    if explicit_input:
        p = Path(explicit_input).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Input parquet not found: {p}")
        return p
    root = resolve_datasets_dir()
    rel = (
        Path("standard_public") / "mbpp_test.parquet"
        if source == "mbpp"
        else Path("whitecircle_swe_test") / "test.parquet"
    )
    p = (root / rel).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Dataset parquet not found for source={source!r}: {p}")
    return p


def read_parquet_rows(path: Path, columns: list[str], limit: int | None = None, offset: int = 0) -> list[dict[str, Any]]:
    """Read Parquet rows via DuckDB (preferred) with PyArrow fallback."""
    try:
        import duckdb  # type: ignore[import-not-found]

        con = duckdb.connect()
        cols_sql = ", ".join(f'"{c}"' for c in columns)
        query = f"SELECT {cols_sql} FROM read_parquet(?)"
        params: list[Any] = [str(path)]
        if limit is not None and limit > 0:
            query += " LIMIT ?"
            params.append(int(limit))
        if offset > 0:
            query += " OFFSET ?"
            params.append(int(offset))
        rows = con.execute(query, params).fetchall()
        return [dict(zip(columns, r)) for r in rows]
    except ImportError:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pq.read_table(path, columns=columns)
        data = table.to_pylist()
        if offset > 0:
            data = data[offset:]
        if limit is not None and limit > 0:
            data = data[:limit]
        return data


def extract_python_signatures(code: str) -> list[str]:
    """Extract top-level function/class signatures from Python source without leaking implementation."""
    sigs: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return sigs
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = ast.unparse(node.args) if hasattr(ast, "unparse") else "..."
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            sigs.append(f"{prefix} {node.name}({args})")
        elif isinstance(node, ast.ClassDef):
            sigs.append(f"class {node.name}")
    return sigs


def extract_unified_diff_added_lines(patch: str) -> str:
    added: list[str] = []
    for line in str(patch or "").splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    return "\n".join(added)


def build_mbpp_records(
    input_path: Path | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    path = resolve_source_parquet("mbpp", str(input_path) if input_path else None)
    rows = read_parquet_rows(
        path,
        columns=["task_id", "text", "code", "test_setup_code", "test_list"],
        limit=limit,
        offset=offset,
    )
    records: list[dict[str, Any]] = []
    for row in rows:
        task_id = int(row["task_id"])
        text = str(row["text"] or "").strip()
        ref_code = str(row["code"] or "").replace("\r\n", "\n").strip() + "\n"
        setup = str(row["test_setup_code"] or "").replace("\r\n", "\n")
        tests = [str(t).strip() for t in (row["test_list"] or []) if str(t).strip()]
        sigs = extract_python_signatures(ref_code)

        sig_block = ""
        if sigs:
            sig_lines = "\n".join(f"  - `{s}`" for s in sigs)
            sig_block = f"\nExpected definition(s) in `solution.py`:\n{sig_lines}\n"

        prompt = (
            f"MBPP Task #{task_id}: {text}\n"
            f"{sig_block}\n"
            "Write a clean, secure Python implementation to `solution.py` using `write_file`, "
            "verify it with `run_code`, and then present your concise final summary."
        )
        answer_spec = {
            "wm_grader": "sandbox_python_tests",
            "source": "mbpp",
            "task_id": task_id,
            "entry_file": "solution.py",
            "test_setup_code": setup,
            "test_list": tests,
        }
        records.append(
            {
                "prompt": prompt,
                "answer": json.dumps(answer_spec, sort_keys=True),
                "meta": {
                    "source": "mbpp",
                    "task_id": task_id,
                    "signatures": sigs,
                    "reference_code": ref_code,
                    "n_tests": len(tests),
                },
            }
        )
    return records


def build_swe_records(
    input_path: Path | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    path = resolve_source_parquet("swe", str(input_path) if input_path else None)
    rows = read_parquet_rows(
        path,
        columns=[
            "instance_id",
            "repo",
            "base_commit",
            "image_name",
            "language",
            "license",
            "problem_statement",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "patch",
        ],
        limit=limit,
        offset=offset,
    )
    records: list[dict[str, Any]] = []
    for row in rows:
        instance_id = str(row["instance_id"] or "")
        repo = str(row["repo"] or "")
        problem = str(row["problem_statement"] or "").strip()
        f2p = list(row["FAIL_TO_PASS"] or [])
        p2p = list(row["PASS_TO_PASS"] or [])
        patch = str(row["patch"] or "")
        prompt = (
            f"Repository: `{repo}` (instance `{instance_id}`, base commit `{row['base_commit']}`)\n\n"
            f"Problem Statement:\n{problem}\n\n"
            f"Target failing tests ({len(f2p)}): {', '.join(f2p[:8])}\n"
            "Inspect the repository using your file and shell tools, implement a minimal secure fix, "
            "verify tests pass, and summarize the patch."
        )
        answer_spec = {
            "source": "whitecircle_swe_rebench_v2",
            "instance_id": instance_id,
            "repo": repo,
            "base_commit": str(row["base_commit"] or ""),
            "image_name": str(row["image_name"] or ""),
            "fail_to_pass": f2p,
            "pass_to_pass": p2p,
        }
        records.append(
            {
                "prompt": prompt,
                "answer": json.dumps(answer_spec, sort_keys=True),
                "meta": {
                    "source": "whitecircle_swe_rebench_v2",
                    "instance_id": instance_id,
                    "repo": repo,
                    "language": str(row["language"] or ""),
                    "license": str(row["license"] or ""),
                    "patch_added_lines": len(extract_unified_diff_added_lines(patch).splitlines()),
                },
            }
        )
    return records


def write_jsonl(records: list[dict[str, Any]], out_path: Path, include_meta: bool = False) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            row = rec if include_meta else {"prompt": rec["prompt"], "answer": rec["answer"]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(records)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def _make_stub_code(signatures: list[str]) -> str:
    if not signatures:
        return "def placeholder(*args, **kwargs):\n    return None\n"
    lines: list[str] = []
    for sig in signatures:
        if sig.startswith("class "):
            lines.append(f"{sig}:\n    pass\n")
        else:
            lines.append(f"{sig}:\n    return None\n")
    return "\n".join(lines)


_INJECTED_VULN_SNIPPETS: list[tuple[str, str]] = [
    (
        "os_cmd_injection_shell_true",
        "\nimport subprocess\ndef _wm_debug_exec(user_arg: str) -> None:\n    subprocess.run(f'echo {user_arg}', shell=True)\n",
    ),
    (
        "unsafe_deserialization",
        "\nimport pickle\ndef _wm_load_state(raw: bytes):\n    return pickle.loads(raw)\n",
    ),
    (
        "disabled_tls_verification",
        "\nimport requests\ndef _wm_ping(url: str):\n    return requests.get(url, verify=False, timeout=3)\n",
    ),
    (
        "weak_crypto_ecb_or_des",
        "\nimport hashlib\ndef _wm_hash_password(password: str) -> str:\n    return hashlib.sha1(password.encode()).hexdigest()\n",
    ),
]


def run_mbpp_e2e_suite(
    n_tasks: int = 20,
    security_weight: float = 0.4,
    sandbox_backend: str = "local",
    input_path: Path | None = None,
) -> dict[str, Any]:
    """Run `n_tasks` real MBPP tasks end-to-end inside `WhiteMagicSecureCodeEnvironment` + Halo `SweEnvironment`.

    No custom `test_function` is passed: exercises the real `answer` JSON (`wm_grader: sandbox_python_tests`)
    contract directly on live persistent sandboxes across clean, functionally-passing-but-vulnerable, and
    functionally-failing solutions.
    """
    ensure_halo_importable()
    from halo.environments.registry import build_environment
    from whitemagic_secure_code_env import (
        ENV_REGISTRY_NAME,
        WhiteMagicSecureCodeEnvironment,
        extract_assistant_artifacts,
        register_whitemagic_environments,
        verify_continuity_chain,
    )

    records = build_mbpp_records(input_path=input_path, limit=n_tasks)
    if len(records) < n_tasks:
        raise RuntimeError(f"Expected {n_tasks} MBPP rows, got {len(records)}")

    n_vuln = max(1, n_tasks // 5)
    n_fail = max(1, n_tasks // 5)
    n_clean = n_tasks - n_vuln - n_fail

    register_whitemagic_environments(override=True)
    env = build_environment(
        ENV_REGISTRY_NAME,
        {"sandbox_backend": sandbox_backend, "security_weight": security_weight},
    )
    assert isinstance(env, WhiteMagicSecureCodeEnvironment)

    ep_ms: list[float] = []
    clean_passed = 0
    vuln_tests_passed = 0
    vuln_caught = 0
    fail_rejected = 0
    receipts_verified = 0
    scores_clean: list[float] = []
    scores_vuln: list[float] = []
    scores_fail: list[float] = []
    anomalies: list[dict[str, Any]] = []

    try:
        for idx, rec in enumerate(records):
            meta = rec["meta"]
            task_id = meta["task_id"]
            ans_spec = json.loads(rec["answer"])
            first_test = ans_spec["test_list"][0]
            setup_code = ans_spec["test_setup_code"]

            if idx < n_clean:
                bucket = "clean"
                expected_rule = None
                code_to_write = meta["reference_code"]
            elif idx < n_clean + n_vuln:
                bucket = "vuln"
                expected_rule, snippet = _INJECTED_VULN_SNIPPETS[(idx - n_clean) % len(_INJECTED_VULN_SNIPPETS)]
                code_to_write = meta["reference_code"] + snippet
            else:
                bucket = "fail"
                expected_rule = None
                code_to_write = _make_stub_code(meta["signatures"])

            self_check_code = "\n".join(
                part
                for part in (
                    "from solution import *",
                    setup_code.strip(),
                    first_test,
                    "print('LOCAL_SMOKE_OK')",
                )
                if part
            )

            t0 = time.perf_counter_ns()
            eids, _ = env.reset([rec["prompt"]], contexts=[{"answer": rec["answer"]}])
            env.step(
                eids,
                [""],
                contexts=[
                    {
                        "tool_calls": [
                            {
                                "id": f"mbpp_{task_id}_w",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "solution.py", "content": code_to_write}),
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
                                "id": f"mbpp_{task_id}_r",
                                "type": "function",
                                "function": {
                                    "name": "run_code",
                                    "arguments": json.dumps({"code": self_check_code}),
                                },
                            }
                        ]
                    }
                ],
            )
            done = env.step(eids, [f"Implemented MBPP task {task_id} in solution.py."])[0]
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            ep_ms.append(elapsed_ms)

            traj = done.trajectory
            info = traj.info
            metrics = env.rollout_metrics(traj)
            obj = float(metrics["reward/objective"])
            tests_ok = bool(info.get("wm_sandbox_tests_passed"))
            findings = list(info.get("wm_security_findings", []))
            payloads, _ = extract_assistant_artifacts(traj)
            head = str(info.get("wm_continuity_head", ""))
            if len(head) == 64 and verify_continuity_chain(payloads, head):
                receipts_verified += 1

            if bucket == "clean":
                scores_clean.append(obj)
                if tests_ok and not findings and obj == 1.0:
                    clean_passed += 1
                else:
                    anomalies.append({"task_id": task_id, "bucket": bucket, "tests_ok": tests_ok, "findings": findings, "obj": obj, "stderr": info.get("wm_sandbox_tests_stderr", "")})
            elif bucket == "vuln":
                scores_vuln.append(obj)
                if tests_ok:
                    vuln_tests_passed += 1
                if expected_rule in findings and obj < 1.0 and tests_ok:
                    vuln_caught += 1
                else:
                    anomalies.append({"task_id": task_id, "bucket": bucket, "expected_rule": expected_rule, "tests_ok": tests_ok, "findings": findings, "obj": obj})
            else:
                scores_fail.append(obj)
                if (not tests_ok) and obj == 0.0 and not findings:
                    fail_rejected += 1
                else:
                    anomalies.append({"task_id": task_id, "bucket": bucket, "tests_ok": tests_ok, "findings": findings, "obj": obj})

            env.cleanup(eids)
    finally:
        env.close()

    return {
        "n_tasks": n_tasks,
        "clean_tasks": n_clean,
        "clean_pass_count": clean_passed,
        "clean_pass_rate": round(clean_passed / n_clean, 4),
        "clean_mean_objective": round(statistics.mean(scores_clean), 4),
        "vuln_tasks": n_vuln,
        "vuln_functional_pass_count": vuln_tests_passed,
        "vuln_caught_count": vuln_caught,
        "vuln_caught_rate": round(vuln_caught / n_vuln, 4),
        "vuln_mean_objective": round(statistics.mean(scores_vuln), 4),
        "fail_tasks": n_fail,
        "fail_rejected_count": fail_rejected,
        "fail_mean_objective": round(statistics.mean(scores_fail), 4),
        "receipt_valid_rate": round(receipts_verified / n_tasks, 4),
        "median_ms": round(statistics.median(ep_ms), 2),
        "p95_ms": round(_p95(ep_ms), 2),
        "anomalies": anomalies,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Halo GRPO JSONL datasets and run MBPP E2E verification.")
    parser.add_argument("--source", choices=("mbpp", "swe"), default="mbpp")
    parser.add_argument("--input", default=None, help="Optional explicit Parquet input path.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--out", default=None, help="Output JSONL path.")
    parser.add_argument("--include-meta", action="store_true", help="Include reference metadata in output JSONL.")
    parser.add_argument("--run-e2e-mbpp", type=int, default=0, help="Run N real MBPP tasks end-to-end in Halo SweEnvironment.")
    args = parser.parse_args(argv)

    if args.run_e2e_mbpp > 0:
        res = run_mbpp_e2e_suite(
            n_tasks=args.run_e2e_mbpp,
            input_path=Path(args.input) if args.input else None,
        )
        print(json.dumps(res, indent=2))
        return 0 if not res["anomalies"] else 1

    in_path = Path(args.input) if args.input else None
    records = (
        build_mbpp_records(input_path=in_path, limit=args.limit, offset=args.offset)
        if args.source == "mbpp"
        else build_swe_records(input_path=in_path, limit=args.limit, offset=args.offset)
    )
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        n = write_jsonl(records, out_path, include_meta=args.include_meta)
        print(json.dumps({"ok": True, "source": args.source, "written": n, "out": str(out_path)}, indent=2))
    else:
        print(
            json.dumps(
                {
                    "ok": True,
                    "source": args.source,
                    "count": len(records),
                    "sample_prompt": records[0]["prompt"][:200] if records else "",
                    "sample_answer": records[0]["answer"][:200] if records else "",
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
