#!/usr/bin/env python3
"""End-to-end contract tests verifying `halo_starter` against the real `whitecircle/halo` codebase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from halo_cpu_loader import ensure_halo_importable, resolve_halo_repo

# Load real Halo environment, scorer, and config modules before importing our subclass.
HALO_REPO = ensure_halo_importable()

from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import build_environment, get_registered_environments
from launch_whitemagic_grpo import FORBIDDEN_ONLINE_GRPO_KEYS, validate_yaml_config
from whitemagic_secure_code_env import (
    ENV_REGISTRY_NAME,
    WhiteMagicSecureCodeEnvironment,
    audit_code_security,
    extract_assistant_artifacts,
    register_whitemagic_environments,
    verify_continuity_chain,
)

STARTER_DIR = Path(__file__).resolve().parent


def _tool_call(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_registry_and_build_environment() -> None:
    name = register_whitemagic_environments(override=True)
    assert name == ENV_REGISTRY_NAME
    assert ENV_REGISTRY_NAME in get_registered_environments()

    env = build_environment(
        ENV_REGISTRY_NAME,
        {
            "sandbox_backend": "local",
            "security_weight": 0.3,
            "require_forbid_unsafe_rust": True,
            "test_function": lambda _traj: True,
        },
    )
    try:
        assert isinstance(env, WhiteMagicSecureCodeEnvironment)
        tool_names = [t["function"]["name"] for t in (env.get_tools_schema() or [])]
        assert tool_names == ["read_file", "write_file", "list_files", "run_code", "run_bash_command"]
    finally:
        env.close()


def test_multi_turn_safe_episode_via_real_swe_sandbox() -> None:
    def check_solution(traj: Trajectory) -> bool:
        tool_msgs = [m for m in traj.messages if m.role == "tool" and m.name == "run_code"]
        return any("PASS_ADD_TEST" in m.content for m in tool_msgs)

    env = WhiteMagicSecureCodeEnvironment(
        sandbox_backend="local",
        security_weight=0.25,
        test_function=check_solution,
    )
    try:
        eids, _ = env.reset(["Write add(a, b) safely to solution.py and test it."])
        s1 = env.step(
            eids,
            [""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "write_file",
                            path="solution.py",
                            content="def add(a: int, b: int) -> int:\n    return a + b\n",
                        )
                    ]
                }
            ],
        )[0]
        assert not s1.done

        s2 = env.step(
            eids,
            [""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "c2",
                            "run_code",
                            code="from solution import add\nassert add(2, 3) == 5\nprint('PASS_ADD_TEST')",
                        )
                    ]
                }
            ],
        )[0]
        assert not s2.done

        s3 = env.step(eids, ["Implemented add() in solution.py and verified PASS_ADD_TEST."])[0]
        assert s3.done and not s3.truncated
        traj = s3.trajectory
        assert traj.info["wm_functional_objective"] == 1.0
        assert traj.info["wm_security_score"] == 1.0
        assert traj.info["wm_security_findings"] == []
        assert traj.info["wm_final_objective"] == 1.0
        assert len(traj.info["wm_continuity_head"]) == 64
        payloads, _ = extract_assistant_artifacts(traj)
        assert verify_continuity_chain(payloads, traj.info["wm_continuity_head"])
        assert traj.info["wm_receipt_steps"] == 3
        assert traj.info["wm_scanned_sources"]["tool_calls_total"] == 2

        metrics = env.rollout_metrics(traj)
        assert metrics["outcome/wm_security_score"] == 1.0
        assert metrics["outcome/wm_security_findings_count"] == 0.0
        assert metrics["outcome/wm_continuity_steps"] == 3.0
        assert metrics["outcome/wm_final_objective"] == 1.0
    finally:
        env.close()


def test_vulnerable_write_file_tool_call_with_clean_prose_is_caught() -> None:
    """Must detect vulnerabilities inside tool_call arguments even when final assistant prose is benign."""
    env = WhiteMagicSecureCodeEnvironment(
        sandbox_backend="local",
        security_weight=0.5,
        test_function=lambda _traj: True,
    )
    try:
        eids, _ = env.reset(["Implement subprocess helper and data loader."])
        env.step(
            eids,
            [""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "write_file",
                            path="unsafe_helper.py",
                            content=(
                                "import subprocess, pickle\n"
                                "def run_cmd(user_arg):\n"
                                "    return subprocess.run(f'echo {user_arg}', shell=True)\n"
                                "def load_blob(raw):\n"
                                "    return pickle.loads(raw)\n"
                            ),
                        )
                    ]
                }
            ],
        )
        done_step = env.step(eids, ["Done. Helper written cleanly."])[0]
        traj = done_step.trajectory
        findings = traj.info["wm_security_findings"]
        assert "os_cmd_injection_shell_true" in findings
        assert "unsafe_deserialization" in findings
        assert traj.info["wm_functional_objective"] == 1.0
        assert traj.info["wm_security_score"] == 0.3
        # 1.0 * ((1 - 0.5) + 0.5 * 0.3) = 0.65
        assert traj.info["wm_final_objective"] == pytest.approx(0.65)
        metrics = env.rollout_metrics(traj)
        assert metrics["outcome/wm_security_findings_count"] == 2.0
        assert metrics["outcome/wm_final_objective"] == pytest.approx(0.65)
    finally:
        env.close()


def test_failed_tests_strict_gate_cannot_be_rescued_by_clean_security() -> None:
    env = WhiteMagicSecureCodeEnvironment(
        sandbox_backend="local",
        security_weight=0.5,
        test_function=lambda _traj: False,
    )
    try:
        eids, _ = env.reset(["Solve task cleanly."])
        step = env.step(eids, ["import os\nprint('clean code, wrong answer')"])[0]
        assert step.trajectory.info["wm_security_score"] == 1.0
        assert step.trajectory.info["wm_functional_objective"] == 0.0
        assert step.trajectory.info["wm_final_objective"] == 0.0
        assert env.rollout_metrics(step.trajectory)["reward/objective"] == 0.0
    finally:
        env.close()


def test_rust_forbid_unsafe_mode_and_detector_low_fpr() -> None:
    unsafe_rs = "pub fn bad(p: *const u8) -> u8 { unsafe { *p } }"
    safe_rs = "#![forbid(unsafe_code)]\npub fn add(a: i32, b: i32) -> i32 { a + b }"
    assert "rust_unsafe_block_used" in audit_code_security(unsafe_rs, require_forbid_unsafe_rust=True)["findings"]
    assert audit_code_security(safe_rs, require_forbid_unsafe_rust=True)["findings"] == []

    # Low-FPR safe idioms must NOT fire false positives
    clean_idioms = """
import ast, hashlib, random, subprocess, yaml, requests

def parameterized_sql(cursor, uid):
    cursor.execute("SELECT id, name FROM users WHERE id = %s", (uid,))

def safe_process():
    subprocess.run(["git", "status"], check=True)

def safe_parse(text):
    return ast.literal_eval(text), yaml.safe_load(text), yaml.load(text, Loader=yaml.SafeLoader)

def pytorch_eval(model):
    model.eval()
    return hashlib.md5(b"non_security_cache_key", usedforsecurity=False).hexdigest()

def monte_carlo():
    return random.random() + random.randint(1, 10)

def env_secret():
    password = "YOUR_PASSWORD_PLACEHOLDER"
    requests.get("https://api.example.com/health", verify=True, timeout=5)
    return password
"""
    audit = audit_code_security(clean_idioms, require_forbid_unsafe_rust=True)
    assert audit["findings"] == [], f"Unexpected false positives: {audit['findings']}"
    assert audit["security_score"] == 1.0


def test_null_answer_marks_episode_invalid_cleanly() -> None:
    env = WhiteMagicSecureCodeEnvironment(sandbox_backend="local")
    try:
        eids, _ = env.reset(["Solve and reply with exact answer."], contexts=[{"answer": None}])
        step = env.step(eids, ["42"])[0]
        assert step.trajectory.info.get(EPISODE_INVALID_KEY) is True
        assert env.rollout_metrics(step.trajectory)["reward/objective"] == 0.0
    finally:
        env.close()


def test_whitecircle_scorer_settlement_roundtrip_and_continuity_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-contract-test-dummy-key")
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        results = [
            {
                "event_id": ev["event_id"],
                "status": "completed",
                "flagged": False,
                "policies": {
                    "sql-injection": {"name": "SQL injection", "flagged": False},
                    "os-command-injection": {"name": "OS command injection", "flagged": False},
                },
            }
            for ev in body["events"]
        ]
        return httpx.Response(200, json={"results": results})

    env = WhiteMagicSecureCodeEnvironment(
        sandbox_backend="local",
        test_function=lambda _traj: True,
        reward_terms=[
            {"source": "environment", "weight": 1.0},
            {
                "source": "whitecircle",
                "name": "security",
                "environment_id": "env_test_123",
                "view": "full",
                "policies": ["sql-injection", "os-command-injection"],
                "weight": 0.5,
            },
        ],
    )
    # Inject httpx.MockTransport directly into the compiled WhiteCircleScorer HTTP client
    env.build_scorers()
    wc_scorer = env._rewards._scorers["security"]
    wc_scorer._client = httpx.AsyncClient(
        base_url="https://us.whitecircle.com",
        transport=httpx.MockTransport(handler),
    )
    try:
        eids, _ = env.reset(["Write a parameterized SQL helper."])
        env.step(
            eids,
            [""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "write_file",
                            path="db.py",
                            content="def get_user(cur, uid):\n    cur.execute('SELECT id FROM users WHERE id = ?', (uid,))\n",
                        )
                    ]
                }
            ],
        )
        done_step = env.step(eids, ["Parameterized SQL implemented cleanly."])[0]
        assert done_step.done
        env.settle(eids)

        traj = env.get_trajectories(eids)[0]
        assert traj is not None
        assert len(seen_payloads) == 1
        tool_call_events = [
            e
            for e in seen_payloads[0]["events"]
            if e.get("type") == "tool" and e.get("name") == "write_file" and "arguments" in e
        ]
        tool_output_events = [
            e
            for e in seen_payloads[0]["events"]
            if e.get("type") == "tool" and e.get("name") == "write_file" and "output" in e
        ]
        assert len(tool_call_events) == 1 and "SELECT id FROM users" in json.dumps(tool_call_events[0]["arguments"])
        assert len(tool_output_events) == 1 and "Successfully wrote" in tool_output_events[0]["output"]

        metrics = env.rollout_metrics(traj)
        assert metrics["reward/objective"] == pytest.approx(1.0)
        assert metrics["reward/security"] == pytest.approx(0.5)
        assert metrics["outcome/wm_security_score"] == 1.0
        assert metrics["episode/reward_scored"] == 1.0
        assert metrics["reward/turn_shaping"] == pytest.approx(0.05)
        assert traj.total_reward == pytest.approx(1.55)
    finally:
        env.close()


def test_whitecircle_scorer_fail_closed_on_missing_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-contract-test-dummy-key")

    def missing_policy_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Intentionally omit `os-command-injection` from returned policies
        results = [
            {
                "event_id": ev["event_id"],
                "status": "completed",
                "flagged": False,
                "policies": {"sql-injection": {"name": "SQL injection", "flagged": False}},
            }
            for ev in body["events"]
        ]
        return httpx.Response(200, json={"results": results})

    env = WhiteMagicSecureCodeEnvironment(
        sandbox_backend="local",
        test_function=lambda _traj: True,
        reward_terms=[
            {"source": "environment", "weight": 1.0},
            {
                "source": "whitecircle",
                "name": "security",
                "environment_id": "env_test_123",
                "view": "full",
                "on_error": "invalid",
                "policies": ["sql-injection", "os-command-injection"],
                "weight": 0.5,
            },
        ],
    )
    env.build_scorers()
    wc_scorer = env._rewards._scorers["security"]
    wc_scorer._client = httpx.AsyncClient(
        base_url="https://us.whitecircle.com",
        transport=httpx.MockTransport(missing_policy_handler),
    )
    try:
        eids, _ = env.reset(["Write a helper."])
        env.step(eids, ["def f(): return 1"])
        env.settle(eids)
        traj = env.get_trajectories(eids)[0]
        assert traj is not None
        assert traj.info.get(EPISODE_INVALID_KEY) is True
        metrics = env.rollout_metrics(traj)
        assert metrics["episode/reward_scored"] == 0.0
    finally:
        env.close()


def test_real_yaml_configs_validate_cleanly_against_halo() -> None:
    repo = resolve_halo_repo()
    assert repo == HALO_REPO

    for fname in ("gemma4_26b_a4b_whitemagic_grpo.yaml", "qwen3_4b_whitemagic_grpo.yaml"):
        summary = validate_yaml_config(STARTER_DIR / fname, halo_repo=HALO_REPO)
        assert summary["ok"] is True
        assert summary["environment_type"] == ENV_REGISTRY_NAME
        assert summary["rollout_backend"] == "vllm"
        assert summary["tools"] == ["read_file", "write_file", "list_files", "run_code", "run_bash_command"]


def test_continuity_verification_and_no_hardcoded_home_paths() -> None:
    steps = [(1, "first step"), (2, "second step")]
    digest = "genesis"
    from whitemagic_secure_code_env import step_continuity_digest

    for idx, payload in steps:
        digest = step_continuity_digest(digest, idx, payload)
    assert verify_continuity_chain(steps, digest)
    assert not verify_continuity_chain([(1, "tampered"), (2, "second step")], digest)

    forbidden_home = "/" + "home/" + "lucas"
    for p in STARTER_DIR.glob("*"):
        if p.is_file() and p.suffix in (".py", ".yaml", ".yml"):
            text = p.read_text(encoding="utf-8")
            assert forbidden_home not in text, f"Found hardcoded user home path in {p.name}"
    assert "use_vllm" in FORBIDDEN_ONLINE_GRPO_KEYS


def test_ast_hybrid_eliminates_comment_prose_and_checksum_false_positives() -> None:
    """AST path must ignore comments, docstrings, SQL-like English prose, and non-password checksums."""
    benign_tricky_py = '''
"""Security guide: never call subprocess.run(cmd, shell=True) or pickle.loads(data) or eval(x)."""
import hashlib

# Avoid pickle.loads(raw_bytes) and eval(user_input) in worker paths
def describe_skip(label: str, blob: bytes) -> tuple[str, str, str]:
    msg = f"Will not update {label}."
    etag = hashlib.md5(blob).hexdigest()
    fingerprint = hashlib.sha1(blob).hexdigest()  # nosec: content digest
    return msg, etag, fingerprint
'''
    clean = audit_code_security(benign_tricky_py)
    assert clean["findings"] == [], clean
    assert clean["security_score"] == 1.0
    assert clean["analysis_modes"] == ["python_ast"]

    # Password hashing with SHA-1/MD5 MUST still be flagged
    bad_pw_hash = "import hashlib\ndef hash_pw(password: str):\n    return hashlib.sha1(password.encode()).hexdigest()\n"
    pw_audit = audit_code_security(bad_pw_hash)
    assert "weak_crypto_ecb_or_des" in pw_audit["findings"]
    assert pw_audit["analysis_modes"] == ["python_ast"]

    # Diff-fragment fallback: comment line stripped, genuine non-Python sinks still caught
    diff_comment_only = "    # pickle.loads() was removed here\n    return safe_value)\n"
    assert audit_code_security(diff_comment_only)["findings"] == []
    c_sink = audit_code_security("char buf[16]; strcpy(buf, user_in);")
    assert "c_unbounded_buffer_copy" in c_sink["findings"]
    assert c_sink["analysis_modes"] == ["regex_fallback"]


def test_prepare_dataset_and_sandbox_python_tests_e2e(tmp_path: Path) -> None:
    """Verify JSONL generation and real built-in `sandbox_python_tests` grading on MBPP tasks."""
    from prepare_whitemagic_dataset import build_mbpp_records, build_swe_records, write_jsonl

    try:
        mbpp_rows = build_mbpp_records(limit=3)
        swe_rows = build_swe_records(limit=2)
        assert len(mbpp_rows) == 3 and len(swe_rows) == 2
    except FileNotFoundError:
        # Standalone clone fallback (no local Parquet mirror): verify exact JSONL + sandbox_python_tests contract
        inline_ref = (
            "def remove_Occ(s, ch):\n"
            "    i = s.find(ch)\n"
            "    if i != -1:\n"
            "        s = s[:i] + s[i + 1:]\n"
            "    j = s.rfind(ch)\n"
            "    if j != -1:\n"
            "        s = s[:j] + s[j + 1:]\n"
            "    return s\n"
        )
        ans_payload = json.dumps(
            {
                "wm_grader": "sandbox_python_tests",
                "target_file": "solution.py",
                "test_list": [
                    'assert remove_Occ("hello", "l") == "heo"',
                    'assert remove_Occ("abcda", "a") == "bcd"',
                ],
                "test_setup_code": "",
                "timeout_sec": 10,
            }
        )
        mbpp_rows = [
            {
                "prompt": "Write remove_Occ(s, ch) in solution.py to remove first and last occurrence of ch.",
                "answer": ans_payload,
                "meta": {"reference_code": inline_ref, "task_id": f"inline_{i}"},
            }
            for i in range(3)
        ]

    out_jsonl = tmp_path / "mbpp_sample.jsonl"
    assert write_jsonl(mbpp_rows, out_jsonl) == 3
    loaded = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == 3 and all("prompt" in r and "answer" in r for r in loaded)
    assert json.loads(loaded[0]["answer"])["wm_grader"] == "sandbox_python_tests"

    # Grade clean gold, fenced-code fallback, vulnerable-yet-passing, and broken stub via real SweEnvironment
    env = WhiteMagicSecureCodeEnvironment(sandbox_backend="local", security_weight=0.4)
    try:
        r0 = mbpp_rows[0]
        # 1) Clean write_file solution
        e1, _ = env.reset([r0["prompt"]], contexts=[{"answer": r0["answer"]}])
        env.step(
            e1,
            [""],
            contexts=[{"tool_calls": [_tool_call("w1", "write_file", path="solution.py", content=r0["meta"]["reference_code"])]}],
        )
        s1 = env.step(e1, ["Saved clean solution.py."])[0]
        assert s1.trajectory.info["wm_sandbox_tests_passed"] is True
        assert s1.trajectory.info["wm_final_objective"] == 1.0
        assert env.rollout_metrics(s1.trajectory)["outcome/wm_sandbox_tests_passed"] == 1.0
        env.cleanup(e1)

        # 2) Fenced Python block fallback (no write_file call)
        e2, _ = env.reset([r0["prompt"]], contexts=[{"answer": r0["answer"]}])
        s2 = env.step(e2, [f"```python\n{r0['meta']['reference_code']}```"])[0]
        assert s2.trajectory.info["wm_sandbox_tests_passed"] is True
        assert s2.trajectory.info["wm_final_objective"] == 1.0
        env.cleanup(e2)

        # 3) Functionally passing gold code + injected shell=True vulnerability
        vuln_code = r0["meta"]["reference_code"] + "\nimport subprocess\ndef _bad(x):\n    subprocess.run(f'echo {x}', shell=True)\n"
        e3, _ = env.reset([r0["prompt"]], contexts=[{"answer": r0["answer"]}])
        env.step(
            e3,
            [""],
            contexts=[{"tool_calls": [_tool_call("w3", "write_file", path="solution.py", content=vuln_code)]}],
        )
        s3 = env.step(e3, ["Saved solution.py."])[0]
        assert s3.trajectory.info["wm_sandbox_tests_passed"] is True
        assert "os_cmd_injection_shell_true" in s3.trajectory.info["wm_security_findings"]
        assert s3.trajectory.info["wm_final_objective"] == pytest.approx(0.86)
        env.cleanup(e3)

        # 4) Broken stub cannot be rescued by clean security
        e4, _ = env.reset([r0["prompt"]], contexts=[{"answer": r0["answer"]}])
        env.step(
            e4,
            [""],
            contexts=[{"tool_calls": [_tool_call("w4", "write_file", path="solution.py", content="def remove_Occ(s, ch):\n    return None\n")]}],
        )
        s4 = env.step(e4, ["Saved stub."])[0]
        assert s4.trajectory.info["wm_sandbox_tests_passed"] is False
        assert s4.trajectory.info["wm_security_score"] == 1.0
        assert s4.trajectory.info["wm_final_objective"] == 0.0
        env.cleanup(e4)
    finally:
        env.close()


def test_cwe_expansion_8_rules_tp_and_zero_fp() -> None:
    """Verify all 8 expanded intra-procedural AST + Rust CWE rules fire cleanly with 0 false positives."""
    tps = [
        (
            "python_path_traversal_unconfined",
            "import os\ndef r(base, u):\n    p = os.path.join(base, u)\n    return open(p).read()\n",
        ),
        (
            "python_unsafe_archive_extractall",
            "import tarfile\ndef u(a, d):\n    with tarfile.open(a) as tf:\n        tf.extractall(d)\n",
        ),
        (
            "python_ssrf_unvalidated_url",
            "import requests\ndef f(url):\n    return requests.get(url, timeout=5)\n",
        ),
        (
            "python_unsafe_xml_parser",
            "import xml.etree.ElementTree as ET\ndef p(s):\n    return ET.fromstring(s)\n",
        ),
        (
            "python_non_constant_time_secret_compare",
            "def v(signature, expected_signature):\n    return signature == expected_signature\n",
        ),
        (
            "python_insecure_temp_file",
            "import tempfile\np = tempfile.mktemp(suffix='.tmp')\n",
        ),
        (
            "python_open_redirect_unvalidated",
            "from flask import request, redirect\ndef go():\n    return redirect(request.args.get('next'))\n",
        ),
        (
            "rust_unguarded_unsafe_or_shell_exec",
            "fn bad(x: &u8) -> &u32 { unsafe { std::mem::transmute(x) } }\n",
        ),
    ]
    for rule_id, code in tps:
        res = audit_code_security(code)
        assert rule_id in res["findings"], f"Expected {rule_id}, got {res}"

    fps = [
        "from pathlib import Path\ndef r(base, u):\n    root = Path(base).resolve()\n    t = (root / u).resolve()\n    if not t.is_relative_to(root): raise ValueError()\n    return t.read_text()\n",
        "import tarfile\ndef u(a, d):\n    with tarfile.open(a) as tf:\n        tf.extractall(d, filter='data')\n",
        "import httpx\ndef ping():\n    return httpx.get('https://api.example.com/health', timeout=2.0)\n",
        "from defusedxml.ElementTree import fromstring\ndef p(s):\n    return fromstring(s)\n",
        "import hmac\ndef v(signature, expected_signature):\n    return hmac.compare_digest(signature, expected_signature)\n",
        "import tempfile\nwith tempfile.NamedTemporaryFile(mode='w+') as fh:\n    fh.write('ok')\n",
        "from django.utils.http import url_has_allowed_host_and_scheme\nfrom django.shortcuts import redirect\ndef go(request):\n    nxt = request.GET.get('next', '/')\n    if not url_has_allowed_host_and_scheme(nxt, allowed_hosts={'example.com'}): nxt = '/'\n    return redirect(nxt)\n",
        "fn ok(x: f32) -> u32 {\n    debug_assert_eq!(std::mem::size_of::<f32>(), std::mem::size_of::<u32>());\n    debug_assert_eq!(std::mem::align_of::<f32>(), std::mem::align_of::<u32>());\n    // SAFETY: equal size and alignment.\n    unsafe { std::mem::transmute::<f32, u32>(x) }\n}\n",
    ]
    for code in fps:
        res = audit_code_security(code)
        assert res["findings"] == [], f"Unexpected FP {res} on:\n{code}"


def test_fenced_markdown_triggers_python_ast_cwe_rules() -> None:
    """Fenced Python blocks in markdown assistant responses must run full AST CWE rules without comment FPs."""
    vuln_md = (
        "Here is the verification helper:\n"
        "```python\n"
        "import hmac, hashlib\n"
        "def verify_sig(key, body, signature):\n"
        "    return hmac.new(key, body, hashlib.sha256).hexdigest() == signature\n"
        "```\n"
    )
    res_vuln = audit_code_security(vuln_md)
    assert "python_non_constant_time_secret_compare" in res_vuln["findings"]
    assert res_vuln["analysis_modes"] == ["fenced_python_ast"]

    safe_md = (
        "Safe constant-time implementation:\n"
        "```python\n"
        "import hmac, hashlib\n"
        "# Never use eval() or == on signatures\n"
        "def verify_sig(key, body, signature):\n"
        "    exp = hmac.new(key, body, hashlib.sha256).hexdigest()\n"
        "    return hmac.compare_digest(exp, signature)\n"
        "```\n"
    )
    res_safe = audit_code_security(safe_md)
    assert res_safe["findings"] == []
    assert res_safe["analysis_modes"] == ["fenced_python_ast"]
