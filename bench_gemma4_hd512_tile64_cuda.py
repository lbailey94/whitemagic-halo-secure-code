#!/usr/bin/env python3
"""Live CUDA Benchmark — Tile Size Ladder for `global_head_dim=512` Attention (Gemma 4 26B-A4B).

Tests shared-memory tile sizing against `whitecircle/halo`'s documented Gemma 4
`global_head_dim=512` global-attention bottleneck (`agent-docs/models/gemma4.md` L86-93):
  - Gemma 4 26B-A4B full-attention layers have `head_dim = 512`, `Hq = 16`, `Hkv = 2` (GQA 8x).
  - Standard `128x128` tiles overflow shared memory on all GPUs.
  - `64x64` (`@YuvrajInfer`) fits H100 SM90 (228 KB SMEM) but STILL exceeds SM89 Ada/L4 (100 KB SMEM).
  - Sweeps mem-efficient SDPA vs FlexAttention across `default`, `64x64 (s1)`, `32x32 (s1)`,
    `32x16 (s1)`, `16x32 (s1)`, and `16x16 (s1)` for `S = [1024, 2048, 4096, 8192]` to find the
    exact fastest legal tile on the host GPU architecture and verify numerical parity.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def _time_cuda(fn: Any, warmup: int = 4, iters: int = 16) -> tuple[float | None, float | None, str | None]:
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ms = round(s.elapsed_time(e) / float(iters), 4)
        mb = round(max(0.0, (torch.cuda.max_memory_allocated() - base) / (1024.0 * 1024.0)), 1)
        return ms, mb, None
    except Exception as exc:
        torch.cuda.empty_cache()
        first_line = str(exc).splitlines()[0] if str(exc) else ""
        return None, None, f"{type(exc).__name__}: {first_line[:160]}"


def run_benchmark(seq_lens: tuple[int, ...] = (1024, 2048, 4096, 8192)) -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required"
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    sm_cap = f"sm_{props.major}{props.minor}"
    smem_kb = round(props.shared_memory_per_block_optin / 1024.0, 1)

    B, Hq, Hkv, D = 1, 16, 2, 512
    rep = Hq // Hkv

    tile_configs: list[tuple[str, dict[str, int] | None]] = [
        ("flex_default", None),
        ("flex_64x64_s1", {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1}),
        ("flex_32x32_s1", {"BLOCK_M": 32, "BLOCK_N": 32, "num_stages": 1}),
        ("flex_32x16_s1", {"BLOCK_M": 32, "BLOCK_N": 16, "num_stages": 1}),
        ("flex_16x32_s1", {"BLOCK_M": 16, "BLOCK_N": 32, "num_stages": 1}),
        ("flex_16x16_s1", {"BLOCK_M": 16, "BLOCK_N": 16, "num_stages": 1}),
    ]

    # Compile one fresh flex wrapper per tile config so torch.compile caches cleanly per option set
    compiled_by_cfg = {name: torch.compile(flex_attention, dynamic=True) for name, _ in tile_configs}

    # Probe which configs fit SMEM at S=1024 first (skip failing configs at longer S to save compile time)
    viable_cfgs: dict[str, bool] = {name: True for name, _ in tile_configs}

    rows: list[dict[str, Any]] = []
    for S in seq_lens:
        torch.manual_seed(20261126 + S)
        q = torch.randn((B, Hq, S, D), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((B, Hkv, S, D), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((B, Hkv, S, D), device="cuda", dtype=torch.bfloat16)

        def _sdpa_mem_eff() -> torch.Tensor:
            k_rep = k.repeat_interleave(rep, dim=1)
            v_rep = v.repeat_interleave(rep, dim=1)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)

        def causal_mask(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        bmask = create_block_mask(causal_mask, B=None, H=None, Q_LEN=S, KV_LEN=S, device="cuda")

        row: dict[str, Any] = {"seq_len": S, "tiles": {}}
        with torch.no_grad():
            ref_out = _sdpa_mem_eff()
            sdpa_ms, sdpa_mb, sdpa_err = _time_cuda(_sdpa_mem_eff)
            row["sdpa_ms"] = sdpa_ms
            row["sdpa_mb"] = sdpa_mb
            row["sdpa_err"] = sdpa_err

            best_tile: str | None = None
            best_ms: float | None = None
            for name, opts in tile_configs:
                if not viable_cfgs[name]:
                    row["tiles"][name] = {"ms": None, "mb": None, "err": "skipped (SMEM OOM at S=1024)", "parity": None}
                    continue
                fn_c = compiled_by_cfg[name]
                if opts is None:
                    call = lambda _f=fn_c: _f(q, k, v, block_mask=bmask, enable_gqa=True)
                else:
                    call = lambda _f=fn_c, _o=opts: _f(q, k, v, block_mask=bmask, enable_gqa=True, kernel_options=_o)
                ms, mb, err = _time_cuda(call)
                parity = None
                if err is None:
                    out = call()
                    parity = round(float((ref_out.float() - out.float()).abs().max().item()), 6)
                    if best_ms is None or (ms is not None and ms < best_ms):
                        best_ms = ms
                        best_tile = name
                else:
                    viable_cfgs[name] = False
                row["tiles"][name] = {"ms": ms, "mb": mb, "err": err, "parity": parity}

            row["best_flex_tile"] = best_tile
            row["best_flex_ms"] = best_ms
            row["best_vs_sdpa_speedup_x"] = round(sdpa_ms / best_ms, 2) if (sdpa_ms and best_ms) else None

        rows.append(row)
        del q, k, v, bmask, ref_out
        torch.cuda.empty_cache()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "sm": sm_cap,
        "smem_per_block_kb": smem_kb,
        "torch_version": torch.__version__,
        "geometry": {"B": B, "Hq": Hq, "Hkv": Hkv, "head_dim": D},
        "benchmarks": rows,
    }


def render_markdown(rep: dict[str, Any]) -> str:
    g = rep["geometry"]
    lines = [
        f"# Live CUDA Benchmark — Gemma 4 `global_head_dim={g['head_dim']}` SMEM Tile Ladder (`{rep['gpu']}` / `{rep['sm']}`)",
        "",
        f"- **Hardware:** `{rep['gpu']}` (`{rep['sm']}`, max opt-in SMEM `{rep['smem_per_block_kb']} KB`) · PyTorch `{rep['torch_version']}`",
        f"- **Geometry:** `B={g['B']}`, `Hq={g['Hq']}`, `Hkv={g['Hkv']}` (GQA `8x`), `head_dim={g['head_dim']}`, causal BF16",
        "",
        "| Seq Len | Mem-Eff SDPA | `default` | `64x64 s1` | `32x32 s1` | `32x16 s1` | `16x32 s1` | `16x16 s1` | Best Flex vs SDPA | Best Parity |",
        "| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    cols = ["flex_default", "flex_64x64_s1", "flex_32x32_s1", "flex_32x16_s1", "flex_16x32_s1", "flex_16x16_s1"]
    for r in rep["benchmarks"]:
        def _cell(c: str) -> str:
            t = r["tiles"][c]
            return f"`{t['ms']:.3f}ms`" if t["ms"] is not None else "OOM"

        spd = f"**`{r['best_vs_sdpa_speedup_x']:.2f}x`** (`{r['best_flex_tile']}`)" if r["best_vs_sdpa_speedup_x"] else "n/a"
        par = (
            f"`{r['tiles'][r['best_flex_tile']]['parity']}`"
            if r["best_flex_tile"] and r["tiles"][r["best_flex_tile"]]["parity"] is not None
            else "n/a"
        )
        sdpa_s = f"`{r['sdpa_ms']:.3f}ms`" if r["sdpa_ms"] is not None else "FAIL"
        lines.append(
            f"| `{r['seq_len']}` | {sdpa_s} | " + " | ".join(_cell(c) for c in cols) + f" | {spd} | {par} |"
        )
    lines.append("")
    lines.append("### Failure Diagnostics (at S=1024)")
    for c in cols:
        err = rep["benchmarks"][0]["tiles"][c]["err"]
        if err:
            lines.append(f"- `{c}`: `{err}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()
    rep = run_benchmark()
    Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(rep)
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
