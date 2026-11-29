#!/usr/bin/env python3
"""Live CUDA Benchmark — `BitLinear158` Group-128 FP16 Ternary Scaling vs Per-Tensor Absmean.

Evaluates PrismML Ternary Bonsai 2.5 (`{-1, 0, +1}` + FP16 scale per 128 weights = `~1.71-1.76 bpw`)
against current `BitLinear158` single per-tensor absmean scaling (`yggdrasil_graft_colab.py:212-215`)
on realistic LLM FFN weight matrices (including heavy-tailed outlier channels observed in Gemma 4 / Qwen3).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def ternarize_per_tensor(w: torch.Tensor) -> torch.Tensor:
    scale = w.detach().abs().mean().clamp(min=1e-5)
    return torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale


def ternarize_group128(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    out_f, in_f = w.shape
    pad = (-in_f) % group_size
    w_pad = F.pad(w, (0, pad)) if pad else w
    wg = w_pad.view(out_f, -1, group_size)
    scale = wg.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-5).to(torch.float16).to(w.dtype)
    wq = torch.clamp(torch.round(wg / scale), -1.0, 1.0) * scale
    wq = wq.view(out_f, -1)
    return wq[:, :in_f] if pad else wq


def _make_realistic_llm_weight(out_f: int, in_f: int, device: torch.device, seed: int) -> torch.Tensor:
    """Gaussian backbone + 1.5% heavy-tailed outlier rows/columns (6x-12x magnitude, matching LLM FFNs)."""
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((out_f, in_f), device=device, dtype=torch.float32, generator=g) * 0.02
    # Inject channel-level outliers matching observed transformer FFN distributions
    n_out_cols = max(1, int(0.015 * in_f))
    n_out_rows = max(1, int(0.015 * out_f))
    col_scale = torch.ones((1, in_f), device=device)
    row_scale = torch.ones((out_f, 1), device=device)
    col_scale[:, :n_out_cols] = 8.0
    row_scale[:n_out_rows, :] = 6.0
    return (w * col_scale * row_scale).to(torch.bfloat16)


def run_benchmark() -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    shapes = [
        ("Huginn-3_FFN", 1536, 512),
        ("Inkling2_Expert", 2304, 4608),
        ("Gemma4_E2B_FFN", 6144, 1536),
        ("Qwen3_9B_FFN", 12288, 4096),
    ]
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for idx, (label, out_f, in_f) in enumerate(shapes):
            w = _make_realistic_llm_weight(out_f, in_f, device, seed=20261126 + idx)
            x = torch.randn((256, in_f), device=device, dtype=torch.bfloat16)

            w_pt = ternarize_per_tensor(w)
            w_g128 = ternarize_group128(w, group_size=128)

            y_fp = F.linear(x, w).float()
            y_pt = F.linear(x, w_pt).float()
            y_g128 = F.linear(x, w_g128).float()

            def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
                return round(float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item()), 5)

            def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
                return round(float((a - b).norm().item() / a.norm().clamp(min=1e-8).item()), 5)

            # Effective bits per weight: 1.585 bits ternary + 16/128 = 0.125 bits FP16 group scale = 1.710 bpw
            bpw_g128 = round(1.585 + 16.0 / 128.0, 3)
            rows.append(
                {
                    "layer": label,
                    "shape": f"{out_f}x{in_f}",
                    "per_tensor_w_cos": _cos(w.float(), w_pt.float()),
                    "group128_w_cos": _cos(w.float(), w_g128.float()),
                    "per_tensor_out_cos": _cos(y_fp, y_pt),
                    "group128_out_cos": _cos(y_fp, y_g128),
                    "per_tensor_rel_l2": _rel_l2(y_fp, y_pt),
                    "group128_rel_l2": _rel_l2(y_fp, y_g128),
                    "err_reduction_pct": round(100.0 * (1.0 - _rel_l2(y_fp, y_g128) / max(1e-8, _rel_l2(y_fp, y_pt))), 1),
                    "bpw_per_tensor": 1.585,
                    "bpw_group128": bpw_g128,
                }
            )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "benchmarks": rows,
    }


def render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        f"# Live CUDA Quantization Fidelity — `BitLinear158` Group-128 vs Per-Tensor (`{rep['gpu']}`)",
        "",
        "- **Weight Regime:** Realistic LLM FFN matrices with `1.5%` heavy-tailed outlier rows/cols (`6x–8x` magnitude)",
        "- **Footprint:** Per-tensor `1.585 bpw` vs Group-128 FP16 scale `1.710 bpw` (`+0.125 bpw` overhead)",
        "",
        "| Layer (`Out x In`) | Per-Tensor Out Cos | Group-128 Out Cos | Per-Tensor Rel-L2 | Group-128 Rel-L2 | Output Error Cut |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rep["benchmarks"]:
        lines.append(
            f"| `{r['layer']}` (`{r['shape']}`) | `{r['per_tensor_out_cos']:.4f}` | **`{r['group128_out_cos']:.4f}`** | `{r['per_tensor_rel_l2']:.4f}` | **`{r['group128_rel_l2']:.4f}`** | **`-{r['err_reduction_pct']:.1f}%`** |"
        )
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
