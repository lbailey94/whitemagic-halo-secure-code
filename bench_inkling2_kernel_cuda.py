#!/usr/bin/env python3
"""Live CUDA GPU parity & speedup benchmark for `FusedInkling2SoftcappedSwiGLU` vs eager PyTorch.

Measures Inkling-2-Small's exact expert FFN width (`M = 2304`, `gate_softcap = 4.0`, `up_softcap = 25.0`)
across routed token counts `N = [256, 2048, 8192, 32768]` in BF16 (plus FP32 parity check):
  - Forward + Backward (`dgate`, `dup`) max abs diff vs eager reference
  - CUDA-event wall-clock ms (forward-only and forward+backward) & speedup multiplier
  - Peak CUDA memory delta (MiB) eliminating eager intermediate FP32/BF16 tensors
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from inkling2_softcapped_swiglu_kernel import (
    DEFAULT_GATE_SOFTCAP,
    DEFAULT_UP_SOFTCAP,
    FusedInkling2SoftcappedSwiGLU,
)


def eager_inkling2_softcapped_swiglu(
    gate_up: torch.Tensor,
    gate_softcap: float = DEFAULT_GATE_SOFTCAP,
    up_softcap: float = DEFAULT_UP_SOFTCAP,
) -> torch.Tensor:
    """Exact eager reference matching `Inkling2SoftcappedSwiGLU` (FP32 softcap & product)."""
    orig_dtype = gate_up.dtype
    half = gate_up.shape[-1] // 2
    gate = gate_up[..., :half].float()
    up = gate_up[..., half:].float()
    gate = gate_softcap * torch.tanh(gate / gate_softcap)
    up = up_softcap * torch.tanh(up / up_softcap)
    return (F.silu(gate) * up).to(orig_dtype)


def _time_cuda_fn(fn: Any, warmup: int = 10, iters: int = 40) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        fn()
    end_ev.record()
    torch.cuda.synchronize()

    avg_ms = start_ev.elapsed_time(end_ev) / float(iters)
    peak_delta_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0))
    return round(avg_ms, 4), round(peak_delta_mb, 2)


def verify_parity(width: int = 2304, n_rows: int = 1024) -> dict[str, Any]:
    torch.manual_seed(20261126)
    out: dict[str, Any] = {}
    for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        x_base = torch.randn((n_rows, 2 * width), device="cuda", dtype=dtype) * 4.0
        dy = torch.randn((n_rows, width), device="cuda", dtype=dtype)

        x_ref = x_base.detach().clone().requires_grad_(True)
        y_ref = eager_inkling2_softcapped_swiglu(x_ref)
        y_ref.backward(dy)

        x_tri = x_base.detach().clone().requires_grad_(True)
        y_tri = FusedInkling2SoftcappedSwiGLU.apply(x_tri, DEFAULT_GATE_SOFTCAP, DEFAULT_UP_SOFTCAP)
        y_tri.backward(dy)

        fwd_diff = float((y_ref.float() - y_tri.float()).abs().max().item())
        bwd_diff = float((x_ref.grad.float() - x_tri.grad.float()).abs().max().item())
        if dtype == torch.float32:
            passed = fwd_diff < 1e-5 and bwd_diff < 1e-5
        else:
            passed = bool(
                torch.allclose(y_ref.float(), y_tri.float(), rtol=1e-2, atol=1e-2)
                and torch.allclose(x_ref.grad.float(), x_tri.grad.float(), rtol=1e-2, atol=2e-2)
            )
        out[dtype_name] = {
            "fwd_max_abs_diff": round(fwd_diff, 8),
            "bwd_max_abs_diff": round(bwd_diff, 8),
            "passed": passed,
        }
    return out


def run_benchmark(
    width: int = 2304,
    row_counts: tuple[int, ...] = (256, 2048, 8192, 32768),
) -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    parity = verify_parity(width=width)
    rows_out: list[dict[str, Any]] = []

    for n_rows in row_counts:
        x_in = torch.randn((n_rows, 2 * width), device="cuda", dtype=torch.bfloat16)
        dy = torch.randn((n_rows, width), device="cuda", dtype=torch.bfloat16)

        # Forward-only
        with torch.no_grad():
            eager_fwd_ms, eager_fwd_mb = _time_cuda_fn(lambda: eager_inkling2_softcapped_swiglu(x_in))
            triton_fwd_ms, triton_fwd_mb = _time_cuda_fn(
                lambda: FusedInkling2SoftcappedSwiGLU.apply(x_in, DEFAULT_GATE_SOFTCAP, DEFAULT_UP_SOFTCAP)
            )

        # Forward + Backward
        def _eager_fb() -> None:
            x = x_in.detach().requires_grad_(True)
            y = eager_inkling2_softcapped_swiglu(x)
            y.backward(dy)

        def _triton_fb() -> None:
            x = x_in.detach().requires_grad_(True)
            y = FusedInkling2SoftcappedSwiGLU.apply(x, DEFAULT_GATE_SOFTCAP, DEFAULT_UP_SOFTCAP)
            y.backward(dy)

        eager_fb_ms, eager_fb_mb = _time_cuda_fn(_eager_fb)
        triton_fb_ms, triton_fb_mb = _time_cuda_fn(_triton_fb)

        rows_out.append(
            {
                "n_rows": n_rows,
                "width": width,
                "eager_fwd_ms": eager_fwd_ms,
                "triton_fwd_ms": triton_fwd_ms,
                "fwd_speedup_x": round(eager_fwd_ms / max(1e-6, triton_fwd_ms), 2),
                "eager_fb_ms": eager_fb_ms,
                "triton_fb_ms": triton_fb_ms,
                "fb_speedup_x": round(eager_fb_ms / max(1e-6, triton_fb_ms), 2),
                "eager_fb_peak_mb": eager_fb_mb,
                "triton_fb_peak_mb": triton_fb_mb,
                "fb_mem_saved_pct": round(100.0 * (1.0 - triton_fb_mb / max(1e-6, eager_fb_mb)), 1),
            }
        )
        del x_in, dy
        torch.cuda.empty_cache()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "width": width,
        "gate_softcap": DEFAULT_GATE_SOFTCAP,
        "up_softcap": DEFAULT_UP_SOFTCAP,
        "parity": parity,
        "benchmarks": rows_out,
    }


def render_markdown(report: dict[str, Any]) -> str:
    p32 = report["parity"]["fp32"]
    p16 = report["parity"]["bf16"]
    lines = [
        f"# Live CUDA Benchmark — Fused Triton `Inkling2SoftcappedSwiGLU` (`{report['gpu']}`)",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` · **PyTorch:** `{report['torch_version']}`",
        f"- **Geometry:** Inkling-2-Small expert FFN width `M={report['width']}` (`gate_softcap={report['gate_softcap']}`, `up_softcap={report['up_softcap']}`)",
        f"- **FP32 Parity:** fwd max_diff `{p32['fwd_max_abs_diff']}` · bwd max_diff `{p32['bwd_max_abs_diff']}` (`passed={p32['passed']}`)",
        f"- **BF16 Parity:** fwd max_diff `{p16['fwd_max_abs_diff']}` · bwd max_diff `{p16['bwd_max_abs_diff']}` (`passed={p16['passed']}`)",
        "",
        "| Routed Tokens (`N`) | Eager Fwd (`ms`) | Triton Fwd (`ms`) | Fwd Speedup | Eager F+B (`ms`) | Triton F+B (`ms`) | F+B Speedup | Eager Peak (`MiB`) | Triton Peak (`MiB`) | Peak VRAM Saved |",
        "| ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ]
    for r in report["benchmarks"]:
        lines.append(
            f"| `{r['n_rows']}` | `{r['eager_fwd_ms']:.3f}` | `{r['triton_fwd_ms']:.3f}` | **`{r['fwd_speedup_x']:.2f}x`** | "
            f"`{r['eager_fb_ms']:.3f}` | `{r['triton_fb_ms']:.3f}` | **`{r['fb_speedup_x']:.2f}x`** | "
            f"`{r['eager_fb_peak_mb']:.1f}` | `{r['triton_fb_peak_mb']:.1f}` | **`{r['fb_mem_saved_pct']:.1f}%`** |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    rep = run_benchmark()
    Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    Path(args.out_md).write_text(render_markdown(rep), encoding="utf-8")
    print(render_markdown(rep))
    assert rep["parity"]["fp32"]["passed"] and rep["parity"]["bf16"]["passed"], rep["parity"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
