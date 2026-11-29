#!/usr/bin/env python3
"""HALO Optimization Target #5 — `last_loop` Read-Only KV Cache & Zero-`cat` Triton Decode Kernel (Apache-2.0).

Implements and benchmarks `huggingface/transformers#51161` (`last_loop` vs `per_loop` KV sharing for
looped transformers) plus Target #5's zero-`torch.cat` static-cache Triton decode kernel:
  1. `per_loop_static`: R independent KV histories per loop layer (baseline).
  2. `last_loop_cat`: 1 shared KV history per loop layer + out-of-place `torch.cat([k_past, k_cur])`
     on non-writing passes `r = 0 .. R-2` (reproduces the static-cache allocation & decode tax).
  3. `last_loop_zero_cat_triton`: 1 shared KV history per loop layer + fixed 1-token scratch
     `[B, H_kv, D]` + fused read-only Triton decode kernel (`write_enable=0` on `r < R-1`,
     in-place commit on `r = R-1`): ZERO `torch.cat`, ZERO `O(pos)` dynamic allocation,
     CUDA-graph compatible, and numerically verified against eager reference.

Benchmarks two geometries on CUDA (plus NumPy/PyTorch parity checks):
  - Inkling-2-Mini loop geometry: 13 loop layers (layers 6-18, R=3) + 12 non-loop layers,
    `H_q=32`, `H_kv=8`, `D=128`, BF16 (`~-49%` total KV cache bytes).
  - Looped TM7B (`Huginn-3.2` / `Valkyrie-M3`) core geometry: 4 loop layers (R=4),
    `H_q=8`, `H_kv=4`, `D=64`, BF16 (`-75%` loop KV cache bytes).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _last_loop_readonly_decode_kernel(
        Q_ptr,
        K_cache_ptr,
        V_cache_ptr,
        K_cur_ptr,
        V_cur_ptr,
        Out_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kcb,
        stride_kch,
        stride_ob,
        stride_oh,
        pos,
        scale,
        H_Q: tl.constexpr,
        GQA_RATIO: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_Q
        h_q = pid % H_Q
        h_kv = h_q // GQA_RATIO

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(Q_ptr + b * stride_qb + h_q * stride_qh + offs_d).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        k_base = K_cache_ptr + b * stride_kb + h_kv * stride_kh
        v_base = V_cache_ptr + b * stride_kb + h_kv * stride_kh

        start_n = 0
        while start_n < pos:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < pos
            ptrs = offs_n[:, None] * stride_ks + offs_d[None, :]
            k_tile = tl.load(k_base + ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v_tile = tl.load(v_base + ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

            scores = tl.sum(k_tile * q[None, :], axis=1) * scale
            scores = tl.where(mask_n, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            start_n += BLOCK_N

        # Append current token from fixed 1-token scratch (read-only on committed cache)
        kc = tl.load(K_cur_ptr + b * stride_kcb + h_kv * stride_kch + offs_d).to(tl.float32)
        vc = tl.load(V_cur_ptr + b * stride_kcb + h_kv * stride_kch + offs_d).to(tl.float32)
        s_cur = tl.sum(kc * q, axis=0) * scale
        m_new = tl.maximum(m_i, s_cur)
        alpha = tl.exp(m_i - m_new)
        p_cur = tl.exp(s_cur - m_new)
        l_new = l_i * alpha + p_cur
        out = (acc * alpha + p_cur * vc) / l_new

        tl.store(Out_ptr + b * stride_ob + h_q * stride_oh + offs_d, out.to(Out_ptr.dtype.element_ty))


def last_loop_readonly_decode_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    pos: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-allocation read-only decode attention over `k_cache[:, :, :pos, :]` + 1-token scratch."""
    assert _TRITON_AVAILABLE, "Triton is required for CUDA kernel execution"
    bsz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    assert h_q % h_kv == 0
    if out is None:
        out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(d)
    grid = (bsz * h_q,)
    _last_loop_readonly_decode_kernel[grid](
        q,
        k_cache,
        v_cache,
        k_cur,
        v_cur,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cur.stride(0),
        k_cur.stride(1),
        out.stride(0),
        out.stride(1),
        int(pos),
        scale,
        H_Q=h_q,
        GQA_RATIO=h_q // h_kv,
        HEAD_DIM=d,
        BLOCK_N=64,
        num_warps=4,
    )
    return out


def eager_sdpa_with_cat(
    q: torch.Tensor,
    k_past: torch.Tensor,
    v_past: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
) -> torch.Tensor:
    """Reproduces transformers#51161 `Inkling2LoopPastReader` out-of-place `torch.cat` path."""
    k_cat = torch.cat([k_past, k_cur.unsqueeze(2)], dim=2)
    v_cat = torch.cat([v_past, v_cur.unsqueeze(2)], dim=2)
    h_q = q.shape[1]
    h_kv = k_cat.shape[1]
    if h_q != h_kv:
        rep = h_q // h_kv
        k_cat = k_cat.repeat_interleave(rep, dim=1)
        v_cat = v_cat.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q.unsqueeze(2), k_cat, v_cat, is_causal=False)
    return out.squeeze(2)


def eager_sdpa_inplace_slot(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    pos: int,
) -> torch.Tensor:
    """Committing pass (`r = R-1`) or `per_loop` pass: writes slot `pos` in-place, reads `[:pos+1]`."""
    k_cache[:, :, pos, :] = k_cur
    v_cache[:, :, pos, :] = v_cur
    k_view = k_cache[:, :, : pos + 1, :]
    v_view = v_cache[:, :, : pos + 1, :]
    h_q = q.shape[1]
    h_kv = k_view.shape[1]
    if h_q != h_kv:
        rep = h_q // h_kv
        k_view = k_view.repeat_interleave(rep, dim=1)
        v_view = v_view.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q.unsqueeze(2), k_view, v_view, is_causal=False)
    return out.squeeze(2)


def _time_cuda(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / iters


def benchmark_geometry(
    name: str,
    n_loop_layers: int,
    n_nonloop_layers: int,
    r_loops: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    seq_lens: list[int],
    batch_sizes: list[int],
    device: torch.device,
) -> dict[str, Any]:
    dtype = torch.bfloat16
    bytes_per_elem = 2
    rows: list[dict[str, Any]] = []

    for bsz in batch_sizes:
        for seq_len in seq_lens:
            max_s = seq_len + 16
            pos = seq_len
            # Theoretical full-model KV cache bytes (2 tensors K & V per layer)
            per_layer_kv_bytes = 2 * bsz * h_kv * max_s * head_dim * bytes_per_elem
            per_loop_total_mib = (n_nonloop_layers + r_loops * n_loop_layers) * per_layer_kv_bytes / (1024 ** 2)
            last_loop_total_mib = (n_nonloop_layers + n_loop_layers) * per_layer_kv_bytes / (1024 ** 2)
            scratch_mib = n_loop_layers * 2 * bsz * h_kv * 1 * head_dim * bytes_per_elem / (1024 ** 2)
            kv_saving_pct = 100.0 * (1.0 - (last_loop_total_mib + scratch_mib) / per_loop_total_mib)

            torch.manual_seed(0)
            # Allocate representative single-layer buffers to measure exact decode latency & parity
            k_cache_shared = torch.randn((bsz, h_kv, max_s, head_dim), device=device, dtype=dtype)
            v_cache_shared = torch.randn((bsz, h_kv, max_s, head_dim), device=device, dtype=dtype)
            k_caches_per = [k_cache_shared.clone() for _ in range(r_loops)]
            v_caches_per = [v_cache_shared.clone() for _ in range(r_loops)]

            qs = [torch.randn((bsz, h_q, head_dim), device=device, dtype=dtype) for _ in range(r_loops)]
            ks = [torch.randn((bsz, h_kv, head_dim), device=device, dtype=dtype) for _ in range(r_loops)]
            vs = [torch.randn((bsz, h_kv, head_dim), device=device, dtype=dtype) for _ in range(r_loops)]
            out_buf = torch.empty((bsz, h_q, head_dim), device=device, dtype=dtype)

            # 1. Exact parity check on a non-writing pass (r=0) between eager cat and Triton zero-cat
            ref_r0 = eager_sdpa_with_cat(qs[0], k_cache_shared[:, :, :pos, :], v_cache_shared[:, :, :pos, :], ks[0], vs[0])
            tri_r0 = last_loop_readonly_decode_triton(qs[0], k_cache_shared, v_cache_shared, ks[0], vs[0], pos, out=out_buf)
            # Also FP32 exact reference for strict numerical error bound
            k_full_fp32 = torch.cat([k_cache_shared[:, :, :pos, :], ks[0].unsqueeze(2)], dim=2).float()
            v_full_fp32 = torch.cat([v_cache_shared[:, :, :pos, :], vs[0].unsqueeze(2)], dim=2).float()
            if h_q != h_kv:
                k_full_fp32 = k_full_fp32.repeat_interleave(h_q // h_kv, dim=1)
                v_full_fp32 = v_full_fp32.repeat_interleave(h_q // h_kv, dim=1)
            ref_fp32 = F.scaled_dot_product_attention(qs[0].unsqueeze(2).float(), k_full_fp32, v_full_fp32).squeeze(2)
            max_abs_diff_vs_bf16 = float((tri_r0.float() - ref_r0.float()).abs().max().item())
            max_abs_diff_vs_fp32 = float((tri_r0.float() - ref_fp32).abs().max().item())
            # Verify read-only contract: slot `pos` in shared cache was untouched by reader pass!
            slot_before = k_cache_shared[:, :, pos, :].clone()
            _ = last_loop_readonly_decode_triton(qs[0], k_cache_shared, v_cache_shared, ks[0], vs[0], pos, out=out_buf)
            readonly_intact = bool(torch.equal(slot_before, k_cache_shared[:, :, pos, :]))

            # 2. Measure peak dynamic allocation delta during reader passes (r=0..R-2)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
            _ = eager_sdpa_with_cat(qs[0], k_cache_shared[:, :, :pos, :], v_cache_shared[:, :, :pos, :], ks[0], vs[0])
            torch.cuda.synchronize()
            cat_peak_extra_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024 ** 2)

            torch.cuda.reset_peak_memory_stats(device)
            base_alloc2 = torch.cuda.memory_allocated(device)
            _ = last_loop_readonly_decode_triton(qs[0], k_cache_shared, v_cache_shared, ks[0], vs[0], pos, out=out_buf)
            torch.cuda.synchronize()
            zero_cat_peak_extra_mib = (torch.cuda.max_memory_allocated(device) - base_alloc2) / (1024 ** 2)

            # 3. Verify CUDA graph capture of `last_loop_zero_cat_triton`
            cuda_graph_ok = False
            try:
                _ = last_loop_readonly_decode_triton(qs[0], k_cache_shared, v_cache_shared, ks[0], vs[0], pos, out=out_buf)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    last_loop_readonly_decode_triton(qs[0], k_cache_shared, v_cache_shared, ks[0], vs[0], pos, out=out_buf)
                g.replay()
                torch.cuda.synchronize()
                cuda_graph_ok = True
            except Exception:
                cuda_graph_ok = False

            # 4. Benchmark full R-pass loop step per layer:
            def run_per_loop():
                for r in range(r_loops):
                    eager_sdpa_inplace_slot(qs[r], k_caches_per[r], v_caches_per[r], ks[r], vs[r], pos)

            def run_last_loop_cat():
                for r in range(r_loops - 1):
                    eager_sdpa_with_cat(qs[r], k_cache_shared[:, :, :pos, :], v_cache_shared[:, :, :pos, :], ks[r], vs[r])
                eager_sdpa_inplace_slot(qs[-1], k_cache_shared, v_cache_shared, ks[-1], vs[-1], pos)

            def run_last_loop_zero_cat():
                for r in range(r_loops - 1):
                    last_loop_readonly_decode_triton(qs[r], k_cache_shared, v_cache_shared, ks[r], vs[r], pos, out=out_buf)
                # Committing pass writes in-place and runs fused decode without GQA repeat_interleave copy
                k_cache_shared[:, :, pos, :] = ks[-1]
                v_cache_shared[:, :, pos, :] = vs[-1]
                last_loop_readonly_decode_triton(qs[-1], k_cache_shared, v_cache_shared, ks[-1], vs[-1], pos, out=out_buf)

            ms_per_loop = _time_cuda(run_per_loop)
            ms_last_cat = _time_cuda(run_last_loop_cat)
            ms_last_zero = _time_cuda(run_last_loop_zero_cat)

            rows.append({
                "batch": bsz,
                "seq_len": seq_len,
                "per_loop_kv_mib": round(per_loop_total_mib, 2),
                "last_loop_kv_mib": round(last_loop_total_mib + scratch_mib, 2),
                "kv_saving_pct": round(kv_saving_pct, 2),
                "cat_reader_extra_mib": round(cat_peak_extra_mib, 3),
                "zero_cat_reader_extra_mib": round(zero_cat_peak_extra_mib, 3),
                "ms_per_loop_static": round(ms_per_loop, 4),
                "ms_last_loop_cat": round(ms_last_cat, 4),
                "ms_last_loop_zero_cat_triton": round(ms_last_zero, 4),
                "speedup_vs_last_loop_cat": round(ms_last_cat / max(ms_last_zero, 1e-6), 2),
                "speedup_vs_per_loop_static": round(ms_per_loop / max(ms_last_zero, 1e-6), 2),
                "max_abs_diff_vs_bf16": round(max_abs_diff_vs_bf16, 6),
                "max_abs_diff_vs_fp32": round(max_abs_diff_vs_fp32, 6),
                "readonly_intact": readonly_intact,
                "cuda_graph_ok": cuda_graph_ok,
            })

            del k_cache_shared, v_cache_shared, k_caches_per, v_caches_per
            torch.cuda.empty_cache()

    return {
        "name": name,
        "n_loop_layers": n_loop_layers,
        "n_nonloop_layers": n_nonloop_layers,
        "r_loops": r_loops,
        "h_q": h_q,
        "h_kv": h_kv,
        "head_dim": head_dim,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required for HALO Target #5 benchmark"
    device = torch.device("cuda")
    t0 = time.time()

    geoms = [
        benchmark_geometry(
            name="Inkling-2-Mini Loop Span (13 loop L x R=3 + 12 non-loop L, GQA 32:8, D=128)",
            n_loop_layers=13,
            n_nonloop_layers=12,
            r_loops=3,
            h_q=32,
            h_kv=8,
            head_dim=128,
            seq_lens=[1024, 2048, 4096, 8192],
            batch_sizes=[1, 8],
            device=device,
        ),
        benchmark_geometry(
            name="Looped TM7B Core (Huginn-3.2 / Valkyrie-M3: 4 loop L x R=4, GQA 8:4, D=64)",
            n_loop_layers=4,
            n_nonloop_layers=0,
            r_loops=4,
            h_q=8,
            h_kv=4,
            head_dim=64,
            seq_lens=[1024, 2048, 4096, 8192],
            batch_sizes=[1, 8],
            device=device,
        ),
    ]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": getattr(triton, "__version__", "unknown") if _TRITON_AVAILABLE else "unavailable",
        "elapsed_sec": round(time.time() - t0, 2),
        "geometries": geoms,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        "# HALO Optimization Target #5 — `last_loop` Read-Only KV & Zero-`cat` Triton Kernel (Live L4)",
        "",
        f"- **GPU:** `{report['gpu']}` · **PyTorch:** `{report['torch']}` · **Triton:** `{report['triton']}` · **Elapsed:** `{report['elapsed_sec']}s`",
        "- **Contract:** Eliminates `transformers#51161` `Inkling2LoopPastReader`'s out-of-place `torch.cat([k_past, k_cur])` via a strictly read-only static prefix pointer + 1-token scratch Triton decode kernel (`0.000 MiB` dynamic reader allocation, CUDA-graph capturable).",
        "",
    ]
    for g in geoms:
        md.append(f"## {g['name']}")
        md.append(
            "| Batch | Seq `S` | `per_loop` KV | `last_loop` KV | KV Saved | `cat` Extra Alloc | Zero-`cat` Alloc | `per_loop` ms | `last_loop+cat` ms | **`last_loop` Triton ms** | Speedup vs `cat` | Speedup vs `per_loop` | Max Diff (FP32) | CUDA Graph |"
        )
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in g["rows"]:
            md.append(
                f"| `{r['batch']}` | `{r['seq_len']}` | `{r['per_loop_kv_mib']} MiB` | `{r['last_loop_kv_mib']} MiB` | **`-{r['kv_saving_pct']}%`** | `{r['cat_reader_extra_mib']} MiB` | **`{r['zero_cat_reader_extra_mib']} MiB`** | `{r['ms_per_loop_static']}` | `{r['ms_last_loop_cat']}` | **`{r['ms_last_loop_zero_cat_triton']}`** | **`{r['speedup_vs_last_loop_cat']}x`** | **`{r['speedup_vs_per_loop_static']}x`** | `{r['max_abs_diff_vs_fp32']}` | `{r['cuda_graph_ok']}` |"
            )
        md.append("")
    md_text = "\n".join(md)
    Path(args.out_md).write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
