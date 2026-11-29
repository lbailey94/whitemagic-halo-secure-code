#!/usr/bin/env python3
"""HALO Optimization Target #4 — Fused Softcapped Chunked Cross-Entropy Triton Kernel (Apache-2.0).

Closes the open `FLCE` (Fused Linear Cross-Entropy) gap documented in `whitecircle/halo`:
  - `agent-docs/models/gemma4.md`: "The fused loss is forced off for `Gemma4ForConditionalGeneration`
    checkpoints, whose own head runs" (leaving `[B*S, 262144]` FP32 logits materialized in HBM).
  - `agent-docs/optimization/liger-kernels.md`: "One fused head for the roster ... refuses the shapes
    it cannot reproduce: a softcap or a vocabulary cut" (affecting BOTH `Gemma 4` `V=262,144,
    softcap=30.0` AND `Inkling 2` `V=131,072 -> unpadded_vocab_size, softcap=30.0`).

This module provides:
  1. Exact NumPy FP64 forward & analytic backward reference (`softcapped_ce_fwd_bwd_numpy`) for
     CPU unit verification against central finite differences.
  2. In-place row-streaming Triton kernel (`_softcap_ce_fwd_bwd_inplace_kernel`) computing
     exact FP32 online log-sum-exp, NLL loss, and analytic softcap Jacobian
     `dL/dz = scale * (softmax(c * tanh(z / c)) - 1_y) * (1 - tanh^2(z / c))`
     directly inside one chunk buffer `[chunk_size, V_eff]` with zero `[N, V]` FP32 logit or
     gradient tensor materialization.
  3. Drop-in `FusedSoftcappedChunkedCE` `torch.autograd.Function` supporting both
     `final_logit_softcapping` and optional `unpadded_vocab_size` truncation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


def softcapped_ce_fwd_bwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    labels: np.ndarray,
    softcap: float = 30.0,
    ignore_index: int = -100,
    unpadded_vocab_size: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact FP64 reference forward + analytic backward for CPU finite-difference verification."""
    h = np.asarray(hidden, dtype=np.float64)
    w_full = np.asarray(weight, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    v_full = w_full.shape[0]
    v_eff = int(unpadded_vocab_size) if unpadded_vocab_size is not None else v_full
    w = w_full[:v_eff]

    z = h @ w.T  # [N, V_eff]
    if softcap is not None and softcap > 0.0:
        t = np.tanh(z / softcap)
        s = softcap * t
        ds_dz = 1.0 - t * t
    else:
        s = z
        ds_dz = np.ones_like(z)

    valid = y != ignore_index
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return 0.0, np.zeros_like(h), np.zeros_like(w_full)

    s_max = np.max(s, axis=1, keepdims=True)
    ex = np.exp(s - s_max)
    sum_ex = np.sum(ex, axis=1, keepdims=True)
    lse = s_max[:, 0] + np.log(sum_ex[:, 0])
    probs = ex / sum_ex

    row_idx = np.arange(h.shape[0])
    safe_y = np.where(valid, y, 0)
    nll = np.where(valid, lse - s[row_idx, safe_y], 0.0)
    loss = float(np.sum(nll) / n_valid)

    d_s = probs.copy()
    d_s[valid, y[valid]] -= 1.0
    d_s = np.where(valid[:, None], d_s / n_valid, 0.0)
    d_z = d_s * ds_dz

    d_h = d_z @ w
    d_w_full = np.zeros_like(w_full)
    d_w_full[:v_eff] = d_z.T @ h
    return loss, d_h, d_w_full


if _TORCH_AVAILABLE and _TRITON_AVAILABLE:

    @triton.jit
    def _softcap_ce_fwd_bwd_inplace_kernel(
        Z_ptr,
        Y_ptr,
        Loss_ptr,
        stride_zr,
        V_EFF,
        softcap,
        inv_softcap,
        grad_scale,
        ignore_index,
        HAS_SOFTCAP: tl.constexpr,
        COMPUTE_BWD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        y = tl.load(Y_ptr + row)
        if y == ignore_index:
            tl.store(Loss_ptr + row, 0.0)
            if COMPUTE_BWD:
                row_ptr = Z_ptr + row * stride_zr
                v = 0
                while v < V_EFF:
                    offs = v + tl.arange(0, BLOCK_V)
                    mask = offs < V_EFF
                    tl.store(row_ptr + offs, tl.zeros([BLOCK_V], dtype=Z_ptr.dtype.element_ty), mask=mask)
                    v += BLOCK_V
            return

        row_ptr = Z_ptr + row * stride_zr
        m_i = -float("inf")
        l_i = 0.0
        target_s = 0.0

        # Pass 1: online FP32 softcap + logsumexp + target logit extraction
        v = 0
        while v < V_EFF:
            offs = v + tl.arange(0, BLOCK_V)
            mask = offs < V_EFF
            z = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                x = z * inv_softcap
                # Numerically stable tanh(x) = (exp(2x) - 1) / (exp(2x) + 1) via sigmoid(2x)
                t = 2.0 * tl.sigmoid(2.0 * x) - 1.0
                s = softcap * t
            else:
                s = z
            s_masked = tl.where(mask, s, -float("inf"))
            m_ij = tl.max(s_masked, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(s_masked - m_new), axis=0)
            m_i = m_new
            is_tgt = mask & (offs == y)
            target_s += tl.sum(tl.where(is_tgt, s, 0.0), axis=0)
            v += BLOCK_V

        lse = m_i + tl.log(l_i)
        tl.store(Loss_ptr + row, lse - target_s)

        # Pass 2: fused analytic backward written IN-PLACE into Z chunk buffer (zero extra [C, V] grad alloc!)
        if COMPUTE_BWD:
            v = 0
            while v < V_EFF:
                offs = v + tl.arange(0, BLOCK_V)
                mask = offs < V_EFF
                z = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    x = z * inv_softcap
                    t = 2.0 * tl.sigmoid(2.0 * x) - 1.0
                    s = softcap * t
                    ds_dz = 1.0 - t * t
                else:
                    s = z
                    ds_dz = 1.0
                p = tl.exp(s - lse)
                is_tgt = offs == y
                d_s = tl.where(is_tgt, p - 1.0, p)
                d_z = (d_s * ds_dz) * grad_scale
                tl.store(row_ptr + offs, d_z.to(Z_ptr.dtype.element_ty), mask=mask)
                v += BLOCK_V


    class FusedSoftcappedChunkedCE(torch.autograd.Function):
        """Chunked fused linear + logit-softcapping + cross-entropy (forward + exact backward)."""

        @staticmethod
        def forward(
            ctx,
            hidden: torch.Tensor,
            weight: torch.Tensor,
            labels: torch.Tensor,
            softcap: float = 30.0,
            ignore_index: int = -100,
            chunk_size: int = 512,
            unpadded_vocab_size: int | None = None,
        ) -> torch.Tensor:
            assert hidden.ndim == 2 and weight.ndim == 2 and labels.ndim == 1
            n_tokens, d_model = hidden.shape
            v_full = weight.shape[0]
            v_eff = int(unpadded_vocab_size) if unpadded_vocab_size is not None else v_full
            assert 0 < v_eff <= v_full

            w_eff = weight[:v_eff]
            valid_mask = labels != ignore_index
            n_valid = int(valid_mask.sum().item())
            if n_valid == 0:
                ctx.save_for_backward(torch.zeros_like(hidden), torch.zeros_like(weight))
                return hidden.new_zeros((), dtype=torch.float32)

            need_bwd = bool(hidden.requires_grad or weight.requires_grad)
            grad_scale = 1.0 / float(n_valid)
            has_softcap = softcap is not None and float(softcap) > 0.0
            sc = float(softcap) if has_softcap else 1.0
            inv_sc = 1.0 / sc

            total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
            grad_hidden = torch.empty_like(hidden) if need_bwd else None
            # Allocate final dW directly in weight.dtype and accumulate in-place via cuBLAS `addmm_`
            # (eliminates temporary [V, D] FP32 allocation and ~90 GiB of redundant HBM traffic!)
            grad_weight = torch.zeros_like(weight) if need_bwd else None
            grad_weight_eff = grad_weight[:v_eff] if need_bwd else None

            c_sz = max(1, min(int(chunk_size), n_tokens))
            # Pre-allocate ONE reusable chunk logit buffer `[c_sz, v_eff]` (never `[N, V]`!)
            z_buf = torch.empty((c_sz, v_eff), device=hidden.device, dtype=hidden.dtype)
            loss_buf = torch.empty((c_sz,), device=hidden.device, dtype=torch.float32)

            for start in range(0, n_tokens, c_sz):
                end = min(n_tokens, start + c_sz)
                cur = end - start
                h_c = hidden[start:end]
                y_c = labels[start:end].contiguous()
                z_c = z_buf[:cur]
                l_c = loss_buf[:cur]

                # Tensor-core GEMM directly into reusable chunk buffer
                torch.matmul(h_c, w_eff.t(), out=z_c)
                _softcap_ce_fwd_bwd_inplace_kernel[(cur,)](
                    z_c,
                    y_c,
                    l_c,
                    z_c.stride(0),
                    v_eff,
                    sc,
                    inv_sc,
                    grad_scale,
                    int(ignore_index),
                    HAS_SOFTCAP=has_softcap,
                    COMPUTE_BWD=need_bwd,
                    BLOCK_V=8192,
                    num_warps=8,
                )
                total_loss = total_loss + l_c.sum()

                if need_bwd:
                    # z_c now holds exact dL/dz in-place!
                    torch.matmul(z_c, w_eff, out=grad_hidden[start:end])
                    grad_weight_eff.addmm_(z_c.t(), h_c)

            loss_out = total_loss * grad_scale
            if need_bwd:
                ctx.save_for_backward(grad_hidden, grad_weight)
            else:
                ctx.save_for_backward(torch.empty(0), torch.empty(0))
            return loss_out

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            grad_h, grad_w = ctx.saved_tensors
            if grad_h.numel() == 0:
                return None, None, None, None, None, None, None
            g = grad_output.to(grad_h.dtype)
            return grad_h * g, grad_w * g, None, None, None, None, None


    def fused_softcapped_chunked_ce(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        softcap: float = 30.0,
        ignore_index: int = -100,
        chunk_size: int = 512,
        unpadded_vocab_size: int | None = None,
    ) -> torch.Tensor:
        return FusedSoftcappedChunkedCE.apply(
            hidden, weight, labels, softcap, ignore_index, chunk_size, unpadded_vocab_size
        )


def eager_softcapped_ce(
    hidden: "torch.Tensor",
    weight: "torch.Tensor",
    labels: "torch.Tensor",
    softcap: float = 30.0,
    ignore_index: int = -100,
    unpadded_vocab_size: int | None = None,
) -> "torch.Tensor":
    """Exact PyTorch eager baseline matching Gemma4ForConditionalGeneration / Inkling2 LM head."""
    w_eff = weight[:unpadded_vocab_size] if unpadded_vocab_size is not None else weight
    logits = F.linear(hidden, w_eff)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits.float(), labels, ignore_index=ignore_index)


def _bench_cuda(out_json: Path, out_md: Path) -> None:
    assert _TORCH_AVAILABLE and _TRITON_AVAILABLE and torch.cuda.is_available()
    device = torch.device("cuda")
    t0 = time.time()

    # 1. Exact FP32 & BF16 forward+backward numerical parity check (small shape for exact compare)
    parity: dict[str, Any] = {}
    for dtype_name, dtype, tol_loss, tol_grad in (("fp32", torch.float32, 1e-4, 1e-4), ("bf16", torch.bfloat16, 2e-2, 2e-2)):
        torch.manual_seed(0)
        h_ref = (torch.randn((256, 512), device=device, dtype=dtype) * 0.5).requires_grad_(True)
        w_ref = (torch.randn((8192, 512), device=device, dtype=dtype) * 0.08).requires_grad_(True)
        y = torch.randint(0, 8000, (256,), device=device, dtype=torch.long)
        y[::17] = -100

        h_tri = h_ref.detach().clone().requires_grad_(True)
        w_tri = w_ref.detach().clone().requires_grad_(True)

        l_ref = eager_softcapped_ce(h_ref, w_ref, y, softcap=30.0, unpadded_vocab_size=8000)
        l_ref.backward()

        l_tri = fused_softcapped_chunked_ce(h_tri, w_tri, y, softcap=30.0, chunk_size=64, unpadded_vocab_size=8000)
        l_tri.backward()

        loss_diff = float((l_tri - l_ref).abs().item())
        dh_diff = float((h_tri.grad.float() - h_ref.grad.float()).abs().max().item())
        dw_diff = float((w_tri.grad.float() - w_ref.grad.float()).abs().max().item())
        # Verify truncated tail rows [8000:8192] have exact zero grad
        tail_max = float(w_tri.grad[8000:].abs().max().item())
        parity[dtype_name] = {
            "loss_ref": round(float(l_ref.item()), 6),
            "loss_fused": round(float(l_tri.item()), 6),
            "loss_abs_diff": round(loss_diff, 6),
            "dhidden_max_diff": round(dh_diff, 6),
            "dweight_max_diff": round(dw_diff, 6),
            "padded_tail_grad_max": tail_max,
            "passed": bool(loss_diff <= tol_loss and dh_diff <= tol_grad and dw_diff <= tol_grad and tail_max == 0.0),
        }

    # 2. Live L4 VRAM + Fwd+Bwd Latency sweep across Gemma 4 (262k vocab) and Inkling 2 (131k -> 128k unpadded)
    configs = [
        ("Gemma-4-26B-A4B (V=262144, D=2816, softcap=30)", 262144, 262144, 2816, [1024, 2048, 4096, 8192], 1024),
        ("Inkling-2 (V=131072->128256, D=2048, softcap=30)", 131072, 128256, 2048, [1024, 2048, 4096, 8192], 1024),
    ]
    results: list[dict[str, Any]] = []
    for label, v_full, v_eff, d_model, n_list, chunk_sz in configs:
        rows: list[dict[str, Any]] = []
        w_base = (torch.randn((v_full, d_model), device=device, dtype=torch.bfloat16) * 0.02)
        for n_tok in n_list:
            h_base = (torch.randn((n_tok, d_model), device=device, dtype=torch.bfloat16) * 0.5)
            y = torch.randint(0, v_eff, (n_tok,), device=device, dtype=torch.long)
            y[::31] = -100

            # Measure Eager PyTorch (catches OOM cleanly!)
            eager_oom = False
            eager_ms = None
            eager_peak_mib = None
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                base_mem = torch.cuda.memory_allocated(device)
                for _ in range(2):
                    h = h_base.detach().clone().requires_grad_(True)
                    w = w_base.detach().clone().requires_grad_(True)
                    loss = eager_softcapped_ce(h, w, y, softcap=30.0, unpadded_vocab_size=v_eff)
                    loss.backward()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                base_mem = torch.cuda.memory_allocated(device)
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                iters = 5
                ev0.record()
                for _ in range(iters):
                    h = h_base.detach().clone().requires_grad_(True)
                    w = w_base.detach().clone().requires_grad_(True)
                    loss = eager_softcapped_ce(h, w, y, softcap=30.0, unpadded_vocab_size=v_eff)
                    loss.backward()
                ev1.record()
                torch.cuda.synchronize()
                eager_ms = round(float(ev0.elapsed_time(ev1)) / iters, 2)
                eager_peak_mib = round((torch.cuda.max_memory_allocated(device) - base_mem) / (1024 ** 2), 1)
            except torch.cuda.OutOfMemoryError:
                eager_oom = True
                torch.cuda.empty_cache()

            # Measure Fused Triton Softcapped Chunked CE
            torch.cuda.empty_cache()
            for _ in range(2):
                h = h_base.detach().clone().requires_grad_(True)
                w = w_base.detach().clone().requires_grad_(True)
                loss = fused_softcapped_chunked_ce(h, w, y, softcap=30.0, chunk_size=chunk_sz, unpadded_vocab_size=v_eff)
                loss.backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            base_mem2 = torch.cuda.memory_allocated(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            iters = 5
            ev0.record()
            for _ in range(iters):
                h = h_base.detach().clone().requires_grad_(True)
                w = w_base.detach().clone().requires_grad_(True)
                loss = fused_softcapped_chunked_ce(h, w, y, softcap=30.0, chunk_size=chunk_sz, unpadded_vocab_size=v_eff)
                loss.backward()
            ev1.record()
            torch.cuda.synchronize()
            fused_ms = round(float(ev0.elapsed_time(ev1)) / iters, 2)
            fused_peak_mib = round((torch.cuda.max_memory_allocated(device) - base_mem2) / (1024 ** 2), 1)

            vram_saved_pct = (
                round(100.0 * (1.0 - fused_peak_mib / eager_peak_mib), 1)
                if (eager_peak_mib and eager_peak_mib > 0)
                else None
            )
            speedup = round(eager_ms / max(fused_ms, 1e-6), 2) if eager_ms is not None else None
            rows.append({
                "tokens": n_tok,
                "chunk_size": chunk_sz,
                "eager_oom": eager_oom,
                "eager_ms": eager_ms,
                "fused_ms": fused_ms,
                "speedup": speedup,
                "eager_peak_extra_mib": eager_peak_mib,
                "fused_peak_extra_mib": fused_peak_mib,
                "vram_saved_pct": vram_saved_pct,
            })
            del h_base, y
            torch.cuda.empty_cache()
        del w_base
        torch.cuda.empty_cache()
        results.append({"name": label, "v_full": v_full, "v_eff": v_eff, "d_model": d_model, "rows": rows})

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": getattr(triton, "__version__", "unknown"),
        "elapsed_sec": round(time.time() - t0, 2),
        "parity": parity,
        "benchmarks": results,
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        "# HALO Optimization Target #4 — Fused Triton Softcapped Chunked Cross-Entropy (`Gemma 4` + `Inkling 2`, Live CUDA)",
        "",
        f"- **GPU:** `{report['gpu']}` · **PyTorch:** `{report['torch']}` · **Triton:** `{report['triton']}` · **Elapsed:** `{report['elapsed_sec']}s`",
        f"- **FP32 Parity:** `loss_diff={parity['fp32']['loss_abs_diff']}`, `dH_max={parity['fp32']['dhidden_max_diff']}`, `dW_max={parity['fp32']['dweight_max_diff']}`, `passed={parity['fp32']['passed']}`",
        f"- **BF16 Parity:** `loss_diff={parity['bf16']['loss_abs_diff']}`, `dH_max={parity['bf16']['dhidden_max_diff']}`, `dW_max={parity['bf16']['dweight_max_diff']}`, `passed={parity['bf16']['passed']}`",
        "",
    ]
    for b in results:
        md.append(f"## {b['name']}")
        md.append("| Tokens `N` | Chunk `C` | Eager F+B (ms) | **Fused Triton F+B (ms)** | Speedup | Eager Peak Extra VRAM | **Fused Peak Extra VRAM** | VRAM Saved |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in b["rows"]:
            em = "**OOM**" if r["eager_oom"] else f"`{r['eager_ms']}`"
            ev = "**OOM**" if r["eager_oom"] else f"`{r['eager_peak_extra_mib']} MiB`"
            sp = "Unlocked" if r["eager_oom"] else f"**`{r['speedup']}x`**"
            sv = "**OOM -> Fits**" if r["eager_oom"] else f"**`-{r['vram_saved_pct']}%`**"
            md.append(
                f"| `{r['tokens']}` | `{r['chunk_size']}` | {em} | **`{r['fused_ms']}`** | {sp} | {ev} | **`{r['fused_peak_extra_mib']} MiB`** | {sv} |"
            )
        md.append("")
    md_text = "\n".join(md)
    out_md.write_text(md_text + "\n", encoding="utf-8")
    print(md_text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--cpu-check", action="store_true")
    args = ap.parse_args()
    if args.cpu_check or not args.out_json:
        # Exact CPU FP64 central finite-difference verification of analytic softcap CE backward!
        rng = np.random.default_rng(0)
        h = rng.standard_normal((6, 8)) * 0.5
        w = rng.standard_normal((16, 8)) * 0.4
        y = np.array([1, 5, -100, 11, 0, 12], dtype=np.int64)
        loss, dh, dw = softcapped_ce_fwd_bwd_numpy(h, w, y, softcap=30.0, unpadded_vocab_size=13)
        eps = 1e-6
        dh_fd = np.zeros_like(h)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                hp = h.copy(); hp[i, j] += eps
                hm = h.copy(); hm[i, j] -= eps
                lp, _, _ = softcapped_ce_fwd_bwd_numpy(hp, w, y, softcap=30.0, unpadded_vocab_size=13)
                lm, _, _ = softcapped_ce_fwd_bwd_numpy(hm, w, y, softcap=30.0, unpadded_vocab_size=13)
                dh_fd[i, j] = (lp - lm) / (2 * eps)
        dw_fd = np.zeros_like(w)
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                wp = w.copy(); wp[i, j] += eps
                wm = w.copy(); wm[i, j] -= eps
                lp, _, _ = softcapped_ce_fwd_bwd_numpy(h, wp, y, softcap=30.0, unpadded_vocab_size=13)
                lm, _, _ = softcapped_ce_fwd_bwd_numpy(h, wm, y, softcap=30.0, unpadded_vocab_size=13)
                dw_fd[i, j] = (lp - lm) / (2 * eps)
        dh_err = float(np.max(np.abs(dh - dh_fd)))
        dw_err = float(np.max(np.abs(dw - dw_fd)))
        assert dh_err < 1e-8 and dw_err < 1e-8 and float(np.max(np.abs(dw[13:]))) == 0.0, (dh_err, dw_err)
        print(json.dumps({"ok": True, "loss": round(loss, 6), "dh_fd_err": dh_err, "dw_fd_err": dw_err}, indent=2))
        return 0
    _bench_cuda(Path(args.out_json), Path(args.out_md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
