#!/usr/bin/env python3
"""Fused Triton `Inkling2SoftcappedSwiGLU` Kernel + Exact Mathematical Reference (Apache-2.0).

Targets `whitecircle/halo` (`v1.3.0rc2` / `9f32a5f`) Optimization Track:
  - `agent-docs/models/inkling2.md` (L61) explicitly notes:
    "The MLP and head stay eager: the softcapped SwiGLU has no fused kernel."
  - `EPInkling2MoELayer._adopt_expert_compute` (`halo/distributed/expert_parallel/families/inkling2.py`)
    already exposes the `_fused_glu_mul` latch matching `halo/kernels/fused_glu.py` (`GluCombine.packed`).

This module provides:
  1. Exact NumPy FP64/FP32 forward and analytic backward reference (`softcapped_swiglu_fwd_numpy`,
     `softcapped_swiglu_bwd_numpy`) so mathematical parity & gradient accuracy can be verified on CPU.
  2. Drop-in row-strided Triton forward/backward kernels (`_softcapped_swiglu_fwd_kernel`,
     `_softcapped_swiglu_bwd_kernel`) and `FusedInkling2SoftcappedSwiGLU` `torch.autograd.Function`
     reading packed `[gate | up]` in-place and returning one packed `[dgate | dup]` buffer with zero
     intermediate HBM materialization across Inkling 2's 48 MoE layers x top-8 routed experts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_GATE_SOFTCAP = 4.0
DEFAULT_UP_SOFTCAP = 25.0


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid over float32/float64 arrays."""
    x_f = np.asarray(x, dtype=np.float64)
    pos = x_f >= 0
    out = np.empty_like(x_f)
    out[pos] = 1.0 / (1.0 + np.exp(-x_f[pos]))
    exp_x = np.exp(x_f[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def softcapped_swiglu_fwd_numpy(
    gate: np.ndarray,
    up: np.ndarray,
    gate_softcap: float = DEFAULT_GATE_SOFTCAP,
    up_softcap: float = DEFAULT_UP_SOFTCAP,
) -> np.ndarray:
    """Exact reference forward matching `Inkling2SoftcappedSwiGLU`:
      g_cap = cap_g * tanh(gate / cap_g)
      u_cap = cap_u * tanh(up / cap_u)
      out   = (g_cap * sigmoid(g_cap)) * u_cap
    """
    if gate_softcap <= 0.0 or up_softcap <= 0.0:
        raise ValueError("softcaps must be strictly positive")
    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    tg = np.tanh(g / gate_softcap)
    tu = np.tanh(u / up_softcap)
    g_cap = gate_softcap * tg
    u_cap = up_softcap * tu
    sg = _sigmoid_np(g_cap)
    return (g_cap * sg) * u_cap


def softcapped_swiglu_bwd_numpy(
    dout: np.ndarray,
    gate: np.ndarray,
    up: np.ndarray,
    gate_softcap: float = DEFAULT_GATE_SOFTCAP,
    up_softcap: float = DEFAULT_UP_SOFTCAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytic gradients (dgate, dup) computed in registers without saving intermediates."""
    if gate_softcap <= 0.0 or up_softcap <= 0.0:
        raise ValueError("softcaps must be strictly positive")
    dy = np.asarray(dout, dtype=np.float64)
    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)

    tg = np.tanh(g / gate_softcap)
    tu = np.tanh(u / up_softcap)
    g_cap = gate_softcap * tg
    u_cap = up_softcap * tu
    sg = _sigmoid_np(g_cap)
    silu_g = g_cap * sg

    # d/d(g_cap) [g_cap * sigmoid(g_cap)] = sigmoid(g_cap) * (1 + g_cap * (1 - sigmoid(g_cap)))
    dsilu_dgcap = sg * (1.0 + g_cap * (1.0 - sg))
    # d/dg [cap_g * tanh(g / cap_g)] = sech^2(g / cap_g) = 1 - tanh^2(g / cap_g)
    dgcap_dg = 1.0 - tg * tg
    ducap_du = 1.0 - tu * tu

    dgate = dy * u_cap * dsilu_dgcap * dgcap_dg
    dup = dy * silu_g * ducap_du
    return dgate, dup


def softcapped_swiglu_packed_numpy(
    gate_up: np.ndarray,
    gate_softcap: float = DEFAULT_GATE_SOFTCAP,
    up_softcap: float = DEFAULT_UP_SOFTCAP,
) -> np.ndarray:
    """Packed `[..., 2*M]` convenience entrypoint mirroring `GluCombine.packed`."""
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dim for packed [gate | up], got {gate_up.shape}")
    half = gate_up.shape[-1] // 2
    return softcapped_swiglu_fwd_numpy(gate_up[..., :half], gate_up[..., half:], gate_softcap, up_softcap)


def _glu_launch_meta(n_rows: int, width: int) -> tuple[tuple[int, int], dict[str, int]]:
    """Keyed on width alone (matches `halo/kernels/fused_glu.py` `_glu_launch`) so EP warmup compiles once."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    grid = (math.ceil(n_rows / rows), math.ceil(width / block_m))
    return grid, {"BLOCK_M": block_m, "ROWS": rows}


try:
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as tl_tanh

    _TORCH_TRITON_AVAILABLE = True
except ImportError:  # CPU-only validation environments
    _TORCH_TRITON_AVAILABLE = False


if _TORCH_TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["n_rows"])
    def _softcapped_swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_out,
        inv_gate_cap,
        gate_cap,
        inv_up_cap,
        up_cap,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = (row < n_rows) & col_mask
            g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            tg = tl_tanh(g * inv_gate_cap)
            tu = tl_tanh(u * inv_up_cap)
            g_cap = gate_cap * tg
            u_cap = up_cap * tu
            out = (g_cap * tl.sigmoid(g_cap)) * u_cap
            tl.store(out_ptr + row * stride_out + cols, out, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _softcapped_swiglu_bwd_kernel(
        dout_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        n_rows,
        width,
        stride_dout,
        stride_gate,
        stride_up,
        stride_dgate,
        stride_dup,
        inv_gate_cap,
        gate_cap,
        inv_up_cap,
        up_cap,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = (row < n_rows) & col_mask
            dy = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)

            tg = tl_tanh(g * inv_gate_cap)
            tu = tl_tanh(u * inv_up_cap)
            g_cap = gate_cap * tg
            u_cap = up_cap * tu
            sg = tl.sigmoid(g_cap)
            silu_g = g_cap * sg

            dsilu_dgcap = sg * (1.0 + g_cap * (1.0 - sg))
            dgate = dy * u_cap * dsilu_dgcap * (1.0 - tg * tg)
            dup = dy * silu_g * (1.0 - tu * tu)

            tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
            tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)

    class FusedInkling2SoftcappedSwiGLU(torch.autograd.Function):
        """Packed `[N, 2*M] -> [N, M]` autograd op eliminating intermediate FP32/BF16 HBM round-trips."""

        @staticmethod
        def forward(
            ctx: Any,
            gate_up: torch.Tensor,
            gate_softcap: float = DEFAULT_GATE_SOFTCAP,
            up_softcap: float = DEFAULT_UP_SOFTCAP,
        ) -> torch.Tensor:
            assert gate_up.is_cuda and gate_up.shape[-1] % 2 == 0
            orig_shape = gate_up.shape
            width = orig_shape[-1] // 2
            flat = gate_up.reshape(-1, 2 * width)
            if not flat.is_contiguous():
                flat = flat.contiguous()
            n_rows = flat.shape[0]
            out = torch.empty((n_rows, width), device=flat.device, dtype=flat.dtype)
            if n_rows > 0:
                grid, meta = _glu_launch_meta(n_rows, width)
                _softcapped_swiglu_fwd_kernel[grid](
                    flat,
                    flat[:, width:],
                    out,
                    n_rows,
                    width,
                    flat.stride(0),
                    flat.stride(0),
                    out.stride(0),
                    1.0 / gate_softcap,
                    float(gate_softcap),
                    1.0 / up_softcap,
                    float(up_softcap),
                    **meta,
                )
            ctx.save_for_backward(flat)
            ctx.gate_softcap = float(gate_softcap)
            ctx.up_softcap = float(up_softcap)
            ctx.orig_shape = orig_shape
            return out.reshape(*orig_shape[:-1], width)

        @staticmethod
        def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor, None, None]:
            (flat,) = ctx.saved_tensors
            width = flat.shape[1] // 2
            n_rows = flat.shape[0]
            dy = dout.reshape(n_rows, width)
            if not dy.is_contiguous():
                dy = dy.contiguous()
            dgate_up = torch.empty_like(flat)
            if n_rows > 0:
                grid, meta = _glu_launch_meta(n_rows, width)
                _softcapped_swiglu_bwd_kernel[grid](
                    dy,
                    flat,
                    flat[:, width:],
                    dgate_up,
                    dgate_up[:, width:],
                    n_rows,
                    width,
                    dy.stride(0),
                    flat.stride(0),
                    flat.stride(0),
                    dgate_up.stride(0),
                    dgate_up.stride(0),
                    1.0 / ctx.gate_softcap,
                    ctx.gate_softcap,
                    1.0 / ctx.up_softcap,
                    ctx.up_softcap,
                    **meta,
                )
            return dgate_up.reshape(ctx.orig_shape), None, None
