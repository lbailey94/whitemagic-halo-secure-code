#!/usr/bin/env python3
"""CPU mathematical & gradient verification for `inkling2_softcapped_swiglu_kernel.py`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from inkling2_softcapped_swiglu_kernel import (
    DEFAULT_GATE_SOFTCAP,
    DEFAULT_UP_SOFTCAP,
    _glu_launch_meta,
    softcapped_swiglu_bwd_numpy,
    softcapped_swiglu_fwd_numpy,
    softcapped_swiglu_packed_numpy,
)


def test_forward_saturation_tails_and_packed_equivalence() -> None:
    probe = np.array([-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0], dtype=np.float64)
    gate = np.tile(probe, (4, 1))
    up = np.tile(probe[::-1], (4, 1))
    out_split = softcapped_swiglu_fwd_numpy(gate, up, DEFAULT_GATE_SOFTCAP, DEFAULT_UP_SOFTCAP)
    out_packed = softcapped_swiglu_packed_numpy(np.concatenate([gate, up], axis=-1), DEFAULT_GATE_SOFTCAP, DEFAULT_UP_SOFTCAP)
    assert np.array_equal(out_split, out_packed)
    assert np.all(np.isfinite(out_split))
    # At gate=+640 -> g_cap -> 4.0, at up=+640 -> u_cap -> 25.0 (tanh(25.6) == 1.0 in fp64)
    extreme = softcapped_swiglu_fwd_numpy(np.array([640.0]), np.array([640.0]), 4.0, 25.0)[0]
    expected_extreme = (4.0 / (1.0 + np.exp(-4.0))) * 25.0
    assert abs(extreme - expected_extreme) < 1e-10


def test_analytic_backward_matches_fp64_central_finite_differences() -> None:
    rng = np.random.default_rng(20261126)
    gate = rng.normal(0.0, 3.0, size=(16, 32))
    up = rng.normal(0.0, 12.0, size=(16, 32))
    dout = rng.normal(0.0, 1.0, size=(16, 32))

    dgate, dup = softcapped_swiglu_bwd_numpy(dout, gate, up, DEFAULT_GATE_SOFTCAP, DEFAULT_UP_SOFTCAP)

    eps = 1e-6
    num_dgate = np.zeros_like(gate)
    num_dup = np.zeros_like(up)
    for i in range(gate.shape[0]):
        for j in range(gate.shape[1]):
            gp = gate.copy()
            gm = gate.copy()
            gp[i, j] += eps
            gm[i, j] -= eps
            lp = np.sum(dout * softcapped_swiglu_fwd_numpy(gp, up))
            lm = np.sum(dout * softcapped_swiglu_fwd_numpy(gm, up))
            num_dgate[i, j] = (lp - lm) / (2.0 * eps)

            up_p = up.copy()
            up_m = up.copy()
            up_p[i, j] += eps
            up_m[i, j] -= eps
            lp = np.sum(dout * softcapped_swiglu_fwd_numpy(gate, up_p))
            lm = np.sum(dout * softcapped_swiglu_fwd_numpy(gate, up_m))
            num_dup[i, j] = (lp - lm) / (2.0 * eps)

    max_err_g = float(np.max(np.abs(dgate - num_dgate)))
    max_err_u = float(np.max(np.abs(dup - num_dup)))
    assert max_err_g < 1e-7, f"dgate finite-diff mismatch: {max_err_g}"
    assert max_err_u < 1e-7, f"dup finite-diff mismatch: {max_err_u}"


def test_launch_grid_geometry_and_zero_hardcoded_paths() -> None:
    grid_small, meta_small = _glu_launch_meta(n_rows=1024, width=1024)
    assert meta_small == {"BLOCK_M": 1024, "ROWS": 4} and grid_small == (256, 1)
    # Inkling-2-Small routed expert width is 2304
    grid_ink, meta_ink = _glu_launch_meta(n_rows=8192, width=2304)
    assert meta_ink == {"BLOCK_M": 512, "ROWS": 8} and grid_ink == (1024, 5)

    forbidden = "/" + "home/" + "lucas"
    for fname in (
        "inkling2_softcapped_swiglu_kernel.py",
        "gemma4_softcapped_chunked_ce_kernel.py",
        "bench_inkling2_dory_kv_cuda.py",
        "test_inkling2_kernel_contract.py",
    ):
        txt = (Path(__file__).resolve().parent / fname).read_text(encoding="utf-8")
        assert forbidden not in txt, f"Hardcoded home path in {fname}"


def test_softcapped_chunked_ce_analytic_backward_fp64_fd() -> None:
    """Verify exact FP64 analytic gradients of Target #4 softcapped + unpadded-vocab cross-entropy."""
    from gemma4_softcapped_chunked_ce_kernel import softcapped_ce_fwd_bwd_numpy

    rng = np.random.default_rng(20261128)
    h = rng.normal(0.0, 0.5, size=(6, 8))
    w = rng.normal(0.0, 0.4, size=(16, 8))
    y = np.array([2, 7, -100, 12, 0, 11], dtype=np.int64)
    loss, dh, dw = softcapped_ce_fwd_bwd_numpy(h, w, y, softcap=30.0, unpadded_vocab_size=13)
    assert np.isfinite(loss) and loss > 0.0
    assert float(np.max(np.abs(dw[13:]))) == 0.0

    eps = 1e-6
    dh_fd = np.zeros_like(h)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            hp = h.copy(); hp[i, j] += eps
            hm = h.copy(); hm[i, j] -= eps
            lp, _, _ = softcapped_ce_fwd_bwd_numpy(hp, w, y, softcap=30.0, unpadded_vocab_size=13)
            lm, _, _ = softcapped_ce_fwd_bwd_numpy(hm, w, y, softcap=30.0, unpadded_vocab_size=13)
            dh_fd[i, j] = (lp - lm) / (2.0 * eps)
    dw_fd = np.zeros_like(w)
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            wp = w.copy(); wp[i, j] += eps
            wm = w.copy(); wm[i, j] -= eps
            lp, _, _ = softcapped_ce_fwd_bwd_numpy(h, wp, y, softcap=30.0, unpadded_vocab_size=13)
            lm, _, _ = softcapped_ce_fwd_bwd_numpy(h, wm, y, softcap=30.0, unpadded_vocab_size=13)
            dw_fd[i, j] = (lp - lm) / (2.0 * eps)
    assert float(np.max(np.abs(dh - dh_fd))) < 1e-8
    assert float(np.max(np.abs(dw - dw_fd))) < 1e-8
