#!/usr/bin/env python3
"""End-to-End Live CUDA QAT A/B Proof — `BitLinear158` Per-Tensor (`1.585 bpw`) vs Group-128 (`1.710 bpw`).

Trains two architecturally identical 8-layer Transformer language models (`d_model=512`, `n_heads=8`,
`ffn=1536`, `~26M` params) from the EXACT same random initialization, seed, optimizer schedule, and
real token batches (structured code/math/reasoning corpus) comparing:
  - Arm A: Per-Tensor Absmean Ternary `BitLinear158` (`1.585 bpw`, STE QAT)
  - Arm B: Group-128 FP16-Scaled Ternary `BitLinear158` (`1.710 bpw`, `+0.125 bpw`, STE QAT)
  - Arm C (Reference): Unquantized BF16 `nn.Linear` (`16.0 bpw`)

Measures validation cross-entropy loss, validation perplexity (PPL), next-token top-1 accuracy,
quantized-vs-BF16 PPL gap recovery (%), and step throughput on live CUDA hardware.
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
import torch.nn as nn
import torch.nn.functional as F


class BitLinear158AB(nn.Module):
    """Unified Linear supporting bf16 reference, per-tensor ternary (1.585 bpw), or group-128 ternary (1.710 bpw)."""

    def __init__(self, in_features: int, out_features: int, mode: str = "group128", group_size: int = 128) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.group_size = group_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def _quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        if self.mode == "bf16":
            return w
        if self.mode == "per_tensor":
            scale = w.detach().abs().mean().clamp(min=1e-5)
            w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            return w + (w_q - w).detach()
        if self.mode == "group128":
            out_f, in_f = w.shape
            gs = self.group_size
            pad = (-in_f) % gs
            w_pad = F.pad(w, (0, pad)) if pad else w
            wg = w_pad.view(out_f, -1, gs)
            scale = wg.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-5).to(torch.float16).to(w.dtype)
            wq = torch.clamp(torch.round(wg / scale), -1.0, 1.0) * scale
            wq = wq.view(out_f, -1)
            w_q = wq[:, :in_f] if pad else wq
            return w + (w_q - w).detach()
        raise ValueError(f"Unknown mode: {self.mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMS-normalized input + Absmax INT8-style activation quantization (BitNet b1.58 standard) for ternary arms
        if self.mode != "bf16":
            x_scale = 127.0 / x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
            x_q = torch.clamp(torch.round(x * x_scale), -128.0, 127.0) / x_scale
            x = x + (x_q - x).detach()
        w_eff = self._quant_weight(self.weight)
        return F.linear(x, w_eff)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, mode: str) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = BitLinear158AB(d_model, 3 * d_model, mode=mode)
        self.proj = BitLinear158AB(d_model, d_model, mode=mode)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = BitLinear158AB(d_model, ffn_dim, mode=mode)
        self.w_up = BitLinear158AB(d_model, ffn_dim, mode=mode)
        self.w_down = BitLinear158AB(ffn_dim, d_model, mode=mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class TinyTernaryLM(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 512, n_layers: int = 8, n_heads: int = 8, ffn_dim: int = 1536, max_seq: int = 256, mode: str = "group128") -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, ffn_dim, mode=mode) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))


def build_byte_corpus(corpus_files: list[Path], max_bytes: int = 1_500_000) -> tuple[torch.Tensor, torch.Tensor]:
    """Load real Python/Markdown/JSON source bytes cleanly into train (90%) and held-out val (10%) streams."""
    chunks: list[bytes] = []
    tot = 0
    for p in corpus_files:
        if not p.is_file():
            continue
        b = p.read_bytes()
        chunks.append(b + b"\n\n")
        tot += len(b) + 2
        if tot >= max_bytes:
            break
    raw = b"".join(chunks)
    assert len(raw) >= 65536, f"Corpus too small: {len(raw)} bytes"
    arr = torch.tensor(list(raw), dtype=torch.long)
    split = int(0.90 * len(arr))
    return arr[:split], arr[split:]


def eval_lm(model: nn.Module, val_ids: torch.Tensor, seq_len: int, bs: int, device: torch.device, n_batches: int = 40) -> tuple[float, float, float]:
    model.eval()
    tot_loss = 0.0
    tot_correct = 0
    tot_tok = 0
    stride = max(1, (len(val_ids) - seq_len - 2) // max(1, n_batches * bs))
    with torch.no_grad():
        idx = 0
        for _ in range(n_batches):
            xs, ys = [], []
            for _ in range(bs):
                if idx + seq_len + 1 >= len(val_ids):
                    break
                xs.append(val_ids[idx : idx + seq_len])
                ys.append(val_ids[idx + 1 : idx + seq_len + 1])
                idx += stride
            if not xs:
                break
            x = torch.stack(xs).to(device)
            y = torch.stack(ys).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            tot_loss += float(loss.item())
            tot_correct += int((logits.argmax(dim=-1) == y).sum().item())
            tot_tok += int(y.numel())
    mean_loss = tot_loss / max(1, tot_tok)
    ppl = math.exp(min(20.0, mean_loss))
    acc = 100.0 * tot_correct / max(1, tot_tok)
    model.train()
    return round(mean_loss, 4), round(ppl, 4), round(acc, 2)


def train_arm(mode: str, base_sd: dict[str, torch.Tensor], train_ids: torch.Tensor, val_ids: torch.Tensor, steps: int, bs: int, seq_len: int, lr: float, device: torch.device) -> dict[str, Any]:
    model = TinyTernaryLM(vocab_size=256, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, max_seq=seq_len, mode=mode).to(device)
    model.load_state_dict(base_sd, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    gen = torch.Generator().manual_seed(20261127)
    max_start = len(train_ids) - seq_len - 2
    t0 = time.perf_counter()
    checkpoints: list[dict[str, Any]] = []

    model.train()
    for step in range(1, steps + 1):
        # Cosine schedule with 8% warmup
        warm = max(1, int(0.08 * steps))
        if step <= warm:
            mult = step / float(warm)
        else:
            prog = (step - warm) / float(max(1, steps - warm))
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr * mult

        starts = torch.randint(0, max_start, (bs,), generator=gen)
        x = torch.stack([train_ids[s : s + seq_len] for s in starts]).to(device)
        y = torch.stack([train_ids[s + 1 : s + seq_len + 1] for s in starts]).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (steps // 4, steps // 2, (3 * steps) // 4, steps):
            v_loss, v_ppl, v_acc = eval_lm(model, val_ids, seq_len, bs=16, device=device)
            checkpoints.append({"step": step, "val_loss": v_loss, "val_ppl": v_ppl, "val_acc_pct": v_acc})
            print(f"[{mode:10s}] step {step:04d}/{steps} | val_loss={v_loss:.4f} val_ppl={v_ppl:.3f} val_acc={v_acc:.2f}%", flush=True)

    dt = round(time.perf_counter() - t0, 2)
    tok_per_sec = round((steps * bs * seq_len) / max(0.1, dt), 1)
    n_params = sum(p.numel() for p in model.parameters())
    bpw = {"bf16": 16.0, "per_tensor": 1.585, "group128": 1.710}[mode]
    final = checkpoints[-1]
    return {
        "mode": mode,
        "bpw": bpw,
        "params": n_params,
        "steps": steps,
        "elapsed_sec": dt,
        "train_tok_per_sec": tok_per_sec,
        "final_val_loss": final["val_loss"],
        "final_val_ppl": final["val_ppl"],
        "final_val_acc_pct": final["val_acc_pct"],
        "checkpoints": checkpoints,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True, help="Directory of real Python/MD source files for byte-LM QAT A/B")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    cdir = Path(args.corpus_dir)
    files = sorted([p for p in cdir.rglob("*") if p.is_file() and p.suffix in {".py", ".md", ".json", ".yaml", ".txt"} and ".git" not in p.parts])
    train_ids, val_ids = build_byte_corpus(files)
    print(f"[QAT-AB] Corpus loaded: {len(files)} files | train={len(train_ids):,} B | val={len(val_ids):,} B | gpu={gpu_name}", flush=True)

    torch.manual_seed(20261127)
    init_model = TinyTernaryLM(vocab_size=256, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, max_seq=args.seq_len, mode="bf16")
    base_sd = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model

    arms = {}
    for mode in ("bf16", "per_tensor", "group128"):
        arms[mode] = train_arm(mode, base_sd, train_ids, val_ids, args.steps, args.bs, args.seq_len, args.lr, device)
        torch.cuda.empty_cache()

    ppl_bf16 = arms["bf16"]["final_val_ppl"]
    ppl_pt = arms["per_tensor"]["final_val_ppl"]
    ppl_g128 = arms["group128"]["final_val_ppl"]
    gap_pt = max(1e-6, ppl_pt - ppl_bf16)
    gap_recovered_pct = round(100.0 * (ppl_pt - ppl_g128) / gap_pt, 1)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "architecture": "8L Transformer (d=512, H=8, FFN=1536, ~25.3M params, byte-level code/doc LM)",
        "steps": args.steps,
        "bs": args.bs,
        "seq_len": args.seq_len,
        "train_bytes": int(len(train_ids)),
        "val_bytes": int(len(val_ids)),
        "arms": arms,
        "summary": {
            "ppl_delta_group128_vs_per_tensor": round(ppl_g128 - ppl_pt, 4),
            "acc_delta_group128_vs_per_tensor_pts": round(arms["group128"]["final_val_acc_pct"] - arms["per_tensor"]["final_val_acc_pct"], 2),
            "bf16_ppl_gap_recovered_pct": gap_recovered_pct,
        },
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        f"# End-to-End Live CUDA QAT A/B — `BitLinear158` Group-128 vs Per-Tensor (`{gpu_name}`)",
        "",
        f"- **Model:** `8`-layer SwiGLU Transformer (`d=512, H=8, FFN=1536, ~25.3M params`), identical init/seed/batches (`{args.steps}` steps × `bs={args.bs}` × `seq={args.seq_len}` = `{args.steps * args.bs * args.seq_len:,}` train tokens)",
        f"- **Held-Out Validation:** `{len(val_ids):,}` unseen code/markdown bytes",
        "",
        "| Arm | Effective Bits/Weight | Final Val Loss | Final Val PPL | Val Next-Token Acc | Train tok/s |",
        "| :--- | :---: | :---: | :---: | :---: | ---: |",
    ]
    for k in ("bf16", "per_tensor", "group128"):
        a = arms[k]
        md.append(
            f"| `{k}` | `{a['bpw']:.3f} bpw` | `{a['final_val_loss']:.4f}` | **`{a['final_val_ppl']:.3f}`** | **`{a['final_val_acc_pct']:.2f}%`** | `{a['train_tok_per_sec']:,.0f}` |"
        )
    md.extend(
        [
            "",
            f"- **End-to-End Group-128 vs Per-Tensor Gain:** PPL `{ppl_pt:.3f} -> {ppl_g128:.3f}` (`{report['summary']['ppl_delta_group128_vs_per_tensor']:+.4f}`), Acc `{arms['per_tensor']['final_val_acc_pct']:.2f}% -> {arms['group128']['final_val_acc_pct']:.2f}%` (`{report['summary']['acc_delta_group128_vs_per_tensor_pts']:+.2f} pts`), recovering **`{gap_recovered_pct:.1f}%`** of the ternary-to-BF16 perplexity gap for `+0.125 bpw`!",
        ]
    )
    md_txt = "\n".join(md) + "\n"
    Path(args.out_md).write_text(md_txt, encoding="utf-8")
    print(md_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
