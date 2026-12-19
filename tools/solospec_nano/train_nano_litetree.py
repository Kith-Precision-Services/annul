#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""Clean-room Apache-2.0 LiteTree 2-Gram Head Trainer for Mistral 5 Nano SoloSpec (`litetree.safetensors`).

Matches `SoloSpecLiteTreeHead` in `keel/include/kps/keel/vellum_solospec.hpp` byte-for-byte:
  S_j(c | parent, h_j) = log_softmax_c(
      tau * log_q[j][c]
      + mlp_bias(log_q[j][c], depth_norm)
      + dot(w_parent @ E[parent] + b_parent + w_ctx @ h_j + b_ctx,
            w_child  @ E[c]      + b_child)
  )
where depth_norm = (d + 1) / 32.0 (kMaxBlockSize = 32), E is token embeddings (3072-d),
and h_j is the drafter's final RMSNormed hidden state at draft row d (3072-d).

Zero-init invariant (`w_child=0`, `mlp_w2=0`, `tau=1.0`) preserves exact marginal ranking at epoch 0.
"""

from __future__ import annotations

import argparse
import copy
import gc
import heapq
import json
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_nano_solospec import (
    NanoPrefixCache,
    NanoSoloSpecAdapter,
    NanoSoloSpecEngine,
    empty_device_cache,
    load_or_tokenize_jsonl,
    select_device,
)

K_MAX_BLOCK_SIZE = 32.0


class LiteTreeHeadModule(nn.Module):
    """Regularized 2-gram conditional rescorer with exact zero-init marginal invariant."""

    def __init__(
        self,
        embed_dim: int = 3072,
        hidden_dim: int = 3072,
        proj_dim: int = 128,
        mlp_hidden: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim
        self.mlp_hidden = mlp_hidden
        self.dropout = dropout

        self.tau = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.w_parent = nn.Parameter(torch.empty(proj_dim, embed_dim, dtype=torch.float32))
        self.b_parent = nn.Parameter(torch.zeros(proj_dim, dtype=torch.float32))
        self.w_child = nn.Parameter(torch.zeros(proj_dim, embed_dim, dtype=torch.float32))
        self.b_child = nn.Parameter(torch.zeros(proj_dim, dtype=torch.float32))
        self.w_ctx = nn.Parameter(torch.empty(proj_dim, hidden_dim, dtype=torch.float32))
        self.b_ctx = nn.Parameter(torch.zeros(proj_dim, dtype=torch.float32))

        self.mlp_w1 = nn.Parameter(torch.empty(mlp_hidden, 2, dtype=torch.float32))
        self.mlp_b1 = nn.Parameter(torch.zeros(mlp_hidden, dtype=torch.float32))
        self.mlp_w2 = nn.Parameter(torch.zeros(mlp_hidden, dtype=torch.float32))
        self.mlp_b2 = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        nn.init.normal_(self.w_parent, std=1e-3)
        nn.init.normal_(self.w_ctx, std=1e-3)
        nn.init.normal_(self.mlp_w1, std=0.05)

    def forward(
        self,
        e_parent: torch.Tensor,    # [N, D]
        e_cands: torch.Tensor,     # [N, K, D]
        h_ctx: torch.Tensor,       # [N, H]
        cand_log_q: torch.Tensor,  # [N, K]
        depth_norm: torch.Tensor,  # [N]
    ) -> torch.Tensor:
        u_p = F.linear(e_parent, self.w_parent, self.b_parent)
        g_j = F.linear(h_ctx, self.w_ctx, self.b_ctx)
        u_eff = u_p + g_j
        v_c = F.linear(e_cands, self.w_child, self.b_child)
        if self.training and self.dropout > 0.0:
            u_eff = F.dropout(u_eff, p=self.dropout, training=True)
            v_c = F.dropout(v_c, p=self.dropout, training=True)
        bilinear = torch.einsum("np,nkp->nk", u_eff, v_c)

        N, K = cand_log_q.shape
        feats = torch.stack([cand_log_q, depth_norm.unsqueeze(1).expand(N, K)], dim=-1)
        mlp_h = F.silu(F.linear(feats, self.mlp_w1, self.mlp_b1))
        mlp_out = torch.einsum("nkm,m->nk", mlp_h, self.mlp_w2) + self.mlp_b2

        raw_z = self.tau * cand_log_q + mlp_out + bilinear
        log_mass_topk = torch.logsumexp(cand_log_q, dim=-1, keepdim=True).clamp_max(0.0)
        return F.log_softmax(raw_z, dim=-1) + log_mass_topk

    def export_safetensors(self, path: Path) -> None:
        from safetensors.torch import save_file as safetensors_save_file

        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "tau": self.tau.detach().float().cpu().contiguous(),
            "w_parent": self.w_parent.detach().float().cpu().contiguous(),
            "b_parent": self.b_parent.detach().float().cpu().contiguous(),
            "w_child": self.w_child.detach().float().cpu().contiguous(),
            "b_child": self.b_child.detach().float().cpu().contiguous(),
            "w_ctx": self.w_ctx.detach().float().cpu().contiguous(),
            "b_ctx": self.b_ctx.detach().float().cpu().contiguous(),
            "mlp_w1": self.mlp_w1.detach().float().cpu().contiguous(),
            "mlp_b1": self.mlp_b1.detach().float().cpu().contiguous(),
            "mlp_w2": self.mlp_w2.detach().float().cpu().contiguous(),
            "mlp_b2": self.mlp_b2.detach().float().cpu().contiguous(),
        }
        safetensors_save_file(state, str(path))


@dataclass
class LiteTreeExample:
    parent_tok: int
    cand_toks: list[int]
    cand_log_q: list[float]
    h_ctx: torch.Tensor  # [D] float16 on CPU
    depth: int
    target_idx: int


@torch.no_grad()
def build_litetree_plan(
    pending_tok: int,
    q_logits: torch.Tensor,
    h_norm: torch.Tensor,
    embed_w: torch.Tensor,
    head: Optional[LiteTreeHeadModule],
    verify_nodes: int = 8,
    top_k: int = 20,
) -> tuple[list[int], list[int], list[int], torch.Tensor]:
    B = q_logits.shape[0]
    dev = q_logits.device
    step_cands: list[tuple[torch.Tensor, torch.Tensor]] = []
    for d in range(B - 1):
        lp = F.log_softmax(q_logits[d].float(), dim=-1)
        kv = min(top_k, lp.shape[-1])
        vals, ids = torch.topk(lp, k=kv)
        step_cands.append((ids, vals))

    tokens = [pending_tok]
    parents = [-1]
    depths = [0]
    cum_lp = [0.0]
    pq: list[tuple[float, int, int, int]] = []

    def expand_node(u: int) -> None:
        d = depths[u]
        if d >= len(step_cands):
            return
        ids, log_q = step_cands[d]
        if head is not None:
            e_p = embed_w[tokens[u]].float().unsqueeze(0)
            e_c = embed_w.index_select(0, ids).float().unsqueeze(0)
            h_j = h_norm[d].float().unsqueeze(0)
            dn = torch.tensor([(d + 1) / K_MAX_BLOCK_SIZE], dtype=torch.float32, device=dev)
            cond_lp = head(e_p, e_c, h_j, log_q.unsqueeze(0), dn)[0]
        else:
            cond_lp = log_q
        for tid, lp_v in zip(ids.cpu().tolist(), cond_lp.cpu().tolist()):
            heapq.heappush(pq, (-(cum_lp[u] + lp_v), d + 1, u, tid))

    expand_node(0)
    while len(tokens) < verify_nodes and pq:
        neg_sc, dep, par, tid = heapq.heappop(pq)
        u = len(tokens)
        tokens.append(tid)
        parents.append(par)
        depths.append(dep)
        cum_lp.append(-neg_sc)
        expand_node(u)

    N = len(tokens)
    mask = torch.zeros((N, N), dtype=torch.bool, device=dev)
    for u in range(N):
        cur = u
        while cur >= 0:
            mask[u, cur] = True
            cur = parents[cur]
    return tokens, parents, depths, mask


@torch.no_grad()
def collect_training_examples(
    engine: NanoSoloSpecEngine,
    adapter: NanoSoloSpecAdapter,
    records: list[dict[str, Any]],
    n_prompts: int = 80,
    blocks_per_prompt: int = 5,
    block_size: int = 8,
    top_k: int = 20,
    max_depth: int = 7,
    mask_token_id: int = 38,
    carry_top_k: int = 8,
    shared_experts: int = 8,
    shared_eta: float = 0.8,
) -> list[LiteTreeExample]:
    examples: list[LiteTreeExample] = []
    t0 = time.monotonic()
    n_tot = min(n_prompts, len(records))
    for pi, rec in enumerate(records[:n_tot], 1):
        p_ids = list(rec["prompt_ids"])
        c_ids = list(rec.get("completion_ids", []))
        if len(c_ids) > 64 and (pi % 2 == 0):
            seed_ids = p_ids + c_ids[: min(96, len(c_ids) - 32)]
        else:
            seed_ids = p_ids

        cache = NanoPrefixCache(engine.n_gdp, engine.n_dsa)
        lg0 = engine.verifier_forward(
            torch.tensor(seed_ids, dtype=torch.long, device=engine.device),
            cache, commit_count=len(seed_ids), return_last_only=True,
        )
        pending = int(lg0[0].argmax().item())
        prev_v_lg: Optional[torch.Tensor] = None
        prev_a = 0

        for _ in range(blocks_per_prompt):
            if pending == engine.cfg.eos_token_id:
                break
            canvas = engine.build_draft_canvas(pending, block_size, mask_token_id, prev_v_lg, prev_a, carry_top_k)
            q_lg, h_norm = engine.draft_forward(
                canvas, cache, adapter,
                shared_experts=shared_experts, shared_eta=shared_eta,
                use_checkpoint=False, return_hidden=True,
            )
            draft_chain = [pending] + [int(q_lg[d].argmax().item()) for d in range(block_size - 1)]
            stash_gdp: list[Any] = [None] * engine.n_gdp
            stash_dsa: list[Any] = [None] * engine.n_dsa
            v_chain_lg = engine.verifier_forward(
                torch.tensor(draft_chain, dtype=torch.long, device=engine.device),
                cache, commit_count=0, stash_gdp=stash_gdp, stash_dsa=stash_dsa,
            )
            n_acc = 0
            for j in range(block_size - 1):
                if int(v_chain_lg[j].argmax().item()) == draft_chain[j + 1]:
                    n_acc += 1
                else:
                    break

            v_toks = list(draft_chain[: n_acc + 1])
            cur = int(v_chain_lg[n_acc].argmax().item())
            v_toks.append(cur)

            engine.commit_stashed(cache, stash_gdp, stash_dsa, n_acc + 1)
            del stash_gdp, stash_dsa

            need_steps = min(block_size - 1, max_depth) - (n_acc + 1)
            if need_steps > 0:
                v_cache = cache.clone_detached()
                for _s in range(need_steps):
                    lg_s = engine.verifier_forward(
                        torch.tensor([cur], dtype=torch.long, device=engine.device),
                        v_cache, commit_count=1, return_last_only=True,
                    )
                    cur = int(lg_s[0].argmax().item())
                    v_toks.append(cur)
                del v_cache

            for d in range(min(block_size - 1, max_depth)):
                true_child = v_toks[d + 1]
                parent_tok = v_toks[d]
                lp = F.log_softmax(q_lg[d].float(), dim=-1)
                kv = min(top_k, lp.shape[-1])
                vals, ids = torch.topk(lp, k=kv)
                id_list = ids.cpu().tolist()
                if true_child in id_list:
                    examples.append(LiteTreeExample(
                        parent_tok=parent_tok,
                        cand_toks=id_list,
                        cand_log_q=vals.cpu().tolist(),
                        h_ctx=h_norm[d].detach().to(torch.float16).cpu(),
                        depth=d + 1,
                        target_idx=id_list.index(true_child),
                    ))

            pending = v_toks[n_acc + 1]
            prev_v_lg = v_chain_lg
            prev_a = n_acc

        del cache
        if pi % 5 == 0 or pi == n_tot:
            gc.collect()
            empty_device_cache(engine.device)
            print(f"[litetree-collect] {pi}/{n_tot} prompts | examples={len(examples)} | dt={time.monotonic()-t0:.1f}s", flush=True)
    return examples


@torch.no_grad()
def eval_tree_al(
    engine: NanoSoloSpecEngine,
    adapter: NanoSoloSpecAdapter,
    val_records: list[dict[str, Any]],
    head: Optional[LiteTreeHeadModule],
    block_size: int = 8,
    verify_nodes: int = 6,
    top_k: int = 20,
    mask_token_id: int = 38,
    carry_top_k: int = 8,
    shared_experts: int = 8,
    shared_eta: float = 0.8,
    max_prompts: int = 12,
    blocks_per_prompt: int = 4,
    prefilled_val: Optional[list[dict[str, Any]]] = None,
) -> float:
    if head is not None:
        head.eval()
    lens: list[int] = []
    for idx, rec in enumerate(val_records[:max_prompts]):
        if prefilled_val is not None and idx < len(prefilled_val):
            cache = prefilled_val[idx]["cache"].clone_to(engine.device)
            pending = int(prefilled_val[idx]["pending0"])
        else:
            p_ids = rec["prompt_ids"]
            cache = NanoPrefixCache(engine.n_gdp, engine.n_dsa)
            lg0 = engine.verifier_forward(
                torch.tensor(p_ids, dtype=torch.long, device=engine.device),
                cache, commit_count=len(p_ids), return_last_only=True,
            )
            pending = int(lg0[0].argmax().item())
        prev_v_lg: Optional[torch.Tensor] = None
        prev_a = 0
        for _ in range(blocks_per_prompt):
            if pending == engine.cfg.eos_token_id:
                break
            canvas = engine.build_draft_canvas(pending, block_size, mask_token_id, prev_v_lg, prev_a, carry_top_k)
            q_lg, h_norm = engine.draft_forward(
                canvas, cache, adapter,
                shared_experts=shared_experts, shared_eta=shared_eta,
                use_checkpoint=False, return_hidden=True,
            )
            t_toks, t_pars, _, t_mask = build_litetree_plan(
                pending, q_lg, h_norm, engine.embed_w, head, verify_nodes=verify_nodes, top_k=top_k,
            )
            tv_lg = engine.verifier_tree_forward(t_toks, t_pars, t_mask, cache)
            children: dict[int, list[int]] = {}
            for u in range(1, len(t_toks)):
                children.setdefault(t_pars[u], []).append(u)
            cur = 0
            path = [0]
            while True:
                nxt = int(tv_lg[cur].argmax().item())
                ch = -1
                for u in children.get(cur, []):
                    if t_toks[u] == nxt:
                        ch = u
                        break
                if ch >= 0:
                    path.append(ch)
                    cur = ch
                else:
                    break
            lens.append(len(path))
            acc_seq = [t_toks[u] for u in path]
            pending = int(tv_lg[cur].argmax().item())
            engine.verifier_forward(
                torch.tensor(acc_seq, dtype=torch.long, device=engine.device),
                cache, commit_count=len(acc_seq),
            )
            carry_rows = [tv_lg[u] for u in path]
            probe = cur
            while len(carry_rows) < block_size:
                chs = children.get(probe, [])
                if not chs:
                    break
                probe = chs[0]
                carry_rows.append(tv_lg[probe])
            prev_v_lg = torch.stack(carry_rows, dim=0)
            prev_a = len(path) - 1
        del cache
    return float(np.mean(lens)) if lens else 1.0


def run_smoke_test(device: torch.device) -> None:
    print(f"=== Nano LiteTree Smoke Test (device={device}) ===", flush=True)
    head = LiteTreeHeadModule(embed_dim=3072, hidden_dim=3072, proj_dim=128, mlp_hidden=32).to(device)
    head.eval()
    N, K, D = 8, 20, 3072
    e_p = torch.randn(N, D, device=device)
    e_c = torch.randn(N, K, D, device=device)
    h_j = torch.randn(N, D, device=device)
    depth_mass_shifts = torch.linspace(-0.1, -2.2, N, device=device).unsqueeze(-1)
    raw_q = F.log_softmax(torch.randn(N, K, device=device), dim=-1) + depth_mass_shifts
    dn = torch.arange(1, N + 1, dtype=torch.float32, device=device) / K_MAX_BLOCK_SIZE

    out0 = head(e_p, e_c, h_j, raw_q, dn)
    zero_init_err = float((out0 - raw_q).abs().max().item())
    assert zero_init_err < 1e-5, f"Zero-init cross-depth mass invariant violated: err={zero_init_err}"

    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=3e-5, weight_decay=1e-2)
    targets = torch.randint(0, K, (N,), device=device)
    log_mass = torch.logsumexp(raw_q, dim=-1, keepdim=True).clamp_max(0.0)
    logp_cond = head(e_p, e_c, h_j, raw_q, dn) - log_mass
    per_ex = F.nll_loss(logp_cond, targets, reduction="none")
    d_weights = torch.pow(0.75, torch.arange(N, dtype=torch.float32, device=device))
    loss0 = (per_ex * (d_weights / d_weights.mean())).mean()
    loss0.backward()
    assert head.w_child.grad is not None and float(head.w_child.grad.abs().max().item()) > 0.0
    opt.step()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "litetree.safetensors"
        head.export_safetensors(p)
        assert p.exists() and p.stat().st_size > 0
    print(
        f"[litetree smoke OK] zero_init_err={zero_init_err:.2e} | loss0={loss0.item():.4f} "
        f"| params={sum(x.numel() for x in head.parameters()):,}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-room Apache-2.0 Nano LiteTree 2-gram trainer")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "rocm", "mps", "metal", "cpu"])
    ap.add_argument("--gguf", default=os.environ.get("NANO_GGUF_PATH", ""))
    ap.add_argument("--rollouts", default="")
    ap.add_argument("--val-prompts", default="")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--out-path", default="./litetree.safetensors")
    ap.add_argument("--expert-mode", default="mmap", choices=["mmap", "gpu"])
    ap.add_argument("--no-compile", action="store_true")

    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--mlp-hidden", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-depth", type=int, default=7)
    ap.add_argument("--depth-decay", type=float, default=0.75)
    ap.add_argument("--collect-prompts", type=int, default=80)
    ap.add_argument("--blocks-per-prompt", type=int, default=5)
    ap.add_argument("--examples-cache", default="")
    ap.add_argument("--val-prefill-cache", default="")
    ap.add_argument("--val-prompts-n", type=int, default=12)
    ap.add_argument("--val-blocks", type=int, default=4)
    ap.add_argument("--update-solospec-config", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = select_device(args.device)
    if args.smoke_test:
        run_smoke_test(device)
        return
    if not (args.gguf and args.rollouts and args.val_prompts and args.adapter_dir):
        ap.error("--gguf, --rollouts, --val-prompts, and --adapter-dir are required")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    adapter_dir = Path(args.adapter_dir)
    ss_cfg_path = adapter_dir / "solospec_config.json"
    ss_cfg = json.loads(ss_cfg_path.read_text())
    ad_cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    draft_layer_ids = ss_cfg.get("draft_layer_ids")
    block_size = int(ss_cfg.get("block_size", 8))
    mask_token_id = int(ss_cfg.get("mask_token_id", 38))

    engine, tok = NanoSoloSpecEngine.from_gguf(
        args.gguf, device, expert_mode=args.expert_mode,
        draft_layer_ids=draft_layer_ids,
        mask_token_id=mask_token_id,
        use_compile=(not args.no_compile and device.type == "cuda"),
        load_vocab=True,
    )
    assert tok is not None

    adapter = NanoSoloSpecAdapter(engine, rank=int(ad_cfg["r"]), alpha=float(ad_cfg["lora_alpha"])).to(device)
    from safetensors import safe_open
    sd = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    n_ld = adapter.load_peft_state_dict(sd)
    print(f"[litetree] Loaded {n_ld} LoRA sites (draft_layers={len(engine.cfg.draft_layer_ids)}, B={block_size})", flush=True)
    adapter.eval()

    train_records = load_or_tokenize_jsonl(
        Path(args.rollouts), Path(args.rollouts).with_suffix(".tok.jsonl"), tok,
    )
    val_records = load_or_tokenize_jsonl(
        Path(args.val_prompts), Path(args.val_prompts).with_suffix(".tok.jsonl"), tok,
    )

    ex_cache_path = Path(args.examples_cache) if args.examples_cache else None
    if ex_cache_path is not None and ex_cache_path.exists():
        examples = torch.load(str(ex_cache_path), map_location="cpu", weights_only=False)
        print(f"[litetree-collect] Loaded {len(examples)} cached examples from {ex_cache_path}", flush=True)
    else:
        examples = collect_training_examples(
            engine, adapter, train_records,
            n_prompts=args.collect_prompts, blocks_per_prompt=args.blocks_per_prompt,
            block_size=block_size, top_k=args.top_k,
            max_depth=args.max_depth,
            mask_token_id=mask_token_id,
            carry_top_k=int(ss_cfg.get("carry_top_k", 8)),
            shared_experts=int(ss_cfg.get("draft_shared_experts", 8)),
            shared_eta=float(ss_cfg.get("draft_shared_eta", 0.8)),
        )
        if ex_cache_path is not None:
            ex_cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(examples, str(ex_cache_path))
            print(f"[litetree-collect] Saved {len(examples)} examples -> {ex_cache_path}", flush=True)

    random.shuffle(examples)
    n_val = max(1, len(examples) // 8)
    val_ex, tr_ex = examples[:n_val], examples[n_val:]
    print(f"[litetree] Dataset: total={len(examples)} | train={len(tr_ex)} | val={len(val_ex)} | proj_dim={args.proj_dim}", flush=True)

    head = LiteTreeHeadModule(
        embed_dim=engine.cfg.dim,
        hidden_dim=engine.cfg.dim,
        proj_dim=args.proj_dim,
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def run_batch(batch: list[LiteTreeExample]) -> tuple[torch.Tensor, float]:
        p_ids = torch.tensor([e.parent_tok for e in batch], dtype=torch.long, device=device)
        c_ids = torch.tensor([e.cand_toks for e in batch], dtype=torch.long, device=device)
        c_lq = torch.tensor([e.cand_log_q for e in batch], dtype=torch.float32, device=device)
        h_c = torch.stack([e.h_ctx for e in batch], dim=0).to(device=device, dtype=torch.float32)
        depths_t = torch.tensor([e.depth for e in batch], dtype=torch.float32, device=device)
        dn = depths_t / K_MAX_BLOCK_SIZE
        tgt = torch.tensor([e.target_idx for e in batch], dtype=torch.long, device=device)
        e_p = engine.embed_w.index_select(0, p_ids).float()
        e_c = engine.embed_w.index_select(0, c_ids.reshape(-1)).float().view(len(batch), -1, engine.cfg.dim)
        logp_cal = head(e_p, e_c, h_c, c_lq, dn)
        log_mass = torch.logsumexp(c_lq, dim=-1, keepdim=True).clamp_max(0.0)
        logp_cond = logp_cal - log_mass
        per_ex = F.nll_loss(logp_cond, tgt, reduction="none")
        d_w = torch.pow(float(args.depth_decay), (depths_t - 1.0).clamp_min(0.0))
        loss = (per_ex * (d_w / d_w.mean().clamp_min(1e-8))).mean()
        acc = float((logp_cond.argmax(dim=-1) == tgt).float().mean().item())
        return loss, acc

    head.eval()
    with torch.no_grad():
        vl0, va0, vb0 = 0.0, 0.0, 0
        for i in range(0, len(val_ex), args.batch_size):
            l0, a0 = run_batch(val_ex[i : i + args.batch_size])
            vl0 += float(l0.item())
            va0 += a0
            vb0 += 1
        vl0 /= max(vb0, 1)
        va0 /= max(vb0, 1)
    print(f"[litetree ep  0/{args.epochs}] zero-init | val_loss={vl0:.4f} val_top1={100*va0:.1f}% tau={float(head.tau.item()):.3f}", flush=True)

    best_val_loss = vl0
    best_val_top1 = va0
    best_epoch = 0
    best_tau = float(head.tau.item())
    best_state = copy.deepcopy(head.state_dict())
    out_path = Path(args.out_path)
    head.export_safetensors(out_path)

    for ep in range(1, args.epochs + 1):
        head.train()
        random.shuffle(tr_ex)
        tr_l, tr_a, n_b = 0.0, 0.0, 0
        for i in range(0, len(tr_ex), args.batch_size):
            batch = tr_ex[i : i + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss, acc = run_batch(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            tr_l += float(loss.item())
            tr_a += acc
            n_b += 1

        head.eval()
        with torch.no_grad():
            vl, va, vb = 0.0, 0.0, 0
            for i in range(0, len(val_ex), args.batch_size):
                loss, acc = run_batch(val_ex[i : i + args.batch_size])
                vl += float(loss.item())
                va += acc
                vb += 1
            vl /= max(vb, 1)
            va /= max(vb, 1)
        improved = vl < best_val_loss
        if improved:
            best_val_loss = vl
            best_val_top1 = va
            best_epoch = ep
            best_tau = float(head.tau.item())
            best_state = copy.deepcopy(head.state_dict())
            head.export_safetensors(out_path)
        print(
            f"[litetree ep {ep:2d}/{args.epochs}] tr_loss={tr_l/max(n_b,1):.4f} tr_top1={100*tr_a/max(n_b,1):.1f}% "
            f"| val_loss={vl:.4f} val_top1={100*va:.1f}% tau={float(head.tau.item()):.3f}{' *' if improved else ''}",
            flush=True,
        )

    head.load_state_dict(best_state)
    head.eval()

    prefilled_val = None
    if args.val_prefill_cache and Path(args.val_prefill_cache).exists():
        prefilled_val = torch.load(args.val_prefill_cache, map_location="cpu", weights_only=False)
        print(f"[litetree] Loaded {len(prefilled_val)} cached val prefixes from {args.val_prefill_cache}", flush=True)

    eval_kw = dict(
        block_size=block_size,
        top_k=args.top_k,
        mask_token_id=mask_token_id,
        carry_top_k=int(ss_cfg.get("carry_top_k", 8)),
        shared_experts=int(ss_cfg.get("draft_shared_experts", 8)),
        shared_eta=float(ss_cfg.get("draft_shared_eta", 0.8)),
        max_prompts=args.val_prompts_n,
        blocks_per_prompt=args.val_blocks,
        prefilled_val=prefilled_val,
    )
    base_tree6 = eval_tree_al(engine, adapter, val_records, None, verify_nodes=6, **eval_kw)
    lt_tree6 = eval_tree_al(engine, adapter, val_records, head, verify_nodes=6, **eval_kw)
    base_tree8 = eval_tree_al(engine, adapter, val_records, None, verify_nodes=8, **eval_kw)
    lt_tree8 = eval_tree_al(engine, adapter, val_records, head, verify_nodes=8, **eval_kw)

    meta = {
        "litetree_file": out_path.name,
        "embed_dim": engine.cfg.dim,
        "hidden_dim": engine.cfg.dim,
        "proj_dim": args.proj_dim,
        "mlp_hidden": args.mlp_hidden,
        "dropout": args.dropout,
        "top_k": args.top_k,
        "max_depth": args.max_depth,
        "depth_decay": args.depth_decay,
        "n_examples": len(examples),
        "n_train": len(tr_ex),
        "n_val": len(val_ex),
        "zero_init_val_loss": round(vl0, 5),
        "zero_init_val_top1": round(va0, 5),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_top1": round(best_val_top1, 5),
        "tau": round(best_tau, 5),
        "heldout_marginal_tree6_al": round(base_tree6, 4),
        "heldout_litetree_tree6_al": round(lt_tree6, 4),
        "heldout_marginal_tree8_al": round(base_tree8, 4),
        "heldout_litetree_tree8_al": round(lt_tree8, 4),
        "val_prompts_n": args.val_prompts_n,
        "val_blocks": args.val_blocks,
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    if args.update_solospec_config:
        ss_cfg["litetree_file"] = out_path.name
        ss_cfg["litetree_metrics"] = {
            "n_examples": len(examples),
            "best_val_loss": round(best_val_loss, 5),
            "tau": round(best_tau, 5),
            "tree6_al": round(lt_tree6, 4),
            "tree8_al": round(lt_tree8, 4),
        }
        ss_cfg_path.write_text(json.dumps(ss_cfg, indent=2) + "\n")
        print(f"[litetree] Updated {ss_cfg_path} with litetree_file={out_path.name}", flush=True)

    print(
        f"[done] Heldout B{block_size}_N6: marginal={base_tree6:.3f} -> litetree={lt_tree6:.3f} "
        f"| B{block_size}_N8: marginal={base_tree8:.3f} -> litetree={lt_tree8:.3f} "
        f"| val_loss {vl0:.4f} -> {best_val_loss:.4f} (ep={best_epoch}, tau={best_tau:.3f}) | saved -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
