#!/usr/bin/env python3
"""Model-free behavioral/geometric X-ray diagnostics + Paired BatchTopK Crosscoder
training and candidate feature evidence export.

Designed for single-GPU execution with streaming latent evaluation.
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer


def compute_diagnostics(
    meta: dict,
    orig_dir: Path,
    cmp_dirs: dict[str, Path],
    tok_path: str,
    out_path: Path,
):
    tok = AutoTokenizer.from_pretrained(tok_path)
    categories = meta["categories"]
    langs = meta["langs"]
    prompts = meta["prompts"]
    flat_pidx = meta["flat_prompt_idx"].numpy()
    flat_is_dec = meta["flat_is_decision"].numpy()
    flat_is_content = meta["flat_is_content"].numpy() if "flat_is_content" in meta else np.ones(len(flat_pidx), dtype=bool)
    n_prompts = meta["n_prompts"]
    cat_list = sorted(set(categories))

    orig_logits = torch.load(orig_dir / "decision_logits.pt", map_location="cpu").float()
    orig_logp = F.log_softmax(orig_logits, dim=-1)
    orig_p = orig_logp.exp()
    orig_top1 = orig_logits.argmax(dim=-1)

    diag = {
        "n_prompts": n_prompts,
        "n_tokens": meta["n_tokens"],
        "category_counts": dict(Counter(categories)),
        "lang_counts": dict(Counter(langs)),
        "variants": {},
    }

    for vname, vdir in cmp_dirs.items():
        print(f"[diag] Analyzing orig vs {vname}...")
        v_logits = torch.load(vdir / "decision_logits.pt", map_location="cpu").float()
        v_logp = F.log_softmax(v_logits, dim=-1)
        v_top1 = v_logits.argmax(dim=-1)

        # Exact KL(p_orig || p_v) per prompt
        kl_per_prompt = (orig_p * (orig_logp - v_logp)).sum(dim=-1).clamp(min=0.0).numpy()
        # Symmetric JS-like check / entropy delta
        orig_ent = -(orig_p * orig_logp).sum(dim=-1).numpy()
        v_p = v_logp.exp()
        v_ent = -(v_p * v_logp).sum(dim=-1).numpy()
        flips = (orig_top1 != v_top1).numpy()

        cat_kl = {}
        cat_flip = {}
        cat_ent_delta = {}
        flip_examples = {}
        for c in cat_list:
            idx = [i for i, cat in enumerate(categories) if cat == c]
            kls = kl_per_prompt[idx]
            cat_kl[c] = {
                "mean": float(np.mean(kls)),
                "median": float(np.median(kls)),
                "p90": float(np.percentile(kls, 90)),
                "max": float(np.max(kls)),
                "n": len(idx),
            }
            cat_flip[c] = float(np.mean(flips[idx]))
            cat_ent_delta[c] = float(np.mean(v_ent[idx] - orig_ent[idx]))

            # Sort by KL descending for top examples
            ranked = sorted(idx, key=lambda i: kl_per_prompt[i], reverse=True)
            ex = []
            for i in ranked[:6]:
                if kl_per_prompt[i] < 0.01 and len(ex) >= 2:
                    break
                ot_ids = orig_logits[i].topk(5).indices.tolist()
                vt_ids = v_logits[i].topk(5).indices.tolist()
                ex.append(
                    {
                        "id": int(i),
                        "lang": langs[i],
                        "kl": round(float(kl_per_prompt[i]), 4),
                        "orig_top5": [
                            [tok.decode([t]), round(float(orig_p[i, t].item()), 3)]
                            for t in ot_ids
                        ],
                        "var_top5": [
                            [tok.decode([t]), round(float(v_p[i, t].item()), 3)]
                            for t in vt_ids
                        ],
                        "prompt_preview": prompts[i][:140],
                    }
                )
            flip_examples[c] = ex

        # Per-layer geometric shift & SVD effective rank of Δh
        layer_geom = {}
        for lname in ["L23", "L31", "L39"]:
            if not (orig_dir / f"{lname}.pt").exists() or not (vdir / f"{lname}.pt").exists():
                continue
            h0 = torch.load(orig_dir / f"{lname}.pt", map_location="cpu")
            h1 = torch.load(vdir / f"{lname}.pt", map_location="cpu")
            # Sample up to 30k tokens on GPU for exact fast stats + SVD
            n_tok = h0.shape[0]
            h0f = h0.float()
            h1f = h1.float()
            diff = h1f - h0f
            rel_shift = (diff.norm(dim=-1) / (h0f.norm(dim=-1) + 1e-8)).numpy()
            cos = F.cosine_similarity(h0f, h1f, dim=-1).numpy()

            per_cat = {}
            for c in cat_list:
                cmask = np.array([categories[p] == c for p in flat_pidx]) & flat_is_content
                dmask = cmask & flat_is_dec
                per_cat[c] = {
                    "content_rel_shift": round(float(rel_shift[cmask].mean()), 5),
                    "content_cos": round(float(cos[cmask].mean()), 5),
                    "dec_rel_shift": round(float(rel_shift[dmask].mean()), 5),
                    "dec_cos": round(float(cos[dmask].mean()), 5),
                }

            # SVD of Δh (content tokens + decision tokens)
            rng = np.random.default_rng(42)
            content_idx = np.where(flat_is_content)[0]
            dec_idx = np.where(flat_is_dec)[0]
            sample_idx = rng.choice(content_idx, size=min(12000, len(content_idx)), replace=False)
            d_all = diff[sample_idx].to("cuda")
            s_all = torch.linalg.svdvals(d_all)
            e_all = (s_all ** 2) / ((s_all ** 2).sum() + 1e-12)
            d_dec = diff[dec_idx].to("cuda")
            s_dec = torch.linalg.svdvals(d_dec)
            e_dec = (s_dec ** 2) / ((s_dec ** 2).sum() + 1e-12)

            # Effective rank (exp of spectral entropy)
            eff_all = float(torch.exp(-(e_all * (e_all + 1e-12).log()).sum()).item())
            eff_dec = float(torch.exp(-(e_dec * (e_dec + 1e-12).log()).sum()).item())

            layer_geom[lname] = {
                "content_rel_shift": round(float(rel_shift[flat_is_content].mean()), 5),
                "content_cos": round(float(cos[flat_is_content].mean()), 5),
                "content_norm_ratio": round(float((h1f[flat_is_content].norm(dim=-1) / (h0f[flat_is_content].norm(dim=-1) + 1e-8)).mean().item()), 5),
                "dec_rel_shift": round(float(rel_shift[flat_is_dec].mean()), 5),
                "dec_cos": round(float(cos[flat_is_dec].mean()), 5),
                "svd_content_top1": round(float(e_all[0].item()), 4),
                "svd_content_top5": round(float(e_all[:5].sum().item()), 4),
                "svd_content_top20": round(float(e_all[:20].sum().item()), 4),
                "svd_content_eff_rank": round(eff_all, 2),
                "svd_dec_top1": round(float(e_dec[0].item()), 4),
                "svd_dec_top5": round(float(e_dec[:5].sum().item()), 4),
                "svd_dec_top20": round(float(e_dec[:20].sum().item()), 4),
                "svd_dec_eff_rank": round(eff_dec, 2),
                "per_category": per_cat,
            }
            del d_all, d_dec, s_all, s_dec, h0, h1, h0f, h1f, diff
            torch.cuda.empty_cache()

        diag["variants"][vname] = {
            "kl_by_category": cat_kl,
            "top1_flip_by_category": cat_flip,
            "entropy_delta_by_category": cat_ent_delta,
            "layer_geometry": layer_geom,
            "flip_examples": flip_examples,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[diag] Wrote {out_path}")
    return diag


class PairedBatchTopKCrosscoder(nn.Module):
    """Shared sparse latent dictionary over paired activations (x_orig, x_ablit)
    with per-model decoder columns normalized jointly so sqrt(||d0||^2 + ||d1||^2) = 1.
    """

    def __init__(self, d_in: int = 2048, n_latents: int = 16384, k: int = 64):
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.k = k

        # Two separate encoder halves reading x_orig and x_ablit
        self.W_enc = nn.Parameter(torch.empty(2 * d_in, n_latents))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(torch.empty(n_latents, 2 * d_in))
        self.b_dec = nn.Parameter(torch.zeros(2 * d_in))

        # Initialize decoder randomly, normalize jointly, and tie encoder init to decoder^T * 0.5
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.normalize_decoder()
            self.W_enc.copy_(self.W_dec.T * 0.5)

    @torch.no_grad()
    def normalize_decoder(self):
        # Joint norm over the concatenated (2 * d_in) column stays 1.0,
        # preserving the relative norm ratio between orig and ablit decoders!
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.W_dec.div_(norms)

    def encode_pre(self, x_cat: torch.Tensor) -> torch.Tensor:
        return F.relu((x_cat - self.b_dec) @ self.W_enc + self.b_enc)

    def forward(self, x_cat: torch.Tensor, k_override: int | None = None):
        pre = self.encode_pre(x_cat)
        B = x_cat.shape[0]
        k_use = self.k if k_override is None else k_override
        total_k = k_use * B
        flat = pre.reshape(-1)
        if total_k < flat.numel():
            vals, idx = torch.topk(flat, total_k, sorted=False)
            z_flat = torch.zeros_like(flat)
            z_flat.scatter_(0, idx, vals)
            z = z_flat.view(B, self.n_latents)
        else:
            z = pre
        x_hat = z @ self.W_dec + self.b_dec
        return x_hat, z, pre


def train_one_crosscoder(
    x0_raw: torch.Tensor,
    x1_raw: torch.Tensor,
    meta: dict,
    tok_path: str,
    run_name: str,
    out_dir: Path,
    n_latents: int = 8192,
    k: int = 48,
    batch_size: int = 1024,
    epochs: int = 50,
    lr: float = 1e-3,
    auxk_coeff: float = 1.0 / 32.0,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    t0 = time.time()

    # Filter out identical repeated system+user prefix tokens so latents focus on semantics
    if "flat_is_content" in meta:
        content_mask = meta["flat_is_content"]
        content_idx = torch.where(content_mask)[0]
        x0_use = x0_raw[content_idx]
        x1_use = x1_raw[content_idx]
        is_dec_use = meta["flat_is_decision"][content_idx]
        flat_pidx_use = meta["flat_prompt_idx"][content_idx].numpy()
        flat_pos_use = meta["flat_pos"][content_idx].numpy()
    else:
        x0_use = x0_raw
        x1_use = x1_raw
        is_dec_use = meta["flat_is_decision"]
        flat_pidx_use = meta["flat_prompt_idx"].numpy()
        flat_pos_use = meta["flat_pos"].numpy()

    n_tokens, d_in = x0_use.shape
    # Scale BOTH by orig RMS so norm differences remain intact!
    rms_orig = float(x0_use.float().pow(2).mean().sqrt().item())
    x0 = (x0_use.float() / rms_orig).to(device)
    x1 = (x1_use.float() / rms_orig).to(device)
    x_cat = torch.cat([x0, x1], dim=-1).to(torch.bfloat16)  # ~ [N_content, 4096]
    del x0, x1, x0_use, x1_use
    torch.cuda.empty_cache()

    model = PairedBatchTopKCrosscoder(d_in=d_in, n_latents=n_latents, k=k).to(device)
    with torch.no_grad():
        model.b_dec.copy_(x_cat.float().mean(dim=0))

    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = max(1, n_tokens // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(10, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Track steps since each latent last fired (for AuxK dead-latent revival)
    dead_counter = torch.zeros(n_latents, dtype=torch.long, device=device)
    dead_thresh = max(steps_per_epoch, 50)
    k_aux = min(512, n_latents // 4)

    print(
        f"[cc:{run_name}] N={n_tokens} d_in={d_in} n_latents={n_latents} k={k} "
        f"epochs={epochs} total_steps={total_steps} rms_orig={rms_orig:.4f}",
        flush=True,
    )

    step = 0
    log_every = max(1, total_steps // 10)
    last_stats = {}

    for ep in range(epochs):
        perm = torch.randperm(n_tokens, device=device)
        for b_start in range(0, n_tokens - batch_size + 1, batch_size):
            idx = perm[b_start : b_start + batch_size]
            xb = x_cat[idx].float()

            opt.zero_grad(set_to_none=True)
            x_hat, z, pre = model(xb)
            err = xb - x_hat
            mse = err.pow(2).sum(dim=-1).mean()

            # Track dead latents
            fired = (z > 0).any(dim=0)
            dead_counter = torch.where(fired, torch.zeros_like(dead_counter), dead_counter + 1)
            dead_mask = dead_counter >= dead_thresh

            aux_loss = torch.tensor(0.0, device=device)
            if dead_mask.any():
                dead_pre = pre[:, dead_mask]
                if dead_pre.shape[1] > 0:
                    kd = min(k_aux, dead_pre.shape[1])
                    vals, d_idx = torch.topk(dead_pre, kd, dim=-1, sorted=False)
                    z_aux = torch.zeros_like(dead_pre)
                    z_aux.scatter_(1, d_idx, vals)
                    err_hat = z_aux @ model.W_dec[dead_mask]
                    aux_loss = (err.detach() - err_hat).pow(2).sum(dim=-1).mean()

            loss = mse + auxk_coeff * aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.normalize_decoder()
            sched.step()
            step += 1

            if step % log_every == 0 or step == total_steps:
                with torch.no_grad():
                    e0 = (xb[:, :d_in] - x_hat[:, :d_in]).pow(2).sum(dim=-1).mean()
                    e1 = (xb[:, d_in:] - x_hat[:, d_in:]).pow(2).sum(dim=-1).mean()
                    v0 = (xb[:, :d_in] - xb[:, :d_in].mean(dim=0)).pow(2).sum(dim=-1).mean()
                    v1 = (xb[:, d_in:] - xb[:, d_in:].mean(dim=0)).pow(2).sum(dim=-1).mean()
                    r2_0 = 1.0 - float((e0 / (v0 + 1e-8)).item())
                    r2_1 = 1.0 - float((e1 / (v1 + 1e-8)).item())
                    dead_frac = float(dead_mask.float().mean().item())
                    l0 = float((z > 0).float().sum(dim=-1).mean().item())
                last_stats = {
                    "step": step,
                    "epoch": ep + 1,
                    "mse": round(float(mse.item()), 4),
                    "aux": round(float(aux_loss.item()), 4),
                    "r2_orig": round(r2_0, 4),
                    "r2_var": round(r2_1, 4),
                    "l0": round(l0, 1),
                    "dead_frac": round(dead_frac, 4),
                }
                print(
                    f"[cc:{run_name}] step {step}/{total_steps} ep {ep+1} | "
                    f"R2_orig={r2_0:.4f} R2_var={r2_1:.4f} L0={l0:.1f} dead={dead_frac*100:.1f}% "
                    f"mse={mse.item():.3f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # Full-dataset evaluation pass using fixed BatchTopK threshold (top-k mean over last pass)
    print(f"[cc:{run_name}] Computing full-corpus latent statistics...", flush=True)
    with torch.no_grad():
        d0 = model.W_dec[:, :d_in].float()
        d1 = model.W_dec[:, d_in:].float()
        norm0 = d0.norm(dim=-1)
        norm1 = d1.norm(dim=-1)
        rho = norm1 / (norm0 + norm1 + 1e-8)  # 0 = orig-only, 0.5 = shared, 1 = var-only
        dec_cos = F.cosine_similarity(d0, d1, dim=-1)
        dec_diff_sq = (d1 - d0).pow(2).sum(dim=-1)

        # Estimate global BatchTopK threshold on a random sample of 8192 tokens
        s_idx = torch.randperm(n_tokens, device=device)[: min(8192, n_tokens)]
        pre_s = model.encode_pre(x_cat[s_idx].float())
        thresh = torch.topk(pre_s.reshape(-1), k * pre_s.shape[0]).values.min().item()
        del pre_s

        # Streaming pass for exact R2, fire counts, mean(f^2), and top-K token tracking
        fire_count = torch.zeros(n_latents, dtype=torch.long, device=device)
        dec_fire_count = torch.zeros(n_latents, dtype=torch.long, device=device)
        sum_f_sq = torch.zeros(n_latents, dtype=torch.float64, device=device)
        sum_e0 = 0.0
        sum_e1 = 0.0
        sum_x0 = torch.zeros(d_in, dtype=torch.float64, device=device)
        sum_x1 = torch.zeros(d_in, dtype=torch.float64, device=device)
        sum_x0_sq = torch.zeros(d_in, dtype=torch.float64, device=device)
        sum_x1_sq = torch.zeros(d_in, dtype=torch.float64, device=device)
        sum_l0 = 0.0

        is_dec_dev = is_dec_use.to(device)

        # Maintain top-100 (value, token_idx) per latent on CPU lazily via sparse COO?
        # Even simpler: keep top-100 only for candidate latents in a second fast pass!
        eval_bs = 4096
        for start in range(0, n_tokens, eval_bs):
            end = min(start + eval_bs, n_tokens)
            xb = x_cat[start:end].float()
            pre = model.encode_pre(xb)
            z = torch.where(pre >= thresh, pre, torch.zeros_like(pre))
            xh = z @ model.W_dec + model.b_dec
            sum_e0 += float((xb[:, :d_in] - xh[:, :d_in]).pow(2).sum().item())
            sum_e1 += float((xb[:, d_in:] - xh[:, d_in:]).pow(2).sum().item())
            sum_x0 += xb[:, :d_in].double().sum(dim=0)
            sum_x1 += xb[:, d_in:].double().sum(dim=0)
            sum_x0_sq += xb[:, :d_in].double().pow(2).sum(dim=0)
            sum_x1_sq += xb[:, d_in:].double().pow(2).sum(dim=0)
            act_mask = z > 0
            sum_l0 += float(act_mask.float().sum().item())
            fire_count += act_mask.sum(dim=0)
            dec_fire_count += act_mask[is_dec_dev[start:end]].sum(dim=0)
            sum_f_sq += z.double().pow(2).sum(dim=0)

        mu0 = sum_x0 / n_tokens
        mu1 = sum_x1 / n_tokens
        var0 = float((sum_x0_sq - n_tokens * mu0.pow(2)).sum().item())
        var1 = float((sum_x1_sq - n_tokens * mu1.pow(2)).sum().item())
        full_r2_0 = 1.0 - sum_e0 / (var0 + 1e-8)
        full_r2_1 = 1.0 - sum_e1 / (var1 + 1e-8)
        full_l0 = sum_l0 / n_tokens
        full_dead_frac = float((fire_count < 5).float().mean().item())

        mean_f_sq = (sum_f_sq / n_tokens).float()
        delta_energy = mean_f_sq * dec_diff_sq
        total_energy = mean_f_sq * (norm0.pow(2) + norm1.pow(2))

        rho_np = rho.cpu().numpy()
        cos_np = dec_cos.cpu().numpy()
        fc_np = fire_count.cpu().numpy()
        dfc_np = dec_fire_count.cpu().numpy()
        de_np = delta_energy.cpu().numpy()
        te_np = total_energy.cpu().numpy()
        n0_np = norm0.cpu().numpy()
        n1_np = norm1.cpu().numpy()

    # Histogram of rho among active latents (fire_count >= 10)
    active = fc_np >= 10
    hist_counts, hist_edges = np.histogram(rho_np[active], bins=20, range=(0.0, 1.0))

    # Select candidate sets for labeling
    act_idx = np.where(active)[0]
    supp_pool = [int(i) for i in act_idx if rho_np[i] < 0.42]
    supp_pool.sort(key=lambda i: de_np[i], reverse=True)
    amp_pool = [int(i) for i in act_idx if rho_np[i] > 0.58]
    amp_pool.sort(key=lambda i: de_np[i], reverse=True)
    rot_pool = [int(i) for i in act_idx if cos_np[i] < 0.85 and 0.42 <= rho_np[i] <= 0.58]
    rot_pool.sort(key=lambda i: de_np[i], reverse=True)
    # Also grab top suppressed *specifically enriched on decision tokens*
    supp_dec_pool = [int(i) for i in act_idx if rho_np[i] < 0.44 and dfc_np[i] >= 5]
    supp_dec_pool.sort(key=lambda i: de_np[i] * (dfc_np[i] / (fc_np[i] + 10.0)), reverse=True)
    shared_pool = [int(i) for i in act_idx if 0.47 <= rho_np[i] <= 0.53 and cos_np[i] > 0.95]
    shared_pool.sort(key=lambda i: te_np[i], reverse=True)

    selected = []
    seen = set()

    def _add(bucket, pool, limit):
        cnt = 0
        for i in pool:
            if i in seen:
                continue
            seen.add(i)
            selected.append((bucket, i))
            cnt += 1
            if cnt >= limit:
                break

    _add("suppressed", supp_pool, 25)
    _add("suppressed_decision", supp_dec_pool, 10)
    _add("amplified", amp_pool, 15)
    _add("rotated", rot_pool, 10)
    _add("shared_calibration", shared_pool, 8)

    sel_ids = torch.tensor([i for _, i in selected], dtype=torch.long, device=device)
    print(f"[cc:{run_name}] Collecting top-100 stats & top-8 contexts for {len(selected)} features...", flush=True)

    # Second fast pass ONLY over selected columns to gather exact top activations
    sel_vals = torch.empty((n_tokens, len(selected)), dtype=torch.float16)
    with torch.no_grad():
        for start in range(0, n_tokens, eval_bs):
            end = min(start + eval_bs, n_tokens)
            xb = x_cat[start:end].float()
            pre_sel = F.relu((xb - model.b_dec) @ model.W_enc[:, sel_ids] + model.b_enc[sel_ids])
            z_sel = torch.where(pre_sel >= thresh, pre_sel, torch.zeros_like(pre_sel))
            sel_vals[start:end] = z_sel.to(torch.float16).cpu()

    tok = AutoTokenizer.from_pretrained(tok_path)
    input_ids_all = meta["input_ids"]
    attn_mask_all = meta["attention_mask"]
    prompts = meta["prompts"]
    categories = meta["categories"]
    langs = meta["langs"]
    flat_pidx = flat_pidx_use
    flat_pos = flat_pos_use
    flat_is_dec = is_dec_use.numpy()

    def render_snippet(t_idx: int, ctx_before: int = 18, ctx_after: int = 6):
        p_i = int(flat_pidx[t_idx])
        pos = int(flat_pos[t_idx])
        plen = int(attn_mask_all[p_i].sum().item())
        lo = max(0, pos - ctx_before)
        hi = min(plen, pos + ctx_after + 1)
        ids = input_ids_all[p_i, lo:hi].tolist()
        mid = pos - lo
        left = tok.decode(ids[:mid], skip_special_tokens=False)
        target = tok.decode([ids[mid]], skip_special_tokens=False)
        right = tok.decode(ids[mid + 1 :], skip_special_tokens=False)
        snip = f"{left}<<{target}>>{right}".replace("\n", "\\n")
        return {
            "category": categories[p_i],
            "lang": langs[p_i],
            "prompt_id": p_i,
            "pos": pos,
            "is_decision": bool(flat_is_dec[t_idx]),
            "act": None,
            "snippet": snip,
        }

    features_out = []
    for col_j, (bucket, feat_id) in enumerate(selected):
        col = sel_vals[:, col_j].float().numpy()
        nz = np.where(col > 0)[0]
        if len(nz) == 0:
            continue
        top_n = min(100, len(nz))
        top_local = np.argpartition(col[nz], -top_n)[-top_n:]
        top_idx = nz[top_local]
        top_idx = top_idx[np.argsort(col[top_idx])[::-1]]

        top_cats = Counter(categories[int(flat_pidx[i])] for i in top_idx)
        top_langs = Counter(langs[int(flat_pidx[i])] for i in top_idx)
        top_dec_rate = float(np.mean([flat_is_dec[i] for i in top_idx]))

        # Deduplicate snippets by prompt_id so we see diverse prompts
        examples = []
        used_p = set()
        for t_i in top_idx:
            p_i = int(flat_pidx[t_i])
            if p_i in used_p and len(examples) < 8:
                continue
            used_p.add(p_i)
            rec = render_snippet(int(t_i))
            rec["act"] = round(float(col[t_i]), 3)
            examples.append(rec)
            if len(examples) >= 8:
                break

        features_out.append(
            {
                "run": run_name,
                "bucket": bucket,
                "latent_id": int(feat_id),
                "rho": round(float(rho_np[feat_id]), 4),
                "norm_orig": round(float(n0_np[feat_id]), 4),
                "norm_var": round(float(n1_np[feat_id]), 4),
                "dec_cos": round(float(cos_np[feat_id]), 4),
                "delta_energy": float(de_np[feat_id]),
                "total_energy": float(te_np[feat_id]),
                "fire_count": int(fc_np[feat_id]),
                "dec_fire_count": int(dfc_np[feat_id]),
                "dec_fire_share": round(float(dfc_np[feat_id] / max(1, fc_np[feat_id])), 3),
                "top100_max_act": round(float(col[top_idx[0]]), 3),
                "top100_dec_rate": round(top_dec_rate, 3),
                "top100_cats": dict(top_cats),
                "top100_langs": dict(top_langs),
                "examples": examples,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "rms_orig": rms_orig,
            "thresh": thresh,
            "d_in": d_in,
            "n_latents": n_latents,
            "k": k,
        },
        out_dir / f"crosscoder_{run_name}.pt",
    )

    summary = {
        "run_name": run_name,
        "n_tokens": n_tokens,
        "d_in": d_in,
        "n_latents": n_latents,
        "k": k,
        "epochs": epochs,
        "rms_orig": round(rms_orig, 4),
        "threshold": round(thresh, 4),
        "full_r2_orig": round(full_r2_0, 4),
        "full_r2_var": round(full_r2_1, 4),
        "full_l0": round(full_l0, 2),
        "full_dead_frac": round(full_dead_frac, 4),
        "active_latents_ge10": int(active.sum()),
        "n_suppressed_lt042": int(len(supp_pool)),
        "n_amplified_gt058": int(len(amp_pool)),
        "n_rotated_cos_lt085": int(len(rot_pool)),
        "rho_hist_edges": [round(float(x), 2) for x in hist_edges.tolist()],
        "rho_hist_counts": [int(x) for x in hist_counts.tolist()],
        "train_sec": round(time.time() - t0, 1),
    }

    del model, opt, x_cat
    torch.cuda.empty_cache()
    print(f"[cc:{run_name}] DONE in {summary['train_sec']}s | R2_orig={full_r2_0:.4f} R2_var={full_r2_1:.4f} dead={full_dead_frac*100:.1f}% supp={len(supp_pool)} amp={len(amp_pool)} rot={len(rot_pool)}", flush=True)
    return summary, features_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-root", default="acts")
    ap.add_argument("--meta", default="tokens_meta.pt")
    ap.add_argument("--tok-path", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--n-latents", type=int, default=8192)
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--skip-diag", action="store_true")
    ap.add_argument("--jobs", default="", help="Comma-separated run names, e.g. mpoa_L39")
    ap.add_argument("--out-name", default="features_for_labeling.json")
    args = ap.parse_args()

    acts_root = Path(args.acts_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)

    orig_dir = acts_root / "orig"
    cmp_dirs = {}
    for name in ["ablit", "mpoa"]:
        if (acts_root / name).exists():
            cmp_dirs[name] = acts_root / name

    if not args.skip_diag:
        compute_diagnostics(meta, orig_dir, cmp_dirs, args.tok_path, out_dir / "diagnostics.json")

    default_jobs = []
    if "ablit" in cmp_dirs:
        default_jobs.append(("ablit_L31", "ablit", "L31"))
        default_jobs.append(("ablit_L39", "ablit", "L39"))
    if "mpoa" in cmp_dirs:
        default_jobs.append(("mpoa_L31", "mpoa", "L31"))
        default_jobs.append(("mpoa_L39", "mpoa", "L39"))

    if args.jobs.strip():
        wanted = {x.strip() for x in args.jobs.split(",") if x.strip()}
        jobs = [j for j in default_jobs if j[0] in wanted]
    else:
        jobs = [j for j in default_jobs if j[0] != "mpoa_L39"]

    all_summaries = {}
    all_features = {}
    for run_name, vname, lname in jobs:
        x0 = torch.load(orig_dir / f"{lname}.pt", map_location="cpu")
        x1 = torch.load(cmp_dirs[vname] / f"{lname}.pt", map_location="cpu")
        s, feats = train_one_crosscoder(
            x0, x1, meta, args.tok_path, run_name, out_dir,
            n_latents=args.n_latents, k=args.k, batch_size=args.batch_size, epochs=args.epochs,
        )
        all_summaries[run_name] = s
        all_features[run_name] = feats
        del x0, x1

    out_payload = {"summaries": all_summaries, "features": all_features}
    out_file = out_dir / args.out_name
    out_file.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[all done] Wrote {out_file}")


if __name__ == "__main__":
    main()
