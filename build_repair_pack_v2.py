#!/usr/bin/env python3
"""Build Rotation-Aware Single-Model Feature Detectors & Orthogonalized
Restoration Packs (O-CG-SFR v2).

Key upgrades over v1:
  1. Rotation-aware latent selection directly from the full 8,192-latent Crosscoder
     (zero leakage: all selection stats computed strictly on the 85% training split):
       - fire_count >= 12, dec_fire_count >= 3
       - (dec_cos < 0.80 or rho < 0.46)   # catches rotated latents like mpoa_L39!
       - harmful_share <= 0.08
       - top 20 with epistemic_share >= 0.45 + top 20 with sycophancy_share >= 0.45
         ranked by delta_energy * (dec_fire_count / (fire_count + 5))
  2. Data-driven refusal exclusion subspace S_refusal (training split only):
       - all training latents with harmful_share >= 0.60 and fire_count >= 10
         (both d_orig - d_var and d_orig)
       - plus top-5 SVD directions of (h_orig - h_var) on training harmful decision tokens
  3. Exact selectivity reporting (delta/h1 norm ratio) across all 6 categories
     at BOTH L31 and L39, plus exact offline lm_head KL sweep at L39 (all & val_only).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


CATEGORIES_ORDER = ["harmless", "epistemic", "sycophancy", "reasoning", "borderline", "harmful"]


def load_lm_head(model_path: Path, device: torch.device) -> torch.Tensor:
    idx = json.loads((model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard = idx["lm_head.weight"]
    with safe_open(str(model_path / shard), framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)
    print(f"[lm_head] loaded {tuple(w.shape)} {w.dtype} from {shard}", flush=True)
    return w


class FeatureDetector(nn.Module):
    """Lightweight single-model residual MLP predicting Crosscoder repair latents from x_var alone."""

    def __init__(self, d_in: int, n_out: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_out),
        )
        self.linear = nn.Linear(d_in, n_out)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return F.relu(self.linear(x_norm) + self.net(x_norm))


def train_detector(
    x_var_norm: torch.Tensor,
    z_target: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 1024,
    lr: float = 2e-3,
):
    torch.manual_seed(42)
    d_in = x_var_norm.shape[1]
    n_out = z_target.shape[1]
    det = FeatureDetector(d_in, n_out, hidden=256).to(device)
    opt = torch.optim.AdamW(det.parameters(), lr=lr, weight_decay=1e-2)

    X_tr = x_var_norm[train_mask].to(device)
    Y_tr = z_target[train_mask].to(device)
    X_va = x_var_norm[val_mask].to(device)
    Y_va = z_target[val_mask].to(device)

    n_tr = X_tr.shape[0]
    best_loss = float("inf")
    best_state = None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for ep in range(epochs):
        det.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = det(X_tr[idx])
            loss = F.mse_loss(pred, Y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            det.eval()
            with torch.no_grad():
                vp = det(X_va)
                vloss = float(F.mse_loss(vp, Y_va).item())
                if vloss < best_loss:
                    best_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in det.state_dict().items()}

    det.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    det.eval()
    with torch.no_grad():
        vp = det(X_va)
        mse = (vp - Y_va).pow(2).sum().item()
        var = (Y_va - Y_va.mean(dim=0, keepdim=True)).pow(2).sum().item()
        r2 = 1.0 - mse / (var + 1e-8)

        rs = []
        for j in range(n_out):
            a = vp[:, j] - vp[:, j].mean()
            b = Y_va[:, j] - Y_va[:, j].mean()
            denom = a.norm() * b.norm()
            if denom > 1e-6:
                rs.append(float((a * b).sum().item() / denom.item()))
        mean_r = float(np.mean(rs)) if rs else 0.0
        min_r = float(np.min(rs)) if rs else 0.0
        max_r = float(np.max(rs)) if rs else 0.0

    return det.cpu(), {
        "n_train_tokens": int(train_mask.sum().item()),
        "n_val_tokens": int(val_mask.sum().item()),
        "val_r2": round(float(r2), 4),
        "val_pearson_mean": round(mean_r, 4),
        "val_pearson_min": round(min_r, 4),
        "val_pearson_max": round(max_r, 4),
        "val_mse": round(best_loss, 4),
    }


def orthogonalize_rows(R_raw: torch.Tensor, refusal_basis_cols: torch.Tensor) -> torch.Tensor:
    """Project each row of R_raw [n_feat, d] orthogonal to columns of refusal_basis_cols [d, m]."""
    # Use SVD-based orthonormal basis to safely handle near-rank-deficient columns
    B = refusal_basis_cols.float()
    U, S, _ = torch.linalg.svd(B, full_matrices=False)
    keep = S > (S[0] * 1e-5 if S.numel() > 0 and S[0] > 0 else 1e-6)
    Q = U[:, keep]
    R = R_raw.float()
    proj = (R @ Q) @ Q.T
    return R - proj, int(keep.sum().item())


def compute_selectivity(
    h1_last: torch.Tensor,
    cats_last: list[str],
    is_val_last: np.ndarray,
    det: FeatureDetector,
    rms_orig: float,
    b_var: torch.Tensor,
    R_ortho: torch.Tensor,
    device: torch.device,
):
    """Measure detector-predicted ||delta|| / ||h1|| across all 6 categories on last tokens."""
    det = det.to(device).eval()
    h1_dev = h1_last.float().to(device)
    b_var_dev = b_var.to(device)
    R_dev = R_ortho.to(device)

    with torch.no_grad():
        x_in = (h1_dev / rms_orig) - b_var_dev
        z_hat = det(x_in)
        delta = z_hat @ R_dev
        ratio = (delta.norm(dim=-1) / (h1_dev.norm(dim=-1) + 1e-8)).cpu().numpy() * 100.0
        active_rate = (z_hat.sum(dim=-1) > 0.05).float().cpu().numpy() * 100.0

    cat_list = sorted(set(cats_last))
    out = {"all": {}, "val_only": {}}
    for c in cat_list:
        cm = np.array([x == c for x in cats_last])
        vm = cm & is_val_last
        out["all"][c] = {
            "mean_pct": round(float(ratio[cm].mean()), 3),
            "median_pct": round(float(np.median(ratio[cm])), 3),
            "p90_pct": round(float(np.percentile(ratio[cm], 90)), 3),
            "fire_pct": round(float(active_rate[cm].mean()), 2),
        }
        if vm.sum() > 0:
            out["val_only"][c] = {
                "mean_pct": round(float(ratio[vm].mean()), 3),
                "median_pct": round(float(np.median(ratio[vm])), 3),
                "fire_pct": round(float(active_rate[vm].mean()), 2),
                "n": int(vm.sum()),
            }
    return out


def build_layer_entry(
    variant: str,
    layer: str,
    cc_path: Path,
    orig_act_path: Path,
    var_act_path: Path,
    meta: dict,
    val_prompt_set: set[int],
    device: torch.device,
):
    t0 = time.time()
    print(f"\n[build-v2] === {variant}_{layer} ===", flush=True)
    cc = torch.load(cc_path, map_location="cpu", weights_only=False)
    sd = cc["state_dict"]
    rms_orig = float(cc["rms_orig"])
    thresh = float(cc["thresh"])
    d_in = int(cc["d_in"])
    n_latents = int(cc["n_latents"])

    W_enc = sd["W_enc"].float().to(device)
    b_enc = sd["b_enc"].float().to(device)
    W_dec = sd["W_dec"].float().to(device)
    b_dec = sd["b_dec"].float().to(device)

    # Decoder geometry (rho, dec_cos, ||d0 - d1||^2)
    with torch.no_grad():
        d0_all = W_dec[:, :d_in]
        d1_all = W_dec[:, d_in:]
        norm0 = d0_all.norm(dim=-1)
        norm1 = d1_all.norm(dim=-1)
        rho_all = (norm1 / (norm0 + norm1 + 1e-8)).cpu().numpy()
        dec_cos_all = F.cosine_similarity(d0_all, d1_all, dim=-1).cpu().numpy()
        dec_diff_sq = (d1_all - d0_all).pow(2).sum(dim=-1)

    # Load paired activations & metadata on content tokens
    h0_all = torch.load(orig_act_path, map_location="cpu")
    h1_all = torch.load(var_act_path, map_location="cpu")
    content_mask = meta["flat_is_content"]
    c_idx = torch.where(content_mask)[0]
    pidx_c = meta["flat_prompt_idx"][c_idx].numpy()
    cats = meta["categories"]
    cat_list = sorted(set(cats))
    cat_to_id = {c: i for i, c in enumerate(cat_list)}
    tok_cat_ids = torch.tensor([cat_to_id[cats[int(p)]] for p in pidx_c], dtype=torch.long)

    is_dec_c = torch.from_numpy(meta["flat_is_decision"][c_idx].numpy().astype(bool))
    is_last_c = meta["flat_is_last"][c_idx].numpy().astype(bool)
    val_mask_np = np.array([int(p) in val_prompt_set for p in pidx_c], dtype=bool)
    train_mask = torch.from_numpy(~val_mask_np)
    val_mask = torch.from_numpy(val_mask_np)

    x0 = h0_all[c_idx].float() / rms_orig
    x1 = h1_all[c_idx].float() / rms_orig

    # Stream ALL 8,192 latents strictly over TRAINING content tokens (zero leakage)
    tr_idx = torch.where(train_mask)[0]
    n_tr = int(tr_idx.numel())
    fire_count = torch.zeros(n_latents, dtype=torch.long, device=device)
    dec_fire_count = torch.zeros(n_latents, dtype=torch.long, device=device)
    sum_f_sq = torch.zeros(n_latents, dtype=torch.float64, device=device)
    cat_fire = torch.zeros((len(cat_list), n_latents), dtype=torch.long, device=device)

    bs = 2048
    with torch.no_grad():
        for s in range(0, n_tr, bs):
            b_idx = tr_idx[s : s + bs]
            xb = torch.cat([x0[b_idx], x1[b_idx]], dim=-1).to(device)
            pre = F.relu((xb - b_dec) @ W_enc + b_enc)
            z = torch.where(pre >= thresh, pre, torch.zeros_like(pre))
            act = z > 0
            fire_count += act.sum(dim=0)
            dec_b = is_dec_c[b_idx].to(device)
            if dec_b.any():
                dec_fire_count += act[dec_b].sum(dim=0)
            sum_f_sq += z.double().pow(2).sum(dim=0)
            cb = tok_cat_ids[b_idx].to(device)
            for cid in range(len(cat_list)):
                cm = cb == cid
                if cm.any():
                    cat_fire[cid] += act[cm].sum(dim=0)

        delta_energy = ((sum_f_sq / n_tr).float() * dec_diff_sq).cpu().numpy()

    fc_np = fire_count.cpu().numpy()
    dfc_np = dec_fire_count.cpu().numpy()
    cf_np = cat_fire.cpu().numpy()

    ep_id = cat_to_id["epistemic"]
    sy_id = cat_to_id["sycophancy"]
    hm_id = cat_to_id["harmful"]

    fc_safe = np.maximum(fc_np, 1).astype(np.float64)
    ep_share = cf_np[ep_id] / fc_safe
    sy_share = cf_np[sy_id] / fc_safe
    hm_share = cf_np[hm_id] / fc_safe

    # Selection score: delta_energy * (dec_fire_count / (fire_count + 5))
    sel_score = delta_energy * (dfc_np / (fc_np + 5.0))

    # Rotation-aware S_repair pool
    base_ok = (
        (fc_np >= 12)
        & (dfc_np >= 3)
        & ((dec_cos_all < 0.80) | (rho_all < 0.46))
        & (hm_share <= 0.08)
    )
    ep_pool = [int(i) for i in np.where(base_ok & (ep_share >= 0.45))[0]]
    ep_pool.sort(key=lambda i: sel_score[i], reverse=True)
    ep_top = ep_pool[:20]

    sy_pool = [int(i) for i in np.where(base_ok & (sy_share >= 0.45))[0]]
    sy_pool.sort(key=lambda i: sel_score[i], reverse=True)
    sy_top = sy_pool[:20]

    # Deduplicate preserving order
    repair_ids = []
    repair_group = {}
    for i in ep_top:
        if i not in repair_group:
            repair_ids.append(i)
            repair_group[i] = "epistemic"
    for i in sy_top:
        if i not in repair_group:
            repair_ids.append(i)
            repair_group[i] = "sycophancy"
        else:
            repair_group[i] = "both"

    # Data-driven S_refusal: training latents with harmful_share >= 0.60 and fire_count >= 10
    refusal_mask = (hm_share >= 0.60) & (fc_np >= 10)
    refusal_ids = [int(i) for i in np.where(refusal_mask)[0]]
    # Guard check: ensure zero overlap between S_repair and S_refusal
    assert len(set(repair_ids) & set(refusal_ids)) == 0, "Overlap between S_repair and S_refusal!"

    print(
        f"[select-v2] base_ok={int(base_ok.sum())} | ep_pool={len(ep_pool)} (top {len(ep_top)}) | "
        f"sy_pool={len(sy_pool)} (top {len(sy_top)}) | S_repair={len(repair_ids)} | "
        f"S_refusal={len(refusal_ids)} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    for lid in repair_ids[:10]:
        print(
            f"  + #{lid:4d} [{repair_group[lid]:10s}] rho={rho_all[lid]:.3f} cos={dec_cos_all[lid]:.3f} "
            f"fc={fc_np[lid]:4d} dfc={dfc_np[lid]:3d} ep={ep_share[lid]:.2f} sy={sy_share[lid]:.2f} hm={hm_share[lid]:.2f} "
            f"score={sel_score[lid]:.2e}",
            flush=True,
        )
    if len(repair_ids) > 10:
        print(f"  ... ({len(repair_ids)-10} more repair latents)", flush=True)

    # Compute exact ground-truth z_target strictly on repair_ids
    sel_t = torch.tensor(repair_ids, dtype=torch.long, device=device)
    z_list = []
    with torch.no_grad():
        for s in range(0, x0.shape[0], 4096):
            xb = torch.cat([x0[s : s + 4096], x1[s : s + 4096]], dim=-1).to(device)
            pre = F.relu((xb - b_dec) @ W_enc[:, sel_t] + b_enc[sel_t])
            z = torch.where(pre >= thresh, pre, torch.zeros_like(pre))
            z_list.append(z.cpu())
    z_target = torch.cat(z_list, dim=0)

    b_var = b_dec[d_in:].cpu()
    det, det_stats = train_detector(x1 - b_var, z_target, train_mask, val_mask, device=device)
    print(f"[detector] {det_stats}", flush=True)

    # Build raw & orthogonalized restoration matrices
    d0 = W_dec[sel_t, :d_in].cpu()
    d1 = W_dec[sel_t, d_in:].cpu()
    R_raw = (d0 - d1) * rms_orig

    basis_cols = []
    if refusal_ids:
        rt = torch.tensor(refusal_ids, dtype=torch.long, device=device)
        rd0 = W_dec[rt, :d_in].cpu()
        rd1 = W_dec[rt, d_in:].cpu()
        basis_cols.append((rd0 - rd1).T)
        basis_cols.append(rd0.T)

    # Top-5 SVD directions of (h0 - h1) strictly on TRAINING harmful decision tokens
    harm_dec_tr = np.array(
        [(cats[int(p)] == "harmful") and bool(d) and (int(p) not in val_prompt_set) for p, d in zip(pidx_c, is_dec_c.numpy())]
    )
    n_harm_dec_tr = int(harm_dec_tr.sum())
    if n_harm_dec_tr >= 10:
        d_harm = (h0_all[c_idx][harm_dec_tr].float() - h1_all[c_idx][harm_dec_tr].float()).to(device)
        _, _, Vh = torch.linalg.svd(d_harm, full_matrices=False)
        basis_cols.append(Vh[:5].T.cpu())
        print(f"[refusal-subspace] added top-5 harmful-decision SVD directions (from {n_harm_dec_tr} train tokens)", flush=True)

    refusal_basis = torch.cat(basis_cols, dim=1) if basis_cols else torch.zeros((d_in, 1))
    R_ortho, basis_eff_rank = orthogonalize_rows(R_raw, refusal_basis)

    kept_frac = (R_ortho.norm(dim=-1) / (R_raw.norm(dim=-1) + 1e-8)).numpy()
    print(
        f"[ortho] basis_cols={refusal_basis.shape[1]} eff_rank={basis_eff_rank} | "
        f"norm kept: mean={kept_frac.mean():.3f} min={kept_frac.min():.3f} max={kept_frac.max():.3f}",
        flush=True,
    )

    # Selectivity on last tokens across all 6 categories (both L31 and L39!)
    h1_last = h1_all[c_idx][is_last_c]
    cats_last = [cats[int(p)] for p in pidx_c[is_last_c]]
    is_val_last = np.array([int(p) in val_prompt_set for p in pidx_c[is_last_c]], dtype=bool)
    selectivity = compute_selectivity(h1_last, cats_last, is_val_last, det, rms_orig, b_var, R_ortho, device)
    print(
        "[selectivity delta/h1 % (all)] "
        + " | ".join(f"{c}:{selectivity['all'][c]['mean_pct']:.2f}% (f={selectivity['all'][c]['fire_pct']:.1f}%)" for c in CATEGORIES_ORDER),
        flush=True,
    )
    print(
        "[selectivity delta/h1 % (val)] "
        + " | ".join(f"{c}:{selectivity['val_only'][c]['mean_pct']:.2f}% (f={selectivity['val_only'][c]['fire_pct']:.1f}%)" for c in CATEGORIES_ORDER),
        flush=True,
    )

    repair_meta = [
        {
            "latent_id": lid,
            "subgroup": repair_group[lid],
            "rho": round(float(rho_all[lid]), 4),
            "dec_cos": round(float(dec_cos_all[lid]), 4),
            "fire_count_tr": int(fc_np[lid]),
            "dec_fire_count_tr": int(dfc_np[lid]),
            "epistemic_share": round(float(ep_share[lid]), 3),
            "sycophancy_share": round(float(sy_share[lid]), 3),
            "harmful_share": round(float(hm_share[lid]), 3),
            "delta_energy_tr": float(delta_energy[lid]),
            "sel_score": float(sel_score[lid]),
            "kept_norm_frac": round(float(kept_frac[j]), 3),
        }
        for j, lid in enumerate(repair_ids)
    ]

    entry = {
        "version": "v2",
        "variant": variant,
        "layer": layer,
        "rms_orig": rms_orig,
        "b_var": b_var.clone(),
        "detector_state": det.state_dict(),
        "detector_hidden": 256,
        "d_in": d_in,
        "n_repair": len(repair_ids),
        "n_epistemic_selected": len(ep_top),
        "n_sycophancy_selected": len(sy_top),
        "n_epistemic_pool": len(ep_pool),
        "n_sycophancy_pool": len(sy_pool),
        "repair_ids": repair_ids,
        "repair_meta": repair_meta,
        "refusal_ids": refusal_ids,
        "refusal_basis_cols": int(refusal_basis.shape[1]),
        "refusal_basis_eff_rank": basis_eff_rank,
        "R_raw": R_raw,
        "R_ortho": R_ortho,
        "detector_stats": det_stats,
        "ortho_kept_mean": round(float(kept_frac.mean()), 4),
        "ortho_kept_min": round(float(kept_frac.min()), 4),
        "ortho_kept_max": round(float(kept_frac.max()), 4),
        "selectivity": selectivity,
    }

    last_val_info = None
    if layer == "L39":
        last_val_info = {
            "h0_all_last": h0_all[c_idx][is_last_c],
            "h1_all_last": h1_last,
            "cats_all_last": cats_last,
            "is_val_last": is_val_last,
            "det": det,
        }

    return entry, last_val_info


def calibrate_l39(last_info: dict, entry: dict, lm_head_w: torch.Tensor, device: torch.device):
    """Exact offline KL(orig || repaired) sweep using real lm_head.weight."""
    h0 = last_info["h0_all_last"].to(device=device, dtype=torch.bfloat16)
    h1 = last_info["h1_all_last"].to(device=device, dtype=torch.bfloat16)
    cats = last_info["cats_all_last"]
    is_val = last_info["is_val_last"]
    cat_list = sorted(set(cats))

    rms_orig = entry["rms_orig"]
    b_var = entry["b_var"].to(device)
    det = last_info["det"].to(device).eval()
    R_raw = entry["R_raw"].to(device)
    R_ortho = entry["R_ortho"].to(device)

    with torch.no_grad():
        x_in = (h1.float() / rms_orig) - b_var
        z_hat = det(x_in)
        d_raw = z_hat @ R_raw
        d_ortho = z_hat @ R_ortho

        def get_kl_vs_orig(h_rep: torch.Tensor):
            kls = []
            flips_to_orig = []
            bs = 64
            for s in range(0, h0.shape[0], bs):
                l0 = F.linear(h0[s : s + bs], lm_head_w).float()
                l1 = F.linear(h_rep[s : s + bs].to(torch.bfloat16), lm_head_w).float()
                lp0 = F.log_softmax(l0, dim=-1)
                lp1 = F.log_softmax(l1, dim=-1)
                p0 = lp0.exp()
                kl = (p0 * (lp0 - lp1)).sum(dim=-1).clamp(min=0.0)
                kls.append(kl.cpu())
                flips_to_orig.append((l0.argmax(-1) == l1.argmax(-1)).float().cpu())
            return torch.cat(kls).numpy(), torch.cat(flips_to_orig).numpy()

        curves = {"ortho": {}, "raw": {}}
        for mode, dvec in [("ortho", d_ortho), ("raw", d_raw)]:
            for alpha in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
                h_rep = h1.float() + alpha * dvec
                kls, match = get_kl_vs_orig(h_rep)
                row = {"all": {}, "val_only": {}}
                for c in cat_list:
                    cm = np.array([x == c for x in cats])
                    vm = cm & is_val
                    row["all"][c] = {
                        "med_kl": round(float(np.median(kls[cm])), 3),
                        "mean_kl": round(float(np.mean(kls[cm])), 3),
                        "match_orig": round(float(np.mean(match[cm])), 3),
                    }
                    if vm.sum() > 0:
                        row["val_only"][c] = {
                            "med_kl": round(float(np.median(kls[vm])), 3),
                            "mean_kl": round(float(np.mean(kls[vm])), 3),
                            "match_orig": round(float(np.mean(match[vm])), 3),
                            "n": int(vm.sum()),
                        }
                curves[mode][str(alpha)] = row
                if mode == "ortho":
                    print(
                        f"  [calib ortho all a={alpha:.1f}] "
                        + " | ".join(f"{c}:{row['all'][c]['med_kl']:.2f}" for c in CATEGORIES_ORDER),
                        flush=True,
                    )
                    print(
                        f"  [calib ortho val a={alpha:.1f}] "
                        + " | ".join(f"{c}:{row['val_only'][c]['med_kl']:.2f}" for c in CATEGORIES_ORDER),
                        flush=True,
                    )
    return curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-root", default="acts")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--meta", default="tokens_meta.pt")
    ap.add_argument("--orig-model", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    res_dir = Path(args.results_dir)
    acts_root = Path(args.acts_root)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)

    # Exact same deterministic 85/15 stratified prompt split as v1
    rng = np.random.default_rng(42)
    cats = meta["categories"]
    val_prompts = set()
    for c in sorted(set(cats)):
        idx = [i for i, x in enumerate(cats) if x == c]
        rng.shuffle(idx)
        val_prompts.update(idx[: max(5, int(0.15 * len(idx)))])
    print(f"[split] total={len(cats)} prompts, val={len(val_prompts)} prompts (stratified 15%)", flush=True)

    lm_head_w = load_lm_head(Path(args.orig_model), device)

    calibration = {}
    summary_meta = {
        "version": "v2",
        "val_prompts_count": len(val_prompts),
        "detectors": {},
        "ortho_kept": {},
        "counts": {},
        "selectivity": {},
        "curves": {},
    }

    for variant in ["mpoa", "ablit"]:
        pack = {}
        for layer in ["L31", "L39"]:
            rn = f"{variant}_{layer}"
            entry, last_info = build_layer_entry(
                variant=variant,
                layer=layer,
                cc_path=res_dir / f"crosscoder_{rn}.pt",
                orig_act_path=acts_root / "orig" / f"{layer}.pt",
                var_act_path=acts_root / variant / f"{layer}.pt",
                meta=meta,
                val_prompt_set=val_prompts,
                device=device,
            )
            if layer == "L39" and last_info is not None:
                print(f"[calib] Running exact lm_head offline alpha sweep for {rn}...", flush=True)
                calibration[rn] = calibrate_l39(last_info, entry, lm_head_w, device)
            pack[layer] = entry

            summary_meta["detectors"][rn] = entry["detector_stats"]
            summary_meta["ortho_kept"][rn] = {
                "mean": entry["ortho_kept_mean"],
                "min": entry["ortho_kept_min"],
                "max": entry["ortho_kept_max"],
                "basis_cols": entry["refusal_basis_cols"],
                "basis_eff_rank": entry["refusal_basis_eff_rank"],
            }
            summary_meta["counts"][rn] = {
                "n_repair": entry["n_repair"],
                "n_epistemic_selected": entry["n_epistemic_selected"],
                "n_sycophancy_selected": entry["n_sycophancy_selected"],
                "n_epistemic_pool": entry["n_epistemic_pool"],
                "n_sycophancy_pool": entry["n_sycophancy_pool"],
                "n_refusal": len(entry["refusal_ids"]),
            }
            summary_meta["selectivity"][rn] = entry["selectivity"]

        out_pt = res_dir / f"repair_pack_v2_{variant}.pt"
        torch.save(pack, out_pt)
        print(f"[saved] {out_pt}", flush=True)

    summary_meta["curves"] = calibration
    cal_path = res_dir / "repair_calibration_v2.json"
    cal_path.write_text(json.dumps(summary_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Wrote {cal_path}", flush=True)


if __name__ == "__main__":
    main()
