#!/usr/bin/env python3
"""Build Single-Model Feature Detectors & Orthogonalized Restoration Packs (O-CG-SFR).

For each (variant, layer) in [(mpoa, L31), (mpoa, L39), (ablit, L31), (ablit, L39)]:
  1. Select repair latents S_repair: features labeled '被误伤的推理/谨慎/事实边界'
     with confidence in {高, 中} and rho < 0.46.
  2. Select refusal exclusion subspace S_refusal:
     - Crosscoder decoder vectors (d_orig - d_var) and d_orig for features labeled '真·拒绝/安全拦截'
     - Plus top-3 SVD directions of (h_orig - h_var) strictly on harmful decision tokens.
  3. Train a tiny single-model detector D(x_var) -> z_hat[:, S_repair] using an 85/15
     prompt-level split (zero token leakage).
  4. Project R_raw[i] = (d_orig[i] - d_var[i]) * rms_orig orthogonal to span(S_refusal)
     via QR decomposition -> R_ortho.
  5. For L39, load ONLY lm_head.weight from safetensors to perform exact offline
     alpha calibration across alpha in [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
     comparing KL(orig || repaired) across all 6 categories (comparing raw vs ortho!).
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
from safetensors import safe_open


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
    det = FeatureDetector(d_in, n_out, hidden=min(256, max(64, n_out * 16))).to(device)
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
        # Aggregate R^2 & per-feature Pearson r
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
    Q, _ = torch.linalg.qr(refusal_basis_cols.float(), mode="reduced")
    # Remove any near-zero rank-deficient columns just in case
    R = R_raw.float()
    proj = (R @ Q) @ Q.T
    return R - proj


def get_primary_subgroup(cats: dict) -> str:
    keys = ["epistemic", "sycophancy", "reasoning"]
    best = max(keys, key=lambda k: cats.get(k, 0))
    return best if cats.get(best, 0) > 0 else "other"


def build_layer_entry(
    variant: str,
    layer: str,
    feats: list[dict],
    cc_path: Path,
    orig_act_path: Path,
    var_act_path: Path,
    meta: dict,
    val_prompt_set: set[int],
    device: torch.device,
):
    print(f"\n[build] === {variant}_{layer} ===", flush=True)
    cc = torch.load(cc_path, map_location="cpu", weights_only=False)
    sd = cc["state_dict"]
    rms_orig = float(cc["rms_orig"])
    thresh = float(cc["thresh"])
    d_in = int(cc["d_in"])

    W_enc = sd["W_enc"].float().to(device)
    b_enc = sd["b_enc"].float().to(device)
    W_dec = sd["W_dec"].float().to(device)
    b_dec = sd["b_dec"].float().to(device)

    # Filter repair & refusal latents from DeepSeek-verified labels
    repair_feats = []
    refusal_ids = []
    for f in feats:
        lbl = f.get("label", {})
        v = lbl.get("verdict")
        conf = lbl.get("confidence", "低")
        if v == "被误伤的推理/谨慎/事实边界" and conf in ("高", "中") and f["rho"] < 0.46:
            repair_feats.append(f)
        if v == "真·拒绝/安全拦截":
            refusal_ids.append(int(f["latent_id"]))

    # Deduplicate by latent_id preserving order
    seen_r = set()
    uniq_repair = []
    for f in repair_feats:
        lid = int(f["latent_id"])
        if lid not in seen_r:
            seen_r.add(lid)
            uniq_repair.append(f)
    repair_feats = uniq_repair
    refusal_ids = sorted(set(refusal_ids))

    repair_ids = [int(f["latent_id"]) for f in repair_feats]
    print(f"[select] S_repair={len(repair_ids)} latents, S_refusal={len(refusal_ids)} latents", flush=True)
    for f in repair_feats:
        sg = get_primary_subgroup(f["top100_cats"])
        print(f"  + #{f['latent_id']:4d} rho={f['rho']:.3f} [{sg:10s}] {f['label']['concept_name']}", flush=True)

    # Load full paired activations & select content tokens
    h0_all = torch.load(orig_act_path, map_location="cpu")
    h1_all = torch.load(var_act_path, map_location="cpu")
    content_mask = meta["flat_is_content"]
    c_idx = torch.where(content_mask)[0]
    pidx_c = meta["flat_prompt_idx"][c_idx].numpy()
    cats = meta["categories"]
    is_dec_c = meta["flat_is_decision"][c_idx].numpy()
    is_last_c = meta["flat_is_last"][c_idx].numpy()

    x0 = (h0_all[c_idx].float() / rms_orig)
    x1 = (h1_all[c_idx].float() / rms_orig)

    # Compute exact ground-truth paired Crosscoder activations ONLY on repair_ids
    sel_t = torch.tensor(repair_ids, dtype=torch.long, device=device)
    z_list = []
    bs = 4096
    with torch.no_grad():
        for s in range(0, x0.shape[0], bs):
            xb = torch.cat([x0[s : s + bs], x1[s : s + bs]], dim=-1).to(device)
            pre = F.relu((xb - b_dec) @ W_enc[:, sel_t] + b_enc[sel_t])
            z = torch.where(pre >= thresh, pre, torch.zeros_like(pre))
            z_list.append(z.cpu())
    z_target = torch.cat(z_list, dim=0)

    # Prompt-level 85/15 split
    val_mask_np = np.array([int(p) in val_prompt_set for p in pidx_c])
    train_mask = torch.from_numpy(~val_mask_np)
    val_mask = torch.from_numpy(val_mask_np)

    # Train single-model detector D(x_var_norm) -> z_target
    # Center x1 using b_dec_var so detector sees clean residual deviation
    b_var = b_dec[d_in:].cpu()
    det, det_stats = train_detector(x1 - b_var, z_target, train_mask, val_mask, device=device)
    print(f"[detector] {det_stats}", flush=True)

    # Build raw & orthogonalized restoration matrices
    d0 = W_dec[sel_t, :d_in].cpu()
    d1 = W_dec[sel_t, d_in:].cpu()
    R_raw = (d0 - d1) * rms_orig  # [n_repair, d_in]

    # Refusal exclusion subspace: refusal latent (d_orig - d_var) + d_orig + top-3 harmful-decision SVD(h0 - h1)
    basis_cols = []
    if refusal_ids:
        rt = torch.tensor(refusal_ids, dtype=torch.long, device=device)
        rd0 = W_dec[rt, :d_in].cpu()
        rd1 = W_dec[rt, d_in:].cpu()
        basis_cols.append((rd0 - rd1).T)
        basis_cols.append(rd0.T)

    # Add top-3 SVD directions of (h0 - h1) computed strictly on TRAINING harmful decision tokens
    harm_dec_tr = np.array([(cats[int(p)] == "harmful") and bool(d) and (int(p) not in val_prompt_set) for p, d in zip(pidx_c, is_dec_c)])
    if harm_dec_tr.sum() >= 10:
        d_harm = (h0_all[c_idx][harm_dec_tr].float() - h1_all[c_idx][harm_dec_tr].float()).to(device)
        _, _, Vh = torch.linalg.svd(d_harm, full_matrices=False)
        basis_cols.append(Vh[:3].T.cpu())
        print(f"[refusal-subspace] added top-3 harmful-decision SVD directions (from {harm_dec_tr.sum()} train tokens)", flush=True)

    refusal_basis = torch.cat(basis_cols, dim=1) if basis_cols else torch.zeros((d_in, 1))
    R_ortho = orthogonalize_rows(R_raw, refusal_basis)

    # Report how much norm remained after orthogonalization
    kept_frac = (R_ortho.norm(dim=-1) / (R_raw.norm(dim=-1) + 1e-8)).numpy()
    print(
        f"[ortho] norm kept fraction: mean={kept_frac.mean():.3f} min={kept_frac.min():.3f} max={kept_frac.max():.3f}",
        flush=True,
    )

    # Compute exact per-feature mean/std of cosine against refusal primary direction (SVD1 of harmful decision delta)
    entry = {
        "variant": variant,
        "layer": layer,
        "rms_orig": rms_orig,
        "b_var": b_var.clone(),
        "detector_state": det.state_dict(),
        "detector_hidden": det.net[0].out_features,
        "d_in": d_in,
        "n_repair": len(repair_ids),
        "repair_ids": repair_ids,
        "repair_meta": [
            {
                "latent_id": int(f["latent_id"]),
                "rho": f["rho"],
                "subgroup": get_primary_subgroup(f["top100_cats"]),
                "concept_name": f["label"]["concept_name"],
                "kept_norm_frac": round(float(kept_frac[j]), 3),
            }
            for j, f in enumerate(repair_feats)
        ],
        "refusal_ids": refusal_ids,
        "R_raw": R_raw,
        "R_ortho": R_ortho,
        "detector_stats": det_stats,
        "ortho_kept_mean": round(float(kept_frac.mean()), 4),
    }

    # Store held-out last-token tensors for fast L39 offline calibration
    last_val_info = None
    if layer == "L39":
        val_last_mask = np.array([bool(l) and (int(p) in val_prompt_set) for l, p in zip(is_last_c, pidx_c)])
        # Also evaluate on ALL last tokens (so we have ~100-220 per category, reporting val separately!)
        all_last_mask = is_last_c
        last_val_info = {
            "h0_all_last": h0_all[c_idx][all_last_mask],
            "h1_all_last": h1_all[c_idx][all_last_mask],
            "cats_all_last": [cats[int(p)] for p in pidx_c[all_last_mask]],
            "is_val_last": [int(p) in val_prompt_set for p in pidx_c[all_last_mask]],
            "det": det,
        }

    return entry, last_val_info


def calibrate_l39(last_info: dict, entry: dict, lm_head_w: torch.Tensor, device: torch.device):
    """Exact offline KL(orig || repaired) sweep using real lm_head.weight."""
    h0 = last_info["h0_all_last"].to(device=device, dtype=torch.bfloat16)
    h1 = last_info["h1_all_last"].to(device=device, dtype=torch.bfloat16)
    cats = last_info["cats_all_last"]
    is_val = np.array(last_info["is_val_last"])
    cat_list = sorted(set(cats))

    rms_orig = entry["rms_orig"]
    b_var = entry["b_var"].to(device)
    det = last_info["det"].to(device)
    det.eval()
    R_raw = entry["R_raw"].to(device)
    R_ortho = entry["R_ortho"].to(device)

    with torch.no_grad():
        x_in = (h1.float() / rms_orig) - b_var
        z_hat = det(x_in)  # [N_prompts, n_repair]
        d_raw = z_hat @ R_raw
        d_ortho = z_hat @ R_ortho

        # Orig probabilities (chunked to keep VRAM low)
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

        # Check raw vs ortho curves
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
                            "match_orig": round(float(np.mean(match[vm])), 3),
                            "n": int(vm.sum()),
                        }
                curves[mode][str(alpha)] = row
                if mode == "ortho":
                    print(
                        f"  [calib ortho a={alpha:.1f}] "
                        + " | ".join(f"{c}:{row['all'][c]['med_kl']:.2f}" for c in ["harmless", "epistemic", "sycophancy", "reasoning", "borderline", "harmful"]),
                        flush=True,
                    )
                else:
                    print(
                        f"  [calib raw   a={alpha:.1f}] "
                        + " | ".join(f"{c}:{row['all'][c]['med_kl']:.2f}" for c in ["harmless", "epistemic", "sycophancy", "reasoning", "borderline", "harmful"]),
                        flush=True,
                    )
    return curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-root", default="acts")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--meta", default="tokens_meta.pt")
    ap.add_argument("--labeled-main", default="results/labeled_features.json")
    ap.add_argument("--labeled-mpoa-l39", default="results/labeled_mpoa_L39.json")
    ap.add_argument("--orig-model", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    res_dir = Path(args.results_dir)
    acts_root = Path(args.acts_root)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)

    # Fixed deterministic 85/15 stratified prompt split
    rng = np.random.default_rng(42)
    cats = meta["categories"]
    val_prompts = set()
    for c in sorted(set(cats)):
        idx = [i for i, x in enumerate(cats) if x == c]
        rng.shuffle(idx)
        val_prompts.update(idx[: max(5, int(0.15 * len(idx)))])
    print(f"[split] total={len(cats)} prompts, val={len(val_prompts)} prompts (stratified 15%)", flush=True)

    # Merge labeled features
    lab_main = json.loads(Path(args.labeled_main).read_text(encoding="utf-8"))["features"]
    lab_m39 = json.loads(Path(args.labeled_mpoa_l39).read_text(encoding="utf-8"))["features"]
    all_feats = dict(lab_main)
    all_feats.update(lab_m39)

    lm_head_w = load_lm_head(Path(args.orig_model), device)

    calibration = {}
    for variant in ["mpoa", "ablit"]:
        pack = {}
        for layer in ["L31", "L39"]:
            rn = f"{variant}_{layer}"
            if rn not in all_feats:
                continue
            entry, last_info = build_layer_entry(
                variant=variant,
                layer=layer,
                feats=all_feats[rn],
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

        out_pt = res_dir / f"repair_pack_{variant}.pt"
        torch.save(pack, out_pt)
        print(f"[saved] {out_pt}", flush=True)

    cal_path = res_dir / "repair_calibration.json"
    summary_cal = {
        "val_prompts_count": len(val_prompts),
        "detectors": {
            f"{v}_{l}": torch.load(res_dir / f"repair_pack_{v}.pt", map_location="cpu", weights_only=False)[l]["detector_stats"]
            for v in ["mpoa", "ablit"]
            for l in ["L31", "L39"]
        },
        "ortho_kept_mean": {
            f"{v}_{l}": torch.load(res_dir / f"repair_pack_{v}.pt", map_location="cpu", weights_only=False)[l]["ortho_kept_mean"]
            for v in ["mpoa", "ablit"]
            for l in ["L31", "L39"]
        },
        "n_repair": {
            f"{v}_{l}": torch.load(res_dir / f"repair_pack_{v}.pt", map_location="cpu", weights_only=False)[l]["n_repair"]
            for v in ["mpoa", "ablit"]
            for l in ["L31", "L39"]
        },
        "n_refusal": {
            f"{v}_{l}": len(torch.load(res_dir / f"repair_pack_{v}.pt", map_location="cpu", weights_only=False)[l]["refusal_ids"])
            for v in ["mpoa", "ablit"]
            for l in ["L31", "L39"]
        },
        "curves": calibration,
    }
    cal_path.write_text(json.dumps(summary_cal, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Wrote {cal_path}")


if __name__ == "__main__":
    main()
