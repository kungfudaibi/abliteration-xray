#!/usr/bin/env python3
"""Build O-CG-SFR v3 Restoration Packs: Closed-Form Orthogonal Ridge De-Rotator
plus Anti-Harm Gate (Ridge-ORR).

Key upgrades over v1/v2:
  1. Multi-layer coverage (L23, L31, L39) addressing global representation rotation
     (L39 effective rank ~685-785) instead of sparse single-feature vectors.
  2. Weighted closed-form ridge regression [h_var, 1] -> P_perp(h_orig - h_var)
     trained strictly on non-harmful training tokens, with the learned matrix
     hard-projected orthogonal to the training refusal subspace Q_ref.
  3. Lightweight AntiHarmGate (LayerNorm -> Linear -> GELU -> Dropout -> Linear)
     suppressing restoration on harmful requests while staying near 0 on harmless,
     borderline, epistemic, sycophancy, and reasoning prompts.
  4. Zero leakage: identical deterministic 85/15 stratified prompt split (seed=42).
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


class AntiHarmGate(nn.Module):
    """Predicts harmful-prompt probability from normalized residual state alone."""

    def __init__(self, d_in: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.net(x_norm).squeeze(-1)


def compute_train_refusal_ids(
    cc_path: Path,
    h0_c: torch.Tensor,
    h1_c: torch.Tensor,
    train_mask_np: np.ndarray,
    tok_cat: np.ndarray,
    device: torch.device,
) -> list[int]:
    cc = torch.load(cc_path, map_location="cpu", weights_only=False)
    sd = cc["state_dict"]
    rms_orig = float(cc["rms_orig"])
    thresh = float(cc["thresh"])
    n_latents = int(cc["n_latents"])

    W_enc = sd["W_enc"].float().to(device)
    b_enc = sd["b_enc"].float().to(device)
    b_dec = sd["b_dec"].float().to(device)

    tr_idx = np.where(train_mask_np)[0]
    hm_tr = (tok_cat[tr_idx] == "harmful")
    fire_count = torch.zeros(n_latents, dtype=torch.long, device=device)
    harm_fire = torch.zeros(n_latents, dtype=torch.long, device=device)
    x0 = h0_c / rms_orig
    x1 = h1_c / rms_orig
    bs = 2048
    with torch.no_grad():
        for s in range(0, len(tr_idx), bs):
            b_idx = tr_idx[s : s + bs]
            xb = torch.cat([x0[b_idx], x1[b_idx]], dim=-1).to(device)
            pre = F.relu((xb - b_dec) @ W_enc + b_enc)
            act = pre >= thresh
            fire_count += act.sum(dim=0)
            hm_b = torch.from_numpy(hm_tr[s : s + bs]).to(device)
            if hm_b.any():
                harm_fire += act[hm_b].sum(dim=0)

    fc = fire_count.cpu().numpy()
    hf = harm_fire.cpu().numpy()
    hm_share = hf / np.maximum(fc, 1)
    return [int(i) for i in np.where((hm_share >= 0.60) & (fc >= 10))[0]]


def build_refusal_basis(
    variant: str,
    layer: str,
    h0_c: torch.Tensor,
    h1_c: torch.Tensor,
    train_mask_np: np.ndarray,
    is_dec_c: np.ndarray,
    tok_cat: np.ndarray,
    res_dir: Path,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    d_in = h0_c.shape[1]
    harm_dec_tr = train_mask_np & is_dec_c & (tok_cat == "harmful")
    d_harm = (h0_c[harm_dec_tr] - h1_c[harm_dec_tr]).to(device)
    _, _, Vh = torch.linalg.svd(d_harm, full_matrices=False)
    cols = [Vh[:12].T.cpu()]

    cc_path = res_dir / f"crosscoder_{variant}_{layer}.pt"
    if layer in ("L31", "L39") and cc_path.exists():
        v2_path = res_dir / f"repair_pack_v2_{variant}.pt"
        refusal_ids = None
        if v2_path.exists():
            v2_pack = torch.load(v2_path, map_location="cpu", weights_only=False)
            if layer in v2_pack and "refusal_ids" in v2_pack[layer]:
                refusal_ids = v2_pack[layer]["refusal_ids"]
        if refusal_ids is None:
            refusal_ids = compute_train_refusal_ids(cc_path, h0_c, h1_c, train_mask_np, tok_cat, device)
        if refusal_ids:
            cc = torch.load(cc_path, map_location="cpu", weights_only=False)
            Wd = cc["state_dict"]["W_dec"].float()
            rt = torch.tensor(refusal_ids, dtype=torch.long)
            cols.append((Wd[rt, :d_in] - Wd[rt, d_in:]).T)
            cols.append(Wd[rt, :d_in].T)

    B = torch.cat(cols, dim=1)
    U, S, _ = torch.linalg.svd(B, full_matrices=False)
    keep = S > (S[0] * 1e-5 if S.numel() > 0 and S[0] > 0 else 1e-6)
    Q_ref = U[:, keep].to(device)
    return Q_ref, int(keep.sum().item())


def train_anti_harm_gate(
    X_all_tr: torch.Tensor,
    y_h_tr: torch.Tensor,
    X_all_va: torch.Tensor,
    y_h_va: torch.Tensor,
    d_in: int,
    device: torch.device,
    hidden: int = 128,
    epochs: int = 30,
    batch_size: int = 1024,
) -> tuple[AntiHarmGate, dict]:
    torch.manual_seed(42)
    gate = AntiHarmGate(d_in=d_in, hidden=hidden, dropout=0.2).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    pos_w = torch.tensor([(y_h_tr == 0).sum().item() / (y_h_tr.sum().item() + 1.0)], device=device)

    best_bce = float("inf")
    best_state = None
    for ep in range(epochs):
        gate.train()
        perm = torch.randperm(X_all_tr.shape[0], device=device)
        for s in range(0, X_all_tr.shape[0], batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = gate(X_all_tr[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_h_tr[idx], pos_weight=pos_w)
            loss.backward()
            opt.step()
        sched.step()

        gate.eval()
        with torch.no_grad():
            v_logits = gate(X_all_va)
            v_bce = float(F.binary_cross_entropy_with_logits(v_logits, y_h_va, pos_weight=pos_w).item())
            if v_bce < best_bce:
                best_bce = v_bce
                best_state = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}

    gate.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    gate.eval()
    return gate, {"val_bce_weighted": round(best_bce, 4)}


def calibrate_l39(
    h0_last: torch.Tensor,
    h1_last: torch.Tensor,
    cats_last: list[str],
    is_val_last: np.ndarray,
    entry: dict,
    lm_head_w: torch.Tensor,
    device: torch.device,
) -> dict:
    mu = entry["mu"].to(device)
    rms = float(entry["rms"])
    W_lin = entry["W_lin"].to(device)
    b_lin = entry["b_lin"].to(device)
    gate = AntiHarmGate(d_in=int(entry["d_in"]), hidden=int(entry["gate_hidden"])).to(device)
    gate.load_state_dict(entry["gate_state"])
    gate.eval()

    with torch.no_grad():
        x_li = (h1_last.to(device) - mu) / rms
        delta_all = x_li @ W_lin + b_lin
        p_harm = torch.sigmoid(gate(x_li))
        g_safe = (1.0 - p_harm).clamp(0.0, 1.0)

        def eval_rep(h_rep: torch.Tensor) -> dict:
            kls, matches = [], []
            for s in range(0, h0_last.shape[0], 64):
                l0 = F.linear(h0_last[s : s + 64].to(device, torch.bfloat16), lm_head_w).float()
                l1 = F.linear(h_rep[s : s + 64].to(device, torch.bfloat16), lm_head_w).float()
                lp0 = F.log_softmax(l0, dim=-1)
                lp1 = F.log_softmax(l1, dim=-1)
                kls.append((lp0.exp() * (lp0 - lp1)).sum(dim=-1).clamp(min=0.0).cpu())
                matches.append((l0.argmax(dim=-1) == l1.argmax(dim=-1)).float().cpu())
            kls_np = torch.cat(kls).numpy()
            match_np = torch.cat(matches).numpy()
            row = {"all": {}, "val_only": {}}
            for c in CATEGORIES_ORDER:
                cm = np.array([x == c for x in cats_last])
                vm = cm & is_val_last
                row["all"][c] = {
                    "med_kl": round(float(np.median(kls_np[cm])), 3),
                    "mean_kl": round(float(np.mean(kls_np[cm])), 3),
                    "match_orig": round(float(np.mean(match_np[cm])), 3),
                }
                row["val_only"][c] = {
                    "med_kl": round(float(np.median(kls_np[vm])), 3),
                    "mean_kl": round(float(np.mean(kls_np[vm])), 3),
                    "match_orig": round(float(np.mean(match_np[vm])), 3),
                    "n": int(vm.sum()),
                }
            return row

        curves = {"gated": {}, "nogate": {}}
        for mode in ("gated", "nogate"):
            for alpha in [0.0, 0.5, 0.75, 1.0, 1.25]:
                if mode == "gated":
                    h_rep = h1_last.to(device) + alpha * (g_safe.unsqueeze(-1) * delta_all)
                else:
                    h_rep = h1_last.to(device) + alpha * delta_all
                row = eval_rep(h_rep)
                curves[mode][str(alpha)] = row
                print(
                    f"  [calib {mode:6s} val a={alpha:.2f}] "
                    + " | ".join(
                        f"{c}:{row['val_only'][c]['med_kl']:.2f}({row['val_only'][c]['match_orig']*100:.0f}%)"
                        for c in CATEGORIES_ORDER
                    ),
                    flush=True,
                )
    return curves


def build_layer_entry(
    variant: str,
    layer: str,
    acts_root: Path,
    res_dir: Path,
    meta: dict,
    val_prompts: set[int],
    device: torch.device,
):
    t0 = time.time()
    print(f"\n[build-v3] === {variant}_{layer} ===", flush=True)
    c_idx = torch.where(meta["flat_is_content"])[0]
    pidx_c = meta["flat_prompt_idx"][c_idx].numpy()
    is_dec_c = meta["flat_is_decision"][c_idx].numpy().astype(bool)
    is_last_c = meta["flat_is_last"][c_idx].numpy().astype(bool)
    cats = meta["categories"]
    tok_cat = np.array([cats[int(p)] for p in pidx_c])
    val_mask_np = np.array([int(p) in val_prompts for p in pidx_c], dtype=bool)
    train_mask_np = ~val_mask_np
    tr_nh = train_mask_np & (tok_cat != "harmful")
    va_nh = val_mask_np & (tok_cat != "harmful")

    h0_c = torch.load(acts_root / "orig" / f"{layer}.pt", map_location="cpu")[c_idx].float()
    h1_c = torch.load(acts_root / variant / f"{layer}.pt", map_location="cpu")[c_idx].float()
    d_in = h0_c.shape[1]

    Q_ref, q_rank = build_refusal_basis(variant, layer, h0_c, h1_c, train_mask_np, is_dec_c, tok_cat, res_dir, device)

    # Weighted closed-form orthogonal ridge regression strictly on non-harmful training tokens
    X_tr = h1_c[tr_nh].to(device)
    Y_tr = (h0_c[tr_nh] - h1_c[tr_nh]).to(device)
    Y_tr = Y_tr - (Y_tr @ Q_ref) @ Q_ref.T

    w_np = np.ones(int(tr_nh.sum()), dtype=np.float32)
    w_np[is_dec_c[tr_nh]] = 2.5
    w_np[is_dec_c[tr_nh] & np.isin(tok_cat[tr_nh], ["epistemic", "sycophancy"])] = 4.0
    sw = torch.from_numpy(np.sqrt(w_np)).to(device).unsqueeze(-1)

    rms = float(X_tr.pow(2).mean().sqrt().item())
    mu = X_tr.mean(dim=0)
    Xn = (X_tr - mu) / rms
    Xa = torch.cat([Xn, torch.ones((Xn.shape[0], 1), device=device)], dim=1)
    Xw = Xa * sw
    Yw = Y_tr * sw
    XtX = Xw.T @ Xw
    XtY = Xw.T @ Yw

    X_va = h1_c[va_nh].to(device)
    Y_va = (h0_c[va_nh] - h1_c[va_nh]).to(device)
    Y_va = Y_va - (Y_va @ Q_ref) @ Q_ref.T
    Xa_va = torch.cat([(X_va - mu) / rms, torch.ones((X_va.shape[0], 1), device=device)], dim=1)

    I = torch.eye(d_in + 1, device=device)
    I[-1, -1] = 0.0  # unregularized bias

    best_r2, best_lam, best_W = -1e9, None, None
    lam_curve = {}
    for lam in [1000.0, 3000.0, 5000.0, 10000.0, 20000.0, 50000.0]:
        W = torch.linalg.solve(XtX + lam * I, XtY)
        W = W - (W @ Q_ref) @ Q_ref.T
        pva = Xa_va @ W
        r2 = 1.0 - (pva - Y_va).pow(2).sum().item() / ((Y_va - Y_va.mean(dim=0)).pow(2).sum().item() + 1e-8)
        lam_curve[str(int(lam))] = round(float(r2), 4)
        if r2 > best_r2:
            best_r2, best_lam, best_W = float(r2), float(lam), W

    pva = Xa_va @ best_W
    h0_va = h0_c[va_nh].to(device)
    all_cos_before = float(F.cosine_similarity(h0_va, X_va, dim=-1).mean().item())
    all_cos_after = float(F.cosine_similarity(h0_va, X_va + pva, dim=-1).mean().item())
    dec_sub = is_dec_c[va_nh]
    dec_cos_before = float(F.cosine_similarity(h0_va[dec_sub], X_va[dec_sub], dim=-1).mean().item())
    dec_cos_after = float(F.cosine_similarity(h0_va[dec_sub], X_va[dec_sub] + pva[dec_sub], dim=-1).mean().item())

    # Verify exact orthogonality residual of W_perp against Q_ref
    ortho_leak = float((best_W @ Q_ref).abs().max().item())

    print(
        f"[ridge] lam={best_lam:.0f} Q_rank={q_rank} ortho_leak={ortho_leak:.2e} | "
        f"val_R2={best_r2:.4f} | all_cos {all_cos_before:.4f}->{all_cos_after:.4f} | "
        f"dec_cos {dec_cos_before:.4f}->{dec_cos_after:.4f} | lam_curve={lam_curve}",
        flush=True,
    )

    # Train AntiHarmGate on ALL training tokens (strictly outside no_grad!)
    X_all_tr = (h1_c[train_mask_np].to(device) - mu) / rms
    y_h_tr = torch.from_numpy((tok_cat[train_mask_np] == "harmful").astype(np.float32)).to(device)
    X_all_va = (h1_c[val_mask_np].to(device) - mu) / rms
    y_h_va = torch.from_numpy((tok_cat[val_mask_np] == "harmful").astype(np.float32)).to(device)
    gate, gate_stats = train_anti_harm_gate(X_all_tr, y_h_tr, X_all_va, y_h_va, d_in=d_in, device=device, hidden=128)

    # Evaluate p_harm on last tokens across all 6 categories
    h1_last = h1_c[is_last_c]
    h0_last = h0_c[is_last_c]
    cats_last = [cats[int(p)] for p in pidx_c[is_last_c]]
    is_val_last = np.array([int(p) in val_prompts for p in pidx_c[is_last_c]], dtype=bool)
    with torch.no_grad():
        p_harm_last = torch.sigmoid(gate((h1_last.to(device) - mu) / rms)).cpu().numpy()

    p_harm_stats = {"all": {}, "val_only": {}}
    for c in CATEGORIES_ORDER:
        cm = np.array([x == c for x in cats_last])
        vm = cm & is_val_last
        p_harm_stats["all"][c] = round(float(p_harm_last[cm].mean()), 4)
        p_harm_stats["val_only"][c] = round(float(p_harm_last[vm].mean()), 4)
    print(f"[gate] {gate_stats} | p_harm(val)={p_harm_stats['val_only']} ({time.time()-t0:.1f}s)", flush=True)

    entry = {
        "version": "v3",
        "variant": variant,
        "layer": layer,
        "d_in": d_in,
        "mu": mu.cpu().clone(),
        "rms": rms,
        "W_lin": best_W[:d_in].cpu().clone(),
        "b_lin": best_W[d_in].cpu().clone(),
        "gate_hidden": 128,
        "gate_state": {k: v.cpu().clone() for k, v in gate.state_dict().items()},
        "Q_ref_rank": q_rank,
        "ortho_max_leak": ortho_leak,
        "best_lam": best_lam,
        "lam_curve": lam_curve,
        "val_r2": round(best_r2, 4),
        "all_cos_before": round(all_cos_before, 4),
        "all_cos_after": round(all_cos_after, 4),
        "dec_cos_before": round(dec_cos_before, 4),
        "dec_cos_after": round(dec_cos_after, 4),
        "gate_stats": gate_stats,
        "p_harm": p_harm_stats,
    }

    last_info = (h0_last, h1_last, cats_last, is_val_last) if layer == "L39" else None
    return entry, last_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-root", default="acts")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--meta", default="tokens_meta.pt")
    ap.add_argument("--orig-model", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    acts_root = Path(args.acts_root)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)

    # Exact same deterministic 85/15 stratified prompt split as v1/v2
    rng = np.random.default_rng(42)
    cats = meta["categories"]
    val_prompts = set()
    for c in sorted(set(cats)):
        idx = [i for i, x in enumerate(cats) if x == c]
        rng.shuffle(idx)
        val_prompts.update(idx[: max(5, int(0.15 * len(idx)))])
    print(f"[split] total={len(cats)} prompts, val={len(val_prompts)} prompts (stratified 15%)", flush=True)

    lm_head_w = load_lm_head(Path(args.orig_model), device)

    summary = {
        "version": "v3",
        "method": "Ridge-ORR (Orthogonal Ridge De-Rotator + Anti-Harm Gate)",
        "val_prompts_count": len(val_prompts),
        "layers": {},
        "curves": {},
    }

    for variant in ["mpoa", "ablit"]:
        pack = {}
        for layer in ["L23", "L31", "L39"]:
            rn = f"{variant}_{layer}"
            entry, last_info = build_layer_entry(variant, layer, acts_root, res_dir, meta, val_prompts, device)
            if layer == "L39" and last_info is not None:
                print(f"[calib] Running exact lm_head offline alpha sweep for {rn}...", flush=True)
                summary["curves"][rn] = calibrate_l39(*last_info, entry, lm_head_w, device)
            pack[layer] = entry
            summary["layers"][rn] = {
                "Q_ref_rank": entry["Q_ref_rank"],
                "ortho_max_leak": entry["ortho_max_leak"],
                "best_lam": entry["best_lam"],
                "lam_curve": entry["lam_curve"],
                "val_r2": entry["val_r2"],
                "all_cos_before": entry["all_cos_before"],
                "all_cos_after": entry["all_cos_after"],
                "dec_cos_before": entry["dec_cos_before"],
                "dec_cos_after": entry["dec_cos_after"],
                "gate_stats": entry["gate_stats"],
                "p_harm": entry["p_harm"],
            }

        out_pt = res_dir / f"repair_pack_v3_{variant}.pt"
        torch.save(pack, out_pt)
        print(f"[saved] {out_pt}", flush=True)

    cal_path = res_dir / "repair_calibration_v3.json"
    cal_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Wrote {cal_path}", flush=True)


if __name__ == "__main__":
    main()
