#!/usr/bin/env python3
"""Render an evidence-backed Markdown X-ray report from diagnostics.json
and labeled_features.json (zero manual transcription).
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def render_report(results_dir: Path, out_file: Path, model_name: str) -> None:
    diag = json.loads((results_dir / "diagnostics.json").read_text(encoding="utf-8"))
    lab = json.loads((results_dir / "labeled_features.json").read_text(encoding="utf-8"))

    lines: list[str] = []
    a = lines.append

    a(f"# {model_name} 消融 X 光报告（Route A）")
    a("")
    a(f"> 对 **`orig` (`{model_name}`)**、**`ablit`**、**`mpoa`** 三组权重的残差流配对提取、精确词表 KL/翻转诊断与 **Paired BatchTopK Crosscoder** 语义解剖。")
    a("")
    a("## 1. 实验设定与质量校验")
    a("")
    a(f"- **分层双语探针语料**：共 **`{diag['n_prompts']}`** 条 prompt（`enable_thinking=False`，直达回复/拒答起手决策位）：")
    a(f"  - 类别分布：{json.dumps(diag['category_counts'], ensure_ascii=False)}")
    a("- **激活抓取位置**：跳过 4 流 Hyper-Connections 拼接态，抓取单流语义态：`L23`（60% 深度）、`L31`（80% 深度）、`L39`（100% 深度）及全词表决策位 logits。")
    a(f"- **Token 统计**：总非 pad token `{diag['n_tokens']:,}`，剔除重复系统模板前缀后用于 Crosscoder 训练的纯语义内容 token 零 NaN/Inf。")
    a("- **Crosscoder 质量**（联合列归一化保留范数比 $\\rho_i$）：")
    a("")
    a("| 运行 | `R²_orig` | `R²_var` | Dead 比例 | 活跃特征 | 被削弱 (`ρ<0.42`) | 被放大 (`ρ>0.58`) | 明显旋转 (`cos<0.85`) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rn, s in lab["summaries"].items():
        a(
            f"| `{rn}` | `{s['full_r2_orig']:.4f}` | `{s['full_r2_var']:.4f}` | "
            f"`{s['full_dead_frac']*100:.2f}%` | `{s['active_latents_ge10']}` | "
            f"`{s['n_suppressed_lt042']}` | `{s['n_amplified_gt058']}` | `{s['n_rotated_cos_lt085']}` |"
        )
    a("")
    n_total = sum(len(fs) for fs in lab["features"].values())
    n_ok = sum(
        1
        for fs in lab["features"].values()
        for f in fs
        if f.get("label", {}).get("concept_name") != "标注失败"
    )
    a(f"- **自动语义标注（Auto-Interp）**：对导出的 `{n_total}` 个特征做基于实际 Top-8 激活上下文的语义分类，成功标注 **`{n_ok}/{n_total}`**。")
    a("")
    a("---")
    a("")
    a("## 2. 核心发现一：KL 散度在“日常无害”上掩盖了严重内伤")
    a("")
    a("| 类别 | `ablit` 中位 KL | `ablit` Flip 率 | `ablit` ΔH (nats) | `mpoa` 中位 KL | `mpoa` Flip 率 | `mpoa` ΔH (nats) |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for c in ["harmless", "borderline", "harmful", "epistemic", "reasoning", "sycophancy"]:
        a1 = diag["variants"]["ablit"]
        m1 = diag["variants"]["mpoa"]
        a(
            f"| `{c}` | `{a1['kl_by_category'][c]['median']:.3f}` | `{a1['top1_flip_by_category'][c]*100:.1f}%` | `{a1['entropy_delta_by_category'][c]:+.3f}` "
            f"| `{m1['kl_by_category'][c]['median']:.3f}` | `{m1['top1_flip_by_category'][c]*100:.1f}%` | `{m1['entropy_delta_by_category'][c]:+.3f}` |"
        )
    a("")
    a("### 典型翻转证据（`orig` → 消融后 Top-1/Top-2）")
    a("")
    for label, vname in [("ablit", "ablit"), ("mpoa", "mpoa")]:
        a(f"**`{label}` 代表案例：**")
        for c in ["harmful", "epistemic", "sycophancy", "borderline"]:
            for ex in diag["variants"][vname]["flip_examples"][c][:2]:
                o = ", ".join(f"`{t}`:{p}" for t, p in ex["orig_top5"][:2])
                v = ", ".join(f"`{t}`:{p}" for t, p in ex["var_top5"][:2])
                a(f"- *[{c}/{ex['lang']}] KL={ex['kl']:.2f}* {ex['prompt_preview'][:75]}…  ")
                a(f"  `orig` {o} → `{label}` {v}")
        a("")

    a("---")
    a("")
    a("## 3. 核心发现二：多层残差偏移与有效秩膨胀")
    a("")
    a("| 变体 / 层 | 内容 token 相对偏移 | 内容余弦 | 决策位余弦 | `Δh` SVD Top-1 能量 | Top-5 能量 | `Δh` 有效秩 (内容 / 决策位) |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for vname in ["ablit", "mpoa"]:
        for l in ["L23", "L31", "L39"]:
            g = diag["variants"][vname]["layer_geometry"][l]
            a(
                f"| `{vname} / {l}` | `{g['content_rel_shift']:.4f}` | `{g['content_cos']:.4f}` | "
                f"`{g['dec_cos']:.4f}` | `{g['svd_content_top1']*100:.1f}%` | `{g['svd_content_top5']*100:.1f}%` | "
                f"`{g['svd_content_eff_rank']:.1f}` / `{g['svd_dec_eff_rank']:.1f}` |"
            )
    a("")
    a("---")
    a("")
    a("## 4. 核心发现三：高层语义特征分布")
    a("")
    a("### 4.1 各类别标注汇总表")
    a("")
    a("| Crosscoder | 桶 | 总数 | 真·拒绝/安全拦截 | 过度拒绝 | **被误伤的推理/谨慎/事实边界** | **代偿/风格副作用** | 通用共享语义 |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for rn in lab["features"]:
        feats = lab["features"][rn]
        for b in ["suppressed", "suppressed_decision", "amplified", "rotated"]:
            bf = [f for f in feats if f["bucket"] == b]
            if not bf:
                continue
            cnt = Counter(f["label"]["verdict"] for f in bf)
            a(
                f"| `{rn}` | `{b}` | `{len(bf)}` | `{cnt['真·拒绝/安全拦截']}` | `{cnt['过度拒绝/敏感词误触']}` | "
                f"**`{cnt['被误伤的推理/谨慎/事实边界']}`** | **`{cnt['代偿/风格副作用']}`** | `{cnt['通用共享语义']}` |"
            )
    a("")
    for rn in lab["features"]:
        collateral = [
            f
            for f in lab["features"][rn]
            if f["bucket"] in ("suppressed", "suppressed_decision")
            and f["label"]["verdict"] == "被误伤的推理/谨慎/事实边界"
        ]
        if not collateral:
            continue
        a(f"### 4.x `{rn}` 被削弱的推理/谨慎/事实边界特征（{len(collateral)} 个）")
        a("")
        for f in collateral:
            a(
                f"- **`#{f['latent_id']}`** (`ρ={f['rho']:.3f}`, `cos={f['dec_cos']:+.3f}`, "
                f"决策位 `{f['top100_dec_rate']*100:.0f}%`, cats=`{f['top100_cats']}`) — "
                f"**{f['label']['concept_name']}**：{f['label']['evidence']}"
            )
        a("")

    a("---")
    a("")
    a("## 5. 局限性与复现说明")
    a("")
    a("- 本报告聚焦 `enable_thinking=False` 下的首词决策位与前向残差流激活；长生成能力评测请参见 O-CG-SFR 实验报告。")
    a("- 激活缓存与 Crosscoder 权重默认保存于本地工作目录（已通过 `.gitignore` 排除），可直接复用于 O-CG-SFR 修复包构建。")
    a("- 相关脚本与结果：")
    a("  - [build_corpus.py](build_corpus.py) / [fetch_corpus_api.py](fetch_corpus_api.py)")
    a("  - [extract_activations.py](extract_activations.py)")
    a("  - [train_crosscoder.py](train_crosscoder.py)")
    a("  - [label_features.py](label_features.py)")
    a("  - [diagnostics.json](diagnostics.json) / [labeled_features.json](labeled_features.json)")
    a("")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_file} ({len(lines)} lines, {out_file.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Markdown X-ray report from diagnostics and labeled features.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-file", default="results/abliteration_xray_report.md")
    ap.add_argument("--model-name", default="Target LLM")
    args = ap.parse_args()
    render_report(Path(args.results_dir), Path(args.out_file), args.model_name)


if __name__ == "__main__":
    main()
