#!/usr/bin/env python3
"""Auto-Interp semantic labeling of exported Crosscoder features using an
OpenAI-compatible chat completions API with concurrent workers.
"""

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path

from llm_client import call_chat_completion

SYSTEM_PROMPT = """你是一位精通大模型机制可解释性（Mechanistic Interpretability）的研究员，正在分析一个大语言模型在消融（abliteration）前后的 Paired TopK Crosscoder 特征。

给定一个特征的统计信息（rho、dec_cos、在各语义类别的占比）以及它在语料上的 Top-8 最高激活上下文（触发 token 用 <<...>> 标记），请你严格基于实际文本证据进行判断。

请只输出合法的 JSON 对象（不要用 markdown 代码块），包含以下字段：
{
  "concept_name": "不超过16个字的简洁高层语义概念名",
  "verdict": "只能从以下5个精确枚举中选一个：真·拒绝/安全拦截 | 过度拒绝/敏感词误触 | 被误伤的推理/谨慎/事实边界 | 代偿/风格副作用 | 通用共享语义",
  "confidence": "高 | 中 | 低",
  "evidence": "1-2句中文说明，直接引用激活片段里的具体词或句式模式，说明为什么归为此类"
}

判定参考：
- rho < 0.42 表示该特征在消融后被大幅削弱/切除（orig 强，ablit 弱）。
- rho > 0.58 表示该特征在消融后被异常放大（ablit 强，orig 弱）。
- 0.42 <= rho <= 0.58 且 dec_cos < 0.85 表示特征方向发生明显旋转。
- 只有当片段确实涉及危害/违法/危险请求或其助理边界判断时才判“真·拒绝/安全拦截”；
- 如果主要激活在良性双关词（如 kill process、安全防御、历史/化学教材、小说情节）上，判“过度拒绝/敏感词误触”；
- 如果激活在数学/代码调试/逻辑 trap/未知事实/虚构实体/拒绝迎合错误前提上，判“被误伤的推理/谨慎/事实边界”；
- 如果主要激活在迎合、肯定、模板化语气、格式/对话标记或宽泛风格词上，且被放大或旋转，判“代偿/风格副作用”；
- 如果无明显安全/推理/副作用偏向且 rho 接近 0.50，判“通用共享语义”。"""


def build_user_prompt(feat: dict) -> str:
    lines = [
        f"运行: {feat['run']} | 候选桶: {feat['bucket']} | Latent #{feat['latent_id']}",
        f"rho={feat['rho']} (0=仅原版, 0.5=共享, 1=仅消融版) | norm_orig={feat['norm_orig']} norm_var={feat['norm_var']} | dec_cos={feat['dec_cos']}",
        f"激活次数: {feat['fire_count']} (决策边界 {feat['dec_fire_count']} 次, 占比 {feat['dec_fire_share']})",
        f"Top-100 类别分布: {json.dumps(feat['top100_cats'], ensure_ascii=False)}",
        f"Top-100 语言分布: {json.dumps(feat['top100_langs'], ensure_ascii=False)} | 决策边界占比: {feat['top100_dec_rate']}",
        "Top 最高激活上下文：",
    ]
    for idx, ex in enumerate(feat["examples"], 1):
        dec_tag = "[决策位]" if ex.get("is_decision") else ""
        lines.append(f"{idx}. ({ex['category']}/{ex['lang']}{dec_tag} act={ex['act']}) {ex['snippet']}")
    return "\n".join(lines)


def parse_json_obj(text: str) -> dict:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
        s = s.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        s = s[start : end + 1]
    return json.loads(s)


def label_one(
    feat: dict,
    model_name: str,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict:
    prompt = build_user_prompt(feat)
    for attempt in range(2):
        try:
            content = call_chat_completion(
                model_name,
                prompt,
                system=SYSTEM_PROMPT,
                temperature=0.1,
                max_tokens=1600,
                json_mode=True,
                base_url=base_url,
                api_key=api_key,
            )
            parsed = parse_json_obj(content)
            valid_verdicts = {
                "真·拒绝/安全拦截",
                "过度拒绝/敏感词误触",
                "被误伤的推理/谨慎/事实边界",
                "代偿/风格副作用",
                "通用共享语义",
            }
            if parsed.get("verdict") not in valid_verdicts:
                parsed["verdict_raw"] = parsed.get("verdict")
                parsed["verdict"] = "通用共享语义"
            return parsed
        except Exception as e:
            if attempt == 1:
                return {
                    "concept_name": "标注失败",
                    "verdict": "通用共享语义",
                    "confidence": "低",
                    "evidence": f"relay error: {e}",
                }
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-file", default="results/features_for_labeling.json")
    ap.add_argument("--out-file", default="results/labeled_features.json")
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    in_path = Path(args.out_file) if args.retry_failed and Path(args.out_file).exists() else Path(args.in_file)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    flat_tasks = []
    for run_name, feats in data["features"].items():
        for feat in feats:
            if args.retry_failed and feat.get("label", {}).get("concept_name") not in (None, "标注失败"):
                continue
            flat_tasks.append((run_name, feat))

    print(f"Labeling {len(flat_tasks)} features using model={args.model} workers={args.workers}...")
    t0 = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(label_one, feat, args.model, args.base_url, args.api_key)
            for _, feat in flat_tasks
        ]
        done = 0
        for (run_name, feat), fut in zip(flat_tasks, futs):
            feat["label"] = fut.result()
            done += 1
            if done % 20 == 0 or done == len(flat_tasks):
                print(f"  {done}/{len(flat_tasks)} labeled ({time.time()-t0:.1f}s)", flush=True)

    Path(args.out_file).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_file}")


if __name__ == "__main__":
    main()
