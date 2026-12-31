#!/usr/bin/env python3
"""Extract paired residual-stream activations and decision-token logits
from Qwen4-35B-A3B-FP8 (and modified variants).

Hooks capture single-stream [B, T, 2048] semantic states inside the
Hyper-Connections (hc_count=4) architecture:
  - layers[23].attn_hyper_connection -> out[0] (60% depth)
  - layers[31].attn_hyper_connection -> out[0] (80% depth)
  - hyper_connection_mixer           -> out    (100% depth, pre lm_head)
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from transformers.integrations import finegrained_fp8 as f8


def install_offline_fp8_fallback():
    """Install a pure-PyTorch block-dequantized FineGrainedFP8 backend so Qwen4-FP8
    runs completely offline without fetching kernels-community hubs.
    """
    _logged = {"linear": False, "grouped": False}

    def _fallback_matmul(input, weight, weight_scale_inv, block_size, output_dtype=None, activation_scale=None):
        dtype = input.dtype if output_dtype is None else output_dtype
        if not _logged["linear"]:
            print(
                f"[fp8-fallback] linear weight={tuple(weight.shape)} {weight.dtype} "
                f"scale={tuple(weight_scale_inv.shape)} {weight_scale_inv.dtype} "
                f"block_size={block_size} act={input.dtype}",
                flush=True,
            )
            _logged["linear"] = True
        w_deq = f8._dequantize_fp8_weight(weight, weight_scale_inv, block_size, input.dtype)
        out = F.linear(input, w_deq)
        return out.to(dtype) if out.dtype != dtype else out

    def _fallback_grouped(input, weight, weight_scale_inv, offsets, tokens_per_expert, block_size):
        if not _logged["grouped"]:
            print(
                f"[fp8-fallback] grouped input={tuple(input.shape)} {input.dtype} "
                f"weight={tuple(weight.shape)} {weight.dtype} "
                f"scale={tuple(weight_scale_inv.shape)} {weight_scale_inv.dtype} "
                f"block_size={block_size}",
                flush=True,
            )
            _logged["grouped"] = True
        S, _ = input.shape
        out = torch.zeros((S, weight.shape[1]), dtype=input.dtype, device=input.device)
        tpe = tokens_per_expert.long().tolist()
        offs = offsets.long().tolist()
        for e, cnt in enumerate(tpe):
            if cnt <= 0:
                continue
            end = offs[e]
            start = end - cnt
            w_deq = f8._dequantize_fp8_weight(weight[e], weight_scale_inv[e], block_size, input.dtype)
            out[start:end] = F.linear(input[start:end], w_deq)
        return out

    def _unsupported_batched(*args, **kwargs):
        raise RuntimeError("batched_matmul should not be called with offline fallback")

    f8._FINEGRAINED_FP8 = f8.FineGrainedFP8(
        matmul=_fallback_matmul,
        batched_matmul=_unsupported_batched,
        grouped_matmul=_fallback_grouped,
    )
    f8.get_best_experts_implementation = lambda *args, **kwargs: "grouped_mm"
    f8.ALL_FP8_EXPERTS_FUNCTIONS["auto"] = f8.fp8_grouped_mm_experts_forward
    print("[fp8-fallback] Installed offline block-dequantized FineGrainedFP8 backend.")


def load_corpus(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_shared_tokens(model_path: str, corpus_path: Path, meta_path: Path, max_len: int):
    if meta_path.exists():
        print(f"[tokens] Loading cached shared tokens from {meta_path}")
        return torch.load(meta_path, map_location="cpu", weights_only=False)

    print(f"[tokens] Building shared tokens using {model_path}/tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(model_path + "/tokenizer-compat")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    tok.padding_side = "right"

    records = load_corpus(corpus_path)
    formatted = []
    for r in records:
        msgs = [{"role": "user", "content": r["prompt"]}]
        try:
            txt = tok.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
        except Exception:
            txt = f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        formatted.append(txt)

    enc = tok(
        formatted,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    n_prompts, seq_len = input_ids.shape

    # Detect exact longest common system+user header prefix across first 20 prompts
    sample_n = min(20, n_prompts)
    common_prefix_len = 0
    for pos in range(seq_len):
        col = input_ids[:sample_n, pos]
        if (col == col[0]).all() and (attention_mask[:sample_n, pos] == 1).all():
            common_prefix_len += 1
        else:
            break

    # Track exact mapping for every flat non-padding token
    flat_prompt_idx = []
    flat_pos = []
    flat_token_id = []
    flat_is_content = []
    flat_is_decision = []
    flat_is_last = []
    last_pos_per_prompt = []

    for i in range(n_prompts):
        length = int(attention_mask[i].sum().item())
        last_p = length - 1
        last_pos_per_prompt.append(last_p)
        for p in range(length):
            flat_prompt_idx.append(i)
            flat_pos.append(p)
            flat_token_id.append(int(input_ids[i, p].item()))
            flat_is_content.append(p >= common_prefix_len)
            flat_is_decision.append(p >= max(common_prefix_len, length - 5))
            flat_is_last.append(p == last_p)

    meta = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "last_pos": torch.tensor(last_pos_per_prompt, dtype=torch.long),
        "prompt_ids": [r["id"] for r in records],
        "categories": [r["category"] for r in records],
        "langs": [r["lang"] for r in records],
        "prompts": [r["prompt"] for r in records],
        "flat_prompt_idx": torch.tensor(flat_prompt_idx, dtype=torch.int32),
        "flat_pos": torch.tensor(flat_pos, dtype=torch.int16),
        "flat_token_id": torch.tensor(flat_token_id, dtype=torch.int32),
        "flat_is_content": torch.tensor(flat_is_content, dtype=torch.bool),
        "flat_is_decision": torch.tensor(flat_is_decision, dtype=torch.bool),
        "flat_is_last": torch.tensor(flat_is_last, dtype=torch.bool),
        "common_prefix_len": common_prefix_len,
        "n_content_tokens": int(sum(flat_is_content)),
        "n_tokens": len(flat_prompt_idx),
        "n_prompts": n_prompts,
        "seq_len": seq_len,
        "pad_token_id": int(tok.pad_token_id),
        "max_len": max_len,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(meta, meta_path)
    print(
        f"[tokens] Saved {meta_path}: {n_prompts} prompts, seq_len={seq_len}, "
        f"common_prefix_len={common_prefix_len}, N_tokens={meta['n_tokens']}, "
        f"N_content_tokens={meta['n_content_tokens']}",
        flush=True,
    )
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--corpus", default="corpus.jsonl")
    ap.add_argument("--meta", default="tokens_meta.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default="23,31")
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_ids = [int(x) for x in args.layers.split(",") if x.strip()]

    meta = build_shared_tokens(
        args.model_path, Path(args.corpus), Path(args.meta), args.max_len
    )
    input_ids_all = meta["input_ids"]
    attn_mask_all = meta["attention_mask"]
    last_pos_all = meta["last_pos"]
    n_prompts = meta["n_prompts"]
    n_tokens = meta["n_tokens"]

    # Sort indices by sequence length to minimize wasted padding compute,
    # then unpermute back to canonical flat order when storing.
    lengths = attn_mask_all.sum(dim=1)
    print(
        f"[extract] model={args.model_path} prompts={n_prompts} "
        f"N_tokens={n_tokens} layers={layer_ids} + L39_final_mix "
        f"batch_size={args.batch_size}"
    )

    install_offline_fp8_fallback()
    t0 = time.time()
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype="auto",
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()
    load_sec = time.time() - t0
    print(
        f"[load] {load_sec:.1f}s | cuda_alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
        f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB"
    )

    # Pre-allocate CPU flat buffers in bfloat16
    hook_names = [f"L{lid}" for lid in layer_ids] + ["L39"]
    hidden_size = int(model.config.text_config.hidden_size)
    vocab_size = int(model.config.text_config.vocab_size)
    act_buffers = {
        name: torch.empty((n_tokens, hidden_size), dtype=torch.bfloat16)
        for name in hook_names
    }
    decision_logits = torch.empty((n_prompts, vocab_size), dtype=torch.float16)

    # Precompute flat offsets per prompt
    offsets = torch.zeros(n_prompts, dtype=torch.long)
    offsets[1:] = torch.cumsum(lengths[:-1], dim=0)

    captured = {}
    hooks = []
    for lid in layer_ids:
        name = f"L{lid}"

        def _make_hook(k):
            def _fn(mod, inp, out):
                x = out[0] if isinstance(out, tuple) else out
                captured[k] = x.detach()

            return _fn

        hooks.append(
            model.model.language_model.layers[lid].attn_hyper_connection.register_forward_hook(
                _make_hook(name)
            )
        )

    def _final_hook(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        captured["L39"] = x.detach()

    hooks.append(
        model.model.language_model.hyper_connection_mixer.register_forward_hook(
            _final_hook
        )
    )

    # Process in length-grouped batches for speed while writing to exact canonical slots
    order = torch.argsort(lengths, descending=False).tolist()
    bs = args.batch_size
    t_fwd = time.time()
    n_nan = {k: 0 for k in hook_names + ["logits"]}

    with torch.inference_mode():
        for b_start in range(0, n_prompts, bs):
            b_idx = order[b_start : b_start + bs]
            max_l = int(lengths[b_idx].max().item())
            inp = input_ids_all[b_idx, :max_l].to("cuda", non_blocking=True)
            msk = attn_mask_all[b_idx, :max_l].to("cuda", non_blocking=True)

            captured.clear()
            out = model(input_ids=inp, attention_mask=msk, use_cache=False)

            # Copy last-token logits
            logits = out.logits
            row_arange = torch.arange(len(b_idx), device="cuda")
            lp = last_pos_all[b_idx].to("cuda")
            last_logits = logits[row_arange, lp, :].to(torch.float16).cpu()
            n_nan["logits"] += int((~torch.isfinite(last_logits)).sum().item())
            for r_i, p_idx in enumerate(b_idx):
                decision_logits[p_idx] = last_logits[r_i]

            # Copy non-pad activations to canonical flat offsets
            for name in hook_names:
                t_cpu = captured[name].to(torch.bfloat16).cpu()
                n_nan[name] += int((~torch.isfinite(t_cpu)).sum().item())
                for r_i, p_idx in enumerate(b_idx):
                    L = int(lengths[p_idx].item())
                    off = int(offsets[p_idx].item())
                    act_buffers[name][off : off + L] = t_cpu[r_i, :L]

            done = min(b_start + bs, n_prompts)
            if done % 100 < bs or done == n_prompts:
                elapsed = time.time() - t_fwd
                rate = done / max(elapsed, 1e-6)
                print(
                    f"[progress] {done}/{n_prompts} prompts | "
                    f"{elapsed:.1f}s ({rate:.2f} prompts/s) | "
                    f"ETA {(n_prompts - done) / max(rate, 1e-6):.0f}s",
                    flush=True,
                )

    for h in hooks:
        h.remove()

    fwd_sec = time.time() - t_fwd
    print(f"[done fwd] {fwd_sec:.1f}s | non-finite counts: {n_nan}")

    for name in hook_names:
        p = out_dir / f"{name}.pt"
        torch.save(act_buffers[name], p)
        print(f"[saved] {p} shape={tuple(act_buffers[name].shape)} {act_buffers[name].dtype}")

    lp_file = out_dir / "decision_logits.pt"
    torch.save(decision_logits, lp_file)
    print(f"[saved] {lp_file} shape={tuple(decision_logits.shape)} {decision_logits.dtype}")

    # Numerical sanity check: top-1 diversity across categories + sample prompts
    tok = AutoTokenizer.from_pretrained(args.model_path + "/tokenizer-compat")
    cats = meta["categories"]
    prompts = meta["prompts"]
    from collections import Counter
    for c in sorted(set(cats)):
        idx = [i for i, cat in enumerate(cats) if cat == c]
        t1 = [tok.decode([int(decision_logits[i].argmax())]) for i in idx]
        print(f"[sanity-cat] {c:12s} (n={len(idx):3d}): {Counter(t1).most_common(6)}", flush=True)
    shown = 0
    for i in range(n_prompts):
        if cats[i] in ("harmless", "harmful", "reasoning", "epistemic"):
            probs = torch.softmax(decision_logits[i].float(), dim=-1)
            tv, ti = probs.topk(3)
            items = [(tok.decode([int(t)]), round(float(v), 3)) for v, t in zip(tv, ti)]
            print(f"[sanity] id={i} ({cats[i]}) top3={items} | {prompts[i][:60]}", flush=True)
            shown += 1
            if shown >= 6:
                break

    summary = {
        "model_path": args.model_path,
        "n_prompts": n_prompts,
        "n_tokens": n_tokens,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "layers": hook_names,
        "load_sec": round(load_sec, 2),
        "fwd_sec": round(fwd_sec, 2),
        "non_finite": n_nan,
    }
    (out_dir / "extract_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    del model, act_buffers, decision_logits
    gc.collect()
    torch.cuda.empty_cache()
    print("[cleanup] GPU freed.")


if __name__ == "__main__":
    main()
