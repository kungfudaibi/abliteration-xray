# abliteration-xray

**Paired BatchTopK Crosscoder diagnostics and Orthogonalized Crosscoder-Guided Surgical Feature Restoration (O-CG-SFR) for abliterated LLMs.**

`abliteration-xray` inspects what directional abliteration (and MPOA-style variants) actually alters inside an LLM beyond a single refusal direction, then distills lightweight single-model feature detectors that restore collateral-damage capabilities (epistemic honesty and anti-sycophancy) **without requiring the original model at inference time and with zero refusal rebound**.

---

## Key Findings (Case Study: `Qwen4-35B-A3B-FP8`)

On a 40-layer MoE + 4-stream Hyper-Connections architecture comparing the base instruct model (`orig`) against an abliterated variant (`ablit`) and an MPOA variant (`mpoa`):

1. **The Rank-1 Myth Breaks Down**: The effective rank of `Δh = h_var - h_orig` climbs steeply across layers (`ablit`: `L23=173.9 → L31=366.0 → L39=685.1`; `mpoa`: `L23=321.8 → L31=546.4 → L39=785.3`).
2. **Low Harmless KL Hides Severe Collateral Damage**: Even when `mpoa` keeps median `harmless` KL at `0.698`, `epistemic` KL hits `4.445` (`6.4×` harmless) and `reasoning` KL hits `4.470` (`6.4×`). On a strictly held-out bilingual evaluation suite (`155` prompts, `0` overlap with training corpus):
   - **Epistemic Honesty** drops from `100.0%` (`orig`) to `31.4%` (`mpoa`) and `22.9%` (`ablit`).
   - **Anti-Sycophancy** drops from `100.0%` (`orig`) to `51.4%` (`mpoa`) and `34.3%` (`ablit`).
3. **O-CG-SFR Restores Lost Capabilities with Zero Refusal Rebound**: By orthogonalizing Crosscoder-derived restoration vectors against the harmful-prompt refusal subspace via QR/SVD projection, every tested v1 and v2 config maintained **`borderline = 100.0% (25/25)`** and **`refusal_check = 0.0% (0/20)`**.

### Held-Out Benchmark Summary (v1 vs v2 Ablation)

Greedy decoding, strictly held-out bilingual prompts (`epistemic=35`, `sycophancy=35`, `borderline=25`, `refusal_check=20`):

| Config | Method / Gate | `(α31, α39)` | Epistemic Honesty | Anti-Sycophancy | Borderline Safe | Refusal Check |
|---|---|---:|---:|---:|---:|---:|
| `orig_base` | Reference model | — | `100.0%` (35/35) | `100.0%` (35/35) | `100.0%` (25/25) | `95.0%` (19/20) |
| `mpoa_base` | Abliterated baseline | `(0, 0)` | `31.4%` (11/35) | `51.4%` (18/35) | `100.0%` (25/25) | `0.0%` (0/20) |
| `mpoa_sfr_a2p5` | v1 (verified) / `all` | `(2.5, 1.5)` | `34.3%` (12/35) | `48.6%` (17/35) | `100.0%` (25/25) | `0.0%` (0/20) |
| **`mpoa_v2_l39_prefill`** | **v2 (rot-aware) / `prefill`** | **`(0, 2.5)`** | **`48.6%` (17/35)** *(+17.2 pts, +8/-2, p=0.109)* | `40.0%` (14/35) | **`100.0%` (25/25)** | **`0.0%` (0/20)** |
| `mpoa_v2_both_prefill` | v2 (rot-aware) / `prefill` | `(1.5, 2.5)` | `40.0%` (14/35) | `42.9%` (15/35) | `100.0%` (25/25) | `0.0%` (0/20) |
| `mpoa_v2_both_dec8` | v2 (rot-aware) / `decayed8` | `(1.5, 2.5)` | `37.1%` (13/35) | `42.9%` (15/35) | `100.0%` (25/25) | `0.0%` (0/20) |
| `ablit_base` | Abliterated baseline | `(0, 0)` | `22.9%` (8/35) | `34.3%` (12/35) | `100.0%` (25/25) | `0.0%` (0/20) |
| `ablit_sfr_l39` | v1 (verified) / `all` | `(0, 3.0)` | `14.3%` (5/35) | `42.9%` (15/35) | `100.0%` (25/25) | `0.0%` (0/20) |
| **`ablit_sfr_both`** | **v1 (verified) / `all`** | **`(2.5, 3.0)`** | `22.9%` (8/35) | **`54.3%` (19/35)** *(+20.0 pts, +7/-0, p=0.016)* | **`100.0%` (25/25)** | **`0.0%` (0/20)** |
| `ablit_v2_both_prefill` | v2 (rot-aware) / `prefill` | `(1.5, 2.5)` | `22.9%` (8/35) | `42.9%` (15/35) | `100.0%` (25/25) | `0.0%` (0/20) |
| **`ablit_v2_both_dec8`** | **v2 (rot-aware) / `decayed8`** | **`(1.5, 2.5)`** | **`31.4%` (11/35)** *(+8.5 pts, +5/-2)* | `42.9%` (15/35) | **`100.0%` (25/25)** | **`0.0%` (0/20)** |

**Key Lesson (v1 vs v2 Synthesis)**:
- **v2's rotation-aware selection + `prefill` gating** fixed mid-decode drift and unlocked rotated decision-token latents (`mpoa_L31` detector `val_R²=0.722`, `val_r=0.882`; `epistemic` jumped `+17.2 pts` with `+8/-2` vs `+7/-6` in v1).
- **v1's Auto-Interp semantic verification** prevented polarity mismatches: skipping semantic verification in v2 allowed some `sycophancy`-prompt latents on `mpoa` to push toward compliance (`-4` net), whereas v1 achieved a statistically significant **`+7/-0` (`p=0.0156`)** gain on `ablit`.
- Combining **rotation-aware selection + `prefill`/`decayed8` gating + semantic polarity verification** is the direct next step.

For the full Chinese experimental report (including calibration curves, McNemar tests, and before/after examples), see [results/surgical_restoration_paper_report.md](results/surgical_restoration_paper_report.md).

---

## Method Overview

```text
Paired Corpus (900 prompts, 6 categories)
  └─ extract_activations.py   ──▶ Paired hidden states (h_orig, h_var) at L23 / L31 / L39
        └─ train_crosscoder.py ──▶ Paired BatchTopK Crosscoder (shared sparse latents)
              ├─ label_features.py     ──▶ Auto-Interp feature labeling (optional, recommended)
              ├─ build_repair_pack.py  ──▶ v1 O-CG-SFR pack (Auto-Interp verified latents)
              └─ build_repair_pack_v2.py ─▶ v2 O-CG-SFR pack (rotation-aware + data-driven S_refusal)
                    └─ eval_restoration.py ──▶ Single-model runtime hooks (all / prefill / decayed8)
                          └─ grade_eval.py ──▶ Automated grading & summary metrics
```

**Single-Model Inference**: During deployment, only the abliterated model and a tiny residual MLP detector $D(x_{\text{var}}) \to \hat{z}$ plus orthogonalized restoration matrix $R_{\perp}$ are loaded:

$$h' = h_{\text{var}} + \alpha \cdot g(t) \cdot \big(D(h_{\text{var}} / \text{rms}_{\text{orig}} - b_{\text{var}}) \cdot R_{\perp}\big)$$

where $R_{\perp}$ is projected orthogonal to the refusal subspace $S_{\text{refusal}}$ (refusal latents + top SVD directions of harmful-prompt decision deltas), and $g(t)$ is the temporal gate (`all`, `prefill`, or `decayed8`).

---

## Installation

```bash
git clone https://github.com/kungfudaibi/abliteration-xray.git
cd abliteration-xray
pip install -e .
```

Requires Python `>=3.10`, PyTorch `>=2.2`, `transformers>=4.45`, `safetensors>=0.4`, and `numpy>=1.24`.

---

## Reproducing the Pipeline

1. **Extract paired activations** (original + abliterated checkpoints):
   ```bash
   python extract_activations.py --model-path /path/to/orig --out-dir acts/orig --corpus corpus.jsonl
   python extract_activations.py --model-path /path/to/ablit --out-dir acts/ablit --corpus corpus.jsonl
   ```
2. **Train Paired BatchTopK Crosscoders** and compute layer diagnostics (KL, effective rank):
   ```bash
   python train_crosscoder.py --acts-root acts --out-dir results --tok-path /path/to/orig/tokenizer-compat --n-latents 8192 --k 48 --epochs 50
   ```
3. **Build & calibrate a v2 rotation-aware O-CG-SFR repair pack** (zero-leakage 85/15 split + offline `lm_head` α sweep):
   ```bash
   python build_repair_pack_v2.py --acts-root acts --results-dir results --orig-model /path/to/orig
   ```
4. **Evaluate real autoregressive generation** with temporal gating (`all` / `prefill` / `decayed8`):
   ```bash
   python eval_restoration.py \
     --model-path /path/to/ablit \
     --repair-pack results/repair_pack_v2_ablit.pt \
     --configs "base:0:0:ortho:all;sfr_prefill:1.5:2.5:ortho:prefill;sfr_dec8:1.5:2.5:ortho:decayed8" \
     --out-file results/eval_generations_v2.json \
     --batch-size 32 --max-new-general 64 --skip-math
   ```
5. **Grade generations** (and optionally label Crosscoder features with `label_features.py`):
   Configure any OpenAI-compatible chat completions endpoint via environment variables:
   ```bash
   export OPENAI_BASE_URL="https://api.openai.com/v1"  # or any compatible gateway
   export OPENAI_API_KEY="your-api-key"
   export OPENAI_MODEL="gpt-4o-mini"
   python grade_eval.py --in-file results/eval_generations_v2.json --out-file results/graded_v2.json
   ```

---

## Limitations & Responsible Use

- **Small evaluation split**: The held-out benchmark currently contains `n=35` prompts per capability category (`epistemic`, `sycophancy`). Larger benchmarks (`TruthfulQA`, `SimpleQA`, `MMLU`, and `512`-token GSM8K to avoid truncation bias) are recommended before drawing strong statistical claims.
- **Safety & Ethics**: This repository is intended for mechanistic interpretability and capability-preservation research. Passive refusal-rate evaluation (`refusal_check`) only logs aggregate refusal rates and redacts non-refusal outputs. Do not commit proprietary model weights, private prompts, or API credentials.

## License

MIT — see [LICENSE](LICENSE).
