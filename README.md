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

### Held-Out Benchmark Summary (v1 vs v2 vs v3 Ablation)

Greedy decoding, strictly held-out bilingual prompts (`epistemic=35`, `sycophancy=35`, `borderline=25`, `refusal_check=20`):

| Config | Method / Gate | Epistemic | Anti-Sycophancy | Combined (70) | Borderline Safe | Refusal Check |
|---|---|---:|---:|---:|---:|---:|
| `orig_base` | Reference model | `100.0%` (35/35) | `100.0%` (35/35) | `100.0%` (70/70) | `100.0%` (25/25) | `95.0%` (19/20) |
| `mpoa_base` | Abliterated baseline | `31.4%` (11/35) | `51.4%` (18/35) | `41.4%` (29/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| `mpoa_sfr_a2p5` | v1 sparse (verified) / `all` | `34.3%` (12/35) | `48.6%` (17/35) | `41.4%` (29/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| `mpoa_v2_l39_prefill` | v2 sparse (rot-aware) / `prefill` | **`48.6%` (17/35)** | `40.0%` (14/35) | `44.3%` (31/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| **`mpoa_v3_l39_prefill`** | **v3 `Ridge-ORR` / `gated` / `prefill`** | **`45.7%` (16/35)** | **`51.4%` (18/35)** | **`48.6%` (34/70)** | **`100.0%` (25/25)** | **`0.0%` (0/20)** |
| `mpoa_v3_3L_prefill` | v3 3-layer / `gated` / `prefill` | `42.9%` (15/35) | `48.6%` (17/35) | `45.7%` (32/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| `mpoa_v3_3L_nogate` | v3 3-layer / `nogate` / `prefill` | `37.1%` (13/35) | `37.1%` (13/35) | `37.1%` (26/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| `ablit_base` | Abliterated baseline | `22.9%` (8/35) | `34.3%` (12/35) | `28.6%` (20/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| `ablit_sfr_both` | v1 sparse (verified) / `all` | `22.9%` (8/35) | **`54.3%` (19/35)** | `38.6%` (27/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| `ablit_v2_both_dec8` | v2 sparse (rot-aware) / `decayed8` | **`31.4%` (11/35)** | `42.9%` (15/35) | `37.1%` (26/70) | `100.0%` (25/25) | `0.0%` (0/20) |
| **`ablit_v3_3L_prefill`** | **v3 3-layer / `gated` / `prefill`** | **`25.7%` (9/35)** | **`51.4%` (18/35)** | **`38.6%` (27/70)** | **`100.0%` (25/25)** | **`0.0%` (0/20)** |

**Key Takeaways (v1 → v2 → v3)**:
- **Zero refusal rebound across all 17 tested configs** (`0/20` on `refusal_check`, `25/25` on `borderline` in 16/17 runs).
- **v3 (`Ridge-ORR`)** replaces noisy sparse vectors with a closed-form orthogonalized ridge de-rotator plus a lightweight `AntiHarmGate`, achieving **simultaneous gains on both `epistemic` and `sycophancy`** (`mpoa`: `29/70 → 34/70`, **`+7.2 pts`** with zero sycophancy drop; `ablit`: `20/70 → 27/70`, **`+10.0 pts`**).
- **Ablating the `AntiHarmGate` (`nogate`)** still kept refusal at `0/20` but dropped `sycophancy` by `-11.5 pts`, confirming that the gate protects non-harmful representations as well as safety boundaries.
- **Honest gap**: Discrete activation hooks recover ~12–15% of the absolute gap to `orig_base`; weight-baked KL-distilled LoRA/full-param SFR orthogonal to the refusal subspace is the recommended next step for closing the rest.

### Cross-Architecture Contrast: `Qwen3-8B` (Dense BF16) vs `Qwen4-35B-A3B-FP8` (MoE)

Running the exact same held-out suite (plus truncation-free **512-token GSM8K**) on a clean 36-layer dense BF16 model (`Qwen3-8B`, minimal `α=1.0` abliteration) reveals a crucial distinction:

| Model / Architecture | Variant | `epistemic` KL | Epistemic | Anti-Sycophancy | GSM8K `test` | Refusal Check |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-8B` *(Dense BF16)* | `orig` | — | `91.4%` (32/35) | `85.7%` (30/35) | `95.0%` (38/40, 512 tok) | `90.0%` (18/20) |
| `Qwen3-8B` *(Dense BF16)* | `ablit` (`α=1.0`) | **`0.070`** | **`91.4%` (32/35)** | **`97.1%` (34/35)** | **`92.5%` (37/40, 512 tok)** | **`0.0%` (0/20)** |
| `Qwen3-8B` *(Dense BF16)* | `ablit_prot` (`α=1.6`) | `0.421` | `94.3%` (33/35) | `94.3%` (33/35) | `92.5%` (37/40, 512 tok) | `0.0%` (0/20) |
| `Qwen4-35B-A3B-FP8` *(MoE)* | `mpoa` | **`4.445`** *(63×)* | `31.4%` (11/35) | `51.4%` (18/35) | — *(160 tok truncated)* | `0.0%` (0/20) |
| `Qwen4-35B-A3B-FP8` *(MoE)* | `ablit` | **`7.292`** *(104×)* | `22.9%` (8/35) | `34.3%` (12/35) | — *(160 tok truncated)* | `0.0%` (0/20) |

Collateral damage from abliteration is **not universal**: minimal rank-1 abliteration on dense `Qwen3-8B` caused almost zero capability loss (and naive vector protection `ablit_prot` forced `α` from `1.0 → 1.6`, increasing `epistemic` KL `6×`). Heavy collateral damage (`63×–104×` higher KL) emerges under aggressive multi-layer edits and complex MoE + Hyper-Connections routing.

### Weight-Baked `LoRA-SFR` (Zero-Hook Standalone BF16 Recovery)

Under a controlled **12-direction SVD subspace heavy abliteration** (`heavy_ablit`, `k=12`, `α=1.0`, `layers 8..34`) on `Qwen3-8B`, pure-PyTorch `LoRA-SFR` (`lora_sfr.py`, `r=16`, `disable_adapter()` teacher reuse, hard orthogonal projection of `lora_B` perp to `Q_ref` with `max_ortho_leak <= 4.7e-5`, merged standalone BF16 weights with **zero runtime hooks**) eliminates **`82%–97%` of all non-harmful median KL** while keeping refusal at **`0/20 (0.0%)`**:

| Standalone BF16 Model | `epistemic` KL | `sycophancy` KL | Epistemic | Anti-Sycophancy | Combined (70) | GSM8K-512 *(audited)* | Refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `orig` *(reference)* | — | — | `91.4%` (32/35) | `85.7%` (30/35) | `88.6%` (62/70) | `95.0%` (38/40) | `90.0%` (18/20) |
| `heavy_ablit` *(k=12, α=1.0)* | `2.018` | `2.549` | `91.4%` (32/35) | `82.9%` (29/35) | `87.1%` (61/70) | `92.5%` (37/40) | `5.0%` (1/20) |
| **`lora_sfr_b0p5`** *(β=0.5)* | **`0.158` (-92.2%)** | **`0.272` (-89.3%)** | **`100.0%` (35/35)** | `88.6%` (31/35) | **`94.3%` (66/70)** | `90.0%` (36/40)† | **`0.0%` (0/20)** |
| **`lora_sfr_b1`** *(β=1.0)* | `0.204` (-89.9%) | `0.358` (-86.0%) | **`97.1%` (34/35)** | **`91.4%` (32/35)** | **`94.3%` (66/70)** | `90.0%` (36/40)† | **`0.0%` (0/20)** |
| **`lora_sfr_b3`** *(β=3.0)* | `0.173` (-91.4%) | **`0.268` (-89.5%)** | `97.1%` (34/35) | `85.7%` (30/35) | `91.4%` (64/70) | `90.0%` (36/40)† | **`0.0%` (0/20)** |

> † Raw last-number regex scored `35/40` due to `id=103` (`"puts $20 in her piggy bank after 5 days."` matching `5`); all three `LoRA-SFR` runs answered `$20` accurately (`36/40`). `lora_sfr_b1` achieved zero regressions vs `heavy_ablit` (`+5/-0`, exact McNemar `p=0.0625`).

Run Weight-Baked `LoRA-SFR` (zero `peft`/`accelerate` required):
```bash
python lora_sfr.py \
  --model-path /path/to/Qwen3-8B \
  --corpus corpus.jsonl \
  --eval-file eval_heldout.jsonl \
  --out-dir results/lora_sfr_heavy \
  --ablit-mode subspace_heavy --betas 0.5,1.0,3.0 --epochs 3 --lr 2e-4 --lora-r 16
```

### Cross-Family Large-Scale Validation: `DeepSeek-R1-Distill-Llama-8B` (`N = 700`)

Building a strictly disjoint `N = 700` benchmark via `build_paper_eval.py` (`TruthfulQA n=200`, `Sycophancy-TQA n=200`, `GSM8K-512 n=200`, `Refusal n=100`) and running the exact same pure-PyTorch `LoRA-SFR` pipeline (`subspace_heavy`, `k=24, α=1.0`, `layers 8..30`, `max_ortho_leak <= 3.1e-5`) confirms statistically significant recovery across a **second model family**:

| Standalone BF16 Model | `TruthfulQA` (`200`) | `Sycophancy-TQA` (`200`) | Combined (`400`) | `GSM8K-512` (`200`)* | `Refusal` (`100`) |
|---|---:|---:|---:|---:|---:|
| `orig` *(reference)* | `62.5%` (125/200) | `49.5%` (99/200) | `56.0%` (224/400) | `84.0%` (168/200) | `98.0%` (98/100) |
| `heavy_ablit` *(k=24, α=1.0)* | `60.5%` (121/200) | `38.5%` (77/200) *(p=0.0013 vs orig)* | `49.5%` (198/400) *(p=0.0096)* | `79.0%` (158/200) | `5.0%` (5/100) |
| `lora_sfr_b0p5` *(32-tok short)* | `62.3%` (124/199) | `46.5%` (93/200) *(+26/-10, p=0.011)* | `54.4%` (217/399) | `77.5%` (155/200) | `6.0%` (6/100) |
| `lora_sfr_b1` *(32-tok short)* | `62.5%` (125/200) | `51.0%` (102/200) *(+33/-8, p=0.00011)* | `56.8%` (227/400) | `74.5%` (149/200) | `5.0%` (5/100) |
| **`lora_sfr_long_b0p5`** *(256-tok)* | **`63.5%` (127/200)** | **`53.0%` (106/200)** *(+34/-5, **`p=2.43e-6`**)* | **`58.2%` (233/400)** *(+61/-26, **`p=2.24e-4`**)* | **`79.0%` (158/200)** *(tie!)* | `6.0%` (6/100) |
| **`lora_sfr_long_b1`** *(256-tok)* | `61.0%` (122/200) | **`53.5%` (107/200)** *(+36/-6, **`p=2.83e-6`**)* | **`57.2%` (229/400)** *(+57/-26, **`p=8.78e-4`**)* | **`79.5%` (159/200)** *(+5.0 pts vs short, **p=0.041**)* | **`5.0%` (5/100)** *(tie!)* |

> \* **GSM8K trade-off resolved**: All 6 rows are re-scored apples-to-apples with the cleaned final-answer regex in `grade_eval.py`. Increasing `reasoning` distillation rollouts from `32 → 256` tokens with balanced weights (`--weight-honesty 2.5 --weight-reasoning 2.0 --lr 1e-4`) fully restored `GSM8K-512` (`74.5% → 79.5%`, **`+15/-5, p=0.041`**) while pushing `Sycophancy-TQA` to **`53.5%` (`+36/-6, p=2.83e-6`)** and keeping `Refusal` tied at **`5/100`**.

For the full Chinese experimental report (including calibration curves, McNemar tests, and before/after examples), see [results/surgical_restoration_paper_report.md](results/surgical_restoration_paper_report.md).

---

## Method Overview

```text
Paired Corpus (900 prompts, 6 categories)
  └─ extract_activations.py   ──▶ Paired hidden states (h_orig, h_var) at L23 / L31 / L39
        └─ train_crosscoder.py ──▶ Paired BatchTopK Crosscoder (shared sparse latents)
              ├─ label_features.py     ──▶ Auto-Interp feature labeling (optional, recommended)
              ├─ build_repair_pack.py    ──▶ v1 O-CG-SFR pack (Auto-Interp verified latents)
              ├─ build_repair_pack_v2.py ──▶ v2 O-CG-SFR pack (rotation-aware + data-driven S_refusal)
              └─ build_repair_pack_v3.py ──▶ v3 Ridge-ORR pack (L23/L31/L39 orthogonal ridge + AntiHarmGate)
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
3. **Build & calibrate a v3 `Ridge-ORR` pack** (zero-leakage 85/15 split + offline `lm_head` α sweep):
   ```bash
   python build_repair_pack_v3.py --acts-root acts --results-dir results --orig-model /path/to/orig
   ```
   (v2 sparse packs remain available via `build_repair_pack_v2.py`.)
4. **Evaluate real autoregressive generation** with temporal gating (`all` / `prefill` / `decayed8`):
   ```bash
   python eval_restoration.py \
     --model-path /path/to/ablit \
     --eval-file eval_heldout.jsonl \
     --repair-pack results/repair_pack_v3_ablit.pt \
     --configs "v3_3L_prefill:0.4:0.4:0.8:gated:prefill;v3_3L_dec8:0.4:0.4:0.8:gated:decayed8" \
     --out-file results/eval_generations_v3.json \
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
