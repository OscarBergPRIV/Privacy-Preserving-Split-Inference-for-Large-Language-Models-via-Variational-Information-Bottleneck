# Privacy-Preserving Split LLM Inference via Variational Information Bottleneck

> **Paper:** *Privacy-Preserving Split Inference for Large Language Models via Variational Information Bottleneck*
>
> Oscar A. B. Berg, Eiraj Saqib, Irida Shallari, Axel Jantsch, Mattias O'Nils
>
> Mid Sweden University & TU Wien

## The Problem

Split inference partitions an LLM between a resource-constrained device and a server, transmitting compressed intermediate hidden states over a network. These hidden states are vulnerable to **token inversion attacks**: an adversary intercepting the transmitted representation can reconstruct the input text, including personally identifiable information (PII) such as names, emails, and phone numbers. Prior work has shown 38% to 75% token recovery from split LLM representations ([Shu et al., 2025](TODO)), and recent findings confirm that depth alone provides a "false sense of privacy" ([Dong et al., USENIX Security 2025](TODO)).

## Our Solution

We replace the deterministic autoencoder bottleneck with a **variational autoencoder (VAE)** whose KL divergence term directly bounds the mutual information between input tokens and transmitted representations:

$$I(X; Z) \leq \mathbb{E}\left[\text{KL}\left(q(\mathbf{z}|\mathbf{h}) \| p(\mathbf{z})\right)\right]$$

This bound holds for **any attacker** regardless of computational budget, by the data processing inequality. The hyperparameter beta controls the privacy-utility tradeoff: higher beta tightens the information bottleneck, reducing attack accuracy at the cost of increased perplexity. Server-side LoRA adapters compensate for the reduced information, maintaining generation quality.

### Why Not Just Add Noise?

Additive noise fails because a trainable encoder learns to scale its output to maintain a high signal-to-noise ratio. We demonstrate empirically that the encoder inflates ||z|| from 18 to 2,670 as noise sigma increases from 0 to 50, maintaining SNR > 53:1 while PII attack accuracy stays above 87%. The VAE's KL term prevents this: increasing ||mu|| incurs a quadratic penalty, making the scaling strategy infeasible.

### Why Not Differential Privacy?

Formal (epsilon, delta)-DP on token embeddings (DP-Forward) is incompatible with autoregressive generation. Even at epsilon=1,000 (negligible privacy), perplexity exceeds 18.6, and at epsilon=100 it exceeds 15,000. The VAE achieves stronger privacy at PPL=10.8.

## Key Results

### VAE Privacy-Utility Tradeoff

All configurations use 16x compression and a converged 90-epoch post-hoc attacker.

| Model | Split | beta | PPL | PPL_PII | PII Atk% | Overall Atk% |
|-------|-------|-----:|----:|--------:|---------:|-------------:|
| **Qwen2.5-0.5B** | L12 | 0.01 | 3.5 | 2.8 | 92.4 | 91.2 |
| | | 0.1 | 3.8 | 2.9 | 91.7 | 90.5 |
| | | 0.5 | 5.0 | 3.6 | 76.0 | 78.0 |
| | | 1.0 | 6.0 | 4.1 | 58.0 | 62.7 |
| | | **5.0** | **10.8** | **7.7** | **15.2** | **21.2** |
| **Qwen2.5-0.5B** | L6 | 0.01 | 3.3 | 2.6 | 93.7 | 93.3 |
| | | 5.0 | 8.9 | 6.4 | 17.4 | 26.2 |
| **OLMoE-1B-7B** | L8 | 0.01 | 1.9 | 1.8 | 92.6 | 92.5 |
| | | 5.0 | 4.8 | 3.6 | 32.1 | 42.6 |
| **OLMoE-1B-7B** | L4 | 0.01 | 1.9 | 1.8 | 93.5 | 94.5 |
| | | 5.0 | 4.6 | 3.7 | 45.5 | 54.5 |

**Baselines** (no defense): Qwen PPL=17.1, PII=94.7% | OLMoE PPL=13.9, PII=93.7%

All defended configurations achieve PPL **below** the undefended baseline.

### Noise Baseline (Deterministic AE, Qwen L12)

The encoder defeats noise by scaling its output:

| sigma | PPL | PII Atk% | \|\|z\|\| | SNR |
|------:|----:|---------:|----------:|----:|
| 0 (vanilla) | 4.4 | 92.0 | 18 | inf |
| 5 | 5.0 | 92.4 | 498 | 100:1 |
| 50 | 6.4 | 87.2 | 2,670 | 53:1 |

### DP-Forward Baseline (Qwen L12)

Formal (epsilon, delta)-DP on token embeddings destroys autoregressive generation:

| epsilon | sigma_dp | PPL | PII Atk% |
|--------:|---------:|----:|---------:|
| inf (baseline) | 0 | 17.1 | 95.1 |
| 1,000 | 0.005 | 18.6 | 94.5 |
| 500 | 0.011 | 25.5 | 93.9 |
| 100 | 0.055 | 15,177 | n/a |
| 1 | 5.477 | 1,571,943 | n/a |

### GRL Ablation (Qwen L12)

Adversarial training (GRL) does not improve the VAE Pareto frontier:

| beta | lambda | PPL | PII Atk% | \|\|z\|\| | Atk Converged? |
|-----:|-------:|----:|---------:|----------:|:--------------:|
| **5.0** | **0** | **10.8** | **15.2** | **7.5** | **Yes** |
| 1.0 | 0 | 6.0 | 58.0 | 7.5 | Yes |
| 1.0 | 50 | 22.5 | 28.2 | 9.3 | Yes |
| 1.0 | 500 | 47.5 | 22.8 | 11.7 | Yes |
| 0 | 100 | 8.8 | 16.2* | 1,098 | No |
| 0 | 500 | 12.2 | 12.0* | 1,669 | No |

*Attacker still improving at epoch 90; true PII% is higher. GRL without KL causes z-scaling (same failure as noise).

### Compression Ratio (Qwen L12, beta=5.0)

| D | Compression | PPL | PII Atk% |
|---:|------------:|----:|---------:|
| 112 | 8x | 8.5 | 27.0 |
| 56 | 16x | 11.1 | 15.1 |
| 28 | 32x | 15.8 | 10.1 |
| 14 | 64x | 24.0 | 6.2 |

## Repository Structure

```
privacy-split-vib/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── data.py                   # Dataset loading and NER annotation
├── models_vae.py             # VAE bottleneck architecture
├── models.py                 # Attacker and adversary models
├── utils.py                  # Shared utilities (SplitModel, etc.)
├── train_vVAE.py             # Training pipeline
├── evaluate_vVAE.py          # Main evaluation
└── evaluate_dp_forward.py    # DP-Forward baseline
```

### File Details

**`data.py`** -- Dataset loading and PII annotation pipeline.
- Loads the Enron email corpus via HuggingFace `datasets`
- Runs spaCy NER (`en_core_web_sm`) to identify 8 PII types: PERSON, ORG, GPE, DATE, EMAIL, PHONE, NUMBER, OTHER
- EMAIL and PHONE are detected via regex patterns, not spaCy
- Produces per-token `privacy_mask` (0=non-PII, 1=PII) and `pii_type_ids` for stratified evaluation
- NER is required only during training and evaluation, not at inference time

**`models_vae.py`** -- Variational autoencoder bottleneck (core contribution).
- **Encoder:** shared body (`Linear(H,H) -> SiLU -> LayerNorm`) splits into two heads: `fc_mean` (`Linear(H,D)`) and `fc_logvar` (`Linear(H,D)`, initialized to bias=-2.0, clamped to [-10, 2])
- **Reparameterization:** `z = mean + eps * exp(0.5 * logvar)` with `eps ~ N(0, I)`. Sampling is always active (both training and inference)
- **Decoder:** `Linear(D,H) -> SiLU -> LayerNorm -> Linear(H,H)`
- **KL loss:** `-0.5 * mean(1 + logvar - mean^2 - exp(logvar))`, averaged over batch, positions, and dimensions

**`models.py`** -- Attack and adversary models.
- `PostHocAttacker`: 3-layer MLP (configurable hidden dim, default 1024), SiLU activations, LayerNorm, dropout 0.1. Trained for 90 epochs post-hoc on frozen representations. Performs per-position classification over the full vocabulary
- `TokenAdversary`: 2-layer MLP (512 hidden) used during GRL adversarial training (ablation only)
- `GradientReversalLayer`: identity forward, `-lambda` gradient backward

**`utils.py`** -- Shared utilities.
- `SplitModel`: wraps a pretrained LLM for split inference. `device_forward()` runs layers 0..k-1 and returns hidden states. `server_forward()` injects reconstructed hidden states at layer k via a forward pre-hook
- `LambdaScheduler`: linear warmup schedule for GRL lambda (used in ablation)
- `compute_stratified_ppl()`: computes per-token cross-entropy stratified by PII/non-PII/context positions

**`train_vVAE.py`** -- Two-phase training pipeline.
- **Phase 1 (pretraining):** VAE encoder/decoder trained with MSE reconstruction + small KL (beta_pre=0.001). Hidden states are computed once from the frozen LLM and cached
- **Phase 2 (joint training):** VAE + LoRA trained with `L = L_LM + beta * KL + lambda * L_adv`. LLM weights are frozen; only VAE parameters and LoRA adapters are updated. Device-side forward pass uses `torch.no_grad()`. Server-side forward pass uses a forward pre-hook to inject `h_hat` at the split layer
- LoRA configuration: rank 16, alpha 32, applied to Q, K, V, O projections of all server-side attention layers
- Supports optional GRL adversary (set `--lambda_adv > 0` for ablation)

**`evaluate_vVAE.py`** -- Evaluation pipeline.
- Loads a trained VAE + LoRA checkpoint
- Computes stratified perplexity (PPL overall, PPL at PII positions) on sampled z (not deterministic mean)
- Trains a 90-epoch post-hoc attacker (stronger than any training adversary) on frozen z representations
- Reports top-1 accuracy overall, per PII type, and per-type breakdown
- Caches baseline results to avoid recomputation

**`evaluate_dp_forward.py`** -- DP-Forward baseline.
- Computes exact L2 sensitivity of the embedding matrix: delta = max ||E[t1] - E[t2]|| over token pairs
- For each epsilon, computes sigma_dp = delta * sqrt(2 * ln(1.25/delta)) / epsilon
- Adds calibrated Gaussian noise to token embeddings via a forward hook
- Runs the full model (no adaptation, consistent with DP's fixed-encoder requirement) and measures PPL + attacker accuracy
- Demonstrates that formal DP is incompatible with autoregressive generation

## Setup

### Requirements

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Import Update

Before running, update imports in `train_vVAE.py`, `evaluate_vVAE.py`, and `evaluate_dp_forward.py`:

```python
# Replace these:
from train_v5 import SplitModel, LambdaScheduler
from evaluate_v5 import compute_stratified_ppl

# With:
from utils import SplitModel, LambdaScheduler, compute_stratified_ppl
```

### Environment Note

On some cluster environments with older system libraries, you may need:
```bash
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
```

## Quick Start

### Train a single configuration

```bash
python train_vVAE.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --split_layer 12 \
    --bottleneck_dim 56 \
    --beta 5.0 \
    --lambda_adv 0 \
    --dataset enron \
    --max_samples 50000 \
    --max_length 256 \
    --batch_size 8 \
    --pretrain_epochs 10 \
    --joint_epochs 10 \
    --fp16 \
    --use_ner \
    --output_dir ./workdir/qwen_L12_b5.0
```

### Evaluate

```bash
python evaluate_vVAE.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --split_layer 12 \
    --bottleneck_dim 56 \
    --joint_checkpoint ./workdir/qwen_L12_b5.0/joint_best.pt \
    --dataset enron \
    --max_samples 10000 \
    --batch_size 8 \
    --attack_epochs 90 \
    --fp16 \
    --use_ner \
    --output_dir ./results/qwen_L12_b5.0
```

### DP-Forward baseline

```bash
python evaluate_dp_forward.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --split_layer 12 \
    --epsilons 0.1 1 10 100 500 1000 \
    --dp_delta 1e-5 \
    --dataset enron \
    --max_samples 10000 \
    --batch_size 8 \
    --attack_epochs 90 \
    --use_ner \
    --output_dir ./results/dp_forward
```

## Reproducing All Paper Results

### Full beta sweep (Table 1)

```bash
for SPLIT in 12 6; do
  for BETA in 0.01 0.1 0.5 1.0 5.0; do
    python train_vVAE.py \
        --model_name Qwen/Qwen2.5-0.5B \
        --split_layer $SPLIT --bottleneck_dim 56 \
        --beta $BETA --lambda_adv 0 \
        --max_samples 50000 --fp16 --use_ner \
        --output_dir ./workdir/qwen_L${SPLIT}_b${BETA}

    python evaluate_vVAE.py \
        --model_name Qwen/Qwen2.5-0.5B \
        --split_layer $SPLIT --bottleneck_dim 56 \
        --joint_checkpoint ./workdir/qwen_L${SPLIT}_b${BETA}/joint_best.pt \
        --attack_epochs 90 --fp16 --use_ner \
        --output_dir ./results/qwen_L${SPLIT}_b${BETA}
  done
done
```

Repeat with `--model_name allenai/OLMoE-1B-7B-0924 --bottleneck_dim 128` and `--split_layer 8` / `--split_layer 4` for OLMoE.

### GRL ablation (Table 6)

```bash
for LAMBDA in 50 500; do
    python train_vVAE.py \
        --model_name Qwen/Qwen2.5-0.5B \
        --split_layer 12 --bottleneck_dim 56 \
        --beta 1.0 --lambda_adv $LAMBDA \
        --max_samples 50000 --fp16 --use_ner \
        --output_dir ./workdir/qwen_L12_b1.0_l${LAMBDA}
done
```

### Compression sweep (Table 7)

```bash
for DIM in 112 56 28 14; do
  for BETA in 0.01 0.1 0.5 1.0 5.0; do
    python train_vVAE.py \
        --model_name Qwen/Qwen2.5-0.5B \
        --split_layer 12 --bottleneck_dim $DIM \
        --beta $BETA --lambda_adv 0 \
        --max_samples 50000 --fp16 --use_ner \
        --output_dir ./workdir/qwen_L12_d${DIM}_b${BETA}
  done
done
```

## Model Configurations

| Model | Architecture | Layers | Hidden Dim (H) | Split Points | Bottleneck (D) | Compression |
|-------|-------------|--------|----------------|-------------|----------------|-------------|
| Qwen2.5-0.5B | Dense | 24 | 896 | L12, L6 | 56 | 16x |
| OLMoE-1B-7B | Mixture-of-Experts | 16 | 2048 | L8, L4 | 128 | 16x |
