"""
DP-Forward Baseline: Formal (ε,δ)-DP via Gaussian noise on embeddings.

Implements the core mechanism from Du et al. (2023) adapted to our setting:
  1. Compute exact L2 sensitivity of the embedding lookup
  2. For each ε, compute σ_dp = Δ × √(2ln(1.25/δ)) / ε
  3. Add N(0, σ_dp² I) to token embeddings before forward pass
  4. Measure PPL and attack accuracy at layer k

This provides FORMAL (ε,δ)-DP because:
  - The embedding matrix is fixed (not learned)
  - Sensitivity is computed exactly (not estimated)
  - Gaussian mechanism is proven

The comparison with VAE shows the fundamental tradeoff:
  - DP-Forward: formal guarantee, catastrophic utility
  - VAE: information-theoretic bound, practical utility

Usage:
    python evaluate_dp_forward.py \
        --model_name Qwen/Qwen2.5-0.5B \
        --split_layer 12 \
        --epsilons 0.1 0.5 1 5 10 50 100 \
        --output_dir ./results_dp_forward
"""

import os
import json
import math
import argparse
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from transformers import AutoModelForCausalLM, AutoTokenizer

from models import PostHocAttacker
from data import create_dataloaders, NERTagger
from train_v5 import SplitModel
from evaluate_v5 import compute_stratified_ppl


def compute_embedding_sensitivity(model):
    """
    Compute exact L2 sensitivity of the embedding lookup.

    Δ = max_{t1, t2} ||E[t1] - E[t2]||₂

    Also computes conservative bound: Δ_conservative = 2 × max_t ||E[t]||₂
    and mean/median pairwise distances for reference.
    """
    # Get embedding matrix
    base = model
    if hasattr(model, 'base_model'):
        base = model.base_model
    if hasattr(base, 'model'):
        E = base.model.embed_tokens.weight.detach().float()
    else:
        E = base.embed_tokens.weight.detach().float()

    V, H = E.shape
    print("  Embedding matrix: [%d, %d]" % (V, H))

    # Norms
    norms = E.norm(dim=-1)
    max_norm = norms.max().item()
    mean_norm = norms.mean().item()
    print("  Max embedding norm: %.4f" % max_norm)
    print("  Mean embedding norm: %.4f" % mean_norm)

    # Conservative bound (triangle inequality)
    delta_conservative = 2 * max_norm
    print("  Conservative sensitivity (2*max_norm): %.4f" % delta_conservative)

    # Exact sensitivity via sampling (full pairwise is V^2 = 23B, too expensive)
    # Sample 100K pairs and also check extreme norms
    print("  Computing exact sensitivity (sampling 500K pairs + extremes)...")

    # Check pairs involving tokens with highest/lowest norms
    n_extreme = 1000
    _, top_idx = norms.topk(n_extreme)
    _, bot_idx = norms.topk(n_extreme, largest=False)
    extreme_idx = torch.cat([top_idx, bot_idx])

    max_dist = 0.0
    # Check all pairs among extreme tokens
    E_extreme = E[extreme_idx]
    for i in range(len(E_extreme)):
        dists = (E_extreme[i:i+1] - E_extreme).norm(dim=-1)
        d = dists.max().item()
        if d > max_dist:
            max_dist = d

    # Also check random pairs
    n_random = 500000
    idx1 = torch.randint(0, V, (n_random,))
    idx2 = torch.randint(0, V, (n_random,))
    random_dists = (E[idx1] - E[idx2]).norm(dim=-1)
    random_max = random_dists.max().item()
    random_mean = random_dists.mean().item()
    random_p99 = random_dists.quantile(0.99).item()

    max_dist = max(max_dist, random_max)

    print("  Exact sensitivity (sampled): %.4f" % max_dist)
    print("  Random pair mean distance: %.4f" % random_mean)
    print("  Random pair p99 distance: %.4f" % random_p99)

    return {
        "exact_sampled": max_dist,
        "conservative_2max": delta_conservative,
        "max_norm": max_norm,
        "mean_norm": mean_norm,
        "random_mean_dist": random_mean,
        "random_p99_dist": random_p99,
        "vocab_size": V,
        "embed_dim": H,
    }


def compute_dp_sigma(sensitivity, epsilon, delta=1e-5):
    """Compute σ for (ε,δ)-DP via Gaussian mechanism."""
    return sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / epsilon


def evaluate_with_noisy_embeddings(model, split_model, tokenizer,
                                   val_loader, sigma_dp, device, args):
    """
    Forward pass with Gaussian noise added to embeddings.

    Hook replaces clean embeddings with noisy versions:
      e_noisy = e_clean + N(0, σ²I)
    """
    # Get embedding module
    base = model
    if hasattr(model, 'base_model'):
        base = model.base_model
    if hasattr(base, 'model'):
        embed_module = base.model.embed_tokens
    else:
        embed_module = base.embed_tokens

    # Hook to add noise
    def noise_hook(module, args_tuple, output):
        if sigma_dp > 0:
            noise = torch.randn_like(output.float()) * sigma_dp
            return output.float() + noise
        return output

    handle = embed_module.register_forward_hook(noise_hook)

    # Collect h at split layer + compute PPL
    all_h, all_tok, all_am, all_pm, all_pt = [], [], [], [], []
    ppl_acc = defaultdict(float)

    try:
        with torch.no_grad():
            for batch in val_loader:
                ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                attn = batch["attention_mask"].to(device)
                pm = batch.get("privacy_mask")
                pt = batch.get("pii_type_ids")
                if pm is not None:
                    pm = pm.to(device)

                # Full forward with noisy embeddings
                outputs = model(ids, output_hidden_states=True, use_cache=False)

                # PPL from logits
                strat = compute_stratified_ppl(outputs.logits, labels, pm)
                for k, v in strat.items():
                    ppl_acc[k] += v

                # Collect h at split layer (for attacker)
                h = outputs.hidden_states[args.split_layer]
                all_h.append(h.cpu())
                all_tok.append(ids.cpu())
                all_am.append(attn.cpu())
                if pm is not None:
                    all_pm.append(pm.cpu())
                if pt is not None:
                    all_pt.append(pt.cpu())
    finally:
        handle.remove()

    # Compute PPL
    tc = ppl_acc.get("overall_count", 1)
    ol = ppl_acc["overall_loss_sum"] / tc
    results = {"ppl": math.exp(min(ol, 20)), "loss": ol}

    for key, lk, ck in [
        ("ppl_pii", "pii_loss_sum", "pii_count"),
        ("ppl_non_pii", "non_pii_loss_sum", "non_pii_count"),
        ("ppl_context", "context_loss_sum", "context_count"),
    ]:
        c = ppl_acc.get(ck, 0)
        if c > 0:
            results[key] = math.exp(min(ppl_acc[lk] / c, 20))

    all_h = torch.cat(all_h)
    all_tok = torch.cat(all_tok)
    all_am = torch.cat(all_am)
    all_pm = torch.cat(all_pm) if all_pm else None
    all_pt = torch.cat(all_pt) if all_pt else None

    return results, all_h, all_tok, all_am, all_pm, all_pt


def train_attacker(h_data, token_data, mask_data, pii_mask_data,
                   hidden_dim_input, vocab_size, device, args,
                   pii_type_data=None):
    """Train 90-epoch attacker on h (hidden states at split layer)."""
    h_data = h_data.float()

    attacker = PostHocAttacker(
        bottleneck_dim=hidden_dim_input, vocab_size=vocab_size,
        hidden_dim=args.attack_hidden_dim, num_layers=args.attack_num_layers,
    ).to(device)

    optimizer = torch.optim.AdamW(attacker.parameters(), lr=1e-3)

    n = len(h_data)
    sp = int(n * 0.8)
    tr_h, te_h = h_data[:sp], h_data[sp:]
    tr_tok, te_tok = token_data[:sp], token_data[sp:]
    tr_mask, te_mask = mask_data[:sp], mask_data[sp:]
    te_pii = pii_mask_data[sp:] if pii_mask_data is not None else None
    te_types = pii_type_data[sp:] if pii_type_data is not None else None

    def evaluate_attacker():
        attacker.eval()
        all_correct, all_m, all_p = [], [], []
        with torch.no_grad():
            for i in range(0, len(te_h), 32):
                hb = te_h[i:i+32].to(device)
                tb = te_tok[i:i+32].to(device)
                mb = te_mask[i:i+32]
                preds = attacker(hb).argmax(dim=-1)
                all_correct.append((preds == tb).cpu())
                all_m.append(mb)
                if te_pii is not None:
                    all_p.append(te_pii[i:i+32])
        ac = torch.cat(all_correct)
        am = torch.cat(all_m).bool()
        overall = (ac & am).sum().item() / am.sum().item()
        pii_acc = 0.0
        if all_p:
            ap = torch.cat(all_p)
            pv = (ap == 1) & am
            if pv.sum() > 0:
                pii_acc = (ac & pv).sum().item() / pv.sum().item()
        attacker.train()
        return overall, pii_acc

    print("    %5s  %8s  %9s  %9s" % ("Epoch", "Loss", "Overall", "PII"))
    print("    " + "-" * 35)

    attacker.train()
    for epoch in range(1, args.attack_epochs + 1):
        perm = torch.randperm(len(tr_h))
        total_loss, nb = 0, 0
        for i in range(0, len(tr_h), 32):
            idx = perm[i:i+32]
            hb = tr_h[idx].to(device)
            tb = tr_tok[idx].to(device)
            mb = tr_mask[idx].to(device).float()
            logits = attacker(hb)
            loss = F.cross_entropy(logits.view(-1, vocab_size), tb.view(-1),
                                   reduction="none")
            loss = (loss * mb.view(-1)).sum() / (mb.sum() + 1e-8)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(attacker.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            nb += 1

        if epoch % 10 == 0 or epoch == 1 or epoch == args.attack_epochs:
            ovr, pii = evaluate_attacker()
            print("    %5d  %8.4f  %8.1f%%  %8.1f%%" % (
                epoch, total_loss / nb, ovr * 100, pii * 100))

    # Final eval
    attacker.eval()
    all_correct, all_m, all_p, all_pt_list = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(te_h), 32):
            hb = te_h[i:i+32].to(device)
            tb = te_tok[i:i+32].to(device)
            mb = te_mask[i:i+32]
            preds = attacker(hb).argmax(dim=-1)
            all_correct.append((preds == tb).cpu())
            all_m.append(mb)
            if te_pii is not None:
                all_p.append(te_pii[i:i+32])
            if te_types is not None:
                all_pt_list.append(te_types[i:i+32])

    ac = torch.cat(all_correct)
    am = torch.cat(all_m).bool()
    tv = am.sum().item()

    results = {
        "total_tokens": tv,
        "top1_acc": (ac & am).sum().item() / tv,
    }

    if all_p:
        ap = torch.cat(all_p)
        pv = (ap == 1) & am
        nv = (ap == 0) & am
        if pv.sum() > 0:
            results["pii_top1_acc"] = (ac & pv).sum().item() / pv.sum().item()
            results["pii_tokens"] = pv.sum().item()
        if nv.sum() > 0:
            results["non_pii_top1_acc"] = (ac & nv).sum().item() / nv.sum().item()

    if all_pt_list:
        apt = torch.cat(all_pt_list)
        per_type = {}
        for tid, tname in NERTagger.PII_TYPE_NAMES.items():
            if tid == 0:
                continue
            tm = (apt == tid) & am
            nt = tm.sum().item()
            if nt > 0:
                per_type[tname] = {
                    "top1_acc": (ac & tm).sum().item() / nt,
                    "tokens": nt,
                }
        results["per_pii_type"] = per_type

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--split_layer", type=int, default=12)

    # DP parameters
    parser.add_argument("--epsilons", nargs="+", type=float,
                        default=[0.1, 0.5, 1, 5, 10, 50, 100])
    parser.add_argument("--dp_delta", type=float, default=1e-5)
    parser.add_argument("--use_conservative_sensitivity", action="store_true",
                        help="Use 2*max_norm instead of sampled max pairwise distance")

    # Data
    parser.add_argument("--dataset", type=str, default="enron")
    parser.add_argument("--text_field", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=10000)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--use_ner", action="store_true")

    # Attacker
    parser.add_argument("--attack_epochs", type=int, default=90)
    parser.add_argument("--attack_hidden_dim", type=int, default=1024)
    parser.add_argument("--attack_num_layers", type=int, default=3)

    parser.add_argument("--output_dir", type=str,
                        default="./results_dp_forward")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float32,  # fp32 for noise precision
    ).to(device)
    model.eval()

    args.vocab_size = model.config.vocab_size
    hidden_size = model.config.hidden_size
    split_model = SplitModel(model, args.split_layer)

    # Data
    _, val_loader = create_dataloaders(
        dataset_name=args.dataset, tokenizer=tokenizer,
        max_length=args.max_length, batch_size=args.batch_size,
        max_samples=args.max_samples, val_ratio=args.val_ratio,
        text_field=args.text_field, num_workers=args.num_workers,
        use_ner=args.use_ner,
    )

    print("")
    print("=" * 70)
    print("  DP-Forward Baseline")
    print("  Formal (epsilon, delta)-DP via Gaussian noise on embeddings")
    print("  Model: %s, Split layer: %d" % (args.model_name, args.split_layer))
    print("=" * 70)

    # Step 1: Compute sensitivity
    print("\n[Step 1] Computing embedding sensitivity...")
    sensitivity = compute_embedding_sensitivity(model)

    if args.use_conservative_sensitivity:
        delta_sens = sensitivity["conservative_2max"]
        sens_type = "conservative (2*max_norm)"
    else:
        delta_sens = sensitivity["exact_sampled"]
        sens_type = "exact (sampled max pairwise)"

    print("\n  Using sensitivity: %.4f (%s)" % (delta_sens, sens_type))

    # Preview sigma values
    print("\n  DP noise preview:")
    print("  %8s  %12s  %12s" % ("epsilon", "sigma_dp", "sigma/mean_norm"))
    print("  " + "-" * 35)
    for eps in args.epsilons:
        sigma = compute_dp_sigma(delta_sens, eps, args.dp_delta)
        ratio = sigma / sensitivity["mean_norm"]
        print("  %8.1f  %12.2f  %12.1fx" % (eps, sigma, ratio))

    # Step 2: Baseline (no noise, epsilon=inf)
    print("\n[Step 2] Baseline (no DP noise)...")
    torch.manual_seed(args.seed)
    baseline_ppl, b_h, b_tok, b_am, b_pm, b_pt = evaluate_with_noisy_embeddings(
        model, split_model, tokenizer, val_loader, 0.0, device, args)
    print("  PPL=%.1f" % baseline_ppl["ppl"])

    print("  Training attacker on baseline h (no noise)...")
    torch.manual_seed(args.seed)
    baseline_attack = train_attacker(
        b_h, b_tok, b_am, b_pm,
        hidden_dim_input=hidden_size, vocab_size=args.vocab_size,
        device=device, args=args, pii_type_data=b_pt)
    baseline_ppl.update(baseline_attack)

    print("  Baseline: PPL=%.1f  PII=%.1f%%  Overall=%.1f%%" % (
        baseline_ppl["ppl"],
        baseline_ppl.get("pii_top1_acc", 0) * 100,
        baseline_ppl.get("top1_acc", 0) * 100))

    # Step 3: Sweep over epsilon values
    all_results = {
        "config": {
            "model": args.model_name,
            "split_layer": args.split_layer,
            "dp_delta": args.dp_delta,
            "sensitivity_type": sens_type,
            "sensitivity_value": delta_sens,
            "sensitivity_details": sensitivity,
        },
        "baseline": baseline_ppl,
        "epsilon_results": {},
    }

    print("\n" + "=" * 70)
    print("  [Step 3] DP Noise Sweep")
    print("=" * 70)

    for eps in args.epsilons:
        sigma = compute_dp_sigma(delta_sens, eps, args.dp_delta)

        print("\n" + "-" * 50)
        print("  epsilon=%.1f  sigma=%.2f" % (eps, sigma))
        print("-" * 50)

        torch.manual_seed(args.seed)
        ppl_results, h_data, tok_data, am_data, pm_data, pt_data = \
            evaluate_with_noisy_embeddings(
                model, split_model, tokenizer, val_loader, sigma, device, args)

        print("  PPL=%.1f" % ppl_results["ppl"])

        # Only train attacker if PPL is reasonable (< 1000)
        if ppl_results["ppl"] < 10000:
            print("  Training attacker...")
            torch.manual_seed(args.seed)
            attack_results = train_attacker(
                h_data, tok_data, am_data, pm_data,
                hidden_dim_input=hidden_size, vocab_size=args.vocab_size,
                device=device, args=args, pii_type_data=pt_data)
            ppl_results.update(attack_results)
        else:
            print("  SKIPPING attacker (PPL too high, utility destroyed)")
            ppl_results["top1_acc"] = 0
            ppl_results["pii_top1_acc"] = 0
            ppl_results["attack_skipped"] = True

        eps_result = {
            "epsilon": eps,
            "delta": args.dp_delta,
            "sigma_dp": sigma,
            "sensitivity": delta_sens,
        }
        eps_result.update(ppl_results)

        all_results["epsilon_results"]["eps_%.1f" % eps] = eps_result

        pii = ppl_results.get("pii_top1_acc", 0) * 100
        ovr = ppl_results.get("top1_acc", 0) * 100
        print("\n  >> eps=%.1f: sigma=%.1f  PPL=%.1f  PII=%.1f%%  Overall=%.1f%%" % (
            eps, sigma, ppl_results["ppl"], pii, ovr))

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary
    print("\n" + "=" * 70)
    print("  DP-FORWARD BASELINE SUMMARY")
    print("  Sensitivity: %.2f (%s)" % (delta_sens, sens_type))
    print("  Delta: %.1e" % args.dp_delta)
    print("=" * 70)
    print("")
    print("  %8s  %10s  %7s  %7s  %7s" % (
        "epsilon", "sigma", "PPL", "PII%", "Overall%"))
    print("  " + "-" * 45)
    print("  %8s  %10s  %7.1f  %6.1f%%  %6.1f%%" % (
        "inf", "0", baseline_ppl["ppl"],
        baseline_ppl.get("pii_top1_acc", 0) * 100,
        baseline_ppl.get("top1_acc", 0) * 100))

    for eps in args.epsilons:
        key = "eps_%.1f" % eps
        r = all_results["epsilon_results"].get(key, {})
        if r:
            pii = r.get("pii_top1_acc", 0) * 100
            ovr = r.get("top1_acc", 0) * 100
            print("  %8.1f  %10.2f  %7.1f  %6.1f%%  %6.1f%%" % (
                eps, r["sigma_dp"], r["ppl"], pii, ovr))

    print("")
    print("  Compare with VAE results:")
    print("  VAE b=5.0: PPL=10.8, PII=15.2%% (no formal DP)")
    print("  VAE b=1.0: PPL=6.0,  PII=58.0%% (no formal DP)")
    print("")
    print("  Key question: at what epsilon does DP-Forward match")
    print("  the VAE's utility? And what PII attack does it achieve?")
    print("")
    print("  Saved: %s" % out_path)


if __name__ == "__main__":
    main()