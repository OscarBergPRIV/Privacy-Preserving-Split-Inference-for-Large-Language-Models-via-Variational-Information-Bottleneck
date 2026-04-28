"""
Evaluation for VAE-based privacy-preserving split inference.

Key features:
    - 90-epoch attacker training (convergence guaranteed)
    - Prints attack accuracy every 10 epochs during training
    - Runs on SAMPLED z (what attacker would actually intercept)
    - Identical metrics to evaluate_v5.py for direct comparison
    - Imports compute_stratified_ppl from evaluate_v5 for consistency
    - Baseline is computed ONCE and cached to shared file
    - vae_no_lora removed (proven identical to vae_defended)

Usage:
    python evaluate_vVAE.py \
        --joint_checkpoint ./workdir_vVAE/joint_best.pt \
        --output_dir ./results_vVAE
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
from models_vae import SplitVAE
from data import create_dataloaders, NERTagger
from train_v5 import SplitModel
from evaluate_v5 import compute_stratified_ppl


def train_attacker_with_logging(z_data, token_data, mask_data, pii_mask_data,
                                bottleneck_dim, vocab_size, device, args,
                                pii_type_data=None):
    """
    Train post-hoc attacker for 90 epochs with periodic accuracy logging.
    Matches evaluate_v5.train_post_hoc_attacker exactly except:
    - 90 epochs instead of 15
    - Prints test accuracy every 10 epochs
    """
    z_data = z_data.float()

    attacker = PostHocAttacker(
        bottleneck_dim=bottleneck_dim, vocab_size=vocab_size,
        hidden_dim=args.attack_hidden_dim, num_layers=args.attack_num_layers,
    ).to(device)

    optimizer = torch.optim.AdamW(attacker.parameters(), lr=1e-3)

    # SAME sequential 80/20 split as v5
    n = len(z_data)
    sp = int(n * 0.8)
    tr_z, te_z = z_data[:sp], z_data[sp:]
    tr_tok, te_tok = token_data[:sp], token_data[sp:]
    tr_mask, te_mask = mask_data[:sp], mask_data[sp:]

    te_pii = pii_mask_data[sp:] if pii_mask_data is not None else None
    te_types = pii_type_data[sp:] if pii_type_data is not None else None

    def evaluate_attacker():
        """Quick eval on test set, returns (overall_acc, pii_acc)."""
        attacker.eval()
        all_correct, all_m, all_p = [], [], []
        with torch.no_grad():
            for i in range(0, len(te_z), 32):
                zb = te_z[i:i+32].to(device)
                tb = te_tok[i:i+32].to(device)
                mb = te_mask[i:i+32]
                preds = attacker(zb).argmax(dim=-1)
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

    # Training with periodic logging
    print("    %5s  %8s  %9s  %9s" % ("Epoch", "Loss", "Overall", "PII"))
    print("    " + "-" * 35)

    attacker.train()
    for epoch in range(1, args.attack_epochs + 1):
        perm = torch.randperm(len(tr_z))
        total_loss, nb = 0, 0
        for i in range(0, len(tr_z), 32):
            idx = perm[i:i+32]
            zb = tr_z[idx].to(device)
            tb = tr_tok[idx].to(device)
            mb = tr_mask[idx].to(device).float()
            logits = attacker(zb)
            loss = F.cross_entropy(logits.view(-1, vocab_size), tb.view(-1),
                                   reduction="none")
            loss = (loss * mb.view(-1)).sum() / (mb.sum() + 1e-8)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(attacker.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            nb += 1

        # Log every 10 epochs + first + last
        if epoch % 10 == 0 or epoch == 1 or epoch == args.attack_epochs:
            ovr, pii = evaluate_attacker()
            print("    %5d  %8.4f  %8.1f%%  %8.1f%%" % (
                epoch, total_loss / nb, ovr * 100, pii * 100))

    # Final full evaluation (same as v5)
    attacker.eval()
    all_correct, all_t5, all_t10, all_m, all_p, all_pt = [], [], [], [], [], []

    with torch.no_grad():
        for i in range(0, len(te_z), 32):
            zb = te_z[i:i+32].to(device)
            tb = te_tok[i:i+32].to(device)
            mb = te_mask[i:i+32]
            logits = attacker(zb)
            preds = logits.argmax(dim=-1)
            correct = (preds == tb).cpu()
            _, t5 = logits.topk(5, dim=-1)
            _, t10 = logits.topk(10, dim=-1)
            all_correct.append(correct)
            all_t5.append((t5 == tb.unsqueeze(-1)).any(dim=-1).cpu())
            all_t10.append((t10 == tb.unsqueeze(-1)).any(dim=-1).cpu())
            all_m.append(mb)
            if te_pii is not None:
                all_p.append(te_pii[i:i+32])
            if te_types is not None:
                all_pt.append(te_types[i:i+32])

    ac = torch.cat(all_correct)
    t5 = torch.cat(all_t5)
    t10 = torch.cat(all_t10)
    am = torch.cat(all_m).bool()
    tv = am.sum().item()

    results = {
        "total_tokens": tv,
        "top1_acc": (ac & am).sum().item() / tv,
        "top5_acc": (t5 & am).sum().item() / tv,
        "top10_acc": (t10 & am).sum().item() / tv,
    }

    if all_p:
        ap = torch.cat(all_p)
        pv = (ap == 1) & am
        nv = (ap == 0) & am
        if pv.sum() > 0:
            results["pii_top1_acc"] = (ac & pv).sum().item() / pv.sum().item()
            results["pii_top5_acc"] = (t5 & pv).sum().item() / pv.sum().item()
            results["pii_tokens"] = pv.sum().item()
        if nv.sum() > 0:
            results["non_pii_top1_acc"] = (ac & nv).sum().item() / nv.sum().item()
            results["non_pii_tokens"] = nv.sum().item()

    if all_pt:
        apt = torch.cat(all_pt)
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


def evaluate_config(split_model, vae, val_loader, device, args,
                    config_name):
    """Evaluate one config using sampled z (what gets transmitted)."""
    all_z, all_tok, all_am, all_pm, all_pt = [], [], [], [], []
    ppl_acc = defaultdict(float)
    has_pii = False

    print("\n  [%s] Collecting z (sampled)..." % config_name)

    with torch.no_grad():
        for batch in val_loader:
            ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attn = batch["attention_mask"].to(device)
            pm = batch.get("privacy_mask")
            pt = batch.get("pii_type_ids")
            if pm is not None:
                pm = pm.to(device)
                has_pii = True

            with autocast('cuda', enabled=args.fp16):
                h = split_model.device_forward(ids)

                if vae is not None:
                    h_hat, z, mean, logvar = vae(h)
                    logits = split_model.server_forward(h_hat, ids)
                    all_z.append(z.cpu())
                else:
                    logits = split_model.model(ids, use_cache=False).logits
                    all_z.append(h.cpu())

                strat = compute_stratified_ppl(logits, labels, pm)
                for k, v in strat.items():
                    ppl_acc[k] += v

            all_tok.append(ids.cpu())
            all_am.append(attn.cpu())
            if pm is not None:
                all_pm.append(pm.cpu())
            if pt is not None:
                all_pt.append(pt.cpu())

    # Compute PPL
    tc = ppl_acc.get("overall_count", 1)
    ol = ppl_acc["overall_loss_sum"] / tc
    results = {"ppl": math.exp(min(ol, 20)), "loss": ol}

    if has_pii:
        for key, lk, ck in [
            ("ppl_pii", "pii_loss_sum", "pii_count"),
            ("ppl_non_pii", "non_pii_loss_sum", "non_pii_count"),
            ("ppl_context", "context_loss_sum", "context_count"),
        ]:
            c = ppl_acc.get(ck, 0)
            if c > 0:
                results[key] = math.exp(min(ppl_acc[lk] / c, 20))

    # Compute VAE-specific metrics
    if vae is not None:
        all_z_cat = torch.cat(all_z)
        z_norm = all_z_cat.float().norm(dim=-1).mean().item()
        z_std = all_z_cat.float().std(dim=-1).mean().item()
        results["z_norm_mean"] = z_norm
        results["z_std_mean"] = z_std

    # Train attacker
    all_z = torch.cat(all_z)
    all_tok = torch.cat(all_tok)
    all_am = torch.cat(all_am)
    pd = torch.cat(all_pm) if all_pm else None
    ptd = torch.cat(all_pt) if all_pt else None

    print("  [%s] Training %d-epoch attacker (z_dim=%d)..." % (
        config_name, args.attack_epochs, all_z.size(-1)))
    attack = train_attacker_with_logging(
        all_z, all_tok, all_am, pd,
        bottleneck_dim=all_z.size(-1), vocab_size=args.vocab_size,
        device=device, args=args, pii_type_data=ptd,
    )
    results.update(attack)
    return results


def load_or_compute_baseline(split_model, val_loader, device, args,
                             baseline_path):
    """Load cached baseline or compute and save it."""
    if os.path.exists(baseline_path):
        print("\n[Baseline] Loading cached results from %s" % baseline_path)
        with open(baseline_path, "r") as f:
            baseline = json.load(f)
        print("  PPL=%.1f  PII=%.1f%%" % (
            baseline.get("ppl", 0),
            baseline.get("pii_top1_acc", 0) * 100))
        return baseline

    print("\n[Baseline] Computing (will be cached for future configs)...")
    torch.manual_seed(args.seed)
    baseline = evaluate_config(
        split_model, None, val_loader, device, args, "baseline")

    os.makedirs(os.path.dirname(baseline_path), exist_ok=True)
    with open(baseline_path, "w") as f:
        json.dump(baseline, f, indent=2)
    print("  Cached to: %s" % baseline_path)
    print("  PPL=%.1f  PII=%.1f%%" % (
        baseline.get("ppl", 0),
        baseline.get("pii_top1_acc", 0) * 100))
    return baseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--split_layer", type=int, default=12)
    parser.add_argument("--bottleneck_dim", type=int, default=56)

    parser.add_argument("--joint_checkpoint", type=str, required=True)

    # Data (IDENTICAL to v5)
    parser.add_argument("--dataset", type=str, default="enron")
    parser.add_argument("--text_field", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=10000)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--use_ner", action="store_true")

    # Attacker (90 epochs for convergence)
    parser.add_argument("--attack_epochs", type=int, default=90)
    parser.add_argument("--attack_hidden_dim", type=int, default=1024)
    parser.add_argument("--attack_num_layers", type=int, default=3)

    parser.add_argument("--output_dir", type=str, default="./results_vVAE")
    parser.add_argument("--baseline_cache", type=str,
                        default="./results_vVAE/baseline_cache.json")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    args.pad_token_id = tokenizer.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if args.fp16 else torch.float32,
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

    # Load checkpoint
    ckpt = torch.load(args.joint_checkpoint, map_location=device)
    beta = ckpt.get("beta", ckpt.get("args", {}).get("beta", "N/A"))
    lam = ckpt.get("target_lambda",
                    ckpt.get("args", {}).get("target_lambda", "N/A"))

    print("")
    print("=" * 60)
    print("  VAE Evaluation")
    print("  Model: %s L%d" % (args.model_name, args.split_layer))
    print("  Beta: %s, Lambda: %s" % (beta, lam))
    print("  Attacker: %d epochs" % args.attack_epochs)
    print("=" * 60)

    all_results = {}

    # 1. Baseline - load from cache or compute once
    all_results["baseline"] = load_or_compute_baseline(
        split_model, val_loader, device, args, args.baseline_cache)

    # 2. VAE + LoRA (the defense being evaluated)
    print("\n[VAE Defended] Evaluating...")
    vae = SplitVAE(
        hidden_size=hidden_size,
        bottleneck_dim=args.bottleneck_dim,
    ).to(device)
    vae.load_state_dict(ckpt["vae"])
    vae.eval()

    lora_path = ckpt.get("lora_path")
    if lora_path and os.path.exists(lora_path):
        from peft import PeftModel
        model_lora = PeftModel.from_pretrained(model, lora_path)
        model_lora.eval()
        sm_lora = SplitModel(model_lora, args.split_layer)
        print("  Loaded LoRA from %s" % lora_path)
    else:
        sm_lora = split_model
        print("  WARNING: No LoRA found, using base model")

    torch.manual_seed(args.seed)
    all_results["vae_defended"] = evaluate_config(
        sm_lora, vae, val_loader, device, args, "vae_defended")

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print("")
    print("=" * 70)
    print("  EVALUATION SUMMARY (VAE)")
    print("  beta=%s, lambda=%s" % (beta, lam))
    print("=" * 70)
    print("")
    print("  %-20s  %7s  %8s  %8s  %7s  %7s  %7s" % (
        "Config", "PPL", "PPL_PII", "PPL_Ctx", "Atk%%", "PII%%", "z_norm"))
    print("  " + "-" * 72)

    for name, r in all_results.items():
        pii = r.get("pii_top1_acc", 0)
        ovr = r.get("top1_acc", 0)
        znorm = r.get("z_norm_mean", 0)
        ppl = r.get("ppl", 0)
        ppl_pii = r.get("ppl_pii", 0)
        ppl_ctx = r.get("ppl_context", 0)
        print("  %-20s  %7.1f  %8.1f  %8.1f  %6.1f%%  %6.1f%%  %7.1f" % (
            name, ppl, ppl_pii, ppl_ctx, ovr * 100, pii * 100, znorm))

    # Per-PII type for defended config
    pt = all_results.get("vae_defended", {}).get("per_pii_type", {})
    if pt:
        print("")
        print("  Per-PII-type (vae_defended):")
        print("  %-10s  %8s  %7s" % ("Type", "Atk%%", "Tokens"))
        print("  " + "-" * 30)
        for ptype in sorted(pt.keys()):
            pd = pt[ptype]
            print("  %-10s  %7.1f%%  %7d" % (
                ptype, pd["top1_acc"] * 100, pd["tokens"]))

    # Privacy gain summary
    baseline_pii = all_results["baseline"].get("pii_top1_acc", 0)
    defended_pii = all_results["vae_defended"].get("pii_top1_acc", 0)
    if baseline_pii > 0:
        reduction = (1 - defended_pii / baseline_pii) * 100
        print("")
        print("  PII attack reduction: %.1f%% -> %.1f%% (%.1f%% reduction)" % (
            baseline_pii * 100, defended_pii * 100, reduction))

    print("")
    print("  Saved: %s" % out_path)


if __name__ == "__main__":
    main()