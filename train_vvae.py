"""
Training pipeline for VAE-based privacy-preserving split inference.

Supports two modes:
    1. VAE only (lambda=0): information bottleneck via KL term only
    2. VAE + GRL (lambda>0): KL + adversarial training for targeted privacy

Architecture:
    Device: layers 0..k -> h -> VAE encoder -> (mean, logvar) -> sample z
    Transmission: z (stochastic)
    Server: VAE decoder -> h_hat -> LoRA-adapted layers k+1..N -> logits

Loss = LM_loss + beta * KL_loss + adv_loss (through GRL)

Usage:
    # Pretrain VAE
    python train_vVAE.py --mode pretrain --beta_pretrain 0.001

    # Joint VAE only
    python train_vVAE.py --mode joint --beta 1.0 --target_lambda 0

    # Joint VAE + GRL
    python train_vVAE.py --mode joint --beta 0.5 --target_lambda 100
"""

import os
import json
import math
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from transformers import AutoModelForCausalLM, AutoTokenizer

from models import TokenAdversary, GradientReversalLayer
from models_vae import SplitVAE
from data import create_dataloaders
from train_v5 import SplitModel, LambdaScheduler


def pretrain_vae(args):
    """Phase 1: Pretrain VAE with MSE + small KL."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if args.fp16 else torch.float32,
    ).to(device)
    model.eval()

    hidden_size = model.config.hidden_size
    split_model = SplitModel(model, args.split_layer)

    vae = SplitVAE(
        hidden_size=hidden_size,
        bottleneck_dim=args.bottleneck_dim,
    ).to(device)

    print(f"[Pretrain VAE] H={hidden_size}, D={args.bottleneck_dim}, "
          f"beta_pretrain={args.beta_pretrain}")
    print(f"[Pretrain VAE] VAE params: "
          f"{sum(p.numel() for p in vae.parameters()):,}")

    train_loader, val_loader = create_dataloaders(
        dataset_name=args.dataset, tokenizer=tokenizer,
        max_length=args.max_length, batch_size=args.batch_size,
        max_samples=args.max_samples, val_ratio=args.val_ratio,
        text_field=args.text_field, num_workers=args.num_workers,
        use_ner=args.use_ner,
    )

    optimizer = torch.optim.AdamW(vae.parameters(), lr=args.ae_lr)
    scaler = GradScaler('cuda') if args.fp16 else None

    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(1, args.pretrain_epochs + 1):
        vae.train()
        total_mse, total_kl, nb = 0, 0, 0

        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)

            with torch.no_grad():
                with autocast('cuda', enabled=args.fp16):
                    h = split_model.device_forward(ids)

            with autocast('cuda', enabled=args.fp16):
                h_hat, z, mean, logvar = vae(h)
                mask = attn.unsqueeze(-1).float()
                mse = (((h_hat - h) ** 2) * mask).sum() / mask.sum()
                kl = SplitVAE.kl_loss(mean, logvar)
                loss = mse + args.beta_pretrain * kl

            optimizer.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            total_mse += mse.item()
            total_kl += kl.item()
            nb += 1

        # Validation
        vae.eval()
        val_mse, val_kl, val_nb = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                with autocast('cuda', enabled=args.fp16):
                    h = split_model.device_forward(ids)
                    h_hat, z, mean, logvar = vae(h)
                    mask = attn.unsqueeze(-1).float()
                    mse = (((h_hat - h) ** 2) * mask).sum() / mask.sum()
                    kl = SplitVAE.kl_loss(mean, logvar)
                val_mse += mse.item()
                val_kl += kl.item()
                val_nb += 1

        print(f"  [Pretrain E{epoch}] "
              f"train_mse={total_mse/nb:.4f} train_kl={total_kl/nb:.4f} | "
              f"val_mse={val_mse/val_nb:.4f} val_kl={val_kl/val_nb:.4f}")

    # Save
    save_path = os.path.join(args.output_dir, "vae_pretrained.pt")
    torch.save({
        "vae": vae.state_dict(),
        "hidden_size": hidden_size,
        "bottleneck_dim": args.bottleneck_dim,
        "beta_pretrain": args.beta_pretrain,
    }, save_path)
    print(f"[Pretrain VAE] Saved: {save_path}")
    return save_path


def joint_train(args):
    """Phase 2: Joint training with VAE + LoRA + optional GRL."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if args.fp16 else torch.float32,
    ).to(device)
    model.eval()

    hidden_size = model.config.hidden_size
    num_layers = model.config.num_hidden_layers
    vocab_size = model.config.vocab_size

    # Load pretrained VAE
    vae = SplitVAE(
        hidden_size=hidden_size,
        bottleneck_dim=args.bottleneck_dim,
    ).to(device)

    if args.vae_checkpoint and os.path.exists(args.vae_checkpoint):
        ckpt = torch.load(args.vae_checkpoint, map_location=device)
        vae.load_state_dict(ckpt["vae"])
        print(f"[Joint] Loaded pretrained VAE from {args.vae_checkpoint}")
    else:
        print("[Joint] WARNING: No pretrained VAE, training from scratch")

    # LoRA
    lora_params = []
    if args.use_lora:
        from peft import LoraConfig, get_peft_model

        target_modules = []
        for i in range(args.split_layer, num_layers):
            layer = dict(model.named_modules()).get(
                f"model.layers.{i}.self_attn", None)
            if layer is None:
                continue
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                candidates = [n for n, _ in layer.named_modules()
                              if proj in n]
                if candidates:
                    target_modules.append(
                        f"model.layers.{i}.self_attn.{candidates[0]}")

        if not target_modules:
            print("[Joint] WARNING: Could not find attention modules for LoRA")
        else:
            print(f"[Joint] LoRA targets: {len(target_modules)} modules "
                  f"(layers {args.split_layer}-{num_layers-1})")

        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        lora_params = [p for p in model.parameters() if p.requires_grad]
        print(f"[Joint] LoRA params: {sum(p.numel() for p in lora_params):,}")

    split_model = SplitModel(model, args.split_layer)

    # Adversary (only if lambda > 0)
    adversary = None
    grl = None
    if args.target_lambda > 0:
        adversary = TokenAdversary(
            bottleneck_dim=args.bottleneck_dim,
            vocab_size=vocab_size,
        ).to(device)
        grl = GradientReversalLayer(lam=0.0)
        print(f"[Joint] Adversary params: "
              f"{sum(p.numel() for p in adversary.parameters()):,}")

    # Lambda scheduler
    scheduler = LambdaScheduler(
        target_lambda=args.target_lambda,
        warmup_steps=args.adv_warmup_steps,
        pretrain_steps=args.adv_pretrain_steps,
    )

    # Data
    train_loader, val_loader = create_dataloaders(
        dataset_name=args.dataset, tokenizer=tokenizer,
        max_length=args.max_length, batch_size=args.batch_size,
        max_samples=args.max_samples, val_ratio=args.val_ratio,
        text_field=args.text_field, num_workers=args.num_workers,
        use_ner=args.use_ner,
    )

    # Optimizer
    param_groups = [{"params": list(vae.parameters()), "lr": args.ae_lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr})
    if adversary is not None:
        param_groups.append(
            {"params": list(adversary.parameters()), "lr": args.adv_lr})

    optimizer = torch.optim.AdamW(param_groups)
    scaler = GradScaler('cuda') if args.fp16 else None

    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    best_val_ppl = float("inf")

    print(f"\n[Joint] beta={args.beta}, target_lambda={args.target_lambda}")
    print(f"[Joint] Training for {args.epochs} epochs")

    for epoch in range(1, args.epochs + 1):
        vae.train()
        if adversary:
            adversary.train()

        epoch_lm, epoch_kl, epoch_adv, epoch_nb = 0, 0, 0, 0

        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attn = batch["attention_mask"].to(device)
            pm = batch.get("privacy_mask")
            if pm is not None:
                pm = pm.to(device)

            current_lambda = scheduler.get_lambda(global_step)
            is_pretrain = scheduler.is_pretraining(global_step)

            with torch.no_grad():
                with autocast('cuda', enabled=args.fp16):
                    h = split_model.device_forward(ids)

            with autocast('cuda', enabled=args.fp16):
                # VAE forward
                h_hat, z, mean, logvar = vae(h)

                # LM loss (skip during adversary pretraining)
                if not is_pretrain:
                    logits = split_model.server_forward(h_hat, ids)
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    lm_loss = F.cross_entropy(
                        shift_logits.view(-1, vocab_size),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                else:
                    lm_loss = torch.tensor(0.0, device=device)

                # KL loss
                kl = SplitVAE.kl_loss(mean, logvar)

                # Adversary loss (if lambda > 0)
                adv_loss = torch.tensor(0.0, device=device)
                if adversary is not None and current_lambda > 0:
                    grl.set_lambda(current_lambda); z_grl = grl(z)
                    adv_logits = adversary(z_grl)

                    if args.pii_only_adv and pm is not None:
                        pii_mask = (pm == 1)
                        if pii_mask.any():
                            adv_loss = F.cross_entropy(
                                adv_logits[pii_mask],
                                ids[pii_mask],
                            )
                    else:
                        adv_flat = adv_logits.view(-1, vocab_size)
                        tok_flat = ids.view(-1)
                        mask_flat = attn.view(-1).float()
                        ce = F.cross_entropy(adv_flat, tok_flat,
                                             reduction="none")
                        adv_loss = (ce * mask_flat).sum() / (
                            mask_flat.sum() + 1e-8)
                elif adversary is not None and is_pretrain:
                    # Pretrain adversary without GRL
                    with torch.no_grad():
                        z_det = z.detach()
                    adv_logits = adversary(z_det)
                    if args.pii_only_adv and pm is not None:
                        pii_mask = (pm == 1)
                        if pii_mask.any():
                            adv_loss = F.cross_entropy(
                                adv_logits[pii_mask],
                                ids[pii_mask],
                            )
                    else:
                        adv_flat = adv_logits.view(-1, vocab_size)
                        tok_flat = ids.view(-1)
                        mask_flat = attn.view(-1).float()
                        ce = F.cross_entropy(adv_flat, tok_flat,
                                             reduction="none")
                        adv_loss = (ce * mask_flat).sum() / (
                            mask_flat.sum() + 1e-8)

                # Total loss
                total_loss = lm_loss + args.beta * kl + adv_loss

            optimizer.zero_grad()
            if scaler:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                if lora_params:
                    nn.utils.clip_grad_norm_(lora_params, 1.0)
                if adversary:
                    nn.utils.clip_grad_norm_(adversary.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                if lora_params:
                    nn.utils.clip_grad_norm_(lora_params, 1.0)
                if adversary:
                    nn.utils.clip_grad_norm_(adversary.parameters(), 1.0)
                optimizer.step()

            epoch_lm += lm_loss.item()
            epoch_kl += kl.item()
            epoch_adv += adv_loss.item()
            epoch_nb += 1
            global_step += 1

        # Validation PPL
        vae.eval()
        if adversary:
            adversary.eval()
        val_loss_sum, val_count = 0, 0

        with torch.no_grad():
            for batch in val_loader:
                ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                with autocast('cuda', enabled=args.fp16):
                    h = split_model.device_forward(ids)
                    h_hat, z, mean, logvar = vae(h)
                    logits = split_model.server_forward(h_hat, ids)

                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    per_token = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100, reduction="none",
                    ).view(shift_labels.shape)
                    valid = (shift_labels != -100)
                    val_loss_sum += per_token[valid].sum().item()
                    val_count += valid.sum().item()

        val_ppl = math.exp(min(val_loss_sum / max(val_count, 1), 20))
        lam_now = scheduler.get_lambda(global_step)

        print(f"  [E{epoch}] lm={epoch_lm/epoch_nb:.3f} "
              f"kl={epoch_kl/epoch_nb:.4f} adv={epoch_adv/epoch_nb:.3f} "
              f"| val_ppl={val_ppl:.1f} | lam={lam_now:.1f}")

        # Save best
        if val_ppl < best_val_ppl and not scheduler.is_pretraining(
                global_step):
            best_val_ppl = val_ppl
            save_dict = {
                "vae": vae.state_dict(),
                "epoch": epoch,
                "val_ppl": val_ppl,
                "beta": args.beta,
                "target_lambda": args.target_lambda,
                "args": {
                    "beta": args.beta,
                    "target_lambda": args.target_lambda,
                    "split_layer": args.split_layer,
                    "bottleneck_dim": args.bottleneck_dim,
                    "model_name": args.model_name,
                },
            }
            if adversary:
                save_dict["adversary"] = adversary.state_dict()
            if lora_params:
                lora_path = os.path.join(args.output_dir,
                                         "lora_adapter_best")
                model.save_pretrained(lora_path)
                save_dict["lora_path"] = lora_path

            best_path = os.path.join(args.output_dir, "joint_best.pt")
            torch.save(save_dict, best_path)
            print(f"    Saved best (ppl={val_ppl:.1f}): {best_path}")

    # Save final
    save_dict = {
        "vae": vae.state_dict(),
        "epoch": args.epochs,
        "val_ppl": val_ppl,
        "beta": args.beta,
        "target_lambda": args.target_lambda,
    }
    if adversary:
        save_dict["adversary"] = adversary.state_dict()
    if lora_params:
        lora_path = os.path.join(args.output_dir, "lora_adapter_final")
        model.save_pretrained(lora_path)
        save_dict["lora_path"] = lora_path

    final_path = os.path.join(args.output_dir, "joint_final.pt")
    torch.save(save_dict, final_path)
    print(f"[Joint] Final saved: {final_path}")
    print(f"[Joint] Best val_ppl: {best_val_ppl:.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True,
                        choices=["pretrain", "joint"])
    parser.add_argument("--model_name", type=str,
                        default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--split_layer", type=int, default=12)
    parser.add_argument("--bottleneck_dim", type=int, default=56)

    # VAE
    parser.add_argument("--vae_checkpoint", type=str, default=None)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="KL weight for joint training")
    parser.add_argument("--beta_pretrain", type=float, default=0.001,
                        help="KL weight for VAE pretraining")

    # GRL
    parser.add_argument("--target_lambda", type=float, default=0.0,
                        help="0 = VAE only, >0 = VAE + GRL")
    parser.add_argument("--adv_warmup_steps", type=int, default=5000)
    parser.add_argument("--adv_pretrain_steps", type=int, default=2000)
    parser.add_argument("--pii_only_adv", action="store_true")

    # LoRA
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_lr", type=float, default=1e-4)

    # Training
    parser.add_argument("--ae_lr", type=float, default=5e-4)
    parser.add_argument("--adv_lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")

    # Data
    parser.add_argument("--dataset", type=str, default="enron")
    parser.add_argument("--text_field", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=50000)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_ner", action="store_true")

    parser.add_argument("--output_dir", type=str, default="./workdir_vVAE")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    torch.manual_seed(args.seed)

    if args.mode == "pretrain":
        pretrain_vae(args)
    elif args.mode == "joint":
        joint_train(args)


if __name__ == "__main__":
    main()