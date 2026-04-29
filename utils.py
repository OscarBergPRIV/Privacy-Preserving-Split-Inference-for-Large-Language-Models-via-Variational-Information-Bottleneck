"""
Shared utilities for privacy-preserving split LLM inference.

Contains:
    - SplitModel: splits an LLM at a given layer for device/server inference
    - LambdaScheduler: GRL lambda warmup schedule (used in ablation)
    - compute_stratified_ppl: stratified perplexity by PII/non-PII tokens
"""

import torch
import torch.nn.functional as F


class SplitModel:
    """
    Splits a pretrained LLM at a given layer.

    device_forward: runs layers 0..split_layer-1, returns hidden states
    server_forward: injects h_hat at split_layer, runs remaining layers
    """

    def __init__(self, model, split_layer):
        self.model = model
        self.split_layer = split_layer

        if hasattr(model, 'config'):
            self.num_layers = model.config.num_hidden_layers
        elif hasattr(model, 'base_model'):
            self.num_layers = model.base_model.model.config.num_hidden_layers
        else:
            raise ValueError("Cannot find model config")

        self.layers = self._find_layers(model)
        assert len(self.layers) == self.num_layers, \
            f"Found {len(self.layers)} layers, expected {self.num_layers}"
        assert split_layer < self.num_layers, \
            f"split_layer={split_layer} >= num_layers={self.num_layers}"

    def _find_layers(self, model):
        for attr_path in [
            lambda m: m.model.layers,       # Qwen, Llama, OLMoE
            lambda m: m.model.h,             # GPT-2
            lambda m: m.base_model.model.model.layers,  # PEFT-wrapped
        ]:
            try:
                layers = attr_path(model)
                if hasattr(layers, '__len__') and len(layers) > 0:
                    return layers
            except AttributeError:
                continue

        for name, module in model.named_modules():
            if name.endswith('.layers') and hasattr(module, '__len__'):
                if len(module) == self.num_layers:
                    print(f"[SplitModel] Found layers at: {name}")
                    return module

        raise ValueError("Cannot find transformer layers")

    @torch.no_grad()
    def device_forward(self, input_ids):
        outputs = self.model(
            input_ids, output_hidden_states=True, use_cache=False,
        )
        return outputs.hidden_states[self.split_layer].detach()

    def server_forward(self, h_hat, input_ids):
        target_layer = self.layers[self.split_layer]

        def hook_fn(module, args):
            if isinstance(args, tuple) and len(args) > 0:
                return (h_hat,) + args[1:]
            return args

        handle = target_layer.register_forward_pre_hook(hook_fn)
        try:
            outputs = self.model(input_ids, use_cache=False)
        finally:
            handle.remove()
        return outputs.logits


class LambdaScheduler:
    """
    GRL lambda scheduling (used in adversarial training ablation).

    Phase 1 (steps 0..pretrain_steps-1): lambda=0 (adversary pre-training)
    Phase 2 (pretrain..pretrain+warmup): linear ramp 0 -> target_lambda
    Phase 3 (beyond): lambda=target_lambda
    """

    def __init__(self, target_lambda, warmup_steps=5000, pretrain_steps=0):
        self.target_lambda = target_lambda
        self.warmup_steps = max(warmup_steps, 1)
        self.pretrain_steps = pretrain_steps

    def is_pretraining(self, step):
        return step < self.pretrain_steps

    def get_lambda(self, step):
        if step < self.pretrain_steps:
            return 0.0
        effective = step - self.pretrain_steps
        if effective >= self.warmup_steps:
            return self.target_lambda
        return self.target_lambda * (effective / self.warmup_steps)


def compute_stratified_ppl(logits, labels, privacy_mask, context_window=3):
    """
    Compute per-token cross-entropy loss stratified by PII type.

    Returns dict with:
        overall_loss_sum, overall_count
        pii_loss_sum, pii_count
        non_pii_loss_sum, non_pii_count
        context_loss_sum, context_count
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    per_token_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1), ignore_index=-100, reduction="none",
    ).view(shift_labels.shape)

    valid = (shift_labels != -100)
    result = {
        "overall_loss_sum": per_token_loss[valid].sum().item(),
        "overall_count": valid.sum().item(),
    }

    if privacy_mask is not None:
        sm = privacy_mask[:, 1:]
        B, S = sm.shape

        pv = (sm == 1) & valid
        result["pii_loss_sum"] = per_token_loss[pv].sum().item() if pv.any() else 0.0
        result["pii_count"] = pv.sum().item()

        nv = (sm == 0) & valid
        result["non_pii_loss_sum"] = per_token_loss[nv].sum().item() if nv.any() else 0.0
        result["non_pii_count"] = nv.sum().item()

        ctx = torch.zeros_like(sm)
        for b in range(B):
            in_pii, count = False, 0
            for s in range(S):
                if sm[b, s] == 1:
                    in_pii, count = True, 0
                elif in_pii:
                    count += 1
                    if count <= context_window:
                        ctx[b, s] = 1
                    else:
                        in_pii = False

        cv = (ctx == 1) & valid & (sm == 0)
        result["context_loss_sum"] = per_token_loss[cv].sum().item() if cv.any() else 0.0
        result["context_count"] = cv.sum().item()

    return result
