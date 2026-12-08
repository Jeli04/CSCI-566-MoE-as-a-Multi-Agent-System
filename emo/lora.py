"""Minimal LoRA for EMO's expert MLPs (no PEFT dependency).

Adapters wrap the gate/up/down projections of chosen experts in each MoE layer. B starts at zero, so a
freshly wrapped model computes exactly what the base model does. Adapter files store the wrapped
experts, rank and alpha alongside the weights, so evaluation can rebuild the same wrappers.
"""

import math

import torch
import torch.nn as nn

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """base(x) + scale * B(A(x)); the base Linear stays frozen, the adapter trains in fp32."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale, self.enabled = base, alpha / rank, True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + ((x.float() @ self.lora_A.T) @ self.lora_B.T * self.scale).to(y.dtype)


from emo_bench import moe_blocks  # EMO and OLMoE blocks share the expert MLP layout


def add_lora(model, experts_by_layer, rank, alpha):
    """Wrap the listed experts' projections. Returns the adapter parameters."""
    params = []
    for block, experts in zip(moe_blocks(model), experts_by_layer):
        for e in experts:
            mlp = block.experts[e]
            for name in PROJECTIONS:
                wrapped = LoRALinear(getattr(mlp, name), rank, alpha)
                setattr(mlp, name, wrapped)
                params += [wrapped.lora_A, wrapped.lora_B]
    return params


def lora_modules(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def save_lora(model, path, experts_by_layer, rank, alpha):
    state = {f"{n}.{p}": getattr(m, p).detach().cpu() for n, m in lora_modules(model).items() for p in ("lora_A", "lora_B")}
    torch.save({"experts": experts_by_layer, "rank": rank, "alpha": alpha, "state": state}, path)


def load_lora(model, path):
    """Load adapters into `model`, wrapping the stored experts first if the model has no adapters yet."""
    data = torch.load(path)
    mods = lora_modules(model)
    if not mods:
        add_lora(model, data["experts"], data["rank"], data["alpha"])
        mods = lora_modules(model)
    expected = {f"{n}.{p}" for n in mods for p in ("lora_A", "lora_B")}
    if expected != set(data["state"]):
        raise ValueError(f"{path}: adapters cover different experts than the ones already wrapped in the model")
    with torch.no_grad():
        for n, m in mods.items():
            m.lora_A.copy_(data["state"][f"{n}.lora_A"])
            m.lora_B.copy_(data["state"][f"{n}.lora_B"])
    set_lora_enabled(model, True)
    return data


def set_lora_enabled(model, enabled):
    for m in lora_modules(model).values():
        m.enabled = enabled
