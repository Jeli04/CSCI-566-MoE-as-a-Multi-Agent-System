"""Load role_train.py checkpoints (emo/ in this repo) on top of the released EMO/OLMoE model.

A fine-tuned run directory holds routers_final.pt (one gate weight per MoE layer), adapters_final.pt
(LoRA on chosen experts' MLPs) and pools.json (each role's allowed experts per layer). This module
mirrors emo/lora.py, emo/role_train.py:RouterHooks and emo/codeforces_eval.py:fast_moe_forward so the
model computes exactly what it computed in those evals.

Routing modes:
  free  - the fine-tuned router picks from all experts (as in the HumanEval / "free" Codeforces evals)
  pools - every position of a role's prompt and continuation routes only inside that role's pool
          (like emo_bench.py --role-pool). DebugBench roles map to the trained roles below.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MOE_BLOCKS = ("EmoSparseMoeBlock", "OlmoeSparseMoeBlock")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
# DebugBench role -> role pool trained in role_train.py (Planner / Programmer / Tester).
ROLE_TO_POOL = {"fixer": "programmer", "reviewer": "planner", "tester": "tester"}


def moe_blocks(model):
    blocks = [m for m in model.modules() if type(m).__name__ in MOE_BLOCKS]
    if len(blocks) != model.config.num_hidden_layers:
        raise RuntimeError(f"Expected one MoE block per layer, found {len(blocks)}")
    return blocks


class LoRALinear(nn.Module):
    """Same as emo/lora.py: base(x) + scale * B(A(x)), adapter in fp32."""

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


def load_routers(model, path):
    trained = torch.load(path, map_location="cpu")
    with torch.no_grad():
        for layer, block in enumerate(moe_blocks(model)):
            gate = block.gate
            gate.weight.copy_(trained[f"layer{layer}"].to(gate.weight.device, gate.weight.dtype))


def load_lora(model, path):
    data = torch.load(path, map_location="cpu")
    for block, experts in zip(moe_blocks(model), data["experts"]):
        for expert in experts:
            mlp = block.experts[expert]
            for name in PROJECTIONS:
                setattr(mlp, name, LoRALinear(getattr(mlp, name), data["rank"], data["alpha"]))
    modules = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    expected = {f"{n}.{p}" for n in modules for p in ("lora_A", "lora_B")}
    if expected != set(data["state"]):
        raise ValueError(f"{path}: adapter keys do not match the wrapped experts")
    with torch.no_grad():
        for n, m in modules.items():
            m.lora_A.copy_(data["state"][f"{n}.lora_A"])
            m.lora_B.copy_(data["state"][f"{n}.lora_B"])
    return len(modules)


class PoolRouting:
    """Forward hooks on every MoE gate that add -1e9 to experts outside the active role's pool
    (same bias as emo/codeforces_eval.py pools mode). `set_role(None)` routes freely."""

    def __init__(self, model, pools):
        blocks = moe_blocks(model)
        n_shared = getattr(blocks[0], "num_shared_experts", 0) or 0
        n_experts = blocks[0].num_experts
        n_routed = n_experts - n_shared
        device = model.get_input_embeddings().weight.device
        self.bias_of_pool = {}
        for role in pools["roles"]:
            member = torch.zeros(len(blocks), n_routed, dtype=torch.bool)
            for layer, pool in enumerate(pools["layers"][role]):
                member[layer, pool.get("allowed", pool["core"] + pool["private"])] = True
            bias = F.pad(torch.where(member, 0.0, -1e9), (0, n_shared))
            self.bias_of_pool[role] = bias.to(device)
        self.bias = None
        for layer, block in enumerate(blocks):
            block.gate.register_forward_hook(self._hook(layer))

    def _hook(self, layer):
        def hook(module, inputs, out):
            if self.bias is None:
                return out
            return out + self.bias[layer].to(out.device, out.dtype)
        return hook

    def set_role(self, role):
        if role is None:
            self.bias = None
            return
        pool = ROLE_TO_POOL[role]
        if pool not in self.bias_of_pool:
            raise ValueError(f"pools.json has no {pool!r} pool (for the {role} role)")
        self.bias = self.bias_of_pool[pool]


def fast_moe_forward(self, hidden_states):
    """emo/codeforces_eval.py:fast_moe_forward. EmoSparseMoeBlock.forward looping only over experts some
    token selected (the released code visits all 128 per layer); same routing and accumulation order."""
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    router_logits = self.gate(hidden_states)
    n_shared = self.num_shared_experts
    weights_std, chosen_std = torch.topk(
        F.softmax(router_logits[:, :-n_shared], dim=1, dtype=torch.float), self.top_k - n_shared, dim=-1
    )
    weights_sh, chosen_sh = torch.topk(
        F.softmax(router_logits[:, -n_shared:], dim=1, dtype=torch.float), n_shared, dim=-1
    )
    routing_weights = torch.cat([weights_std, weights_sh], dim=1).to(hidden_states.dtype)
    selected_experts = torch.cat([chosen_std, chosen_sh + (self.num_experts - n_shared)], dim=1)
    final = torch.zeros(
        (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
    )
    by_slot = selected_experts.T
    for expert_idx in torch.unique(selected_experts).tolist():
        idx, top_x = torch.where(by_slot == expert_idx)
        current = self.experts[expert_idx](hidden_states[top_x]) * routing_weights[top_x, idx, None]
        final.index_add_(0, top_x, current.to(hidden_states.dtype))
    return final.reshape(batch_size, sequence_length, hidden_dim), router_logits


def use_fast_moe(model):
    blocks = [m for m in model.modules() if type(m).__name__ == "EmoSparseMoeBlock"]
    if not blocks:
        return False
    for block in blocks:
        if block.always_active_experts or block.num_shared_experts < 1 or block.norm_topk_prob:
            return False
    type(blocks[0]).forward = fast_moe_forward
    return True
