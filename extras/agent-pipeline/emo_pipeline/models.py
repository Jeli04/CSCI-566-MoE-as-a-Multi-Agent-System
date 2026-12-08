import random
import time
from dataclasses import dataclass, field


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float
    peak_gpu_bytes: int | None = None
    trace: dict = field(default_factory=dict)


def validate_assignment(assignment, layers, experts, top_k):
    if assignment is None:
        return
    if set(assignment) != {str(i) for i in range(layers)}:
        raise ValueError("Assignment must specify every MoE layer")
    for group in assignment.values():
        if (len(group) < top_k or len(group) != len(set(group))
                or any(type(e) is not int or not 0 <= e < experts for e in group)):
            raise ValueError("Invalid expert IDs or group smaller than router top-k")


class MockAdapter:
    """Synthetic outputs/routing only; no reference answers are consulted."""
    mock = True
    layers, experts, top_k = 2, 8, 2
    capabilities = {"trace": True, "restrict": True, "offload": False}
    identity = "mock-v1"

    def generate(self, prompt, role, max_tokens, seed, assignment=None, trace=False):
        validate_assignment(assignment, self.layers, self.experts, self.top_k)
        start = time.perf_counter()
        text = ("Check the boundary conditions and arithmetic in the implementation."
                if role == "reviewer" else "def solution(*args):\n    return None\n")
        text = " ".join(text.split()[:max_tokens]) if role == "reviewer" else text
        records = {"prompt": {}, "output": {}}
        rng = random.Random(seed)
        for layer in range(self.layers):
            pool = assignment[str(layer)] if assignment else list(range(self.experts))
            preferred = ([0, 1, 2, 3] if role == "reviewer" else [4, 5, 6, 7])
            scores = {e: (10 if e in preferred else 0) + rng.random() for e in pool}
            chosen = sorted(pool, key=lambda e: scores[e], reverse=True)[:self.top_k]
            records["output"][str(layer)] = [chosen[:] for _ in text.split()]
            records["prompt"][str(layer)] = [chosen[:]]
        return Generation(text, len(prompt.split()), len(text.split()), time.perf_counter() - start,
                          trace=records if trace else {})


class HFAdapter:
    """Unrestricted causal LM generation; gated routing for verified OLMoE 4.50 layout.

    EMO custom code is NOT automatically trusted. A compatible local checkpoint or
    a reviewed adapter is required when its architecture differs from OLMoE.
    """
    mock = False

    def __init__(self, checkpoint, revision, device="cpu"):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if transformers.__version__ != "4.50.3":
            raise ValueError("HF adapter requires transformers==4.50.3")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, revision=revision, trust_remote_code=False).to(device).eval()
        self.device = device
        self.identity = {"checkpoint": checkpoint, "revision": revision,
                         "resolved_commit": getattr(self.model.config, "_commit_hash", None)}
        config = self.model.config
        self.gates = []
        if config.model_type == "olmoe":
            self.gates = [layer.mlp.gate for layer in self.model.model.layers]
            if not all(isinstance(gate, torch.nn.Linear) and gate.out_features == config.num_experts
                       for gate in self.gates):
                raise ValueError("Unrecognized OLMoE gate layout")
        self.layers = len(self.gates)
        self.experts = getattr(config, "num_experts", 0)
        self.top_k = getattr(config, "num_experts_per_tok", 0)
        self.capabilities = {"trace": bool(self.gates), "restrict": bool(self.gates), "offload": False}

    def generate(self, prompt, role, max_tokens, seed, assignment=None, trace=False):
        torch = self.torch
        if (assignment is not None or trace) and not self.gates:
            raise NotImplementedError("Expert tracing/restriction requires the supported OLMoE gate layout")
        validate_assignment(assignment, self.layers, self.experts, self.top_k)
        torch.manual_seed(seed)
        if self.tokenizer.chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        hooks = []
        records = {"prompt": {}, "output": {}}
        phase = [None]

        def hook_for(layer):
            def gate_hook(module, args, logits):
                if assignment is not None:
                    mask = torch.full_like(logits, float("-inf"))
                    allowed = assignment[str(layer)]
                    mask[..., allowed] = logits[..., allowed]
                    logits = mask
                if phase[0] is not None:
                    chosen = logits.topk(self.top_k, dim=-1).indices.reshape(-1, self.top_k).cpu().tolist()
                    records[phase[0]][str(layer)] = chosen
                return logits
            return gate_hook

        def sync():
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize(self.device)

        try:
            for i, gate in enumerate(self.gates):
                hooks.append(gate.register_forward_hook(hook_for(i)))
            if str(self.device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(self.device)
            sync()
            start = time.perf_counter()
            with torch.inference_mode():
                result = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                             use_cache=True, pad_token_id=self.tokenizer.eos_token_id)
            sync()
            elapsed = time.perf_counter() - start
            peak = (torch.cuda.max_memory_allocated(self.device)
                    if str(self.device).startswith("cuda") else None)
            prefix = inputs["input_ids"].shape[1]
            output = result[:, prefix:]
            if trace:
                # Replay chosen tokens outside timing. This captures every output token,
                # including the final token (generation cache hooks otherwise miss it).
                phase[0] = "prompt"
                with torch.inference_mode():
                    self.model(**inputs, use_cache=False)
                    phase[0] = "output"
                    self.model(input_ids=result, attention_mask=torch.ones_like(result), use_cache=False)
                records["output"] = {k: v[prefix:] for k, v in records["output"].items()}
            return Generation(self.tokenizer.decode(output[0], skip_special_tokens=True), prefix,
                              output.shape[1], elapsed, peak, records if trace else {})
        finally:
            for hook in hooks:
                hook.remove()
