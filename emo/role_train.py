"""Router-only fine-tuning of EMO with role expert pools (Planner / Programmer / Tester).

Each role gets a pool per layer: a shared core (experts all roles use) plus private experts no other
role may use. During training a role's tokens may only route inside its pool, and an auxiliary loss
pulls the router's unrestricted probability mass into that pool, so the separation survives without
the mask. `--mode control` trains the same routers on the same data with no pools, for comparison.

`--open-roles programmer` makes a role "open": it may route to every expert except the other (closed)
roles' private experts, instead of only its own pool. The closed roles keep their exclusive experts.
Each pool layer in pools.json lists its "allowed" experts, which evaluation code uses for the mask.

Only the router (gate) weights train; experts, attention and embeddings stay frozen. Pools are built
from a role-probe run's selection split, and the probe's selection and eval problems are excluded
from training, so `role_probe.py probe --router-weights` gives a clean before/after comparison.

Continued training: `--init-from RUN` starts from RUN's final routers and adapters and reuses its
pools and train/dev split. `--loss-roles programmer` puts only that role's tokens in the loss,
`--train-lora-experts private:programmer` trains only the adapters on that role's private experts
(the others stay as loaded), `--freeze-routers` keeps the gates fixed, and `--end-label` counts the
separator after each loss role's part (e.g. "\\n\\nTest cases:\\n" after the code) as that role, so
the model learns to end its part.
"""

import argparse
import collections
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import sys
import time

from emo_bench import MODEL, default_revision, digest, moe_blocks, num_shared, read_jsonl, write_json, write_jsonl
from role_probe import encode, pieces_of, UNLABELLED


def build_pools(profile, segments, roles, core, private, draft_order, open_roles=(), selection="probe", seed=0):
    """profile: [segments, layers, n_routed] mean routing on the selection split.

    Per layer: `core` experts with the highest minimum use across roles, then a draft in `draft_order`
    where each role takes, in turn, the free expert it uses most relative to the busiest other role.
    A closed role is allowed its core + private experts; an open role every expert except the closed
    roles' private ones.
    selection="random" ignores the profile's values: per layer, disjoint random core and private sets of the
    same sizes (seeded), as an ablation of the probe-based choice.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    p_all = profile[[segments.index(r) for r in roles]]  # [roles, layers, E]
    pools = {r: [] for r in roles}
    for l in range(p_all.shape[1]):
        p = p_all[:, l]
        if selection == "random":
            perm = [int(e) for e in rng.permutation(p.shape[-1])]
            core_ids = perm[:core]
            own = {r: perm[core + i * private: core + (i + 1) * private] for i, r in enumerate(roles)}
        else:
            core_ids = [int(e) for e in np.argsort(-p.min(0))[:core]]
            own = {r: [] for r in roles}
        taken = set(core_ids) | {e for r in roles for e in own[r]}
        while any(len(own[r]) < private for r in roles):
            for r in draft_order:
                if len(own[r]) >= private:
                    continue
                i = roles.index(r)
                advantage = p[i] - np.delete(p, i, 0).max(0)
                advantage[list(taken)] = -np.inf
                e = int(np.argmax(advantage))
                own[r].append(e)
                taken.add(e)
        fenced = {e for r in roles if r not in open_roles for e in own[r]}
        for r in roles:
            allowed = (set(range(p.shape[-1])) - fenced) if r in open_roles else set(core_ids) | set(own[r])
            pools[r].append({"core": sorted(core_ids), "private": sorted(own[r]), "allowed": sorted(allowed)})
    return pools


class RouterHooks:
    """Forward hooks on every MoE gate. Adds `bias` ([T, n_experts]) to the logits when set, and keeps
    each layer's raw and biased routed-expert logits for the auxiliary losses."""

    def __init__(self, model):
        blocks = moe_blocks(model)
        self.blocks = blocks
        self.n_routed = blocks[0].num_experts - num_shared(blocks[0])
        self.routed_k = blocks[0].top_k - num_shared(blocks[0])
        self.bias, self.raw, self.biased = None, [None] * len(blocks), [None] * len(blocks)
        for layer, block in enumerate(blocks):
            block.gate.register_forward_hook(self._hook(layer))

    def _hook(self, layer):
        def hook(module, inputs, out):
            self.raw[layer] = out[:, :self.n_routed]
            if self.bias is not None:
                out = out + self.bias[layer].to(out.dtype)
            self.biased[layer] = out[:, :self.n_routed]
            return out
        return hook

    def gates(self):
        return [b.gate for b in self.blocks]


def train(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("EMO uses custom Transformers code. Use the .venv from requirements.txt (transformers==4.57.1).")
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("No CUDA GPU available. Run on an allocated GPU node.")
    out = Path(args.output)
    if out.exists():
        raise ValueError(f"Output already exists: {out}. Choose a new directory to preserve the run.")
    if args.lb_scope == "pool" and args.mode != "pools":
        raise ValueError("--lb-scope pool balances within role pools, so it needs --mode pools")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    probe_run = Path(args.probe_run)
    excluded = {json.loads(l)["id"] for l in open(probe_run / "examples.jsonl")}
    rows = [r for r in read_jsonl(args.data) if r["id"] not in excluded]
    pieces0, roles = pieces_of(rows[0])
    controls = list(dict.fromkeys(n for _, n in pieces0 if n not in roles and n != UNLABELLED))
    segments = controls + roles
    sel = torch.load(probe_run / "selection_profiles.pt")
    if sel["segments"] != segments:
        raise ValueError(f"Probe segments {sel['segments']} differ from data segments {segments}")
    draft = [r for r in args.draft_order.split(",") if r in roles] + [r for r in roles if r not in args.draft_order.split(",")]
    open_roles = [r for r in args.open_roles.split(",") if r]
    if set(open_roles) - set(roles) or set(open_roles) == set(roles):
        raise ValueError(f"--open-roles must name some but not all of {roles}")
    loss_roles = [r for r in args.loss_roles.split(",") if r] or list(roles)
    if set(loss_roles) - set(roles):
        raise ValueError(f"--loss-roles must be among {roles}")
    init = Path(args.init_from) if args.init_from else None
    if init is not None:
        if init.resolve() == out.resolve():
            raise ValueError("--init-from and --output must differ")
        for f in ("routers_final.pt", "pools.json", "split.jsonl", "metadata.json"):
            if not (init / f).is_file():
                raise ValueError(f"--init-from {init}: {f} missing")
        init_meta = json.loads((init / "metadata.json").read_text())
        if not init_meta.get("complete"):
            raise ValueError(f"--init-from {init} did not finish training")
        if init_meta["mode"] != args.mode:
            raise ValueError(f"--init-from {init} was trained with --mode {init_meta['mode']}, not {args.mode}")
        init_pools = json.loads((init / "pools.json").read_text())
        if (init_pools["core"], init_pools["private"]) != (args.core, args.private):
            raise ValueError(f"--init-from {init} has core/private {init_pools['core']}/{init_pools['private']}")
        pools, open_roles = init_pools["layers"], init_pools.get("open_roles", [])
        pools_record = {**init_pools, "copied_from": str(init / "pools.json")}
    else:
        pools = build_pools(sel["segment_profile"].double().numpy(), segments, roles, args.core, args.private, draft,
                            open_roles, args.pool_selection, args.pool_seed)
        pools_record = {"roles": roles, "core": args.core, "private": args.private, "draft_order": draft,
                        "selection": args.pool_selection, "pool_seed": args.pool_seed,
                        "open_roles": open_roles, "source": str(probe_run / "selection_profiles.pt"), "layers": pools}
    lora_only = None  # per layer, the experts whose adapters train (None = all wrapped experts)
    if args.train_lora_experts != "all":
        kind, _, role = args.train_lora_experts.partition(":")
        if kind != "private" or role not in roles:
            raise ValueError("--train-lora-experts must be 'all' or 'private:<role>'")
        lora_only = [set(pl["private"]) for pl in pools[role]]

    out.mkdir(parents=True)
    write_json(out / "pools.json", pools_record)

    revision = args.revision or default_revision(args.model)
    common = {"revision": revision, "trust_remote_code": True, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, **common, torch_dtype=dtype,
                                                 device_map="auto" if torch.cuda.is_available() else None,
                                                 attn_implementation="eager")
    model.config.output_router_logits = False
    model.config.use_cache = False
    hooks = RouterHooks(model)
    n_routed, n_layers, n_experts = hooks.n_routed, model.config.num_hidden_layers, model.config.num_experts
    for p in model.parameters():
        p.requires_grad_(False)
    gate_params = []
    init_routers = torch.load(init / "routers_final.pt") if init is not None else None
    for l, g in enumerate(hooks.gates()):
        g.weight.data = g.weight.data.float()  # train routers in fp32; the hook casts logits back
        if init_routers is not None:
            g.weight.data.copy_(init_routers[f"layer{l}"].to(g.weight.device, torch.float32))
        if not args.freeze_routers:
            g.weight.requires_grad_(True)
            gate_params.append(g.weight)
    for g in hooks.gates():
        # Runs after RouterHooks' hook, so the stored logits stay fp32 and the MoE block gets its own dtype back.
        g.register_forward_pre_hook(lambda m, inp: (inp[0].to(m.weight.dtype),))
        g.register_forward_hook(lambda m, inp, out: out.to(dtype))
    # Option A: LoRA adapters on every expert that belongs to some role pool (the same experts in both
    # modes, so pools vs control differ only in routing). Other experts and the shared expert stay frozen.
    lora_experts, lora_params = None, []
    if init is not None and (init / "adapters_final.pt").is_file() and args.train_experts != "lora":
        raise ValueError(f"--init-from {init} has adapters; pass --train-experts lora to load them")
    if args.train_experts == "lora":
        from lora import add_lora, load_lora
        if init is not None:
            if not (init / "adapters_final.pt").is_file():
                raise ValueError(f"--init-from {init}: adapters_final.pt missing")
            data = load_lora(model, init / "adapters_final.pt")  # wraps the run's experts with its rank/alpha
            lora_experts, args.lora_rank, args.lora_alpha = data["experts"], data["rank"], data["alpha"]
        else:
            if args.lora_scope == "all":  # every routed expert (the shared expert stays frozen)
                lora_experts = [list(range(n_routed)) for _ in range(n_layers)]
            else:
                lora_experts = [sorted({e for r in roles for e in pools[r][l]["core"] + pools[r][l]["private"]})
                                for l in range(n_layers)]
            add_lora(model, lora_experts, args.lora_rank, args.lora_alpha)
        for l, (block, experts) in enumerate(zip(moe_blocks(model), lora_experts)):
            if lora_only is not None and not lora_only[l] <= set(experts):
                raise ValueError(f"layer {l}: --train-lora-experts names experts without adapters")
            for e in experts:
                train_it = lora_only is None or e in lora_only[l]
                for name in ("gate_proj", "up_proj", "down_proj"):
                    m = getattr(block.experts[e], name)
                    for p in (m.lora_A, m.lora_B):
                        p.requires_grad_(train_it)
                        if train_it:
                            lora_params.append(p)
    if not gate_params and not lora_params:
        raise ValueError("nothing to train")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    device = model.get_input_embeddings().weight.device

    # Allowed-expert masks per role: [layers, n_experts] additive bias, shared expert(s) always allowed.
    role_bias, role_member = {}, {}
    for r in roles:
        member = torch.zeros(n_layers, n_routed, dtype=torch.bool)
        for l, pl in enumerate(pools[r]):
            member[l, pl["allowed"]] = True
        role_member[r] = member.to(device)
        bias = torch.where(member, 0.0, -1e9)
        role_bias[r] = F.pad(bias, (0, n_experts - n_routed)).to(device)

    def labelled(pieces):
        """With --end-label, the separator right after a loss role's part counts as that role."""
        if not args.end_label:
            return pieces
        return [[t, pieces[i - 1][1] if n == UNLABELLED and i > 0 and pieces[i - 1][1] in loss_roles else n]
                for i, (t, n) in enumerate(pieces)]

    examples = []
    for r in rows:
        ids, seg = encode(tokenizer, labelled(pieces_of(r)[0]), segments)
        if len(ids) <= args.max_tokens and all(seg.count(s) >= 2 for s in range(len(segments))):
            examples.append((r["id"], ids, seg))
    rng.shuffle(examples)
    if init is not None:  # the same dev and train problems as the run we continue
        by_id = {e[0]: e for e in examples}
        split = read_jsonl(init / "split.jsonl")
        missing = [s["id"] for s in split if s["id"] not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} problems of {init}/split.jsonl are missing here, e.g. {missing[:3]}")
        dev = [by_id[s["id"]] for s in split if s["split"] == "dev"]
        train_set = [by_id[s["id"]] for s in split if s["split"] == "train"]
    else:
        dev, train_set = examples[:args.n_dev], examples[args.n_dev:]
    write_jsonl(out / "split.jsonl", [{"id": i, "split": "dev"} for i, _, _ in dev] + [{"id": i, "split": "train"} for i, _, _ in train_set])
    steps = int(len(train_set) * args.epochs) // args.grad_accum
    groups = ([{"params": gate_params, "lr": args.lr}] if gate_params else []) + \
             ([{"params": lora_params, "lr": args.lora_lr}] if lora_params else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    role_idx = {r: segments.index(r) for r in roles}

    settings = {"mode": args.mode, "model": args.model, "requested_revision": revision,
                "resolved_revision": getattr(model.config, "_commit_hash", None), "data": args.data,
                "data_sha256": digest(args.data), "probe_run": str(probe_run), "roles": roles, "controls": controls,
                "n_train": len(train_set), "n_dev": len(dev), "excluded_probe_problems": len(excluded),
                "epochs": args.epochs, "grad_accum": args.grad_accum, "optimizer_steps": steps, "lr": args.lr,
                "warmup": args.warmup, "lb_coef": args.lb_coef, "lb_scope": args.lb_scope, "pool_coef": args.pool_coef,
                "pool_selection": args.pool_selection, "pool_seed": args.pool_seed, "anneal_frac": args.anneal_frac,
                "lock_from": args.lock_from, "core": args.core,
                "private": args.private, "open_roles": open_roles, "max_tokens": args.max_tokens, "seed": args.seed,
                "train_experts": args.train_experts, "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
                "lora_scope": args.lora_scope, "lora_lr": args.lora_lr, "lora_experts_per_layer": [len(x) for x in lora_experts] if lora_experts else None,
                "init_from": str(init) if init is not None else None, "loss_roles": loss_roles,
                "train_lora_experts": args.train_lora_experts, "freeze_routers": args.freeze_routers,
                "end_label": args.end_label,
                "trained_lora_experts_per_layer": [len(x) for x in lora_only] if lora_only is not None else None,
                "trainable_parameters": sum(p.numel() for p in gate_params + lora_params),
                "trainable_router_parameters": sum(p.numel() for p in gate_params),
                "packages": {p: version(p) for p in ("torch", "transformers", "accelerate")},
                "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version}
    write_json(out / "metadata.json", settings)
    print(f"mode={args.mode} train={len(train_set)} dev={len(dev)} steps={steps} "
          f"trainable={settings['trainable_parameters']:,}", flush=True)

    # Global load balancing (EMO): expert-use fractions over the whole accumulated batch, not one problem.
    # Each problem backpropagates on its own, so the fractions come from a window of the last grad_accum
    # problems (this one included); they carry no gradient, as in the standard balancing loss.
    lb_window = collections.deque(maxlen=max(1, args.grad_accum - 1))

    def run(ids, seg, restrict, track=False):
        """Forward one example. Returns (loss-role CE sum, loss-role token count, lb loss, pool loss,
        per-role in-pool mass, per-role (CE sum, token count)).
        `track` adds this problem's expert use to the global-balancing window (training steps only)."""
        seg_t = torch.tensor(seg, device=device)
        # The bias stays set after the forward: gradient checkpointing re-runs the gates during
        # backward and must see the same mask. The next call replaces it.
        hooks.bias = None
        if restrict:
            bias = torch.zeros(n_layers, len(ids), n_experts, device=device)
            for r in roles:
                bias[:, seg_t == role_idx[r]] = role_bias[r][:, None, :]
            hooks.bias = bias
        logits = model(input_ids=torch.tensor([ids], device=device)).logits[0]
        is_role = torch.zeros(len(ids), dtype=torch.bool, device=device)
        for r in roles:
            is_role |= seg_t == role_idx[r]
        targets = torch.tensor(ids[1:], device=device)
        # Upcast only the role positions: the full fp32 logits (T x 100k) were the largest allocation.
        keep = is_role[:-1]
        ce_all = F.cross_entropy(logits[:-1][keep].float(), targets[keep], reduction="none")
        seg_kept = seg_t[:-1][keep]
        by_role = {r: (ce_all[seg_kept == role_idx[r]].sum(), int((seg_kept == role_idx[r]).sum())) for r in roles}
        ce = ce_all[sum(seg_kept == role_idx[r] for r in loss_roles).bool()]
        lb, pool, mass, counts = 0.0, 0.0, {}, []
        for l in range(n_layers):
            probs = torch.softmax(hooks.biased[l].float(), dim=-1)
            chosen = torch.zeros_like(probs).scatter_(1, probs.topk(hooks.routed_k, dim=-1).indices, 1.0)
            counts.append(chosen.sum(0).detach())
            if args.lb_scope == "pool":
                # Balance each role over its own pool only (role tokens cannot leave it); 7 = perfectly even.
                term = 0.0
                for r in roles:
                    pos, member = seg_t == role_idx[r], role_member[r][l]
                    f_r, p_r = chosen[pos].mean(0).detach()[member], probs[pos].mean(0)[member]
                    term = term + member.sum() * (f_r * p_r).sum()
                lb = lb + term / len(roles)
            else:
                if args.lb_scope == "global":
                    used = counts[l] + sum(c[l] for c, _ in lb_window)
                    frac = used / (len(ids) + sum(t for _, t in lb_window))
                else:  # "local": this problem alone, as in the first runs
                    frac = chosen.mean(0).detach()
                lb = lb + n_routed * (frac * probs.mean(0)).sum()
            raw = torch.softmax(hooks.raw[l].float(), dim=-1)
            for r in roles:
                pos = seg_t == role_idx[r]
                inside = (raw[pos] * role_member[r][l]).sum(-1).clamp_min(1e-9)
                pool = pool - inside.log().mean()
                mass[r] = mass.get(r, 0.0) + inside.mean().item() / n_layers
        if track:
            lb_window.append((counts, len(ids)))
        return ce.sum(), ce.numel(), lb / n_layers, pool / (n_layers * len(roles)), mass, by_role

    def evaluate():
        """Dev CE over all roles' tokens (as in every earlier run), plus each role's own CE."""
        model.eval()
        sums = {k: {r: 0.0 for r in roles} for k in ("restricted", "free")}
        counts, mass_tot = {r: 0 for r in roles}, {r: 0.0 for r in roles}
        with torch.no_grad():
            for _, ids, seg in dev:
                *_, by_r = run(ids, seg, True)
                _, _, _, _, mass, by_f = run(ids, seg, False)
                for r in roles:
                    sums["restricted"][r] += by_r[r][0].item(); sums["free"][r] += by_f[r][0].item()
                    counts[r] += by_r[r][1]; mass_tot[r] += mass[r] / len(dev)
        model.train()
        n = sum(counts.values())
        return {"restricted_ce": sum(sums["restricted"].values()) / n, "free_ce": sum(sums["free"].values()) / n,
                "role_restricted_ce": {r: round(sums["restricted"][r] / max(counts[r], 1), 4) for r in roles},
                "role_free_ce": {r: round(sums["free"][r] / max(counts[r], 1), 4) for r in roles},
                "in_pool_mass": {r: round(v, 4) for r, v in mass_tot.items()}}

    def save(tag):
        torch.save({f"layer{l}": g.weight.detach().to(torch.bfloat16).cpu() for l, g in enumerate(hooks.gates())},
                   out / f"routers_{tag}.pt")
        if lora_experts is not None:  # every wrapped expert, trained this run or not
            from lora import save_lora
            save_lora(model, out / f"adapters_{tag}.pt", lora_experts, args.lora_rank, args.lora_alpha)

    log = (out / "train_log.jsonl").open("x", encoding="utf-8")
    first = {"step": 0, **evaluate()}
    log.write(json.dumps(first) + "\n"); log.flush()
    print(json.dumps(first), flush=True)
    pools_mode = args.mode == "pools"
    lock_step = math.ceil(args.lock_from * steps)
    ramp_steps = args.anneal_frac * steps

    def schedule(step):
        """(hard lock on?, pool-loss weight) at optimizer step `step`. Defaults: locked from 0, full weight."""
        if not pools_mode:
            return False, 0.0
        ramp = min(1.0, step / ramp_steps) if ramp_steps > 0 else 1.0
        return step >= lock_step, args.pool_coef * ramp

    step, micro, started = 0, 0, time.monotonic()
    running = {"ce": 0.0, "lb": 0.0, "pool": 0.0, "n": 0}
    order = []
    for _ in range(math.ceil(args.epochs)):
        order += rng.sample(train_set, len(train_set))
    order = order[:steps * args.grad_accum]
    for _, ids, seg in order:
        restrict, pool_weight = schedule(step)
        ce_sum, n, lb, pool, _, _ = run(ids, seg, restrict, track=True)
        loss = ce_sum / max(n, 1) + args.lb_coef * lb + pool_weight * pool
        (loss / args.grad_accum).backward()
        running["ce"] += ce_sum.detach().item() / max(n, 1); running["lb"] += float(lb.detach())
        running["pool"] += float(pool.detach()) if torch.is_tensor(pool) else float(pool); running["n"] += 1
        micro += 1
        if micro % args.grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_(gate_params + lora_params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0 or step == steps:
            k = running.pop("n")
            rec = {"step": step, "lr": sched.get_last_lr()[0], "locked": restrict, "pool_weight": pool_weight, **{f"train_{a}": v / k for a, v in running.items()},
                   "elapsed_s": round(time.monotonic() - started)}
            running = {"ce": 0.0, "lb": 0.0, "pool": 0.0, "n": 0}
            if step % args.eval_every == 0 or step == steps:
                rec.update(evaluate())
                save("last")
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
    save("final")
    settings.update({"complete": True, "train_seconds": time.monotonic() - started, "final_eval": evaluate()})
    write_json(out / "metadata.json", settings)
    print(json.dumps(settings["final_eval"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("pools", "control"), required=True)
    parser.add_argument("--data", default="data/codecontests_roles.jsonl")
    parser.add_argument("--probe-run", required=True, help="role-probe run whose selection profiles seed the pools")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--core", type=int, default=12, help="shared experts per layer in every role's pool")
    parser.add_argument("--private", type=int, default=12, help="private experts per layer per role")
    parser.add_argument("--draft-order", default="tester,programmer,planner")
    parser.add_argument("--open-roles", default="",
                        help="comma-separated roles that may use every expert except other roles' private ones")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--lb-coef", type=float, default=0.01)
    parser.add_argument("--lb-scope", choices=("global", "local", "pool"), default="global",
                        help="global: balance expert use over the accumulated batch (EMO); local: within each problem "
                             "(the first runs, 6770874/6770875), which pushes one problem's tokens apart; pool: each "
                             "role within its own pool (pools mode only)")
    parser.add_argument("--train-experts", choices=("none", "lora"), default="none",
                        help="lora: also train LoRA adapters on every expert in some role pool (option A)")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-scope", choices=("pools", "all"), default="pools",
                        help="pools: LoRA on experts in some role pool (same set in both modes); all: every routed expert")
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    # The pool loss only moves probability mass into the pool (within-pool ratios are untouched), so it
    # does not compete with the restricted CE and can be weighted like it.
    parser.add_argument("--pool-coef", type=float, default=1.0)
    parser.add_argument("--pool-selection", choices=("probe", "random"), default="probe",
                        help="random: disjoint random pools of the same sizes (ablation of the probe-based draft)")
    parser.add_argument("--pool-seed", type=int, default=0, help="seed for --pool-selection random")
    parser.add_argument("--anneal-frac", type=float, default=0.0,
                        help="ramp the pool loss weight linearly from 0 to --pool-coef over this fraction of steps")
    parser.add_argument("--lock-from", type=float, default=0.0,
                        help="hard-restrict role tokens to their pools only from this fraction of steps on (pools mode)")
    parser.add_argument("--init-from", help="continue from this role-train run's final routers/adapters, pools and split")
    parser.add_argument("--loss-roles", default="", help="comma-separated roles whose tokens are in the loss (default: all)")
    parser.add_argument("--train-lora-experts", default="all",
                        help="all: every wrapped expert's adapters train; private:<role>: only that role's private experts")
    parser.add_argument("--freeze-routers", action="store_true", help="keep the router (gate) weights fixed")
    parser.add_argument("--end-label", action="store_true",
                        help="count the separator after each loss role's part as that role (learn to end the part)")
    parser.add_argument("--n-dev", type=int, default=88)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true", help="for smoke tests on a tiny model")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
