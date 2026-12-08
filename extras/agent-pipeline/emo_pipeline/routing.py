import random
from collections import Counter


def aggregate(traces, layers, experts):
    counts = {str(layer): [0] * experts for layer in range(layers)}
    for trace in traces:
        if set(trace.get("output", {})) != set(counts):
            raise ValueError("Missing per-layer generated-token traces")
        for layer, tokens in trace["output"].items():
            for selected in tokens:
                for expert in selected:
                    counts[layer][expert] += 1
    if any(not sum(values) for values in counts.values()):
        raise ValueError("No generated-token observations")
    return counts


def select_groups(counts, size):
    groups = {}
    for layer, values in counts.items():
        if size > len(values) or size < 1:
            raise ValueError("Invalid group size")
        groups[layer] = sorted(range(len(values)), key=lambda e: (-values[e], e))[:size]
    return groups


def assignments(counts, size, experts, seed):
    selected = {role: select_groups(counts[role], size) for role in ("reviewer", "fixer")}
    pooled = {layer: [a + b for a, b in zip(values, counts["fixer"][layer])]
              for layer, values in counts["reviewer"].items()}
    shared = select_groups(pooled, size)
    rng = random.Random(seed)
    random_groups = {role: {layer: sorted(rng.sample(range(experts), size)) for layer in shared}
                     for role in selected}
    return {"direct": None, "unrestricted": None, "role_specific": selected,
            "swapped": {"reviewer": selected["fixer"], "fixer": selected["reviewer"]},
            "shared": {"reviewer": shared, "fixer": shared}, "random": random_groups}


def overlap(groups):
    return {layer: len(set(group) & set(groups["fixer"][layer])) /
            len(set(group) | set(groups["fixer"][layer]))
            for layer, group in groups["reviewer"].items()}


def union_size(groups, layers, experts):
    if groups is None:
        return layers * experts
    return sum(len(set(groups["reviewer"][layer]) | set(groups["fixer"][layer]))
               for layer in groups["reviewer"])
