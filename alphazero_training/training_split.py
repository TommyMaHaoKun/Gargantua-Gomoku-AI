"""Partition original-game groups jointly across data sources and D4 aliases."""
import hashlib
import numpy as np
from .build_rapfi_loss_curriculum import _transform_state


def canonical_state(state):
    return hashlib.sha256(min(_transform_state(state, s).tobytes() for s in range(8))).hexdigest()


def regroup_pools(pools, seed, validation_fraction):
    if not 0 < validation_fraction < 0.5:
        raise ValueError("Global split requires a validation fraction in (0, 0.5)")
    parent, seen, cache = {}, {}, {}
    def find(node):
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]
    nodes_by_pool = []
    keys_by_pool = []
    for index, pool in enumerate(pools):
        nodes, keys = [], []
        for group, row in zip(pool.group_ids, pool.states):
            node = (index, str(group))
            raw = row.tobytes()
            if raw not in cache:
                cache[raw] = canonical_state(row)
            key = cache[raw]
            find(node)
            if key in seen:
                parent[find(node)] = find(seen[key])
            seen[key] = node
            nodes.append(node)
            keys.append(key)
        nodes_by_pool.append(nodes)
        keys_by_pool.append(keys)
    components = sorted({find(n) for n in parent})
    component_id = {node: i for i, node in enumerate(components)}
    pool_groups = [np.asarray([component_id[find(n)] for n in nodes]) for nodes in nodes_by_pool]
    shuffled = np.arange(len(components))
    np.random.default_rng(seed).shuffle(shuffled)
    target = max(1, round(len(components) * validation_fraction))
    validation = set()
    for group in shuffled:
        proposed = validation | {int(group)}
        if all(set(groups.tolist()) - proposed for groups in pool_groups):
            validation = proposed
        if len(validation) >= target:
            break
    if not validation:
        raise ValueError("No disjoint validation component leaves training data in every pool")
    training_keys, validation_keys = set(), set()
    for pool, groups, keys in zip(pools, pool_groups, keys_by_pool):
        mask = np.isin(groups, list(validation))
        pool.validation_indices = np.flatnonzero(mask)
        pool.training_indices = np.flatnonzero(~mask)
        pool.group_ids = groups
        pool.group_count = len(np.unique(groups))
        pool.group_key = "global_original_game_and_D4_component"
        priorities = pool.priority[pool.training_indices]
        _, inverse = np.unique(groups[pool.training_indices], return_inverse=True)
        sums = np.bincount(inverse, weights=priorities)
        probabilities = priorities / sums[inverse]
        pool.training_probabilities = probabilities / probabilities.sum()
        training_keys.update(keys[i] for i in pool.training_indices)
        validation_keys.update(keys[i] for i in pool.validation_indices)
    if training_keys & validation_keys:
        raise AssertionError("D4 split isolation failed")
    return {"method": "global original-game groups unioned by D4-equivalent states", "seed": seed,
        "components": len(components), "validation_components": len(validation),
        "training_d4_states": len(training_keys), "validation_d4_states": len(validation_keys),
        "train_validation_d4_overlap": 0,
        "validation_state_set_sha256": hashlib.sha256("\n".join(sorted(validation_keys)).encode()).hexdigest()}
