"""
Topology, peer sampling, snapshot-based mixing and byte accounting for peer-to-peer
gossip. Pure functions over state dicts / index lists - no dependency on Clip or
MultiFCL, so this is unit-testable without a model (see tests/test_gossip.py).

NOVELTY_PLAN.md section 5.2 fixes the setting this serves: K clients, no server, a
communication graph that may be directed or time-varying, one gossip step = each client
reads a snapshot of `fanout` neighbours and mixes them in.

Topologies implemented now: "complete" (uniform random peer sampling every round - what
G1's vanilla gossip and, later, G3's push-sum use) and "ring" (fixed, worst-case mixing,
for the sweep in NOVELTY_PLAN.md section 9.2). "random_regular" and "time_varying_geometric"
are listed in that sweep too but not implemented yet - M2 only exercises "complete"; the
other two are deferred to M4 rather than shipped untested.
"""

import copy

import torch


# ---------------------------------------------------------------------- topologies

def sample_neighbors_complete(client_index, num_clients, fanout, rng):
    """Uniform random peer sampling: `fanout` distinct clients, never itself."""
    candidates = [c for c in range(num_clients) if c != client_index]
    fanout = min(fanout, len(candidates))
    return sorted(rng.sample(candidates, fanout)) if fanout > 0 else []


def sample_neighbors_ring(client_index, num_clients, fanout, rng):
    """
    Fixed ring: client i's neighbours are the fanout closest clients by ring distance
    (ceil(fanout/2) forward, floor(fanout/2) back), the same every round regardless of
    `rng` - the worst-mixing topology in the sweep, kept for comparison against "complete".
    """
    if num_clients <= 1:
        return []
    fanout = min(fanout, num_clients - 1)
    forward = (fanout + 1) // 2
    backward = fanout // 2
    neighbours = [(client_index + d) % num_clients for d in range(1, forward + 1)]
    neighbours += [(client_index - d) % num_clients for d in range(1, backward + 1)]
    return sorted(set(neighbours))


TOPOLOGIES = {"complete": sample_neighbors_complete, "ring": sample_neighbors_ring}


def sample_neighbors(topology, client_index, num_clients, fanout, rng):
    if topology not in TOPOLOGIES:
        raise ValueError(f"Unknown topology {topology!r}; choices are {sorted(TOPOLOGIES)}")
    return TOPOLOGIES[topology](client_index, num_clients, fanout, rng)


# ---------------------------------------------------------------------- snapshot mixing

def plan_gossip_round(clients_params, topology, fanout, rng, active=None):
    """
    The read half of one gossip round, over ALL active clients at once: decides every
    client's neighbours from ONE snapshot of clients_params, before anyone's state
    changes. This is the fix for the sister project's "live-model order bug"
    (NOVELTY_PLAN.md section 5.5) - a round is planned wholesale, then applied wholesale,
    so a client can never read another client's already-updated state from later in the
    same round.

    `active` restricts who takes part (e.g. clients with no data this task can still be
    read from as neighbours, matching the "relay" behaviour in the plan, but omitting a
    client from `active` also excludes it from initiating this round). Returns a dict
    {client_index: [neighbour_index, ...]}.
    """
    active = range(len(clients_params)) if active is None else active
    return {i: sample_neighbors(topology, i, len(clients_params), fanout, rng) for i in active}


def uniform_mix(own_state, neighbour_states):
    """
    D-PSGD-style unweighted average of own_state with each of neighbour_states, including
    self with weight 1 (so fanout 0 - no neighbours - is a no-op). This is deliberately
    naive: it does not know which classes a client has data for, so mixing in a neighbour's
    untrained (still-initial) rows for classes it never saw dilutes a client's own trained
    rows - the effect NOVELTY_PLAN.md section 5.4(a) motivates evidence-weighting against,
    kept here on purpose as the "before" baseline (G1) that G3 is meant to beat.
    """
    if not neighbour_states:
        return {k: v.clone() for k, v in own_state.items()}
    n = 1 + len(neighbour_states)
    return {
        key: (own_state[key] + sum(ns[key] for ns in neighbour_states)) / n
        for key in own_state
    }


def apply_gossip_round(clients_params, neighbours_by_client):
    """
    The write half: given the round planned by plan_gossip_round (so every neighbour list
    was chosen from the same pre-round snapshot), mix each active client's own state with
    its neighbours' PRE-ROUND states and return the new list of client params. Clients not
    in `neighbours_by_client` are returned unchanged (they did not initiate this round, but
    may still have been read from as a neighbour - that is the relay behaviour).
    """
    snapshot = clients_params  # already the pre-round state; never mutated below
    new_params = list(clients_params)
    for client_index, neighbours in neighbours_by_client.items():
        neighbour_states = [snapshot[n] for n in neighbours]
        new_params[client_index] = uniform_mix(snapshot[client_index], neighbour_states)
    return new_params


def gossip_round(clients_params, topology, fanout, rng, active=None):
    """plan + apply in one call, for when nothing else needs the plan in between."""
    plan = plan_gossip_round(clients_params, topology, fanout, rng, active)
    return apply_gossip_round(clients_params, plan), plan


# ---------------------------------------------------------------------- push-sum

def push_sum_step(s_list, omega_list, topology, fanout, rng):
    """
    One push-sum step (Kempe et al., FOCS 2003) over K clients' (s_i, omega_i) pairs -
    the mechanism NOVELTY_PLAN.md section 5.4 (G3) uses in place of G1's uniform_mix.

    Where uniform_mix AVERAGES snapshot values (own + neighbours, divided by count),
    push-sum SPLITS AND SUMS mass: client i keeps a 1/(k_i+1) share of (s_i, omega_i) and
    pushes an equal share to each of its k_i sampled neighbours; every client's new state
    is the SUM of every share addressed to it (its own retained share, plus whatever
    arrived from clients that happened to pick it this step). Total mass (Σ s, Σ omega) is
    exactly conserved, so after enough steps every ratio s_i/omega_i converges to the true
    weighted average Σ(omega_i · x_i) / Σ(omega_i) - the class-wise evidence weighting
    NOVELTY_PLAN.md section 5.4(a) needs, which repeated uniform_mix cannot express: with
    weights this skewed (most clients hold zero mass for most classes - see section 3.2's
    measured 78% zero-sample rate), averaging in a bunch of zero-weight clients as if they
    were equally informed dilutes the signal roughly fanout-to-one; push-sum instead lets
    zero-mass clients relay without ever contributing to the sum.

    Neighbours are sampled fresh every step from a snapshot of the CURRENT (pre-step)
    state, same snapshot discipline as plan_gossip_round/apply_gossip_round - see that
    module docstring for why (the sister project's live-model order bug).

    `s_list[i]` is a dict of tensors (one state can span several parameter tensors - a
    class's row across all 5 heads, or the whole adapter set - mixed together atomically);
    `omega_list[i]` is a plain float. Every client always participates (there is no
    `active` restriction here, unlike plan_gossip_round): a client with zero current
    evidence still has to relay whatever mass reaches it, or that mass would be stranded
    and never reach the clients who need it - the "relay" behaviour of NOVELTY_PLAN.md
    section 5.5, made structural rather than optional for push-sum.

    Returns (new_s_list, new_omega_list, neighbours_by_client) - the plan is also returned
    so callers can do byte accounting (push_sum_bytes) without resampling.
    """
    k = len(s_list)
    neighbours_by_client = {i: sample_neighbors(topology, i, k, fanout, rng) for i in range(k)}

    new_s = [{key: torch.zeros_like(v) for key, v in s_list[i].items()} for i in range(k)]
    new_omega = [0.0] * k

    for i in range(k):
        neighbours = neighbours_by_client[i]
        share = 1.0 / (1 + len(neighbours))
        targets = [i] + neighbours  # self-retention is just "pushing to yourself"
        for t in targets:
            for key, v in s_list[i].items():
                new_s[t][key] += share * v
            new_omega[t] += share * omega_list[i]

    return new_s, new_omega, neighbours_by_client


def push_sum_readout(s_list, omega_list, previous_values=None):
    """
    x_i <- s_i / omega_i wherever omega_i > 0 (real mass has arrived); otherwise keep
    `previous_values[i]` (still stale - no evidence has reached this client yet through
    however many steps have run). Returns a list of dicts, or None entries where there is
    neither mass nor a previous value to fall back on.
    """
    out = []
    for i in range(len(s_list)):
        if omega_list[i] > 0:
            out.append({key: v / omega_list[i] for key, v in s_list[i].items()})
        else:
            out.append(previous_values[i] if previous_values is not None else None)
    return out


def relative_disagreement(values):
    """
    Consensus-distance diagnostic (NOVELTY_PLAN.md section 8, "decentralization
    diagnostics"): mean distance of each client's state from the cross-client mean,
    relative to the mean state's own magnitude - so it reads as a fraction regardless of
    the parameters' absolute scale, comparable across rounds and across adapters vs rows.
    `values` is a list of dicts of tensors (None entries are skipped - a client with no
    state yet contributes nothing to either the mean or the spread). Returns None if fewer
    than 2 clients have a value (disagreement is undefined for 0 or 1 points).
    """
    present = [v for v in values if v is not None]
    if len(present) < 2:
        return None

    def flat(d):
        return torch.cat([t.reshape(-1) for _, t in sorted(d.items())])

    vecs = torch.stack([flat(v) for v in present])
    mean = vecs.mean(dim=0)
    mean_norm = mean.norm().item()
    spread = (vecs - mean).norm(dim=1).mean().item()
    return spread / (mean_norm + 1e-8)


def push_sum_bytes(s_list, neighbours_by_client):
    """Total bytes moved in one push-sum step: each directed (sender, neighbour) edge
    carries that sender's SHARE of its state (same size as the full state - the share is
    a scaled copy, not a smaller message) plus one float for the omega scalar."""
    total = 0
    for i, neighbours in neighbours_by_client.items():
        if not neighbours:
            continue
        size = message_bytes(s_list[i]) + 4  # + omega
        total += size * len(neighbours)
    return total


# ---------------------------------------------------------------------- byte accounting

def message_bytes(state_dict):
    """fp32 bytes to send one client's full mixed state to one neighbour."""
    return 4 * sum(v.numel() for v in state_dict.values())


def round_bytes(clients_params, neighbours_by_client):
    """
    Total bytes moved in one gossip round: each (client, neighbour) edge carries one full
    copy of the neighbour's state to the client - symmetric to B0's message_floats
    accounting (MultiFCL.py), which also counts a full parameter vector per message. If
    two clients happen to read each other in the same round, that is two separate,
    independently-counted messages, not a discount.
    """
    total = 0
    for client_index, neighbours in neighbours_by_client.items():
        if not neighbours:
            continue
        size = message_bytes(clients_params[neighbours[0]])
        total += size * len(neighbours)
    return total
