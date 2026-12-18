"""
utils/gossip.py: topologies, snapshot semantics, mixing math, byte accounting.
No torch model needed - synthetic state dicts.

    python tests/test_gossip.py
"""

import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.gossip import (  # noqa: E402
    apply_gossip_round, gossip_round, message_bytes, plan_gossip_round,
    push_sum_bytes, push_sum_readout, push_sum_step, relative_disagreement,
    round_bytes, sample_neighbors, uniform_mix,
)


def close(a, b, tol=1e-6):
    assert abs(a - b) < tol, (a, b)


def state(value):
    return {"a": torch.full((2,), float(value)), "b": torch.full((3, 3), float(value))}


# ---------------------------------------------------------------------- topologies

def test_complete_never_includes_self_and_respects_fanout():
    rng = random.Random(0)
    for _ in range(20):
        n = sample_neighbors("complete", client_index=3, num_clients=10, fanout=4, rng=rng)
        assert len(n) == 4 and 3 not in n and len(set(n)) == 4


def test_complete_fanout_capped_at_num_clients_minus_one():
    rng = random.Random(0)
    n = sample_neighbors("complete", client_index=0, num_clients=3, fanout=10, rng=rng)
    assert sorted(n) == [1, 2]


def test_ring_is_deterministic_and_symmetric_topology():
    rng = random.Random(0)
    a = sample_neighbors("ring", client_index=0, num_clients=6, fanout=2, rng=rng)
    b = sample_neighbors("ring", client_index=0, num_clients=6, fanout=2, rng=random.Random(999))
    assert a == b == [1, 5]  # unaffected by rng, unlike "complete"

    # every client appears as SOMEONE's ring neighbour (no isolated node)
    all_n = set()
    for i in range(6):
        all_n.update(sample_neighbors("ring", i, 6, 2, rng))
    assert all_n == set(range(6))


def test_unknown_topology_rejected():
    try:
        sample_neighbors("mesh", 0, 5, 2, random.Random(0))
        assert False, "should have raised"
    except ValueError:
        pass


# ---------------------------------------------------------------------- mixing math

def test_uniform_mix_includes_self_with_equal_weight():
    own = state(0.0)
    neighbours = [state(3.0)]
    out = uniform_mix(own, neighbours)
    close(out["a"][0].item(), 1.5)  # (0 + 3) / 2

    out2 = uniform_mix(own, [state(3.0), state(9.0)])
    close(out2["a"][0].item(), 4.0)  # (0 + 3 + 9) / 3


def test_uniform_mix_with_no_neighbours_is_identity_but_a_copy():
    own = state(5.0)
    out = uniform_mix(own, [])
    close(out["a"][0].item(), 5.0)
    out["a"][0] = 999.0
    close(own["a"][0].item(), 5.0)  # not aliased


def test_repeated_uniform_mixing_converges_to_consensus():
    """Sanity check for G1: with everyone mixing with everyone, repeated rounds should
    pull all clients toward the mean, not just toward each other pairwise."""
    clients = [state(v) for v in [0.0, 10.0, 100.0]]
    rng = random.Random(0)
    mean = sum(v for v in [0.0, 10.0, 100.0]) / 3

    for _ in range(200):
        clients, _ = gossip_round(clients, "complete", fanout=2, rng=rng)

    spread = max(c["a"][0].item() for c in clients) - min(c["a"][0].item() for c in clients)
    assert spread < 1e-3, f"did not converge, spread={spread}"
    for c in clients:
        close(c["a"][0].item(), mean, tol=1e-2)


# ---------------------------------------------------------------------- snapshot semantics

def test_snapshot_semantics_order_independent():
    """The bug this exists to prevent (NOVELTY_PLAN.md 5.5): if client 0 already mixed in
    this round before client 1 reads it, client 1 sees an already-blended value. Planning
    from one snapshot must give the same result regardless of processing order."""
    clients = [state(0.0), state(10.0), state(20.0)]
    rng = random.Random(0)
    plan = plan_gossip_round(clients, "complete", fanout=2, rng=rng)  # every client reads both others

    forward = apply_gossip_round(clients, plan)

    # apply in reverse client order by hand - same maths, should be identical either way
    # since apply_gossip_round only ever reads from the untouched `clients` snapshot
    reverse_order = {k: plan[k] for k in reversed(list(plan))}
    backward = apply_gossip_round(clients, reverse_order)

    for f, b in zip(forward, backward):
        close(f["a"][0].item(), b["a"][0].item())

    # and it must actually differ from naively updating in place (the bug being guarded
    # against): if client 0 were mixed first and client 1 then read the UPDATED client 0,
    # client 1's result would differ from what it got using the true snapshot.
    naive = [c["a"][0].item() for c in clients]  # 0, 10, 20
    naive[0] = (naive[0] + naive[1] + naive[2]) / 3  # client 0 mixes first: 10.0
    naive[1] = (naive[1] + naive[0] + naive[2]) / 3  # client 1 now sees the UPDATED naive[0]
    assert abs(naive[1] - forward[1]["a"][0].item()) > 1e-6, \
        "test is vacuous: naive in-place update happened to match the snapshot result"


def test_inactive_clients_are_unchanged_but_still_readable():
    clients = [state(0.0), state(10.0)]
    rng = random.Random(0)
    # only client 0 initiates; client 1 has no data this task (not "active") but is still
    # a valid neighbour for client 0 to read - the "relay" behaviour
    plan = plan_gossip_round(clients, "complete", fanout=1, rng=rng, active=[0])
    assert plan == {0: [1]}
    out = apply_gossip_round(clients, plan)
    close(out[0]["a"][0].item(), 5.0)   # mixed with client 1's value
    close(out[1]["a"][0].item(), 10.0)  # client 1 itself untouched


# ---------------------------------------------------------------------- byte accounting

def test_message_bytes_is_fp32_param_count():
    s = state(0.0)  # "a": 2 floats, "b": 9 floats -> 11 floats
    assert message_bytes(s) == 4 * 11


def test_round_bytes_counts_one_message_per_directed_edge():
    clients = [state(0.0), state(1.0), state(2.0)]
    plan = {0: [1, 2], 1: [0]}  # client 0 reads 2 neighbours, client 1 reads 1, client 2 reads none
    total = round_bytes(clients, plan)
    assert total == message_bytes(clients[0]) * 3  # 2 + 1 directed messages, uniform size


# ---------------------------------------------------------------------- push-sum

def push_state(values, omegas):
    """values: list of floats (one scalar "row" per client, wrapped as a 1-element tensor
    under key "x"). omegas: list of floats."""
    s = [{"x": torch.tensor([v * w])} for v, w in zip(values, omegas)]
    return s, list(map(float, omegas))


def run_push_sum(s, omega, topology, fanout, rng, steps):
    for _ in range(steps):
        s, omega, _ = push_sum_step(s, omega, topology, fanout, rng)
    return s, omega


def test_push_sum_conserves_total_mass():
    s, omega = push_state(values=[0.0, 10.0, 100.0, -5.0], omegas=[1.0, 2.0, 0.0, 3.0])
    total_s_before = sum(d["x"].item() for d in s)
    total_omega_before = sum(omega)

    rng = random.Random(0)
    for _ in range(10):
        s, omega, _ = push_sum_step(s, omega, "complete", fanout=2, rng=rng)
        # fp32 accumulation drift over repeated splits/sums, not a correctness bound
        close(sum(d["x"].item() for d in s), total_s_before, tol=1e-4)
        close(sum(omega), total_omega_before, tol=1e-4)


def test_push_sum_fanout_zero_is_identity():
    s, omega = push_state(values=[1.0, 2.0], omegas=[3.0, 4.0])
    new_s, new_omega, plan = push_sum_step(s, omega, "complete", fanout=0, rng=random.Random(0))
    assert plan == {0: [], 1: []}
    close(new_s[0]["x"].item(), s[0]["x"].item())
    close(new_omega[0], omega[0])


def test_push_sum_converges_to_the_weighted_average_not_the_plain_mean():
    values = [0.0, 100.0, 100.0]
    omegas = [10.0, 1.0, 1.0]  # client 0 dominates the weighted average
    weighted_mean = sum(v * w for v, w in zip(values, omegas)) / sum(omegas)  # ~16.7
    plain_mean = sum(values) / len(values)  # ~66.7
    assert abs(weighted_mean - plain_mean) > 20, "test setup should make the two means clearly different"

    s, omega = push_state(values, omegas)
    rng = random.Random(0)
    s, omega = run_push_sum(s, omega, "complete", fanout=2, rng=rng, steps=300)

    for i in range(3):
        close(s[i]["x"].item() / omega[i], weighted_mean, tol=1e-2)


def test_push_sum_zero_mass_clients_relay_without_diluting():
    """The property that motivates push-sum over uniform_mix (NOVELTY_PLAN.md 5.4(a)):
    2 clients hold real evidence, 8 hold none (omega=0, matching a client with zero
    training samples for a class). Push-sum must converge every client - owners AND
    relays - to the 2 owners' weighted average, undiluted by the 8 zero-mass relays."""
    values = [10.0, 30.0] + [999.0] * 8   # relays' "value" is garbage - must never count
    omegas = [1.0, 1.0] + [0.0] * 8
    target = 20.0  # (10*1 + 30*1) / 2

    s, omega = push_state(values, omegas)
    rng = random.Random(0)
    s, omega = run_push_sum(s, omega, "complete", fanout=2, rng=rng, steps=500)

    for i in range(10):
        assert omega[i] > 1e-6, f"client {i} never received any mass after 500 steps"
        close(s[i]["x"].item() / omega[i], target, tol=1e-2)

    # contrast: uniform_mix run the same way pulls toward the relays' garbage value
    # instead of ignoring it, which is exactly the dilution push-sum is built to avoid
    clients = [{"x": torch.tensor([v])} for v in values]
    rng2 = random.Random(0)
    for _ in range(500):
        clients, _ = gossip_round(clients, "complete", fanout=2, rng=rng2)
    uniform_result = clients[0]["x"].item()
    assert abs(uniform_result - target) > 50, (
        f"uniform_mix should NOT reach the weighted target ({target}); got {uniform_result}"
    )


def test_push_sum_readout_falls_back_to_previous_value():
    s = [{"x": torch.tensor([5.0])}, {"x": torch.tensor([0.0])}]
    omega = [2.0, 0.0]
    previous = [{"x": torch.tensor([-1.0])}, {"x": torch.tensor([42.0])}]

    out = push_sum_readout(s, omega, previous_values=previous)
    close(out[0]["x"].item(), 2.5)   # real mass -> s/omega
    close(out[1]["x"].item(), 42.0)  # no mass yet -> previous value, untouched

    out_no_fallback = push_sum_readout(s, omega, previous_values=None)
    assert out_no_fallback[1] is None


# ---------------------------------------------------------------------- consensus distance

def test_relative_disagreement_zero_at_exact_consensus():
    values = [{"x": torch.tensor([5.0, -5.0])} for _ in range(4)]
    close(relative_disagreement(values), 0.0)


def test_relative_disagreement_shrinks_as_push_sum_mixes():
    s, omega = push_state(values=[0.0, 10.0, 100.0], omegas=[1.0, 1.0, 1.0])
    rng = random.Random(0)

    def disagreement():
        vals = push_sum_readout(s, omega)
        return relative_disagreement(vals)

    d0 = disagreement()
    assert d0 > 0.1, f"clients should start far apart: {d0}"
    for _ in range(50):
        s, omega, _ = push_sum_step(s, omega, "complete", fanout=2, rng=rng)
    d50 = disagreement()
    assert d50 < d0 / 10, f"disagreement should shrink sharply with mixing: {d0} -> {d50}"


def test_relative_disagreement_needs_two_points():
    assert relative_disagreement([]) is None
    assert relative_disagreement([{"x": torch.tensor([1.0])}]) is None
    assert relative_disagreement([{"x": torch.tensor([1.0])}, None]) is None


def test_push_sum_bytes_includes_omega():
    s = [{"x": torch.zeros(5)}, {"x": torch.zeros(5)}, {"x": torch.zeros(5)}]
    plan = {0: [1, 2]}  # client 0 pushes to 2 neighbours
    total = push_sum_bytes(s, plan)
    assert total == (4 * 5 + 4) * 2  # (state bytes + omega bytes) per edge, 2 edges


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
