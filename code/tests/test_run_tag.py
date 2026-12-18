"""
run_tag() naming collisions - the bug class that lost a completed 1h18m cluster job on
2026-09-29 (M4): two configs differing only in --consensus_max_steps produced the SAME
tag, so the second run's JSON and self-named log silently overwrote the first's. Pure and
fast (no torch model): run_tag() only ever reads self.args, so a bare object carrying just
an `.args` namespace is enough to call it.

    python tests/test_run_tag.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods_clip.GossipMultiFCL import GossipMultiFCL  # noqa: E402


class FakeRunner:
    """Just enough of GossipMultiFCL for run_tag(): it reads self.args and nothing else."""
    run_tag = GossipMultiFCL.run_tag

    def __init__(self, **overrides):
        defaults = dict(
            run_tag="", dataset="cub200", split_mode="distribution_based_skew",
            split_beta=0.05, split_alpha=2, num_tasks=10, num_clients=10, adapter_dim=8,
            gossip_mode="evidence", topology="complete", gossip_fanout=2, gossip_steps=5,
            gossip_g_bg=1, consensus_eps=1e-3, consensus_max_steps=50, feature_cache=0,
            seed=42,
        )
        defaults.update(overrides)
        self.args = argparse.Namespace(**defaults)


def tag_of(**overrides):
    return FakeRunner(**overrides).run_tag()


def test_every_evidence_flag_changes_the_tag():
    """The exact bug: two runs differing in only ONE flag must never produce the same
    tag, or one silently overwrites the other's results. Checked for every flag that
    controls gossip_mode=evidence's behaviour, one at a time."""
    base = tag_of()
    variations = {
        "gossip_fanout": 3,
        "gossip_steps": 1,
        "gossip_g_bg": 0,
        "consensus_eps": 1e-2,
        "consensus_max_steps": 0,   # the exact bug: this one was missing from run_tag()
        "topology": "ring",
        "seed": 7,
        "split_beta": 0.1,
        "evidence_weighting": "equal",   # ablation switches added 2026-10-05
        "restore_old_rows": 0,
    }
    for flag, new_value in variations.items():
        varied = tag_of(**{flag: new_value})
        assert varied != base, f"changing --{flag} alone did not change the run_tag - collision risk"


def test_consensus_max_steps_specifically():
    """The literal pair that collided: g=1, gbg=1, eps=1e-3, only cms differs."""
    on = tag_of(gossip_steps=1, gossip_g_bg=1, consensus_max_steps=50)
    off = tag_of(gossip_steps=1, gossip_g_bg=1, consensus_max_steps=0)
    assert on != off, f"H3-on/H3-off collide again: {on!r} == {off!r}"


def test_default_ablation_flags_keep_existing_run_names():
    """Runs made before the ablation switches existed must keep their file names."""
    assert tag_of() == tag_of(evidence_weighting="count", restore_old_rows=1)
    assert "_wequal" in tag_of(evidence_weighting="equal")
    assert "_norestore" in tag_of(restore_old_rows=0)
    # the four ablations are four different names
    names = {tag_of(evidence_weighting="equal"), tag_of(restore_old_rows=0),
             tag_of(gossip_g_bg=0), tag_of(consensus_max_steps=0), tag_of()}
    assert len(names) == 5


def test_contribution_weight():
    from methods_clip.GossipMultiFCL import contribution_weight
    assert contribution_weight(29, equal=False) == 29
    assert contribution_weight(0, equal=False) == 0      # no data: relays only
    assert contribution_weight(29, equal=True) == 1
    assert contribution_weight(0, equal=True) == 1       # equal: the empty client counts too


def test_explicit_run_tag_overrides_everything():
    assert tag_of(run_tag="my_custom_tag") == "my_custom_tag"


def test_vanilla_and_local_only_unaffected_by_evidence_only_flags():
    # gossip_g_bg/consensus_* are meaningless for B1/G1 and must not appear in their tags
    b1 = tag_of(gossip_mode="local_only")
    g1 = tag_of(gossip_mode="vanilla")
    for tag in (b1, g1):
        # "_eps" not "eps" - "gsteps5" legitimately contains "eps" as a substring
        assert "_gbg" not in tag and "_cms" not in tag and "_eps" not in tag, tag


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
