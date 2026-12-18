"""
Decentralized MultiFCL: no server, no FedAvg. Subclasses MultiFCL and reuses everything
that does not depend on a shared global model - train_client, the cached/uncached input
helpers, checkpoint/log/metrics plumbing - overriding only what a server used to do:
aggregation (mode-dependent) and evaluation (per client, not once for a shared model).
See NOVELTY_PLAN.md section 5 for the full design. Three `--gossip_mode` values:

- "local_only" (B1): zero communication. The lower bound every gossip variant must beat.
- "vanilla" (G1): after every round, active clients read a snapshot of `fanout` peers and
  average ALL their trainable parameters unweighted - including rows for classes a peer
  never saw, still at their zero/random init. Deliberately naive; measured (section 3.2)
  to collapse to ~2% accuracy under this project's heterogeneous splits, ~40x below B0.
- "evidence" (G3, the proposed method): class-wise evidence-weighted push-sum in place of
  uniform averaging, plus three mechanisms a plain gossip average cannot express - see
  _train_task_evidence's docstring for the per-round algorithm, and the class-level
  docstring further down for why each piece exists.

Feature caching (utils/feature_cache.py, built for M1) assumed ONE shared adapter set
after task 1 - true only for the centralized server. Here every client can end task 1
with different adapters (B1: pure local training; G1/G3: gossip-mixed, G3 explicitly
driven toward - but never made exactly identical to - consensus), so each client gets
its OWN cache. self.feature_cache is repointed to the active client's cache before every
train_client / evaluate_params call, which is the only hook those inherited methods need
- see build_feature_cache below.
"""

import random
import time

import numpy as np
import torch

from methods_clip.MultiFCL import MultiFCL
from models.clip import Clip
from utils.feature_cache import FeatureCache
from utils.gossip import (
    apply_gossip_round, plan_gossip_round, push_sum_bytes, push_sum_readout,
    push_sum_step, relative_disagreement, round_bytes,
)


def contribution_weight(n, equal):
    """Push-sum weight a client brings: its sample count n (G3), or 1 for everyone when
    `equal` (the evidence-weighting ablation: a plain mean, empty clients included)."""
    return 1 if equal else n


class GossipMultiFCL(MultiFCL):
    GOSSIP_MODES = ("local_only", "vanilla", "evidence")

    def __init__(self, args):
        if args.gossip_mode not in self.GOSSIP_MODES:
            raise ValueError(f"--gossip_mode must be one of {self.GOSSIP_MODES}, got {args.gossip_mode!r}")
        if getattr(args, "save_task0", "") or getattr(args, "resume_task0", ""):
            # Checkpointing assumes one global_params dict (see MultiFCL.save_checkpoint);
            # a gossip run has K client states instead, and no server round to freeze at a
            # single point. Left for M4 rather than silently checkpointing the wrong thing.
            raise NotImplementedError(
                "--save_task0/--resume_task0 are not supported for GossipMultiFCL yet"
            )

        super().__init__(args)
        self.feature_caches = [None] * args.num_clients  # per-client (see module docstring)
        self.gossip_rng = random.Random(args.seed)
        self._task_end_results = None

        # G3 only: persistent push-sum state, keyed by class id for rows, plus two
        # reserved non-class keys for sigma and (task-1-only) adapters. See
        # _train_task_evidence for exactly when each key is reset vs carried forward.
        self.push_state = {}
        self._row_keys_cache = None
        self._sigma_keys_cache = None
        self._round_diagnostics_cache = {}

    # ------------------------------------------------------------------ naming

    def run_tag(self):
        args = self.args
        if getattr(args, "run_tag", ""):
            return args.run_tag
        prefix = {"local_only": "B1", "vanilla": "G1", "evidence": "G3"}[args.gossip_mode]
        if args.split_mode == "distribution_based_skew":
            split = f"beta{args.split_beta}"
        elif args.split_mode == "quantity_based_skew":
            split = f"alpha{args.split_alpha}"
        else:
            split = args.split_mode
        tag = f"{prefix}_{args.dataset}_{split}_T{args.num_tasks}_K{args.num_clients}_ad{args.adapter_dim}"
        if args.gossip_mode in ("vanilla", "evidence"):
            tag += f"_{args.topology}_fanout{args.gossip_fanout}_gsteps{args.gossip_steps}"
        if args.gossip_mode == "evidence":
            # Every evidence-mode flag that can change the result belongs here, unconditionally
            # - two runs that differ only in consensus_max_steps (2026-09-29, M4) silently
            # collided on the same run_tag and one overwrote the other's JSON *and* log, since
            # neither carried anything to tell them apart. Lost a completed 1h18m cluster job
            # to it. Never trust "this flag probably doesn't need to be in the name."
            tag += f"_gbg{args.gossip_g_bg}_eps{args.consensus_eps}_cms{args.consensus_max_steps}"
            # Ablation switches are appended only when they leave their default, so every
            # earlier run keeps its existing file name.
            if getattr(args, "evidence_weighting", "count") != "count":
                tag += f"_w{args.evidence_weighting}"
            if not getattr(args, "restore_old_rows", 1):
                tag += "_norestore"
        if getattr(args, "feature_cache", 0):
            tag += "_fc"
        return f"{tag}_seed{args.seed}"

    # ------------------------------------------------------------------ training + gossip

    def train_task(self, task_index, round_index):
        if self.args.gossip_mode == "evidence":
            self._train_task_evidence(task_index, round_index)
            return

        active = []
        for client_index in range(self.args.num_clients):
            if not self.args.data_manager.get_client_train_data_summary(task_index, client_index):
                continue
            active.append(client_index)
            self.feature_cache = self.feature_caches[client_index]  # see module docstring
            self.train_client(task_index, round_index, client_index)

        if self.args.gossip_mode == "vanilla":
            self._gossip(active)
        # local_only: no aggregation of any kind - clients_params[k] is exactly what
        # train_client just wrote, so bytes stay at 0 for the whole run.

    def _gossip(self, active):
        """
        `active` = clients with data this task, who may INITIATE a gossip step; a client
        with no data this task is still eligible as a neighbour (the relay behaviour in
        NOVELTY_PLAN.md 5.5), since it is simply omitted from `active` rather than deleted.
        Uses plan-then-apply snapshot semantics throughout (utils/gossip.py), so every
        client in one gossip step reads the same pre-step state regardless of order.
        """
        for _ in range(self.args.gossip_steps):
            plan = plan_gossip_round(
                self.clients_params, self.args.topology, self.args.gossip_fanout,
                self.gossip_rng, active=active,
            )
            # round_bytes is the round's total system traffic (one message per directed
            # edge). Credited once, to bytes_up, so it sums the same way as B0's
            # bytes_up+bytes_down - there is no separate "download of a broadcast" event
            # to book against bytes_down in a peer-to-peer round.
            self.bytes_up += round_bytes(self.clients_params, plan)
            self.clients_params = apply_gossip_round(self.clients_params, plan)

    # ------------------------------------------------------------------ G3: evidence-weighted push-sum

    def _train_task_evidence(self, task_index, round_index):
        """
        G3's per-round algorithm (NOVELTY_PLAN.md section 5.4). Local training is
        identical to every other mode (inherited train_client, unmodified); what differs
        is entirely in how clients_params is updated afterward:

        1. Snapshot old-class rows (classes from a PREVIOUS task) before training, since
           cross-entropy's softmax gradient nudges every class's row a little even when a
           batch's labels are all from the current task.
        2. Train every client that has data this task (inherited train_client).
        3. Restore old-class rows from the snapshot, undoing that drift (S4). This alone,
           with gossip_g_bg=0, is what keeps a finished task's knowledge from silently
           decaying - the ablation this project measures G3's full version against.
        4. Reset push_state fresh for THIS round's current-task classes (S1/S2): each
           client contributes (n_ic * row, n_ic) if it owns class c this task, else
           (0, 0) - a non-owner relays but never dilutes (utils/gossip.py's
           push_sum_step, proven in tests/test_gossip.py). Sigma (not per-class, always
           trainable) and, in task 1 only, adapters get the same fresh-reset-every-round
           treatment, weighted by each client's total sample count for the task (matching
           Eq. 3's weighting in the centralized code).
        5. Run `gossip_steps` push-sum steps on all of that; read every client's row back
           as s/omega wherever omega > 0 (real evidence has reached it), else leave it as
           whatever Eq. 6-7 initialised or the previous round left behind.
        6. Run `gossip_g_bg` BACKGROUND push-sum steps on old classes' CARRIED-FORWARD
           state - no fresh injection, since old classes are not retrained - so this only
           refines what was already there. This is what can produce positive BWT (H4): a
           client still far from consensus when its task ended keeps improving on it from
           other clients' knowledge, which the centralized server cannot do (section 3.2's
           measured BWT = -Forgetting).
        7. On task 1's last round only: extra gossip-only steps on adapters until
           cross-client disagreement drops below --consensus_eps or --consensus_max_steps
           is hit, THEN freeze them ("consensus-then-freeze", section 5.4(b) / H3).
        """
        dm = self.args.data_manager
        K = self.args.num_clients
        _, current_classes, old_classes = dm.get_labels_all_new_old(task_index)
        current_classes = sorted(set(current_classes))
        old_classes = sorted(set(old_classes))

        def summary(client_index):
            return dm.get_client_train_data_summary(task_index, client_index) or {}

        # 1-2: snapshot old rows, then train (only clients with data this task drift)
        old_snapshots = [self._extract_rows(self.clients_params[i], old_classes) for i in range(K)]
        active = []
        for i in range(K):
            if not summary(i):
                continue
            active.append(i)
            self.feature_cache = self.feature_caches[i]
            self.train_client(task_index, round_index, i)

        # 3: restore (ablation: --restore_old_rows 0 leaves the drift in)
        if getattr(self.args, "restore_old_rows", 1):
            for i in active:
                self._restore_rows(self.clients_params[i], old_snapshots[i])

        # 4: fresh evidence - current-task rows, sigma, (adapters if task 1)
        # (ablation: --evidence_weighting equal gives every client weight 1 for everything)
        equal = getattr(self.args, "evidence_weighting", "count") == "equal"
        for c in current_classes:
            s0, omega0 = [], []
            for i in range(K):
                n_ic = contribution_weight(summary(i).get(c, 0), equal)
                row = self._get_row(self.clients_params[i], c)
                s0.append({k: n_ic * v for k, v in row.items()} if n_ic > 0
                         else {k: torch.zeros_like(v) for k, v in row.items()})
                omega0.append(float(n_ic))
            self.push_state[c] = (s0, omega0)

        task_totals = [contribution_weight(sum(summary(i).values()), equal) for i in range(K)]
        self.push_state["__sigma__"] = self._weighted_contrib(
            [self._get_sigma(self.clients_params[i]) for i in range(K)], task_totals
        )
        if task_index == 0:
            self.push_state["__adapters__"] = self._weighted_contrib(
                [self._get_adapters(self.clients_params[i]) for i in range(K)], task_totals
            )

        # 5: g steps on this round's fresh keys, then read every one back
        fresh_keys = list(current_classes) + ["__sigma__"]
        if task_index == 0:
            fresh_keys.append("__adapters__")
        self._run_push_sum(fresh_keys, self.args.gossip_steps)
        for c in current_classes:
            self._readout_row(c)
        self._readout_sigma()
        if task_index == 0:
            self._readout_adapters()

        # 6: background consensus on old classes, no fresh injection
        old_keys = [c for c in old_classes if c in self.push_state]
        if old_keys and self.args.gossip_g_bg > 0:
            self._run_push_sum(old_keys, self.args.gossip_g_bg)
            for c in old_keys:
                self._readout_row(c)

        self._round_diagnostics_cache = {
            "row_disagreement_mean": self._row_disagreement(current_classes),
            "old_row_disagreement_mean": self._row_disagreement(old_keys),
            "adapter_disagreement": self._adapter_disagreement(),
        }

        # 7: consensus-then-freeze, task 1's last round only
        if task_index == 0 and round_index == self.args.rd_global - 1:
            self._consensus_then_freeze_adapters()

    def _consensus_then_freeze_adapters(self):
        """
        Extra gossip-only steps (no local training in between) on adapters, until
        cross-client disagreement drops below --consensus_eps or --consensus_max_steps is
        exhausted. Without this, every client ends task 1 with a slightly different
        feature extractor - build_feature_cache (inherited from GossipMultiFCL, unchanged)
        already tolerates that by building one cache per client regardless, but H3 asks
        whether skipping this step measurably hurts accuracy anyway.
        """
        if "__adapters__" not in self.push_state:
            return  # gossip_steps could be 0, or no client had any task-1 data at all

        s, omega = self.push_state["__adapters__"]
        eps, max_steps = self.args.consensus_eps, self.args.consensus_max_steps
        steps_taken = 0
        d = relative_disagreement(push_sum_readout(s, omega))
        while (d is None or d >= eps) and steps_taken < max_steps:
            s, omega, plan = push_sum_step(
                s, omega, self.args.topology, self.args.gossip_fanout, self.gossip_rng
            )
            self.bytes_up += push_sum_bytes(s, plan)
            steps_taken += 1
            d = relative_disagreement(push_sum_readout(s, omega))

        self.push_state["__adapters__"] = (s, omega)
        self._readout_adapters()
        del self.push_state["__adapters__"]  # frozen: train_task never touches it again

        self._round_diagnostics_cache["adapter_disagreement_after_freeze"] = d
        self._round_diagnostics_cache["consensus_freeze_steps"] = steps_taken
        print(f"CONSENSUS adapters frozen after {steps_taken} extra step(s), "
              f"disagreement {d if d is not None else float('nan'):.6f} (eps={eps})")

    # -- state accessors: a "row" spans all 5 heads for one class; sigma and adapters are
    # not per-class, so they get the same (s, omega) push-sum shape via _weighted_contrib.

    def _row_keys(self):
        if self._row_keys_cache is None:
            self._row_keys_cache = ["fc.weight"] + [
                f"fc_multi.{i}.weight" for i, fc in enumerate(self.model.fc_multi) if fc
            ]
        return self._row_keys_cache

    def _sigma_keys(self):
        if self._sigma_keys_cache is None:
            self._sigma_keys_cache = ["fc.sigma"] + [
                f"fc_multi.{i}.sigma" for i, fc in enumerate(self.model.fc_multi) if fc
            ]
        return self._sigma_keys_cache

    def _get_row(self, params, class_id):
        return {k: params[k][class_id].clone() for k in self._row_keys()}

    def _set_row(self, params, class_id, row):
        for k, v in row.items():
            params[k][class_id] = v

    def _extract_rows(self, params, class_ids):
        return {c: self._get_row(params, c) for c in class_ids}

    def _restore_rows(self, params, snapshot):
        for c, row in snapshot.items():
            self._set_row(params, c, row)

    def _get_sigma(self, params):
        return {k: params[k].clone() for k in self._sigma_keys()}

    def _set_sigma(self, params, sigma):
        for k, v in sigma.items():
            params[k] = v.clone()

    def _get_adapters(self, params):
        return {k: v.clone() for k, v in params.items() if Clip.is_adapter_param_name(k)}

    def _set_adapters(self, params, adapters):
        for k, v in adapters.items():
            params[k] = v.clone()

    def _weighted_contrib(self, values, weights):
        """(s, omega) from a list of per-client dicts + matching weights - the "fresh
        evidence" shape push_sum_step expects, for state that is not per-class."""
        s = [{k: float(w) * v for k, v in val.items()} for val, w in zip(values, weights)]
        return s, [float(w) for w in weights]

    def _run_push_sum(self, keys, steps):
        for _ in range(steps):
            for key in keys:
                s, omega = self.push_state[key]
                s, omega, plan = push_sum_step(
                    s, omega, self.args.topology, self.args.gossip_fanout, self.gossip_rng
                )
                self.push_state[key] = (s, omega)
                self.bytes_up += push_sum_bytes(s, plan)

    def _readout_row(self, class_id):
        s, omega = self.push_state[class_id]
        previous = [self._get_row(self.clients_params[i], class_id) for i in range(self.args.num_clients)]
        for i, v in enumerate(push_sum_readout(s, omega, previous_values=previous)):
            if v is not None:
                self._set_row(self.clients_params[i], class_id, v)

    def _readout_sigma(self):
        s, omega = self.push_state["__sigma__"]
        previous = [self._get_sigma(self.clients_params[i]) for i in range(self.args.num_clients)]
        for i, v in enumerate(push_sum_readout(s, omega, previous_values=previous)):
            if v is not None:
                self._set_sigma(self.clients_params[i], v)

    def _readout_adapters(self):
        s, omega = self.push_state["__adapters__"]
        previous = [self._get_adapters(self.clients_params[i]) for i in range(self.args.num_clients)]
        for i, v in enumerate(push_sum_readout(s, omega, previous_values=previous)):
            if v is not None:
                self._set_adapters(self.clients_params[i], v)

    def _row_disagreement(self, classes):
        """Mean cross-client relative_disagreement over `classes` - used for both
        current-task classes (should shrink each round, driven by fresh push-sum) and old
        classes (should shrink only if gossip_g_bg > 0, since nothing else touches them)."""
        if not classes:
            return None
        ds = [d for d in (
            relative_disagreement([self._get_row(self.clients_params[i], c)
                                   for i in range(self.args.num_clients)])
            for c in classes
        ) if d is not None]
        return float(np.mean(ds)) if ds else None

    def _adapter_disagreement(self):
        values = [self._get_adapters(self.clients_params[i]) for i in range(self.args.num_clients)]
        return relative_disagreement(values)

    # ------------------------------------------------------------------ per-client evaluation

    def evaluate_and_record_round(self, task_index, round_index, start):
        results = []
        for client_index in range(self.args.num_clients):
            self.feature_cache = self.feature_caches[client_index]
            results.append(self.evaluate_params(self.clients_params[client_index], task_index))
        self._task_end_results = results

        accs = np.array([r["accuracy_mask"] for r in results])
        print(
            f"RESULT task {task_index} round {round_index}: "
            f"accuracy_mask mean {accs.mean():.4f} std {accs.std():.4f} "
            f"min {accs.min():.4f} max {accs.max():.4f}"
        )
        self.metrics.record_round(
            task=task_index,
            round=round_index,
            accuracy_mask=100 * accs.mean(),
            accuracy_mask_std=100 * accs.std(),
            accuracy_mask_min=100 * accs.min(),
            accuracy_mask_max=100 * accs.max(),
            bytes_up=self.bytes_up,
            bytes_down=self.bytes_down,
            elapsed_s=time.time() - start,
            **self._round_diagnostics_cache,  # {} unless gossip_mode == "evidence"
        )
        self._round_diagnostics_cache = {}

    # ------------------------------------------------------------------ per-client cache

    def after_first_task(self):
        if getattr(self.args, "feature_cache", 0):
            self.build_feature_cache()
        # no checkpointing here - see __init__

    def build_feature_cache(self):
        from utils.seed_utils import preserved_rng

        t0 = time.time()
        total_bytes = 0
        with preserved_rng():
            for client_index in range(self.args.num_clients):
                self.model.load_trained_params(self.clients_params[client_index])
                cache = FeatureCache.build(self.model, self.args.data_manager, self.args)
                self.feature_caches[client_index] = cache
                total_bytes += cache.num_bytes()
        print(f"CACHE built: {total_bytes / 1e6:.0f} MB total, {self.args.num_clients} clients, "
              f"in {time.time() - t0:.0f}s")
