import copy
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.clip import Clip
from utils.feature_cache import FeatureCache, FeatureDataset
from utils.functions import detach_params, raw_collate_fn
from utils.logging_setup import tagged_log
from utils.metrics import FCLMetrics
from utils.seed_utils import get_rng_state, preserved_rng, set_rng_state


class MultiFCL:
    def __init__(self, args):
        self.args = args

        self.model = Clip(args)
        self.model.apply_adapter()
        self.model.apply_multi_fc(multi_fc_type="cosine")

        self.clients_params = [
            self.model.generate_trained_params() for _ in range(args.num_clients)
        ]
        self.global_params = self.model.generate_trained_params()
        self.global_summary = defaultdict(int)

        # record every task global params
        self.global_params_history = []

        # NOTE: set global model params
        Clip.init_fc_params(self.global_params, set_zero=True)
        Clip.init_adapter_params(self.global_params, set_zero=True)
        Clip.init_fc_multi_params(self.global_params, set_zero=True)

        # Evaluation bookkeeping (utils/metrics.py). Read-only: nothing below feeds training,
        # and none of it draws random numbers, so the training run is unchanged.
        data_manager = args.data_manager
        task_classes = [
            sorted(data_manager.get_task_train_data_summary(t).keys())
            for t in range(args.num_tasks)
        ]
        client_class_counts = np.zeros((args.num_clients, data_manager.num_labels), dtype=int)
        for t in range(args.num_tasks):
            for k in range(args.num_clients):
                for label, n in Counter(data_manager.get_client_train_data(t, k).targets).items():
                    client_class_counts[k, int(label)] += n
        self.metrics = FCLMetrics(task_classes, client_class_counts)
        self.bytes_up = 0
        self.bytes_down = 0

        # encoder features for tasks after the first (utils/feature_cache.py); off by default
        self.feature_cache = None

    def run(self):
        # Everything below is written to <log_dir>/<run_tag>.log, so the log and the
        # metrics JSON it produces share a filename stem by construction - see
        # utils/logging_setup.py for why this replaced hand-typed SLURM job names.
        log_path = os.path.join(self.resolve_path(self.args.log_dir), self.run_tag() + ".log")
        header = [f"RUN_TAG {self.run_tag()}"] + [
            f"CONFIG {k}={getattr(self.args, k)}" for k in self.CHECKPOINT_KEYS
        ]
        with tagged_log(log_path, header):
            self._run()

    def _run(self):
        self.model.to(self.args.device)
        start = time.time()

        first_task = 0
        if getattr(self.args, "resume_task0", ""):
            self.load_checkpoint(self.args.resume_task0)
            first_task = 1

        for task_index in range(first_task, self.args.num_tasks):
            for round_index in range(self.args.rd_global):
                self.train_task(task_index, round_index)
                self.evaluate_and_record_round(task_index, round_index, start)

            self.record_task_end(task_index)
            row = self.metrics.task_matrix(0)[task_index, : task_index + 1]
            print(f"TASKACC task {task_index}: " + " ".join(f"{100 * a:.2f}" for a in row))

            if task_index == 0:
                self.after_first_task()

        print(f"ELAPSED {time.time() - start:.0f}s")
        print("SUMMARY " + self.metrics.headline())
        self.save_metrics()

    # ------------------------------------------------------------------ evaluation hooks
    # Split out of the loop above so a subclass (GossipMultiFCL) can evaluate every client's
    # own model instead of one global one, without duplicating the task/round loop itself.
    # Contract: evaluate_and_record_round sets self._task_end_results to a list of length
    # num_clients (one eval-result dict per client - here the same global dict, repeated,
    # since there is one model; a per-client method gives each client its own). record_task_end
    # then reads that list uniformly, so it never needs to know whether the results came
    # from one model or many.

    def evaluate_and_record_round(self, task_index, round_index, start):
        result = self.evaluate_global(task_index)
        print(
            f"RESULT task {task_index} round {round_index}: "
            f"accuracy {result['accuracy']:.4f}, "
            f"accuracy_mask {result['accuracy_mask']:.4f}"
        )
        self.metrics.record_round(
            task=task_index,
            round=round_index,
            accuracy=100 * result["accuracy"],
            accuracy_mask=100 * result["accuracy_mask"],
            bytes_up=self.bytes_up,
            bytes_down=self.bytes_down,
            elapsed_s=time.time() - start,
        )
        self._task_end_results = [result] * self.args.num_clients

    def record_task_end(self, task_index):
        for client_index, result in enumerate(self._task_end_results):
            self.metrics.record_task_end(
                task_index, client_index, result["class_correct"], result["class_total"]
            )

    def after_first_task(self):
        """Adapters are frozen from here on: build the feature cache and/or checkpoint."""
        if getattr(self.args, "feature_cache", 0):
            self.build_feature_cache()
        if getattr(self.args, "save_task0", ""):
            self.save_checkpoint(self.args.save_task0)

    def build_feature_cache(self):
        t0 = time.time()
        with preserved_rng():
            self.model.load_trained_params(self.global_params)
            self.feature_cache = FeatureCache.build(self.model, self.args.data_manager, self.args)
        print(
            f"CACHE built: {self.feature_cache.num_bytes() / 1e6:.0f} MB "
            f"in {time.time() - t0:.0f}s"
        )

    # ------------------------------------------------------------------ task-1 checkpoint
    # Task 1 is the only expensive part (the adapters train through the whole ViT). A
    # checkpoint taken right after it lets later experiments start at task 2 on cached
    # features. It stores the random state too, so a resumed run continues exactly as
    # the uninterrupted run would have.

    CHECKPOINT_KEYS = (
        "dataset", "split_mode", "split_alpha", "split_beta", "force_cover_all_labels",
        "num_tasks", "num_clients", "num_clients_local_train", "seed", "adapter_dim",
        "adapter_dropout", "ep_local", "bs_local", "lr_local_encoder", "wd_local_encoder",
        "lr_local_fc", "wd_local_fc", "rd_global", "initialization_temp",
    )

    def resolve_path(self, path):
        return path if os.path.isabs(path) else os.path.join(self.args.base_dir, path)

    def save_checkpoint(self, path):
        path = self.resolve_path(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "after_task": 0,
                "config": {k: getattr(self.args, k) for k in self.CHECKPOINT_KEYS},
                "global_params": self.global_params,
                "clients_params": self.clients_params,
                "global_summary": dict(self.global_summary),
                "global_params_history": self.global_params_history,
                "metrics": self.metrics.state_dict(),
                "bytes": (self.bytes_up, self.bytes_down),
                "feature_cache": self.feature_cache.state_dict() if self.feature_cache else None,
                "rng": get_rng_state(),
            },
            path,
        )
        print(f"CHECKPOINT saved to {path}")

    def load_checkpoint(self, path):
        path = self.resolve_path(path)
        ckpt = torch.load(path)
        now = {k: getattr(self.args, k) for k in self.CHECKPOINT_KEYS}
        mismatch = {k: (ckpt["config"].get(k), v) for k, v in now.items() if ckpt["config"].get(k) != v}
        if mismatch:
            raise ValueError(f"{path} was made with a different config (saved, now): {mismatch}")

        self.global_params = ckpt["global_params"]
        self.clients_params = ckpt["clients_params"]
        self.global_summary = defaultdict(int, ckpt["global_summary"])
        self.global_params_history = ckpt["global_params_history"]
        self.metrics.load_state_dict(ckpt["metrics"])
        self.bytes_up, self.bytes_down = ckpt["bytes"]

        if getattr(self.args, "feature_cache", 0):
            if ckpt["feature_cache"] is not None:
                self.feature_cache = FeatureCache.from_state_dict(ckpt["feature_cache"])
            else:
                self.build_feature_cache()

        set_rng_state(ckpt["rng"])  # last: nothing after this may draw randomness
        print(f"RESUMED from {path} (after task 1)")

    def run_tag(self):
        args = self.args
        if getattr(args, "run_tag", ""):
            return args.run_tag
        if args.split_mode == "distribution_based_skew":
            split = f"beta{args.split_beta}"
        elif args.split_mode == "quantity_based_skew":
            split = f"alpha{args.split_alpha}"
        else:
            split = args.split_mode
        tag = f"B0_{args.dataset}_{split}_T{args.num_tasks}_K{args.num_clients}_ad{args.adapter_dim}"
        if getattr(args, "feature_cache", 0):
            tag += "_fc"
        if getattr(args, "resume_task0", ""):
            tag += "_resumed"
        return f"{tag}_seed{args.seed}"

    def metrics_dir(self):
        return self.resolve_path(getattr(self.args, "out_dir", "results/runs"))

    def save_metrics(self):
        out_dir = self.metrics_dir()
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, self.run_tag() + ".json")

        config = {
            k: v for k, v in vars(self.args).items()
            if isinstance(v, (int, float, str, bool)) or v is None
        }
        config["device"] = str(self.args.device)
        config["method"] = "MultiFCL (centralized, FedAvg server)"
        self.metrics.save(path, extra=config)
        print(f"METRICS saved to {path}")

    def message_floats(self, task_index):
        """
        Parameters in one client<->server message, counted the way the paper does
        (Appendix C): heads and their scales every round, adapters only while they train
        (task 1). That is 0.54M then 0.38M on CIFAR-100.
        """
        n = 0
        for key, value in self.global_params.items():
            if Clip.is_adapter_param_name(key) and task_index > 0:
                continue
            n += value.numel()
        return n

    def train_task(self, task_index, round_index):
        clients_labels_avg_features = {}

        # train client models
        for client_index in range(self.args.num_clients):
            if not self.args.data_manager.get_client_train_data_summary(
                task_index, client_index
            ):
                continue
            else:
                labels_avg_features = self.train_client(
                    task_index, round_index, client_index
                )
                clients_labels_avg_features[client_index] = labels_avg_features

        # update global model
        task_summary = self.args.data_manager.get_task_train_data_summary(task_index)

        for label in task_summary:
            self.global_params["fc.weight"][label].fill_(0)

            for fc_index, fc in enumerate(self.model.fc_multi):
                if not self.model.fc_multi[fc_index]:
                    continue
                self.global_params[f"fc_multi.{fc_index}.weight"][label].fill_(0)

        for client_index in range(self.args.num_clients):
            client_summary = self.args.data_manager.get_client_train_data_summary(
                task_index, client_index
            )
            if not client_summary:
                continue

            for label in client_summary:
                self.global_params["fc.weight"][label] += (
                    client_summary[label]
                    / task_summary[label]
                    * self.clients_params[client_index]["fc.weight"][label]
                )

                for fc_index, fc in enumerate(self.model.fc_multi):
                    if not self.model.fc_multi[fc_index]:
                        continue
                    self.global_params[f"fc_multi.{fc_index}.weight"][label] += (
                        client_summary[label]
                        / task_summary[label]
                        * self.clients_params[client_index][
                            f"fc_multi.{fc_index}.weight"
                        ][label]
                    )

        total_num_samples = sum([task_summary[label] for label in task_summary])
        num_samples_per_clients = {}
        for client_index in range(self.args.num_clients):
            task_client_summary = self.args.data_manager.get_client_train_data_summary(
                task_index, client_index
            )
            if not task_client_summary:
                continue

            num_samples_per_clients[client_index] = sum(
                [task_client_summary[label] for label in task_client_summary]
            )

        for key in self.global_params:
            if not (Clip.is_adapter_param_name(key) or key.endswith(".sigma")):
                continue

            self.global_params[key].fill_(0)

            for client_index in num_samples_per_clients:
                scale = num_samples_per_clients[client_index] / total_num_samples
                self.global_params[key] += (
                    scale * self.clients_params[client_index][key]
                )

        if round_index == 0:
            for label in task_summary:
                self.global_summary[label] += task_summary[label]
        if round_index == self.args.rd_global - 1:
            self.global_params_history.append(copy.deepcopy(self.global_params))

        # distribute global model to clients
        self.global_params = detach_params(self.global_params)
        self.clients_params = [
            copy.deepcopy(self.global_params) for _ in range(self.args.num_clients)
        ]

        # traffic: every client that trained uploads, every client receives the broadcast
        message_bytes = 4 * self.message_floats(task_index)
        self.bytes_up += len(clients_labels_avg_features) * message_bytes
        self.bytes_down += self.args.num_clients * message_bytes

    # ------------------------------------------------------------------ inputs
    # With the feature cache on, loaders yield cached encoder features ([B, E+1, D])
    # instead of images, and the helpers below skip the encoder. Pixel batches are 4-D,
    # cached batches 3-D. Loaders keep the same length, batch size and shuffle in both
    # cases, so both runs draw the same random numbers and see the same batches.

    def make_loader(self, data, shuffle, cached=None):
        if cached is None:
            return DataLoader(
                data.enable_return_raw(),
                batch_size=self.args.bs_local,
                shuffle=shuffle,
                collate_fn=raw_collate_fn,
            )
        return DataLoader(
            FeatureDataset(cached, data.targets), batch_size=self.args.bs_local, shuffle=shuffle
        )

    def to_input(self, batch):
        if torch.is_tensor(batch):
            return batch.to(self.args.device)
        pixels = self.model.processor(images=batch, return_tensors="pt")["pixel_values"]
        return pixels.to(self.args.device)

    def features(self, x):
        """Final pooled features, i.e. Clip.forward_features."""
        return x[:, -1] if x.dim() == 3 else self.model.forward_features(x)

    def multi_features(self, x):
        """Per-expert CLS features plus final features, i.e. Clip.forward_multi_features."""
        if x.dim() != 3:
            return self.model.forward_multi_features(x)
        layer_features = [None] * len(self.model.fc_multi)
        for expert_index, layer_index in enumerate(self.feature_cache.expert_layers):
            layer_features[layer_index] = x[:, expert_index]
        return {"layer_features": layer_features, "final_features": x[:, -1]}

    def logits(self, x):
        """Final-head logits, i.e. Clip.forward."""
        return self.model.fc(x[:, -1]) if x.dim() == 3 else self.model(x)

    def train_client(self, task_index, round_index, client_index):
        data = self.args.data_manager.get_client_train_data(task_index, client_index)
        cached = None
        if self.feature_cache is not None and task_index > 0:
            cached = self.feature_cache.train_part(task_index, client_index)
        data_loader = self.make_loader(data, shuffle=True, cached=cached)
        self.model.load_trained_params(self.clients_params[client_index])

        # record labels and features for average features
        labels_features = defaultdict(list)

        if task_index > 0 and round_index == 0:
            self.model.eval()
            self.model.freeze()

            _, _, labels_old = self.args.data_manager.get_labels_all_new_old(task_index)
            labels_old = np.array(labels_old)

            with torch.no_grad():
                labels_features = defaultdict(list)

                for images, labels in data_loader:
                    images, labels = self.to_input(images), labels.to(self.args.device)

                    features = self.features(images)

                    for label, feature in zip(labels, features):
                        labels_features[int(label)].append(
                            feature.clone().detach().cpu()
                        )

                labels_avg_features = {
                    label: torch.stack(features_list).mean(dim=0)
                    for label, features_list in labels_features.items()
                }

                for label in labels_avg_features:
                    label_feature = labels_avg_features[label]
                    label_feature = label_feature.to(self.args.device)
                    label_feature_projected = self.model.visual_projection_linear(
                        label_feature
                    )

                    labels_text_features = self.model.text_features[labels_old]
                    labels_text_features = labels_text_features.to(self.args.device)
                    labels_text_features_projected = self.model.text_projection_linear(
                        labels_text_features
                    )

                    attn = torch.einsum(
                        "ij,j->i",
                        labels_text_features_projected,
                        label_feature_projected,
                    )

                    attn = torch.nn.functional.softmax(
                        attn / self.args.initialization_temp, dim=0
                    )

                    for fc_index, fc in enumerate(self.model.fc_multi):
                        if not self.model.fc_multi[fc_index]:
                            continue

                        weight_old = fc.weight[labels_old]
                        weight_new = attn @ weight_old

                        self.model.fc_multi[fc_index].weight[label].copy_(weight_new)

                    # fc
                    weight_old = self.model.fc.weight[labels_old]
                    weight_new = attn @ weight_old

                    self.model.fc.weight[label].copy_(weight_new)

        self.model.train()
        self.model.unfreeze()

        if task_index > 0:
            for name, param in self.model.named_parameters():
                if Clip.is_adapter_param_name(name):
                    param.requires_grad = False

            lr_encoder = 0
            wd_encoder = 0
            lr_fc = self.args.lr_local_fc
            wd_fc = self.args.wd_local_fc
        else:
            lr_encoder = self.args.lr_local_encoder
            wd_encoder = self.args.wd_local_encoder
            lr_fc = self.args.lr_local_fc
            wd_fc = self.args.wd_local_fc

        params = []
        for name, param in self.model.named_parameters():
            if name.startswith("network"):
                params.append(
                    {"params": param, "lr": lr_encoder, "weight_decay": wd_encoder}
                )
            elif name.startswith("fc"):
                params.append({"params": param, "lr": lr_fc, "weight_decay": wd_fc})
            else:
                params.append(
                    {"params": param, "lr": lr_encoder, "weight_decay": wd_encoder}
                )

        optimizer = torch.optim.AdamW(params)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.args.ep_local
        )

        for epoch in range(self.args.ep_local):
            epoch_loss = 0

            for images, labels in data_loader:
                images, labels = self.to_input(images), labels.to(self.args.device)

                optimizer.zero_grad()

                multi_features = self.multi_features(images)
                multi_logits = self.model.forward_multi_fc(multi_features)

                loss_combined = torch.tensor(0.0, device=self.args.device)

                final_probs = torch.nn.functional.softmax(
                    multi_logits["final_logits"], dim=1
                )

                weights = []
                for layer_index, layer_logits in enumerate(
                    multi_logits["layer_logits"]
                ):
                    if not self.model.fc_multi[layer_index]:
                        continue

                    layer_probs = torch.nn.functional.softmax(layer_logits, dim=1)
                    log_probs = torch.log(layer_probs + 1e-8)

                    kl_div = torch.nn.functional.kl_div(
                        log_probs, final_probs, reduction="none"
                    ).sum(dim=1)
                    weight = 1 / (kl_div + 1e-8)
                    weights.append(weight)

                weights = torch.stack(weights, dim=1)
                weights = weights / weights.sum(dim=1, keepdim=True)

                weight_index = 0
                for layer_index, layer_logits in enumerate(
                    multi_logits["layer_logits"]
                ):
                    if not self.model.fc_multi[layer_index]:
                        continue

                    weight = weights[:, weight_index].unsqueeze(1)
                    loss_combined += (
                        weight
                        * torch.nn.functional.cross_entropy(
                            layer_logits, labels, reduction="none"
                        )
                    ).mean()

                    weight_index += 1

                loss_final = torch.nn.functional.cross_entropy(
                    multi_logits["final_logits"], labels
                )

                loss = 0.5 * loss_combined + loss_final
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            print(
                f"Epoch {epoch + 1}/{self.args.ep_local}, Loss: {epoch_loss / len(data_loader):.6f}, LR: {scheduler.get_last_lr()[0]:.6f}"
            )

            scheduler.step()

        self.model.eval()
        self.model.freeze()
        with torch.no_grad():
            labels_features = defaultdict(list)

            for images, labels in data_loader:
                images, labels = self.to_input(images), labels.to(self.args.device)

                features = self.features(images)

                for label, feature in zip(labels, features):
                    labels_features[int(label)].append(feature.clone().detach().cpu())

            labels_avg_features = {
                label: torch.stack(features_list).mean(dim=0)
                for label, features_list in labels_features.items()
            }

        self.clients_params[client_index] = self.model.get_trainable_params()

        return labels_avg_features

    def evaluate_global(self, task_index):
        return self.evaluate_params(self.global_params, task_index)

    def evaluate_params(self, params, task_index):
        """
        The evaluation loop, over whichever params are loaded - self.global_params for the
        centralized server, or one client's own params in the gossip subclass. Always reads
        self.feature_cache (whichever cache is "active" - see GossipMultiFCL, which points
        it at a different client's cache before calling this).
        """

        labels_all, labels_new, labels_old = (
            self.args.data_manager.get_labels_all_new_old(task_index)
        )

        data = self.args.data_manager.get_test_data(labels_all)
        cached = None
        if self.feature_cache is not None:
            cached = self.feature_cache.test_part(labels_all)
        data_loader = self.make_loader(data, shuffle=False, cached=cached)
        self.model.load_trained_params(params)

        self.model.eval()
        self.model.freeze()

        correct, total = 0, 0
        correct_new, total_new = 0, 0
        correct_old, total_old = 0, 0

        correct_mask = 0
        correct_new_mask = 0
        correct_old_mask = 0

        # per-class counts from the same predictions (masked to seen classes, as in CIL)
        num_labels = self.args.data_manager.num_labels
        class_correct = torch.zeros(num_labels, dtype=torch.long)
        class_total = torch.zeros(num_labels, dtype=torch.long)

        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = self.to_input(images), labels.to(self.args.device)

                outputs = self.logits(images)

                _, predicted = torch.max(outputs, 1)
                mask = torch.full_like(outputs, float("-inf"))
                mask[:, labels_all] = 0
                _, predicted_mask = torch.max(outputs + mask, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                correct_mask += (predicted_mask == labels).sum().item()

                labels_cpu = labels.cpu()
                hit = (predicted_mask == labels).cpu()
                class_total += torch.bincount(labels_cpu, minlength=num_labels)
                class_correct += torch.bincount(labels_cpu[hit], minlength=num_labels)

                pos_new = torch.isin(
                    labels, torch.tensor(labels_new, device=self.args.device)
                )
                if pos_new.any():
                    total_new += pos_new.sum().item()
                    correct_new += (predicted[pos_new] == labels[pos_new]).sum().item()
                    correct_new_mask += (
                        (predicted_mask[pos_new] == labels[pos_new]).sum().item()
                    )

                pos_old = torch.isin(
                    labels, torch.tensor(labels_old, device=self.args.device)
                )
                if pos_old.any():
                    total_old += pos_old.sum().item()
                    correct_old += (predicted[pos_old] == labels[pos_old]).sum().item()
                    correct_old_mask += (
                        (predicted_mask[pos_old] == labels[pos_old]).sum().item()
                    )

        accuracy = correct / total if total > 0 else 0.0

        accuracy_mask = correct_mask / total if total > 0 else 0.0

        return {
            "accuracy": accuracy,
            "accuracy_mask": accuracy_mask,
            "class_correct": class_correct.numpy(),
            "class_total": class_total.numpy(),
        }
