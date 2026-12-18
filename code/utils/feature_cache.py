"""
Cached encoder features for every task after the first.

MultiFCL freezes its adapters after task 1, and the CLIP backbone never trains. From then
on the image encoder is a fixed function and the image preprocessing is deterministic
(resize / centre-crop / normalise, no augmentation), so each image's features can be
computed once and reused. After task 1 the only thing that trains is the five cosine heads.

Per image we store the CLS token after each expert block plus the final pooled output,
[E+1, D] fp32 (5 x 768 for ViT-B/16), in exactly the order the training and test datasets
list their images. That lets the cached run keep the same DataLoaders (same length,
batch size and shuffling), which means the same random draws and the same batches.

One deviation from the uncached run, by construction: the features are computed in eval
mode, so the adapters' dropout (active during head training in the original code, since
the model is in train() mode even though the adapters are frozen) is absent.
tests/check_cache.py shows the cache is otherwise exact (dropout 0 -> identical run).
"""

import torch
from torch.utils.data import DataLoader, Dataset

from utils.functions import raw_collate_fn


class FeatureDataset(Dataset):
    """Stands in for an iData: same length and labels, yields cached features instead of images."""

    def __init__(self, features, targets):
        assert len(features) == len(targets), (len(features), len(targets))
        self.features = features
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]


class FeatureCache:
    def __init__(self, train, test, expert_layers):
        self.train = train                  # {(task, client): [n, E+1, D]}
        self.test = test                    # {label: [n, E+1, D]}
        self.expert_layers = list(expert_layers)

    def train_part(self, task_index, client_index):
        return self.train.get((task_index, client_index))

    def test_part(self, labels):
        return torch.cat([self.test[int(label)] for label in labels])

    def num_bytes(self):
        parts = list(self.train.values()) + list(self.test.values())
        return sum(p.numel() * p.element_size() for p in parts)

    def state_dict(self):
        return {"train": self.train, "test": self.test, "expert_layers": self.expert_layers}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state["train"], state["test"], state["expert_layers"])

    @classmethod
    @torch.no_grad()
    def build(cls, model, data_manager, args, first_task=1):
        """
        Encode every training image of tasks >= first_task and every test image, with the
        model's current (frozen) adapters. The caller must have loaded the final task-1
        adapters and should wrap this in seed_utils.preserved_rng().
        """
        expert_layers = [i for i, fc in enumerate(model.fc_multi) if fc]
        model.eval()

        def encode(data):
            loader = DataLoader(data.enable_return_raw(), batch_size=args.bs_local,
                                shuffle=False, collate_fn=raw_collate_fn)
            chunks = []
            for images, _ in loader:
                pixels = model.processor(images=images, return_tensors="pt")["pixel_values"]
                out = model.forward_multi_features(pixels.to(args.device))
                per_expert = [out["layer_features"][i] for i in expert_layers]
                chunks.append(torch.stack(per_expert + [out["final_features"]], dim=1).float().cpu())
            return torch.cat(chunks)

        train = {}
        for t in range(first_task, args.num_tasks):
            for k in range(args.num_clients):
                data = data_manager.get_client_train_data(t, k)
                if len(data) > 0:
                    train[(t, k)] = encode(data)

        test = {int(label): encode(data_manager.get_test_data([label]))
                for label in data_manager.dataset_labels}

        return cls(train, test, expert_layers)
