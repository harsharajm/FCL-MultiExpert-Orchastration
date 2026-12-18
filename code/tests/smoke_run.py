"""
Tiny end-to-end MultiFCL run: random mini-CLIP, synthetic images, CPU, no downloads.

Exercises the real training / aggregation / evaluation code paths (main.py's flow) so
harness changes can be checked without the cluster. Point it at any copy of the code:

    python tests/smoke_run.py --code_root ~/pytorch            # untouched baseline
    python tests/smoke_run.py --code_root .  --out_dir /tmp/x  # this copy
    python tests/smoke_run.py --code_root .  --feature_cache 1   # extra flags go to main.py's parser

tests/check_readonly.py runs both and diffs the training output.
"""

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

NUM_CLASSES = 12
TRAIN_PER_CLASS = 40
TEST_PER_CLASS = 10
IMAGE_SIZE = 32


def build_fakes():
    from transformers import (AutoProcessor, CLIPConfig, CLIPModel, CLIPTextConfig,
                              CLIPTextModel, CLIPVisionConfig, CLIPVisionModel)

    # 4 layers so apply_multi_fc(num_multi_fc=4) gets one expert per layer
    vision = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                              num_attention_heads=2, image_size=IMAGE_SIZE, patch_size=8,
                              projection_dim=16)
    text = CLIPTextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=2, vocab_size=64, max_position_embeddings=16,
                          projection_dim=16)
    config = CLIPConfig.from_text_vision_configs(text, vision, projection_dim=16)

    def seeded(build, seed):
        # "pretrained" weights: fixed, and built without touching the global RNG
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return build()

    class FakeProcessor:
        def __call__(self, images=None, text=None, return_tensors="pt", padding=False):
            if images is not None:
                arr = np.stack([
                    np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
                    for img in images
                ])
                return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()}
            ids = torch.tensor([[(sum(map(ord, w)) + k) % 60 + 1 for k in range(4)] + [63] for w in text])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    AutoProcessor.from_pretrained = classmethod(lambda cls, *a, **k: FakeProcessor())
    CLIPModel.from_pretrained = classmethod(lambda cls, *a, **k: seeded(lambda: CLIPModel(config), 1))
    CLIPVisionModel.from_pretrained = classmethod(lambda cls, *a, **k: seeded(lambda: CLIPVisionModel(vision), 2))
    CLIPTextModel.from_pretrained = classmethod(lambda cls, *a, **k: seeded(lambda: CLIPTextModel(text), 3))


def build_fake_dataset(code_root):
    from data.datasets import iDataset

    class FakeDataset(iDataset):
        use_path = False
        trainset_transform = None
        testset_transform = None

        def download_data(self, args):
            rng = np.random.RandomState(123)  # private RNG: same data in every run
            means = rng.randint(40, 216, size=(NUM_CLASSES, 1, 1, 3))

            def make(n):
                x = means[:, None] + rng.normal(0, 40, size=(NUM_CLASSES, n, IMAGE_SIZE, IMAGE_SIZE, 3))
                x = np.clip(x, 0, 255).astype(np.uint8).reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 3)
                y = np.repeat(np.arange(NUM_CLASSES), n)
                return x, y

            self.trainset_data, self.trainset_targets = make(TRAIN_PER_CLASS)
            self.testset_data, self.testset_targets = make(TEST_PER_CLASS)
            self.labels_text = [f"class {c}" for c in range(NUM_CLASSES)]

    return FakeDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code_root", required=True)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    cli, extra = p.parse_known_args()  # anything else is passed through to main's parser

    code_root = os.path.abspath(os.path.expanduser(cli.code_root))
    sys.path.insert(0, code_root)
    build_fakes()
    FakeDataset = build_fake_dataset(code_root)

    from data.data_manager import DataManager
    from utils.options import parse_args
    from utils.seed_utils import set_seed

    DataManager.load_dataset = lambda self: FakeDataset()

    sys.argv = [
        "main.py", "--dataset", "fake", "--num_tasks", "3", "--num_clients", "4",
        "--num_clients_local_train", "4", "--rd_global", "2", "--ep_local", "1",
        "--bs_local", "8", "--split_mode", "distribution_based_skew", "--split_beta", "0.5",
        "--adapter_dim", "4", "--seed", str(cli.seed),
    ] + extra
    args = parse_args()
    args.base_dir = code_root
    args.datasets_dir = os.path.join(code_root, "resource")
    args.device = torch.device("cpu")
    if cli.out_dir:
        args.out_dir = cli.out_dir
        args.log_dir = cli.out_dir  # keep the self-named log beside the JSON, in the same tmp dir
        if not getattr(args, "run_tag", ""):
            args.run_tag = "smoke"

    set_seed(args.seed)
    args.data_manager = DataManager(args)

    # Self-contained dispatch, not utils/dispatch.py: this script's whole point is to run
    # against ANY code root (check_readonly.py points it at the untouched ~/pytorch, which
    # by definition has none of this project's new files, dispatch.py included - only
    # main.py, which never runs against another root, can lean on the shared helper).
    if args.method == "GossipMultiFCL":
        from methods_clip.GossipMultiFCL import GossipMultiFCL
        GossipMultiFCL(args).run()
    else:
        from methods_clip.MultiFCL import MultiFCL
        MultiFCL(args).run()


if __name__ == "__main__":
    main()
