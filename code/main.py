import sys

sys.stdout.reconfigure(line_buffering=True)

import os

import torch

from data.data_manager import DataManager
from utils.dispatch import build_method
from utils.options import parse_args
from utils.seed_utils import set_seed

if __name__ == "__main__":
    
    # parse args
    args = parse_args()
    args.base_dir = os.path.dirname(os.path.abspath(__file__))
    args.datasets_dir = os.path.join(args.base_dir, "resource")
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # set seed
    set_seed(args.seed)

    # data manager
    data_manager = DataManager(args)
    args.data_manager = data_manager

    # run method
    build_method(args).run()