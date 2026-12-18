import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--seed', type=int, default=42, 
                        help='random seed')
    
    parser.add_argument('--num_tasks', type=int, default=10, 
                        help='number of tasks')
    parser.add_argument('--num_clients', type=int, default=10,
                        help="number of clients")
    parser.add_argument('--num_clients_local_train', type=int, default=10,
                        help="number of clients in a local training")
    
    # local train
    parser.add_argument('--ep_local', type=int, default=5,
                        help="local client epochs")
    parser.add_argument('--bs_local', type=int, default=32,
                        help="local client batch size")
    parser.add_argument('--lr_local_encoder', type=float, default=1e-5,
                        help="local client encoder learning rate")
    parser.add_argument('--wd_local_encoder', type=float, default=5e-2,
                        help="local client encoder weight decay")
    parser.add_argument('--lr_local_fc', type=float, default=3e-3,
                        help="local client fc learning rate")
    parser.add_argument('--wd_local_fc', type=float, default=5e-2,
                        help="local client fc weight decay")
    
    # global
    parser.add_argument('--rd_global', type=int, default=5,
                        help="global rounds")

    # Adapter
    parser.add_argument('--adapter_dim', type=int, default=8,
                        help='adapter dimension')
    parser.add_argument('--adapter_dropout', type=float, default=0.1,
                        help='adapter dropout rate')

    # dataset
    parser.add_argument('--dataset', type=str, default='cub200',
                        help="name of dataset")
    
    # dataset split
    parser.add_argument('--split_mode', type=str, default='distribution_based_skew',
                        help='data split mode')
    parser.add_argument('--split_alpha', type=int, default=2,
                        help='quantity skew alpha')
    parser.add_argument('--force_cover_all_labels', type=int, default=1,
                        help='force cover all labels (0: False, 1: True)')
    parser.add_argument('--split_beta', type=float, default=0.05,
                        help='distribution skew beta')
    
    # method
    parser.add_argument('--method', type=str, default='MultiFCL',
                        choices=['MultiFCL', 'GossipMultiFCL'],
                        help="name of method")

    # gossip (methods_clip/GossipMultiFCL.py, utils/gossip.py); ignored by MultiFCL
    parser.add_argument('--gossip_mode', type=str, default='local_only',
                        choices=['local_only', 'vanilla', 'evidence'],
                        help="B1 (no communication), G1 (uniform snapshot gossip), "
                             "or G3 (evidence-weighted push-sum)")
    parser.add_argument('--topology', type=str, default='complete',
                        choices=['complete', 'ring'],
                        help="peer-sampling graph for gossip_mode=vanilla/evidence")
    parser.add_argument('--gossip_fanout', type=int, default=2,
                        help="neighbours each gossiping client reads per gossip/push-sum step")
    parser.add_argument('--gossip_steps', type=int, default=1,
                        help="mixing steps per round: G1's snapshot averages, or G3's "
                             "push-sum steps on current-task classes/sigma/task-1 adapters")

    # G3 only (methods_clip/GossipMultiFCL.py, gossip_mode=evidence)
    parser.add_argument('--gossip_g_bg', type=int, default=1,
                        help="background push-sum steps per round on OLD classes' "
                             "carried-forward state (no fresh evidence injected); 0 "
                             "disables background consensus (an ablation - H3/H4)")
    parser.add_argument('--evidence_weighting', type=str, default='count', choices=['count', 'equal'],
                        help="'count': a client's push-sum weight for a class is its sample count "
                             "(G3). 'equal': every client weighs 1 for every class, rows, sigma and "
                             "adapters alike, so push-sum converges to the plain mean (ablation)")
    parser.add_argument('--restore_old_rows', type=int, default=1, choices=[0, 1],
                        help="1: put old-class rows back after local training (G3). 0: leave the "
                             "drift in (ablation)")
    parser.add_argument('--consensus_eps', type=float, default=1e-3,
                        help="relative cross-client adapter disagreement to stop at "
                             "before freezing them at the end of task 1")
    parser.add_argument('--consensus_max_steps', type=int, default=50,
                        help="cap on extra gossip-only steps spent trying to reach "
                             "--consensus_eps before freezing adapters anyway")
    
    # initialization
    parser.add_argument('--initialization_temp', type=float, default=0.05,
                        help='initialization temperature')

    # evaluation output
    parser.add_argument('--out_dir', type=str, default='results/runs',
                        help='directory for the metrics JSON (relative to the code dir)')
    parser.add_argument('--log_dir', type=str, default='results/logs',
                        help='directory for the self-named run log (relative to the code dir)')
    parser.add_argument('--run_tag', type=str, default='',
                        help='metrics JSON / log file name; built from the config when empty')

    # speed (utils/feature_cache.py): encoder features cached once adapters freeze
    parser.add_argument('--feature_cache', type=int, default=0,
                        help='1: after task 1, train heads and evaluate on cached features')
    parser.add_argument('--save_task0', type=str, default='',
                        help='checkpoint path to write right after task 1 (relative to the code dir)')
    parser.add_argument('--resume_task0', type=str, default='',
                        help='checkpoint path to start from, skipping task 1')
    
    args = parser.parse_args()
    
    return args