import argparse

import torch


def get_args():
    parser = argparse.ArgumentParser(description='RL')
    parser.add_argument('--scenario', default='legacy', choices=['legacy', 'cpn_macro'],
                        help='training scenario to run (default: legacy)')
    # model config
    parser.add_argument('--algo', default='ppo',
                        help='algorithm to use: ppo (only PPO is supported)')
    parser.add_argument('--lr', type=float, default=2.5e-5,
                        help='learning rate (default: 2.5e-5)')
    parser.add_argument('--eps', type=float, default=1e-5,
                        help='RMSprop optimizer epsilon (default: 1e-5)')
    parser.add_argument('--alpha', type=float, default=0.99,
                        help='RMSprop optimizer apha (default: 0.99)')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='discount factor for rewards (default: 0.99)')
    parser.add_argument('--use-gae', action='store_true', default=True,
                        help='use generalized advantage estimation (default: enabled)')
    parser.add_argument('--no-gae', action='store_false', dest='use_gae',
                        help='disable generalized advantage estimation')
    parser.add_argument('--gae-lambda', type=float, default=0.95,
                        help='gae lambda parameter (default: 0.95)')
    parser.add_argument('--entropy-coef', type=float, default=0.01,
                        help='entropy term coefficient (default: 0.01)')
    parser.add_argument('--value-loss-coef', type=float, default=0.5,
                        help='value loss coefficient (default: 0.5)')
    parser.add_argument('--max-grad-norm', type=float, default=0.5,
                        help='max norm of gradients (default: 0.5)')
    parser.add_argument('--ppo-epoch', type=int, default=4,
                        help='number of ppo epochs (default: 4)')
    parser.add_argument('--num-mini-batch', type=int, default=32,
                        help='number of batches for ppo (default: 32)')
    parser.add_argument('--clip-param', type=float, default=0.1,
                        help='ppo clip parameter (default: 0.1)')
    parser.add_argument('--recurrent-policy', action='store_true', default=False,
                        help='use a recurrent policy') # DRL-OR-S do not support recurrent-policy
    parser.add_argument('--use-linear-lr-decay', action='store_true', default=False,
                        help='use a linear schedule on the learning rate')
    parser.add_argument('--use-linear-clip-decay', action='store_true', default=False,
                        help='use a linear schedule on the ppo clipping parameter')
    
    # running config
    parser.add_argument('--seed', type=int, default=1,
                        help='random seed (default: 1)')
    parser.add_argument('--cuda-deterministic', action='store_true', default=False,
                        help="sets flags for determinism when using CUDA (potentially slow!)")
    parser.add_argument('--num-steps', type=int, default=512,
                        help='number of forward steps (default: 512) i.e.num-step for each update epoch')
    parser.add_argument('--num-pretrain-epochs', type=int, default=30,
                        help='number of pretraining epochs  (default: 30)')
    parser.add_argument('--num-pretrain-steps', type=int, default=128,
                        help='number of forward steps for pretraining (default: 128)')
    parser.add_argument('--ckpt-steps', type=int, default=10000,
                        help='number of iteration steps for each checkpoint when training')
    parser.add_argument('--num-env-steps', type=int, default=10000000,
                        help='number of environment steps to train (default: 1000000)')
    parser.add_argument('--env-name', default='Abi',
                        help='environment to train on (default: Abi)') 
    parser.add_argument('--log-dir', default='/tmp/macro',
                        help='directory to save agent logs (default: /tmp/macro)')
    parser.add_argument('--save-dir', default='./trained_models/',
                        help='directory to save agent logs (default: ./trained_models/)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                        help='device selection: auto | cpu | cuda (default: auto)')
    parser.add_argument("--demand-matrix", default='TM.txt', 
                        help='demand matrix input file name (default:test.txt)') # deprecated 
    parser.add_argument("--model-load-path", default=None,
                        help='load model parameters from the model-load-path')
    parser.add_argument("--model-save-path", default=None,
                        help='save model parameters at the model-save-path')
    parser.add_argument('--use-mininet', action='store_true', default=False,
                        help='Whether using NN-simulator or mininet for training')
    parser.add_argument('--simu-port', type=int, default=5000,
                        help='TCP port for simulator/mininet (default: 5000)')
    parser.add_argument('--mode', default=None, 
                        help='Mode: (train|test)')

    # cpn macro config
    parser.add_argument('--task-config', default='./configs/cpn_task.yaml',
                        help='task config path for cpn_macro scenario')
    parser.add_argument(
        '--benchmark-mode',
        default='none',
        choices=['none', 'random_node', 'sp_node', 'wp_node', 'greedy_sp', 'greedy_wp'],
        help='baseline mode for cpn_macro: none, random_node, sp_node/greedy_sp, wp_node/greedy_wp'
    )
    parser.add_argument('--train-config', default='./configs/cpn_train.yaml',
                        help='training config path for cpn_macro scenario')
    parser.add_argument('--use-gat', action='store_true', default=None,
                        help='use the GAT encoder for cpn_macro; overrides train config when present')
    parser.add_argument('--no-gat', action='store_false', dest='use_gat',
                        help='use the MLP encoder for cpn_macro; overrides train config when present')
    parser.add_argument('--gat-layers', type=int, default=None,
                        help='number of GAT layers for cpn_macro; overrides train config when present')
    parser.add_argument('--compute-config', default=None,
                        help='compute node config path for cpn_macro scenario')
    parser.add_argument('--max-hops', type=int, default=16,
                        help='maximum hop count for one CPN task')
    parser.add_argument('--reward-mode', default='global_local', choices=['global_only', 'global_local', 'local_only'],
                        help='reward composition mode for cpn_macro')
    parser.add_argument('--reward-local-weight', type=float, default=1.0,
                        help='scale for local reward when using global_local mode')
    parser.add_argument('--reward-global-weight', type=float, default=1.0,
                        help='scale for global reward when using global_local mode')
    parser.add_argument('--reward-log-interval', type=int, default=100,
                        help='log average reward every N steps')
    parser.add_argument('--early-stop', action='store_true', default=False,
                        help='enable reward-based early stopping during training')
    parser.add_argument('--no-early-stop', action='store_false', dest='early_stop',
                        help='disable reward-based early stopping during training')
    parser.add_argument('--early-stop-min-steps', type=int, default=10000,
                        help='minimum env steps before early stopping checks start')
    parser.add_argument('--early-stop-patience', type=int, default=8,
                        help='number of reward-log intervals without improvement before early stop')
    parser.add_argument('--early-stop-min-delta', type=float, default=1e-3,
                        help='minimum improvement in monitored reward to reset early-stop patience')
    parser.add_argument('--backend', default='analytic', choices=['analytic'],
                        help='simulation backend for cpn_macro')
    parser.add_argument('--auto-generate-compute', action='store_true', default=True,
                        help='auto-generate compute config when Compute.txt does not exist')
    parser.add_argument('--task-seed', type=int, default=1,
                        help='random seed for task generation in cpn_macro')
    parser.add_argument('--benchmark-seed', type=int, default=None,
                        help='random seed for benchmark policy randomness in cpn_macro')
    parser.add_argument('--eval-topos', nargs='*', default=None,
                        help='topology list for cpn_macro eval, e.g. Abi GEA DialtelecomCz')
    parser.add_argument('--save-metrics-json', default=None,
                        help='path to dump cpn_macro metrics as json')
    args = parser.parse_args()

    if args.device == 'cpu':
        args.cuda = False
    elif args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but no GPU is available.')
        args.cuda = True
    else:
        args.cuda = not args.no_cuda and torch.cuda.is_available()

    assert args.algo in ['ppo'] # DRL-OR-S only support PPO
    
    return args
