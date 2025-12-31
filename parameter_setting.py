import argparse

def int_or_none(value):
    if value.lower() == 'none':
        return None
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid value: '{value}'. Expected integer or 'None'.")
    

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="porto", choices=["porto","geolife","tdrive"], help='Dataset.')
    parser.add_argument('--model', type=str, default='SIMformer', choices=["SIMformer", "LSTM"], help='model')
    parser.add_argument("--config_path", type=str, default="./config.yaml", help="config file path")
    parser.add_argument('--gpu_id', type=int, default=0, help='gpu id used') 
    parser.add_argument('--seed', type=int, default=0, help='seed')

    # model related
    parser.add_argument("--batch_size", type=int, default=32, help='batch size for training networks')

    # dataset condensation related
    parser.add_argument('--mom', type=float, default=0.9, help='momentum')
    parser.add_argument('--l2', type=float, default=0, help='l2 regularization')

    # buffer related
    parser.add_argument('--buffer_path', type=str, default='./buffers', help='buffer path')
    parser.add_argument('--train_epochs', type=int, default=50)
    parser.add_argument('--num_experts', type=int, default=10, help="training iterations")
    parser.add_argument('--hidden_dim', type=int, default=128, help="trajectory vector length")
    parser.add_argument('--save_interval', type=int, default=10)
    

    # distill related
    parser.add_argument('--distill_output_path', type=str, default='./logged_files_test', help='distill output dir')
    parser.add_argument('--max_files', type=int_or_none, default=None, help='number of expert files to read (leave as None unless doing ablations)')
    parser.add_argument('--max_experts', type=int_or_none, default=None, help='number of experts to read per file (leave as None unless doing ablations)')

    parser.add_argument('--syn_num', type=int, default=300, help='the size of the synthetic dataset')
    parser.add_argument('--Iteration', type=int, default=500, help='how many distillation steps to perform')
    parser.add_argument('--lr_traj', type=float, default=0.1, help='learning rate for updating synthetic trajectories')
    parser.add_argument('--lr_lr', type=float, default=1e-5, help='learning rate for updating... learning rate')

    parser.add_argument('--max_start_epoch', type=int, default=45, help='max epoch we can start at')
    parser.add_argument('--expert_epochs', type=int, default=3, help='how many expert epochs the target params are')
    parser.add_argument('--syn_steps', type=int, default=10, help='how many steps to take on synthetic data')
    parser.add_argument('--use_syn_minibatch', type=int, default=25, help='batch size at the dataset distilling step, None means updating all the synthetic dataset every step')

    parser.add_argument('--eval_it', type=int, default=50, help='how often to evaluate')
    parser.add_argument('--num_eval', type=int, default=1, help=' how many networks to evaluate on')
    parser.add_argument('--epoch_eval_train', type=int, default=100, help='epochs to train a model with synthetic data')
    
    # length variation related
    parser.add_argument("--syn_len", type=str, default="learnable_mask", choices=["fixed", "learnable"], help="whether to use \matchbf K to change the length of the synthetic trajectories")
    parser.add_argument("--ste", type=str, default="E_len_global", choices=["E_len_norm", "E_len_loc_glo", "E_len_local", "E_len_global"], help="STE methods")
    parser.add_argument('--syn_len_max', type=int, default=200, help='the max length of synthetic trajectories')    
    parser.add_argument('--lr_len', type=float, default=0.5, help='lr for updating the length of the synthetic trajectories')
    parser.add_argument('--syn_len_para_ini', type=str, default='{"method": "dis_laplace", "scale": 1.0}', help="Laplace prior parameters")
    parser.add_argument('--len_norm_factor', type=float, default=10000, help='regularization term factor')

    # synthetic trajectories related
    parser.add_argument("--syn_ini", type=str, default="k-medoids", choices=["randomly_generated", "randomly_select", "k-medoids"], help="The initialization method of synthetic trajectories")

    # augmentation related
    parser.add_argument('--track_aug', type=str, default='null', choices=["null", "straight", "simplify", "shift", "mask", "subset"], help="data augment methods (track training step), null means no aug method is used") 
    parser.add_argument('--distill_aug', type=str, default='null', choices=["null", "straight", "simplify", "shift", "mask", "subset"], help="data augment methods (dataset distilling step), null means no aug method is used") 
    parser.add_argument('--syn_eval_aug', type=str, default='null', choices=["null", "straight", "simplify", "shift", "mask", "subset"], help="data augment methods (eval step, not used), null means no aug method is used") 
    
    parser.add_argument("--traj_simp_dist", type=float, default=0.001, help="epsilon of rdp")
    parser.add_argument("--traj_mask_ratio", type=float, default=0.3, help="mask ratio")
    parser.add_argument("--traj_subset_ratio", type=float, default=0.5, help="subset ratio")
    parser.add_argument("--cl_K", type=int, default=2048, help="size of queue of Moco") 
    parser.add_argument("--cl_T", type=float, default=0.05, help="τ (track training step)")
    
    parser.add_argument("--cl_K_syn_eval", type=int, default=300, help="not used")
    parser.add_argument("--cl_T_syn_eval", type=float, default=1.0, help="τ (eval step, not used)")
    parser.add_argument("--cl_T_distill", type=float, default=0.01, help="τ (dataset distilling step)")
    
    parser.add_argument('--nce_factor', type=float, default=0.01, help='nce loss factor')

    # Trajectory similarity measures related
    parser.add_argument("--sampling_num", type=int, default=20, help="how many target trajectories to select for anchor trajectory when training the trajectory encoding model") 
    parser.add_argument("--target_measure", type=str, default="dtw", choices=["dtw","haus","fret"], help="distance measures for ground truth similarity")
    parser.add_argument("--emb_sim_metric", type=str, default="euc", choices=["cos","euc","chebyshev"], help="representation simialrity function") 

    
    return parser.parse_args()
