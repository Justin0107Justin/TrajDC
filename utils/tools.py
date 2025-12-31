import os
import torch
import random
import datetime
import logging 
import numpy as np 
import pickle as pk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import matplotlib as mpl
from scipy import stats


def log_ini(save_dir):
    log_file = os.path.join(save_dir, "printed_info.txt")
    logging.basicConfig(
        filename=log_file, 
        level=logging.INFO, 
        format='%(asctime)s %(message)s', 
        filemode='w')   
    # 立即记录一条日志
    logging.info("Start logging")

def log_and_print(message):
    print(message)
    logging.info(message)


def set_seed(seed: int):
    """
    Helper function for reproducible behavior to set the seed in ``random``, ``numpy``, ``torch`` and/or ``tf`` (if
    installed).

    Args:
        seed (:obj:`int`): The seed to set.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def data_prepare(dataset, target_measure, dataset_config): 
    """
    Return train_data, test_data, alpha
    each data is a tuple of (traj_data, dis_matrix) 
    """

    # Load the dataset in a 2:1:7 ratio.
    train_start, eval_start, test_start = 0, 3000, 4000    
    traj_data_path = dataset_config[dataset]["traj_data"]
    dis_matrix_path = dataset_config[dataset]["dis_matrix"][target_measure]
    traj_data = pk.load(open(traj_data_path, 'rb'))
    dis_matrix = pk.load(open(dis_matrix_path, 'rb'))
    data_range = dataset_config[dataset]["data_range"]
    dis_matrix = dis_matrix/np.max(dis_matrix[:eval_start,:eval_start])

    train_dis_matrix = torch.tensor(dis_matrix[train_start:eval_start, train_start:eval_start]).float()
    eval_dis_matrix = torch.tensor(dis_matrix[eval_start:test_start, eval_start:test_start]).float()
    test_dis_matrix = torch.tensor(dis_matrix[test_start:, test_start:]).float()
    train_data = (traj_data[train_start:eval_start],train_dis_matrix)
    eval_data = (traj_data[eval_start:test_start], eval_dis_matrix)
    test_data = (traj_data[test_start:], test_dis_matrix)
    
    if target_measure == "fret": 
        alpha = 16
    if target_measure == "haus":
        alpha = 16
    if target_measure == "dtw":
        alpha = 16 
         
    print(f"[Data Preparation] Alpha for {target_measure.upper()}: {alpha}")
    print(f"[Data Preparation] Loading {dataset.upper()}-{target_measure.upper()} Dataset")
    print(f"[Data Preparation] Train: {len(train_data[0])}, Eval: {len(eval_data[0])}, Test: {len(test_data[0])}")
    print("-"*100)
    
    return train_data, eval_data, test_data, alpha, data_range


def save_model(path, epoch, model_states, embs):
    isExist = os.path.exists(path)
    if not isExist:
        os.makedirs(path)
    target_path = os.path.join(path,'model_checkpoint_{}.tar'.format(epoch))
    torch.save({
        'epoch':epoch,
        'model_state_dict':model_states,
        "embs": embs},
         target_path
        )
    print(f"[Model Saving] Save Model Checkpoint at Epoch {epoch} in {target_path}")
        
def para_nums(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model Initialization] Total number of trainable parameters: {total_params}")
    return total_params

def truncated_rand(mu = 0, sigma = 0.5, factor = 100, bound_lo = -100, bound_hi = 100):
    # using the defaults parameters, the success rate of one-pass random number generation is ~96%
    # gauss visualization: https://www.desmos.com/calculator/jxzs8fz9qr?lang=zh-CN
    while True:
        n = random.gauss(mu, sigma) * factor
        if bound_lo <= n <= bound_hi:
            break
    return n

def get_buffer_dir(args, config, cur_time=False):
    lr_mom_str = "lr_teacher" + str(config["model"][args.model]["lr_teacher"]).replace(".", "dot") + "_mom" + str(args.mom).replace(".", "dot")
    if args.track_aug == "null":
        save_dir = os.path.join(args.buffer_path, args.dataset, args.target_measure, args.emb_sim_metric, args.track_aug, args.model, lr_mom_str)
    else:
        save_dir = os.path.join(args.buffer_path, args.dataset, args.target_measure, args.emb_sim_metric, args.track_aug, "clT_" + str(args.cl_T).replace(".", "dot"), args.model, lr_mom_str)
    
    if cur_time:
        curr_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        save_dir = os.path.join(save_dir, curr_time)
    return save_dir


def plot_trajectory_length_distribution(data1, data2, data1_name="Original", data2_name="Synthetic", save_path=None):
    mpl.rcParams.update(mpl.rcParamsDefault)

    if hasattr(data1, 'numpy'):
        lengths1 = data1.numpy()
    else:
        lengths1 = np.array(data1)
        
    if hasattr(data2, 'numpy'):
        lengths2 = data2.numpy()
    else:
        lengths2 = np.array(data2)

    plt.rcParams['axes.unicode_minus'] = False
    
    colors = ['#1f77b4', '#ff7f0e']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.patch.set_facecolor('white')
    
    ax1 = axes[0, 0]
    ax1.set_facecolor('white')
    ax1.hist(lengths1, bins=20, alpha=0.7, label=data1_name, color=colors[0], edgecolor='black', linewidth=0.5)
    ax1.hist(lengths2, bins=20, alpha=0.7, label=data2_name, color=colors[1], edgecolor='black', linewidth=0.5)
    ax1.set_xlabel("Trajectory Length")
    ax1.set_ylabel('Frequency')
    ax1.set_title('(a) Histogram', fontweight='bold')
    ax1.legend(frameon=True, fancybox=True, shadow=True)
    ax1.grid(True, alpha=0.3, color='lightgray')
    
    ax2 = axes[0, 1]
    ax2.set_facecolor('white')
    sns.kdeplot(lengths1, label=data1_name, fill=True, alpha=0.5, color=colors[0], ax=ax2)
    sns.kdeplot(lengths2, label=data2_name, fill=True, alpha=0.5, color=colors[1], ax=ax2)
    ax2.set_xlabel('Trajectory Length')
    ax2.set_ylabel('Density')
    ax2.set_title('(b) Probability Distribution Function', fontweight='bold')
    ax2.legend(frameon=True, fancybox=True, shadow=True)
    ax2.grid(True, alpha=0.3, color='lightgray')
    
    ax3 = axes[1, 0]
    ax3.set_facecolor('white')
    box_plot = ax3.boxplot([lengths1, lengths2], patch_artist=True)
    ax3.set_xticklabels([data1_name, data2_name])
    
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor('black')
    
    for element in ['whiskers', 'caps', 'medians']:
        for line in box_plot[element]:
            line.set_color('black')
            line.set_linewidth(1.5)
    
    for i, flier in enumerate(box_plot['fliers']):
        flier.set(marker='o', color=colors[i], alpha=0.5)
    
    ax3.set_ylabel('Trajectory Length')
    ax3.set_title('(c) Box Plots', fontweight='bold')
    ax3.grid(True, alpha=0.3, color='lightgray')
    
    ax4 = axes[1, 1]
    ax4.set_facecolor('white')
    sorted1 = np.sort(lengths1)
    sorted2 = np.sort(lengths2)
    y1 = np.arange(1, len(sorted1) + 1) / len(sorted1)
    y2 = np.arange(1, len(sorted2) + 1) / len(sorted2)
    
    ax4.plot(sorted1, y1, label=data1_name, alpha=0.8, color=colors[0], linewidth=2.5)
    ax4.plot(sorted2, y2, label=data2_name, alpha=0.8, color=colors[1], linewidth=2.5)
    ax4.set_xlabel('Trajectory Length')
    ax4.set_ylabel('Cumulative Probability')
    ax4.set_title('(d) Cumulative Distribution Function', fontweight='bold')
    ax4.legend(frameon=True, fancybox=True, shadow=True)
    ax4.grid(True, alpha=0.3, color='lightgray')
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight', facecolor='white')
    
    # plt.show()
    plt.close(fig)
    
    log_and_print("=" * 50)
    log_and_print("Trajectory Length Distribution Summary")
    log_and_print("=" * 50)
    log_and_print(f"{data1_name}:")
    log_and_print(f"  Length Range: {np.min(lengths1)} - {np.max(lengths1)}")
    log_and_print(f"  Mean: {np.mean(lengths1):.2f} ± {np.std(lengths1):.2f}")
    log_and_print(f"  Median: {np.median(lengths1)}")
    log_and_print(f"{data2_name}:")
    log_and_print(f"  Length Range: {np.min(lengths2)} - {np.max(lengths2)}")
    log_and_print(f"  Mean: {np.mean(lengths2):.2f} ± {np.std(lengths2):.2f}")
    log_and_print(f"  Median: {np.median(lengths2)}")
    log_and_print("=" * 50)
