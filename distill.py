import os
import yaml
import time
import torch
import random
import datetime
import torch.nn as nn
import numpy as np
import pickle as pk
import traj_augment
import moco

from parameter_setting import parse_args
from utils.tools import set_seed, data_prepare, log_and_print, log_ini, plot_trajectory_length_distribution, get_buffer_dir
from dataloader import TransformerDataLoader  
from loss import SimpleMSELoss
from models.model import get_model
from train_test import train_one_epoch, test
from torchreparam import ReparamModule
from torch.nn.utils.rnn import pad_sequence
from learnable_mask import AutogradSTEMaskGenerator as AutogradSTEMaskGenerator
from syn_data_ini import k_medoids_sampling


args = parse_args()
with open(args.config_path) as f:
    config = yaml.safe_load(f)

curr_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
lr_mom_str = "lr_teacher" + str(config["model"][args.model]["lr_teacher"]).replace(".", "dot") + "_mom" + str(args.mom).replace(".", "dot")
save_dir = os.path.join(args.distill_output_path, args.dataset, args.target_measure, args.emb_sim_metric, f"TrackAug_{args.track_aug}", f"DistillAug_{args.distill_aug}", f"SynEvalAug_{args.syn_eval_aug}", args.model, lr_mom_str, curr_time)

if not os.path.exists(save_dir):
    os.makedirs(save_dir)
yaml.dump(dict(vars(args)), open(os.path.join(save_dir, 'config.yaml'), 'w'))

log_ini(save_dir)
set_seed(args.seed)
args.device = torch.device("cuda:" + str(args.gpu_id) if torch.cuda.is_available() else "cpu")

train_dataset, eval_dataset, test_dataset, alpha, data_range = data_prepare(args.dataset, args.target_measure, config["datasets"])

eval_it_pool = np.arange(0, args.Iteration + 1, args.eval_it).tolist()
model_eval_pool = [args.model]
metric_num = 6
syn_num = args.syn_num
mean_x = torch.tensor([data_range["mean_lon"], data_range["mean_lat"]], dtype=torch.float, device=args.device).view(1, 1, -1)
std_x = torch.tensor([data_range["std_lon"], data_range["std_lat"]], dtype=torch.float, device=args.device).view(1, 1, -1)

if args.syn_ini == "randomly_select": 
    traj_idx = torch.randperm(len(train_dataset[0]))[:syn_num]
    x_syn = [torch.tensor(train_dataset[0][i], dtype=torch.float, device=args.device) for i in traj_idx]
    y_syn = train_dataset[1][traj_idx, :][:, traj_idx].detach().clone().to(args.device)
elif args.syn_ini == "k-medoids":
    traj_idx = k_medoids_sampling(train_dataset[1], args.syn_num, max_iters=1000)
    x_syn = [torch.tensor(train_dataset[0][i], dtype=torch.float, device=args.device) for i in traj_idx]
    y_syn = train_dataset[1][traj_idx, :][:, traj_idx].detach().clone().to(args.device)
elif args.syn_ini == "randomly_generated":
    x_syn = [torch.normal(mean=mean_x.squeeze(), std=std_x.squeeze().expand(torch.randint(20, args.syn_len_max, ()), -1)) for _ in range(args.syn_num)]
    A = torch.rand(args.syn_num, args.syn_num, dtype=torch.float, device=args.device)
    A = A * (train_dataset[1].max() - train_dataset[1].min()) + train_dataset[1].min()
    y_syn = (A + A.T) / 2
    y_syn[torch.arange(args.syn_num), torch.arange(args.syn_num)] = 0.0


criterion = SimpleMSELoss(emb_sim_metric=args.emb_sim_metric).to(args.device)
syn_lr = nn.Parameter(torch.tensor([config["model"][args.model]["lr_teacher"]], dtype=torch.float, device=args.device))


if args.syn_len == "learnable":
    traj_ini_len = torch.tensor([len(traj) for traj in x_syn])
    log_and_print(f"the real lengths of synthetic trajectories: {traj_ini_len}")
    max_traj_len = max(args.syn_len_max, max(traj_ini_len))

    mask_generator = AutogradSTEMaskGenerator(traj_ini_len, syn_num, max_traj_len, args.ste, eval(args.syn_len_para_ini), args.len_norm_factor).to(args.device) 
    optimizer_len = torch.optim.SGD(mask_generator.parameters(), lr=args.lr_len, momentum=0.5)

    padded_x_syn = []
    for tensor in x_syn: 
        if tensor.size(0) < max_traj_len:
            pad_size = max_traj_len - tensor.size(0)
            padding = tensor[-1].squeeze(0).repeat(pad_size, 1)
            padded_tensor = torch.cat([tensor, padding], dim=0)
            padded_x_syn.append(padded_tensor)
        else:
            padded_x_syn.append(tensor)
    padded_x_syn = nn.Parameter(torch.stack(padded_x_syn))

    optimizer_data = torch.optim.SGD([padded_x_syn], lr=args.lr_traj, momentum=0.5)

elif args.syn_len == "fixed":
    x_syn = nn.ParameterList(x_syn)
    optimizer_data = torch.optim.SGD(x_syn, lr=args.lr_traj, momentum=0.5)


optimizer_lr = torch.optim.SGD([syn_lr], lr=args.lr_lr,momentum=0.5)

expert_dir = get_buffer_dir(args, config, cur_time=False)
expert_files = []
n = 0
while os.path.exists(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n))):
    expert_files.append(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n)))
    n += 1
if n == 0:
    raise AssertionError("No buffers detected at {}".format(expert_dir))
file_idx = 0
expert_idx = 0
random.shuffle(expert_files)
if args.max_files is not None:
    expert_files = expert_files[:args.max_files]
buffer = torch.load(expert_files[file_idx])
if args.max_experts is not None:
    buffer = buffer[:args.max_experts]
random.shuffle(buffer)


all_acc = {m: {} for m in model_eval_pool}
best_acc = {m: torch.zeros(metric_num) for m in model_eval_pool}
best_acc_training_time = {m: 0 for m in model_eval_pool}
distill_time = []

for it in range(0, args.Iteration + 1): 
    log_and_print(f"{it}-th updating synthetic dataset")
    save_this_it = False
    if it in eval_it_pool or it == args.Iteration:
        if args.syn_len == "learnable":
            syn_traj_len = mask_generator.get_traj_len()
            log_and_print("Trajectories' length: ")
            log_and_print(syn_traj_len)
            len_diff = sum(torch.abs(traj_ini_len.to(args.device) - syn_traj_len)).item()
            log_and_print(f"{it} Iteration: the abs of difference between syn_traj_len and traj_ini_len: {len_diff}")
            plot_trajectory_length_distribution(traj_ini_len.cpu(), syn_traj_len.cpu(), "Original", "Synthetic", os.path.join(save_dir, f"{it}_updated_syn_data.pdf"))
            x_syn = []
            for s_i in range(len(padded_x_syn)):
                x_syn.append(padded_x_syn[s_i, :syn_traj_len[s_i]])
        
        eval_x_syn = [x.detach() for x in x_syn]
        eval_y_syn = y_syn.detach()

        cur_best_acc = {m: 0 for m in model_eval_pool}
        cur_best_acc_training_time = {m: 0 for m in model_eval_pool}

        for model_eval in model_eval_pool:
            log_and_print('-------------------------\nEvaluation\nmodel_train = %s, model_eval = %s, iteration = %d'%(args.model, model_eval, it))
            best_topk_acc_list = []
            training_time_list = []

            for it_eval in range(args.num_eval):
                net_eval = get_model(args, config)
                if args.syn_eval_aug != "null":
                    syn_moco_ins = moco.MoCoBuffer(
                        base_encoder_q=net_eval,
                        base_encoder_k=get_model(args, config),
                        dim=args.hidden_dim,
                        sim_fn=criterion,
                        K=args.syn_num,
                        m=0.999,
                        T=args.cl_T_syn_eval,
                        ).to(args.device)
                else:
                    syn_moco_ins = None
                train_dataloader = TransformerDataLoader(dataset=(eval_x_syn, eval_y_syn), data_range=data_range, batch_size=args.batch_size, mode="syn_train", alpha=alpha, aug=args.syn_eval_aug, args=args)
                eval_dataloader = TransformerDataLoader(dataset=eval_dataset, data_range=data_range, batch_size=args.batch_size, mode="syn_test", alpha=alpha, aug=args.syn_eval_aug, args=args)
                test_dataloader = TransformerDataLoader(dataset=test_dataset, data_range=data_range, batch_size=args.batch_size, mode="syn_test", alpha=alpha, aug=args.syn_eval_aug, args=args)   

                lr_net = syn_lr.item()
                eval_optim = torch.optim.SGD(net_eval.parameters(), lr=lr_net, momentum=args.mom, weight_decay=args.l2)

                best_eval_topk_acc_per_eval = -torch.ones(metric_num)  # top1, top5, top10, top20, top50, R10@50
                training_time_per_eval_start = time.time()
                for ep in range(args.epoch_eval_train):
                    avg_batch_loss, epoch_training_time = train_one_epoch(net_eval, train_dataloader, eval_optim, criterion, args.device, args.syn_eval_aug, syn_moco_ins, args.nce_factor)
                    log_and_print("Eval_Syn (Train): It_eval: {}\tEpoch: {}\tTrain average batch loss: {:.6f}\tEpoch time: {}".format(it_eval, ep, avg_batch_loss, epoch_training_time))

                    eval_topk_acc, epoch_eval_time = test(net_eval, eval_dataloader, args)
                    log_and_print("Eval_Syn (Eval): It_eval: {}\tEpoch: {}\t{}@Top-k Acc:{}\tEval time:{}".format(it_eval, ep, args.target_measure.upper(), eval_topk_acc, epoch_eval_time))
                    
                    cur_eval_topk_acc = torch.tensor(list(eval_topk_acc.values()))
                    if (cur_eval_topk_acc > best_eval_topk_acc_per_eval).sum() > (metric_num / 2):
                        log_and_print(f"[Epoch {ep}] Best Eval Score Updated, Test Model on Test Dataset...")
                        best_eval_topk_acc_per_eval = cur_eval_topk_acc
                        
                        test_topk_acc, test_time = test(net_eval, test_dataloader, args)
                        log_and_print("Eval_Syn (Test): It_eval: {}\tEpoch: {}\t{}@Top-k Acc:{}\tTest time:{}\n".format(it_eval, ep, args.target_measure.upper(), test_topk_acc, test_time))
                
                training_time_list.append(time.time() - training_time_per_eval_start)
                best_topk_acc_list.append(torch.tensor(list(test_topk_acc.values())))

            cur_best_acc[model_eval] = torch.stack(best_topk_acc_list).mean(0)
            cur_best_acc_training_time[model_eval] = sum(training_time_list) / len(training_time_list)
            all_acc[model_eval][it] = cur_best_acc[model_eval], cur_best_acc_training_time[model_eval]

        save_this_it = (np.stack(list(cur_best_acc.values())).mean(0) > np.stack(list(best_acc.values())).mean(0)).sum() > (metric_num / 2)
        if save_this_it:
            best_acc.update(cur_best_acc)
            best_acc_training_time.update(cur_best_acc_training_time)
            with torch.no_grad():
                x_syn_save = [x_syn[i].detach().cpu() for i in range(syn_num)]
                y_syn_save = y_syn.detach().cpu()
                torch.save(x_syn_save, os.path.join(save_dir, "syn_trajs_best.pt"))
                torch.save(y_syn_save, os.path.join(save_dir, "syn_ys_best.pt"))
        log_and_print(f"The Performance of the condensed dataset: {it}-iteration\ncur_best_acc:{cur_best_acc}\ntraining_time:{cur_best_acc_training_time}")
        log_and_print(f"best_acc:{best_acc}\ntraining_time:{best_acc_training_time}")

    distill_start_time = time.time()
    student_net = get_model(args, config)
    student_net = ReparamModule(student_net)
    student_net.train()
    num_params = sum([np.prod(p.size()) for p in (student_net.parameters())])

    expert_track = buffer[expert_idx]
    expert_idx += 1
    if expert_idx == len(buffer):
        expert_idx = 0
        file_idx += 1
        if file_idx == len(expert_files):
            file_idx = 0
            random.shuffle(expert_files)
        log_and_print("loading file {}".format(expert_files[file_idx]))
        if args.max_files != 1:
            del buffer
            buffer = torch.load(expert_files[file_idx])
        if args.max_experts is not None:
            buffer = buffer[:args.max_experts]
        random.shuffle(buffer)   

    start_epoch = np.random.randint(0, args.max_start_epoch)
    starting_params = expert_track[start_epoch]
    target_params = expert_track[start_epoch + args.expert_epochs]

    starting_params = torch.cat([p.data.reshape(-1).to(args.device) for p in starting_params], 0)
    target_params = torch.cat([p.data.reshape(-1).to(args.device) for p in target_params], 0)
    
    student_params = torch.cat([p.data.reshape(-1).to(args.device) for p in starting_params], 0).requires_grad_(True)


    if args.distill_aug != "null":
        moco_ins = moco.SimplifiedMoCoDistill(
            net=student_net,
            ini_q_paras=student_params,
            sim_fn=criterion,
            T=args.cl_T_distill,
            )
    
        if args.distill_aug == "simplify":
            if args.syn_len == "learnable":
                temp_traj_len = mask_generator.get_traj_len()
                aug_trajs = [torch.tensor(traj_augment.rdp(padded_x_syn[i, :temp_traj_len[i], :].cpu().detach().numpy().tolist(), args.traj_simp_dist)) for i in range(args.syn_num)]
            elif args.syn_len == "fixed":
                temp_traj_len = torch.tensor([len(x) for x in x_syn])
                aug_trajs = [torch.tensor(traj_augment.rdp(x_syn[i].cpu().detach().numpy().tolist(), args.traj_simp_dist)) for i in range(args.syn_num)]
        
    for step in range(args.syn_steps):
        grad = None

        syn_minibatch_idx = torch.randperm(syn_num)[:args.use_syn_minibatch]
        y_syn_minibatch = y_syn[syn_minibatch_idx, :][:, syn_minibatch_idx]
        y_syn_minibatch = torch.exp(-alpha * y_syn_minibatch)

        if args.syn_len == "learnable":
            padded_x = padded_x_syn[syn_minibatch_idx, :, :]
            mask_x = mask_generator(syn_minibatch_idx)
        elif args.syn_len == "fixed":
            x_syn_minibatch = [x_syn[i] for i in syn_minibatch_idx]
            padded_x = pad_sequence(x_syn_minibatch, batch_first=True, padding_value=0).to(args.device)
            mask_x = padded_x[:, :, 0].ne(0)
        
        if args.distill_aug != "null":
            if args.distill_aug == "shift":
                padded_aug_x = traj_augment.shift(padded_x)
                aug_mask_x = padded_aug_x[:, :, 0].ne(0)
            elif args.distill_aug == "straight":  # 
                padded_aug_x = padded_x
                aug_mask_x = padded_aug_x[:, :, 0].ne(0)
            elif args.distill_aug == "simplify":
                aug_trajs_batch = [aug_trajs[i] for i in syn_minibatch_idx]
                padded_aug_x = pad_sequence(aug_trajs_batch, batch_first=True, padding_value=0).to(args.device).float()
                aug_mask_x = padded_aug_x[:, :, 0].ne(0)
            elif args.distill_aug == "mask": 
                if args.syn_len == "learnable":
                    temp_traj_len = mask_generator.get_traj_len(syn_minibatch_idx)
                    aug_trajs_batch = [traj_augment.mask(padded_x[i, :temp_traj_len[i], :].detach(), args.traj_mask_ratio) for i in range(padded_x.shape[0])]
                elif args.syn_len == "fixed":
                    aug_trajs_batch = [traj_augment.mask(x_syn_minibatch[i].detach(), args.traj_mask_ratio) for i in range(len(x_syn_minibatch))]
                padded_aug_x = pad_sequence(aug_trajs_batch, batch_first=True, padding_value=0).to(args.device).float()
                aug_mask_x = padded_aug_x[:, :, 0].ne(0)   
            elif args.distill_aug == "subset":
                if args.syn_len == "learnable":
                    temp_traj_len = mask_generator.get_traj_len(syn_minibatch_idx)
                    aug_trajs_batch = [traj_augment.subset(padded_x[i, :temp_traj_len[i], :].detach(), args.traj_subset_ratio) for i in range(padded_x.shape[0])]
                elif args.syn_len == "fixed":
                    aug_trajs_batch = [traj_augment.subset(x_syn_minibatch[i].detach(), args.traj_subset_ratio) for i in range(len(x_syn_minibatch))]
                padded_aug_x = pad_sequence(aug_trajs_batch, batch_first=True, padding_value=0)
                aug_mask_x = padded_aug_x[:, :, 0].ne(0)                   
                        
            padded_aug_x = padded_aug_x = ((padded_aug_x - mean_x.to(args.device)) / std_x.to(args.device)) * aug_mask_x.view(args.use_syn_minibatch, -1, 1)
            padded_x = ((padded_x - mean_x.to(args.device)) / std_x.to(args.device)) * mask_x.view(args.use_syn_minibatch, -1, 1)

            x_syn_minibatch_vec, nce_loss = moco_ins(padded_x, mask_x, padded_aug_x, aug_mask_x, student_params, args)
            selected_idx = torch.randint(0, args.use_syn_minibatch, (args.use_syn_minibatch,))
            mse_loss = criterion(x_syn_minibatch_vec, x_syn_minibatch_vec[selected_idx], y_syn_minibatch[torch.arange(0, len(syn_minibatch_idx)), selected_idx]) 

            grad = torch.autograd.grad(mse_loss + args.nce_factor * nce_loss, student_params, create_graph=True)[0]
            student_params = student_params - syn_lr * grad          
        else:
            padded_x = ((padded_x - mean_x.to(args.device)) / std_x.to(args.device)) * mask_x.view(args.use_syn_minibatch, -1, 1)
            if args.model in ["GRU", "LSTM"]:
                with torch.backends.cudnn.flags(enabled=False):
                    x_syn_minibatch_vec = student_net(padded_x, mask_x,  flat_param=student_params)
            else:
                x_syn_minibatch_vec = student_net(padded_x, mask_x,  flat_param=student_params)
            x_syn_minibatch_vec = nn.functional.normalize(x_syn_minibatch_vec, dim=1)
            selected_idx = torch.randint(0, args.use_syn_minibatch, (args.use_syn_minibatch,))
            mse_loss = criterion(x_syn_minibatch_vec, x_syn_minibatch_vec[selected_idx], y_syn_minibatch[torch.arange(0, len(syn_minibatch_idx)), selected_idx]) 
            grad = torch.autograd.grad(mse_loss, student_params, create_graph=True)[0]
            student_params = student_params - syn_lr * grad

    param_loss = torch.nn.functional.mse_loss(student_params, target_params, reduction="sum")
    param_dist = torch.nn.functional.mse_loss(starting_params, target_params, reduction="sum")

    param_loss /= num_params
    param_dist /= num_params    
    param_loss /= param_dist
    grand_loss = param_loss

    
    if args.syn_len == "learnable":
        optimizer_data.zero_grad()
        optimizer_lr.zero_grad()
        optimizer_len.zero_grad()
        grand_loss.backward()

        nn.utils.clip_grad_norm_(syn_lr, max_norm=0.5, norm_type=2)
        nn.utils.clip_grad_norm_(padded_x_syn, max_norm=5.0, norm_type=2)

        optimizer_data.step()
        optimizer_lr.step()
        optimizer_len.step()
    
    elif args.syn_len == "fixed":
        optimizer_data.zero_grad()
        optimizer_lr.zero_grad()
        grand_loss.backward()

        nn.utils.clip_grad_norm_(syn_lr, max_norm=0.5, norm_type=2)
        nn.utils.clip_grad_norm_(x_syn, max_norm=5.0, norm_type=2)

        optimizer_data.step()
        optimizer_lr.step()

    distill_end_time = time.time()
    distill_time_it = distill_end_time - distill_start_time
    distill_time.append(distill_time_it)

log_and_print(f"Final condensed dataset performance: iteration {it}: \nbest_acc:{best_acc}\ntraining_time:{best_acc_training_time}")
log_and_print(f"Performance per Iteration: {all_acc}")
log_and_print(f"Average time taken per round to update the dataset: {sum(distill_time)/len(distill_time)}")
