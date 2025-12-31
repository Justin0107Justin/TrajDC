import os
import yaml
import time
import datetime
import torch
import moco
import logging

from parameter_setting import parse_args
from utils.tools import set_seed, get_buffer_dir
from dataloader import TransformerDataLoader  
from loss import SimpleMSELoss

from train_test import train_one_epoch, test
from utils.tools import log_ini, log_and_print, data_prepare
from models.model import get_model


args = parse_args()
with open(args.config_path) as f:
    config = yaml.safe_load(f)

save_dir = get_buffer_dir(args, config, cur_time=False)

if not os.path.exists(save_dir):
    os.makedirs(save_dir)
yaml.dump(dict(vars(args)), open(os.path.join(save_dir, 'config.yaml'), 'w'))

log_ini(save_dir)
set_seed(args.seed)
args.device = torch.device("cuda:" + str(args.gpu_id) if torch.cuda.is_available() else "cpu")
# args.device = torch.device("cpu")

train_dataset, eval_dataset, test_dataset, alpha, data_range = data_prepare(args.dataset, args.target_measure, config["datasets"])

train_dataloader = TransformerDataLoader(dataset=train_dataset, data_range= data_range, batch_size=args.batch_size, mode="train", alpha=alpha, aug=args.track_aug, args=args)
eval_dataloader = TransformerDataLoader(dataset=eval_dataset, data_range= data_range, batch_size=args.batch_size, mode="test", alpha=alpha, aug=args.track_aug, args=args)
test_dataloader = TransformerDataLoader(dataset=test_dataset, data_range= data_range, batch_size=args.batch_size, mode="test", alpha=alpha, aug=args.track_aug, args=args)    

# loss 
criterion = SimpleMSELoss(emb_sim_metric=args.emb_sim_metric).to(args.device)
metric_num = 6

tracks = []
e2e_training_time = []
training_time = []
eval_time = []
test_topk_acc = []
for it in range(args.num_experts):
    log_and_print("======================")
    log_and_print("Track ID : {}".format(it))    

    start_time = time.time()

    teacher_net = get_model(args, config)

    teacher_optim = torch.optim.SGD(teacher_net.parameters(), lr=config["model"][args.model]["lr_teacher"], momentum=args.mom, weight_decay=args.l2)
    teacher_optim.zero_grad()

    if args.track_aug != "null":
        moco_ins = moco.MoCoBuffer(
            base_encoder_q=teacher_net,
            base_encoder_k=get_model(args, config),
            dim=args.hidden_dim,
            sim_fn=criterion,
            K=args.cl_K,
            m=0.999,
            T=args.cl_T,
            ).to(args.device)
    else:
        moco_ins = None

    timestamps = []
    timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])
    
    best_eval_topk_acc_per_track = -torch.ones(metric_num)  # top1, top5, top10, top20, top50, R10@50
    training_time_per_track = 0 
    eval_time_per_track = 0 
    for e in range(args.train_epochs): 
        avg_batch_loss, epoch_training_time = train_one_epoch(teacher_net, train_dataloader, teacher_optim, criterion, args.device, args.track_aug, moco_ins, args.nce_factor)
        log_and_print("Train:\tEpoch: {}\tTrain average batch loss: {:.6f}\tEpoch time: {}".format(e, avg_batch_loss, epoch_training_time))
        training_time_per_track += epoch_training_time

        eval_topk_acc, epoch_eval_time = test(teacher_net, eval_dataloader, args)
        log_and_print("Eval:\tEpoch: {}\t{}@Top-k Acc:{}\tEval time:{}".format(e, args.target_measure.upper(), eval_topk_acc, epoch_eval_time))
        eval_time_per_track += epoch_eval_time 

        cur_eval_topk_acc = torch.tensor(list(eval_topk_acc.values()))
        if (cur_eval_topk_acc > best_eval_topk_acc_per_track).sum() > (metric_num / 2): 
            log_and_print(f"[Epoch {e}] Best Eval Score Updated, Test Model on Test Dataset...")
            best_eval_topk_acc_per_track = cur_eval_topk_acc

            test_topk_acc_per_track, test_time = test(teacher_net, test_dataloader, args)
            log_and_print("Test:\tEpoch: {}\t{}@Top-k Acc:{}\tTest time:{}\n".format(e, args.target_measure.upper(), test_topk_acc_per_track, test_time))
        
        timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])

    end_time = time.time()

    training_time.append(training_time_per_track)
    eval_time.append(eval_time_per_track)
    e2e_training_time.append(end_time - start_time)
    test_topk_acc.append(torch.tensor(list(test_topk_acc_per_track.values())))
    tracks.append(timestamps)

    if(len(tracks) == args.save_interval):
        n = 0
        while(os.path.exists(os.path.join(save_dir, "replay_buffer_{}.pt".format(n)))):
            n += 1
        log_and_print("Saving {}".format(os.path.join(save_dir, "replay_buffer_{}.pt".format(n))))
        torch.save(tracks, os.path.join(save_dir, "replay_buffer_{}.pt".format(n)))
        tracks = []

test_topk_acc_tensor = torch.stack(test_topk_acc)

log_and_print(f"avg test topk acc: {test_topk_acc_tensor.mean(0)}")
log_and_print(f"avg training time: {sum(training_time) / len(training_time)}")
log_and_print(f"avg eval time: {sum(eval_time) / len(eval_time)}")
log_and_print(f"avg end-to-end time: {sum(e2e_training_time) / len(e2e_training_time)}")

torch.save({
    'test_topk_acc': test_topk_acc_tensor,
    'training_time': training_time,
    'eval_time': eval_time,
    'end_to_end_training_time': e2e_training_time
}, os.path.join(save_dir, 'metrics.pt'))

