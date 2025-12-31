import time
import torch
from utils.top_k import top_k
import torch.nn as nn


def train_one_epoch(model, train_dataloader, optimizer, criterion, device, aug="null", moco_ins=None, nce_factor=0.01):
    dataloader = train_dataloader.get_dataloader()
    similarity = train_dataloader.similarity.to(device)
    start_time = time.time()
    model.train() 
    epoch_loss = 0
    for idx, batch in enumerate(dataloader):
        if aug == "null":
            padded_trajs, batch_idx = batch[0].to(device), batch[1].to(device)
        else:
            padded_trajs, batch_idx, padded_aug_trajs = batch[0].to(device), batch[1].to(device), batch[2].to(device)

        # anchor trajs
        trajs_mask = train_dataloader.dataset.get_padded_mask(padded_trajs)
        padded_trajs = train_dataloader.dataset.get_normalized_padded_traj(padded_trajs, trajs_mask)
        if aug != "null":
            aug_trajs_mask = train_dataloader.dataset.get_padded_mask(padded_aug_trajs)
            padded_aug_trajs = train_dataloader.dataset.get_normalized_padded_traj(padded_aug_trajs, aug_trajs_mask)

        shuffled_batch_idx = torch.randperm(padded_trajs.shape[0])
        shuffled_idx = batch_idx[shuffled_batch_idx]

        # similarity
        batch_sim = similarity[batch_idx, shuffled_idx] 

        # forward
        if aug != "null":
            traj_vecs, nce_loss = moco_ins(padded_trajs, trajs_mask, padded_aug_trajs, aug_trajs_mask)
            mse_loss = criterion(traj_vecs, traj_vecs[shuffled_batch_idx], batch_sim)
            loss = mse_loss + nce_factor * nce_loss
        else:
            traj_vecs = model.forward(padded_trajs, trajs_mask)
            traj_vecs = nn.functional.normalize(traj_vecs, dim=1)
            loss = criterion(traj_vecs, traj_vecs[shuffled_batch_idx], batch_sim)
        
        # backward
        epoch_loss += loss.item()  # total loss of this epoch  

        #################### Gradient descent and backpropagation  ####################
        optimizer.zero_grad()
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)  # Prevent gradient explosion.
        optimizer.step()
    end_time = time.time()  
    return epoch_loss / (idx + 1), end_time - start_time


def test(model, test_dataloader, args):
    dataloader = test_dataloader.get_dataloader()
    dis_matrix = test_dataloader.get_dis_matrix()
    start_time = time.time()
    # 1. Obtain trajectory representation vector
    model.eval()    
    emds = torch.zeros(len(dataloader.dataset), args.hidden_dim).to(args.device) # batch_size * hidden_dim
    with torch.no_grad():
        for batch in dataloader:
            trajs, IDs = batch
            trajs = trajs.to(args.device)  # [batch_size, max_seq_len, 2]
            IDs = IDs.to(args.device)  # [batch_size]

            padding_masks = test_dataloader.dataset.get_padded_mask(trajs)  # get mask
            trajs = test_dataloader.dataset.get_normalized_padded_traj(trajs, padding_masks)  # normalize
            traj_vecs = model.forward(trajs, padding_masks)
            traj_vecs = nn.functional.normalize(traj_vecs, dim=1)
            emds[IDs] = traj_vecs
        # 2. calculate top-k acc
    topk_acc = top_k(emds.cpu(), dis_matrix, metric=args.emb_sim_metric)  
    end_time = time.time() 
    return topk_acc, end_time - start_time



