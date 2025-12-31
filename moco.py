# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# https://github.com/facebookresearch/moco

# Modified by: Yupu

import torch
import torch.nn as nn
import torch.nn.functional as F 


class MoCoBuffer(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """

    def __init__(
        self,
        base_encoder_q,
        base_encoder_k, 
        sim_fn,
        dim: int = 128,
        K: int = 65536,
        m: float = 0.999,
        T: float = 0.07,
    ) -> None:
        """
        dim: feature dimension (default: 128)
        K: queue size; number of negative keys (default: 65536)
        m: moco momentum of updating key encoder (default: 0.999)
        T: softmax temperature (default: 0.07)
        """
        super(MoCoBuffer, self).__init__()

        self.K = K
        self.m = m
        self.T = T
        
        self.sim_fn = sim_fn
        self.criterion = nn.CrossEntropyLoss()

        # create the encoders
        # num_classes is the output fc dimension
        self.encoder_q = base_encoder_q 
        self.encoder_k = base_encoder_k 

        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data.copy_(param_q.data)  # initialize
            param_k.requires_grad = False  # not update by gradient

        # create the queue
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        # gather keys before updating queue
        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        
        if ptr + batch_size <= self.K:
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            self.queue[:, ptr:self.K] = keys.T[:, 0:self.K - ptr]
            self.queue[:, 0:batch_size - self.K + ptr] = keys.T[:, self.K - ptr:]

        # replace the keys at ptr (dequeue and enqueue)
        ptr = (ptr + batch_size) % self.K  # move pointer

        self.queue_ptr[0] = ptr

    def forward(self, traj_q, mask_q, traj_k, mask_k):
        # compute query features
        embedding_q = self.encoder_q(traj_q, mask_q)  # queries: NxC
        q = nn.functional.normalize(embedding_q, dim=1)

        # compute key features
        with torch.no_grad():  # no gradient to keys
            self._momentum_update_key_encoder()  # update the key encoder

            k = self.encoder_k(traj_k, mask_k)  # keys: NxC
            k = nn.functional.normalize(k, dim=1)

        # compute logits
        # Einstein sum is more intuitive
        # positive logits: Nx1
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # l_pos = self.sim_fn.get_pred_sim(q, k).unsqueeze(-1)
        # negative logits: NxK
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])
        # l_neg = self.sim_fn.get_pred_sim(q.unsqueeze(1), self.queue.T.unsqueeze(0))

        # logits: Nx(1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)

        # apply temperature
        logits /= self.T

        # labels: positive key indicators
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)

        # dequeue and enqueue
        self._dequeue_and_enqueue(k)
        nce_loss = self.criterion(logits, labels)

        return q, nce_loss


class MoCoDistill(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """

    def __init__(
        self,
        net,
        ini_q_paras,
        sim_fn, 
        dim: int = 128,
        K: int = 65536,
        m: float = 0.999,
        T: float = 0.07,
    ) -> None:
        """
        dim: feature dimension (default: 128)
        K: queue size; number of negative keys (default: 65536)
        m: moco momentum of updating key encoder (default: 0.999)
        T: softmax temperature (default: 0.07)
        """
        super(MoCoDistill, self).__init__()

        self.K = K
        self.m = m
        self.T = T

        self.sim_fn = sim_fn
        self.criterion = nn.CrossEntropyLoss()

        # create the encoders
        self.net = net
        self.en_q_paras = ini_q_paras
        self.en_k_paras = ini_q_paras.detach().clone()
        self.en_k_paras.requires_grad = False

        # create the queue
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0).to(ini_q_paras.device)

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        self.en_k_paras.data = self.en_k_paras.data * self.m + self.en_q_paras * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        # gather keys before updating queue
        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        # assert self.K % batch_size == 0  # for simplicity
        
        if ptr + batch_size <= self.K:
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            self.queue[:, ptr:self.K] = keys.T[:, 0:self.K - ptr]
            self.queue[:, 0:batch_size - self.K + ptr] = keys.T[:, self.K - ptr:]

        # replace the keys at ptr (dequeue and enqueue)
        ptr = (ptr + batch_size) % self.K  # move pointer

        self.queue_ptr[0] = ptr

    def forward(self, traj_q, mask_q, traj_k, mask_k, en_q_paras, args):
        self.en_q_paras = en_q_paras
        # compute query features
        if args.model in ["GRU", "LSTM"]:
            with torch.backends.cudnn.flags(enabled=False):
                embedding_q = self.net(traj_q, mask_q,  flat_param=self.en_q_paras)
        else:
            embedding_q = self.net(traj_q, mask_q,  flat_param=self.en_q_paras)
        q = nn.functional.normalize(embedding_q, dim=1)  # queries: NxC

        # compute key features
        with torch.no_grad():  # no gradient to keys
            self._momentum_update_key_encoder()  # update the key encoder
            k = self.net(traj_k, mask_k,  flat_param=self.en_k_paras)
            k = nn.functional.normalize(k, dim=1)

        # compute logits
        # Einstein sum is more intuitive
        # positive logits: Nx1
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # l_pos = self.sim_fn.get_pred_sim(q, k).unsqueeze(-1)
        # negative logits: NxK
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])
        l_neg = self.sim_fn.get_pred_sim(q.unsqueeze(1), self.queue.T.unsqueeze(0))

        # logits: Nx(1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)

        # apply temperature
        logits /= self.T 

        # labels: positive key indicators
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)

        # dequeue and enqueue
        self._dequeue_and_enqueue(k)

        nce_loss = self.criterion(logits, labels)

        return q, nce_loss


class SimplifiedMoCoBuffer(nn.Module):
    def __init__(
        self,
        base_encoder,
        sim_fn,
        T: float = 0.1,
    ) -> None:
        super(SimplifiedMoCoBuffer, self).__init__()
        
        self.T = T
        self.sim_fn = sim_fn
        self.criterion = nn.CrossEntropyLoss()

        # create the encoders
        # num_classes is the output fc dimension
        self.encoder = base_encoder

    def forward(self, traj_q, mask_q, traj_k, mask_k):
        embedding_q = self.encoder(traj_q, mask_q)
        q = F.normalize(embedding_q, dim=1)

        with torch.no_grad():
            embedding_k = self.encoder(traj_k, mask_k)
            k = F.normalize(embedding_k, dim=1)

        batch_size = q.shape[0]
        
        # 正样本相似度
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # l_pos = self.sim_fn.get_pred_sim(q, k).unsqueeze(-1)
        
        l_neg = torch.einsum("nc,mc->nm", [q, k])
        # l_neg = self.sim_fn.get_pred_sim(q.unsqueeze(1), k.unsqueeze(0))
        mask = torch.eye(batch_size, device=q.device).bool()
        l_neg = l_neg.masked_fill(mask, -1e9)
        
        K_neg = min(50, batch_size - 1)
        l_neg, _ = torch.topk(l_neg, K_neg, dim=1, largest=True)
        
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)
        
        nce_loss = self.criterion(logits, labels)

        return q, nce_loss


class SimplifiedMoCoDistill(nn.Module):
    def __init__(
        self,
        net,
        ini_q_paras,
        sim_fn,
        T: float = 0.1,
    ) -> None:
        super(SimplifiedMoCoDistill, self).__init__()
        
        self.T = T
        self.sim_fn = sim_fn
        self.criterion = nn.CrossEntropyLoss()
        
        self.net = net
        self.en_q_paras = ini_q_paras

    def forward(self, traj_q, mask_q, traj_k, mask_k, en_q_paras, args):
        self.en_q_paras = en_q_paras

        if args.model in ["GRU", "LSTM"]:
            with torch.backends.cudnn.flags(enabled=False):
                embedding_q = self.net(traj_q, mask_q, flat_param=self.en_q_paras)
        else:
            embedding_q = self.net(traj_q, mask_q, flat_param=self.en_q_paras)
        q = F.normalize(embedding_q, dim=1)

        with torch.no_grad():
            k = self.net(traj_k, mask_k, flat_param=self.en_q_paras)
            k = F.normalize(k, dim=1)

        batch_size = q.shape[0]
        
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # l_pos = self.sim_fn.get_pred_sim(q, k).unsqueeze(-1)
        l_neg = torch.einsum("nc,mc->nm", [q, k])
        # l_neg = self.sim_fn.get_pred_sim(q.unsqueeze(1), k.unsqueeze(0))
        mask = torch.eye(batch_size, device=q.device).bool()
        l_neg = l_neg.masked_fill(mask, -1e9)
        
        K_neg = min(50, batch_size - 1)
        l_neg, _ = torch.topk(l_neg, K_neg, dim=1, largest=True)
        
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)
        
        nce_loss = self.criterion(logits, labels)

        return q, nce_loss


