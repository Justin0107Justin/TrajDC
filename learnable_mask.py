
import torch
import torch.nn as nn
import torch.nn.functional as F 


class ExpectedNormMaskSTE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, len_logits, mask_size, max_len, norm_factor):
        assert norm_factor != 0
        len_probs = F.softmax(len_logits, dim=-1)
        expected_len = torch.sum(len_probs * torch.arange(1, max_len+1, device=len_probs.device).float(), 
                               dim=-1, keepdim=False)
        len_hard = torch.round(expected_len).clamp(1, max_len).int()
        
        hard_mask = torch.zeros(mask_size, max_len, device=len_probs.device)
        for i in range(mask_size):
            hard_mask[i, :len_hard[i]] = 1.0
        
        len_logits_l2_norm = torch.linalg.norm(len_logits, dim=-1, ord=2, keepdim=True)  # shape:[mask_size, 1] 
        ctx.save_for_backward(len_probs, len_logits_l2_norm)

        ctx.mask_size = mask_size
        ctx.max_len = max_len
        ctx.norm_factor = norm_factor

        return hard_mask
    
    @staticmethod
    def backward(ctx, grad_output):
        mask_size = ctx.mask_size
        max_len = ctx.max_len
        norm_factor = ctx.norm_factor

        len_logits, len_logits_l2_norm = ctx.saved_tensors
        regular_term = (norm_factor / mask_size) * (len_logits / (len_logits_l2_norm + 1e-8))
        return regular_term, None, None, None

        
class ExpectedLenLocalMaskSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, len_logits, mask_size, max_len, norm_factor):
        len_probs = F.softmax(len_logits, dim=-1)
        expected_len = torch.sum(len_probs * torch.arange(1, max_len+1, device=len_probs.device).float(), 
                               dim=-1, keepdim=False)
        len_hard = torch.round(expected_len).clamp(1, max_len).int()
        
        hard_mask = torch.zeros(mask_size, max_len, device=len_probs.device)
        for i in range(mask_size):
            hard_mask[i, :len_hard[i]] = 1.0

        if norm_factor != 0:
            len_logits_l2_norm = torch.linalg.norm(len_logits, dim=-1, ord=2, keepdim=True)  # shape:[mask_size, 1] 
            ctx.save_for_backward(len_probs, len_logits_l2_norm)
        else:
            ctx.save_for_backward(len_probs)
        ctx.mask_size = mask_size
        ctx.max_len = max_len
        ctx.norm_factor = norm_factor

        return hard_mask
    
    @staticmethod
    def backward(ctx, grad_output):
        mask_size = ctx.mask_size
        max_len = ctx.max_len
        norm_factor = ctx.norm_factor
        if norm_factor != 0:
            len_logits, len_logits_l2_norm = ctx.saved_tensors
        else: 
            len_logits = ctx.saved_tensors[0]

        position_weights = torch.arange(1, max_len+1, device=len_logits.device).float().unsqueeze(0)

        grad_len_logits = grad_output * position_weights

        if norm_factor != 0:
            regular_term = (norm_factor / mask_size) * (len_logits / (len_logits_l2_norm + 1e-8))
            return grad_len_logits + regular_term, None, None, None
        else:
            return grad_len_logits, None, None, None


class ExpectedLenGlobalMaskSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, len_logits, mask_size, max_len, norm_factor):
        len_probs = F.softmax(len_logits, dim=-1)
        expected_len = torch.sum(len_probs * torch.arange(1, max_len+1, device=len_probs.device).float(), 
                               dim=-1, keepdim=False)
        len_hard = torch.round(expected_len).clamp(1, max_len).int()
        
        hard_mask = torch.zeros(mask_size, max_len, device=len_probs.device)
        for i in range(mask_size):
            hard_mask[i, :len_hard[i]] = 1.0

        if norm_factor != 0:
            len_logits_l2_norm = torch.linalg.norm(len_logits, dim=-1, ord=2, keepdim=True)  # shape:[mask_size, 1] 
            ctx.save_for_backward(len_probs, len_logits_l2_norm)
        else:
            ctx.save_for_backward(len_probs)
        ctx.mask_size = mask_size
        ctx.max_len = max_len
        ctx.norm_factor = norm_factor
        
        return hard_mask
    
    @staticmethod
    def backward(ctx, grad_output):
        mask_size = ctx.mask_size
        max_len = ctx.max_len
        norm_factor = ctx.norm_factor
        if norm_factor != 0:
            len_logits, len_logits_l2_norm = ctx.saved_tensors
        else: 
            len_logits = ctx.saved_tensors[0]

        grad_sum_per_sample = torch.sum(grad_output, dim=1, keepdim=True)  # [mask_size]
        position_weights = torch.arange(1, max_len+1, device=len_logits.device).float().unsqueeze(0)
        grad_len_logits = grad_sum_per_sample * position_weights

        if norm_factor != 0:
            regular_term = (norm_factor / mask_size) * (len_logits / (len_logits_l2_norm + 1e-8))
            return grad_len_logits + regular_term, None, None, None
        else:
            return grad_len_logits, None, None, None

class ExpectedLenGlobalLocalMaskSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, len_logits, mask_size, max_len, norm_factor):
        len_probs = F.softmax(len_logits, dim=-1)
        expected_len = torch.sum(len_probs * torch.arange(1, max_len+1, device=len_probs.device).float(), 
                               dim=-1, keepdim=False)
        len_hard = torch.round(expected_len).clamp(1, max_len).int()
        
        hard_mask = torch.zeros(mask_size, max_len, device=len_probs.device)
        for i in range(mask_size):
            hard_mask[i, :len_hard[i]] = 1.0

        if norm_factor != 0:
            len_logits_l2_norm = torch.linalg.norm(len_logits, dim=-1, ord=2, keepdim=True)  # shape:[mask_size, 1] 
            ctx.save_for_backward(len_probs, len_logits_l2_norm)
        else:
            ctx.save_for_backward(len_probs)
        ctx.mask_size = mask_size
        ctx.max_len = max_len
        ctx.norm_factor = norm_factor
        
        return hard_mask
    
    @staticmethod
    def backward(ctx, grad_output):
        mask_size = ctx.mask_size
        max_len = ctx.max_len
        norm_factor = ctx.norm_factor
        if norm_factor != 0:
            len_logits, len_logits_l2_norm = ctx.saved_tensors
        else: 
            len_logits = ctx.saved_tensors[0]
        grad_sum_per_sample = torch.sum(grad_output, dim=1, keepdim=True)  # [mask_size, 1]
        grad_sum_per_sample = grad_output + grad_sum_per_sample
        
        position_weights = torch.arange(1, max_len+1, device=len_logits.device).float().unsqueeze(0)
        
        grad_len_logits = grad_sum_per_sample * position_weights

        if norm_factor != 0:
            regular_term = (norm_factor / mask_size) * (len_logits / (len_logits_l2_norm + 1e-8))
            return grad_len_logits + regular_term, None, None, None
        else:
            return grad_len_logits, None, None, None

class AutogradSTEMaskGenerator(nn.Module):
    def __init__(self, traj_ini_len, mask_size=2, max_len=5, ste="cpf", para_ini={"method": "dis_laplace", "scale": 1.0}, norm_factor=None):
        super().__init__()
        self.max_len = max_len
        self.mask_size = mask_size
        self.ste = ste
        self.norm_factor = norm_factor
        self.len_logits = nn.Parameter(self._laplace_init(traj_ini_len, concentration=1 / para_ini["scale"]))


    def forward(self, mask_idx=None):
        if mask_idx == None:
            len_logits = self.len_logits
            mask_size = self.mask_size
        else:
            len_logits = self.len_logits[mask_idx, :]
            mask_size = len(mask_idx)
        

        if self.ste == "E_len_local":
            return ExpectedLenLocalMaskSTE.apply(len_logits, mask_size, self.max_len, self.norm_factor)
        elif self.ste == "E_len_global":
            return ExpectedLenGlobalMaskSTE.apply(len_logits, mask_size, self.max_len, self.norm_factor)
        elif self.ste == "E_len_loc_glo":
            return ExpectedLenGlobalLocalMaskSTE.apply(len_logits, mask_size, self.max_len, self.norm_factor)
        elif self.ste == "E_len_norm":
            return ExpectedNormMaskSTE.apply(len_logits, mask_size, self.max_len, self.norm_factor)

    def _laplace_init(self, initial_lengths, concentration=5.0): 
        len_logits = torch.zeros(self.mask_size, self.max_len)
        
        for i, target_len in enumerate(initial_lengths):
            positions = torch.arange(1, self.max_len + 1, dtype=torch.float32)
            distances = torch.abs(positions - target_len) / self.max_len 
            len_logits[i] = -concentration * distances
        
        return len_logits
    
    def get_traj_len(self, mask_idx=None):
        if mask_idx == None:
            len_logits = self.len_logits
        else:
            len_logits = self.len_logits[mask_idx, :]

        with torch.no_grad():
            len_probs = F.softmax(len_logits, dim=-1)
            expected_len = torch.sum(len_probs * torch.arange(1, self.max_len+1, device=len_probs.device).float(), dim=-1, keepdim=False)
            return torch.round(expected_len).clamp(1, self.max_len).int()
    
    def get_expected_len(self):
        with torch.no_grad():
            len_probs = F.softmax(self.len_logits, dim=-1)
            return torch.sum(len_probs * torch.arange(1, self.max_len+1, device=len_probs.device).float(), dim=-1, keepdim=False)



