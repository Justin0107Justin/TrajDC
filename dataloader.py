from torch.utils.data import Dataset, DataLoader
import torch 
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import traj_augment 

class TransformerDataset(Dataset):
    def __init__(self, trajs, data_range, mode="train"):
        super(TransformerDataset, self).__init__()
        if data_range is None:
            raise ValueError("Data Range is None!")
        self.mean_lon = data_range["mean_lon"] 
        self.mean_lat = data_range["mean_lat"]
        self.std_lon = data_range["std_lon"]
        self.std_lat = data_range["std_lat"] 
        print(f"[Data Preparation] Creating Transformer Dataset for {mode} ...")

        # trajectories
        if mode != "syn_train":
            self.trajs = [torch.tensor(trajs[i]) for i in range(len(trajs))]
        else:
            self.trajs = trajs
        
        self.IDs = torch.arange(0, len(trajs)).int()  # list of data IDs, but also mapping between integer index and ID
        
        print(f"[Data Preparation] Totally {len(self.trajs)} samples prepared in Transformer Dataset.")

    def __len__(self):
        return len(self.IDs)
     
    def __getitem__(self, idx):
        return self.trajs[idx], idx  
    
    def get_items(self, indices):
        return [self.__getitem__(i)[0] for i in indices]
    
    def get_padded_mask(self, padded_trajs):
        return padded_trajs[:, :, 0].ne(0)
    
    def get_normalized_padded_traj(self, padded_trajs, padding_masks):
        padded_trajs[:, :, 0] = ((padded_trajs[:, :, 0] - self.mean_lon) / self.std_lon) * padding_masks
        padded_trajs[:, :, 1] = ((padded_trajs[:, :, 1] - self.mean_lat) / self.std_lat) * padding_masks
        return padded_trajs
    

class TransformerDataLoader():
    
    def __init__(self, dataset: tuple, data_range=None, batch_size=20, mode="train", alpha=16, aug=False, args=None):
        trajs, dis_matrix = dataset 
        self.dis_matrix = dis_matrix
        self.dataset = TransformerDataset(trajs, data_range=data_range, mode=mode)
        self.batch_size = batch_size
        self.mode = mode
        self.alpha = alpha
        self.aug = aug
        print(f"[Data Preparation] Creating Transformer DataLoader for {mode} ...")
        print(f"[Data Preparation] Transformer DataLoader: {len(trajs)} samples")
        self.dataloader = self.create_dataloader() 
        print(f"[Data Preparation] Transformer DataLoader using alpha={self.alpha} to normalize the distance matrix")
        print(f"[Data Preparation] Transformer DataLoader, shape of distance matrix: {self.dis_matrix.shape}")
        print("-"*100)
        self.similarity = torch.exp(-self.alpha*self.dis_matrix)
        if self.aug == "simplify":
            self.aug_simplify_trajs = [torch.tensor(traj_augment.rdp(trajs[i], args.traj_simp_dist)) for i in range(len(trajs))]
        elif self.aug == "mask":
            self.traj_mask_ratio = args.traj_mask_ratio
        elif self.aug == "subset":
            self.traj_subset_ratio = args.traj_subset_ratio

    def get_dataloader(self):  
        return self.dataloader
    
    def get_dis_matrix(self):
        return self.dis_matrix    

    def my_train_collate_fn(self, data):
        trajs, indices = zip(*data)
        padded_trajs = pad_sequence(trajs, batch_first=True, padding_value=0)
        if self.aug == "null":
            return padded_trajs, torch.tensor(indices)
        elif self.aug == "straight":
            padded_aug_traj = padded_trajs.clone() 
        elif self.aug == "shift":
            padded_aug_traj = traj_augment.shift(padded_trajs)
        elif self.aug == "simplify":
            aug_trajs_batch = [self.aug_simplify_trajs[i] for i in indices]
            padded_aug_traj = pad_sequence(aug_trajs_batch, batch_first=True, padding_value=0).float()
        elif self.aug == "mask":
            aug_trajs_batch = [traj_augment.mask(trajs[i], self.traj_mask_ratio) for i in range(len(trajs))]
            padded_aug_traj = pad_sequence(aug_trajs_batch, batch_first=True, padding_value=0).float()
        elif self.aug == "subset":
            aug_trajs_batch = [traj_augment.subset(trajs[i], self.traj_subset_ratio) for i in range(len(trajs))]
            padded_aug_traj = pad_sequence(aug_trajs_batch, batch_first=True, padding_value=0).float()
        return padded_trajs, torch.tensor(indices), padded_aug_traj

    def my_test_collate_fn(self, data):
        trajs, indices = zip(*data)
        padded_trajs = pad_sequence(trajs, batch_first=True, padding_value=0)
        return padded_trajs, torch.tensor(indices)
        
    def create_dataloader(self) -> DataLoader:
        """
        given trajectory dataset and batch_size, return the corresponding DataLoader 
        """        
        if self.mode == "train":
            dataloader = DataLoader(dataset=self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=1, 
                                   pin_memory=True, collate_fn=self.my_train_collate_fn)
        elif self.mode == "syn_train":
            dataloader = DataLoader(dataset=self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=0, 
                                   pin_memory=False, collate_fn=self.my_train_collate_fn)
        elif self.mode == "test":
            dataloader = DataLoader(dataset=self.dataset, batch_size=self.batch_size, shuffle=False, num_workers=1, 
                                   pin_memory=True, collate_fn=self.my_test_collate_fn)
        elif self.mode == "syn_test":
            dataloader = DataLoader(dataset=self.dataset, batch_size=self.batch_size, shuffle=False, num_workers=0, 
                                   pin_memory=False, collate_fn=self.my_test_collate_fn)
        print(f"[Data Preparation] Transformer DataLoader: batch size {self.batch_size}")
        return dataloader