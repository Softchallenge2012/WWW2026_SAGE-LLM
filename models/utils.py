import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path 
import pickle
import math  # Added: for sqrt function
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

# supports fuzzy-density constraint loss
class ClusterHandler(nn.Module):
    def __init__(self, dataset, hidden_size, device, use_fuzzy=True, fuzzy_m=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.device = device
        self.dataset = dataset
        self.use_fuzzy = use_fuzzy 

        # Only initialize fuzzy constraint (must load fuzzy files)
        self._load_fuzzy_constraint_files()
        # self.fuzzy_m = 1.8  # Fuzzy exponent
        self.fuzzy_m = fuzzy_m if fuzzy_m is not None else 2

    def _load_fuzzy_constraint_files(self):
        """Load core files for fuzzy constraints (hdbscan_fuzzy_U.pkl, hdbscan_cluster_centers.pkl)"""
        data_dir = Path(f'data/{self.dataset}/handled/')
        
        # Load fuzzy membership vectors
        fuzzy_U_path = data_dir / "hdbscan_fuzzy_U.pkl"
        if not fuzzy_U_path.exists():
            raise FileNotFoundError(f"Fuzzy membership file not found: {fuzzy_U_path}")
        with open(fuzzy_U_path, 'rb') as f:
            self.fuzzy_U = torch.tensor(pickle.load(f), dtype=torch.float32, device=self.device)
        
        # Load weighted cluster centers
        cluster_centers_path = data_dir / "hdbscan_cluster_centers.pkl"
        if not cluster_centers_path.exists():
            raise FileNotFoundError(f"Weighted cluster centers file not found: {cluster_centers_path}")
        with open(cluster_centers_path, 'rb') as f:
            self.hdbscan_cluster_centers = torch.tensor(pickle.load(f), dtype=torch.float32, device=self.device)
        
        self.num_fuzzy_clusters = self.hdbscan_cluster_centers.shape[0]
        print(f"[Fuzzy Init] Successfully loaded fuzzy files: num_items={self.fuzzy_U.shape[0]}, num_clusters={self.num_fuzzy_clusters}")

    def calculate_cluster_loss(self, item_ids, item_embeddings):
        """Compute only fuzzy-density constraint loss"""
        if item_ids.numel() == 0:
            return torch.tensor(0.0, device=self.device)
        
        #print(f"[Fuzzy Loss] Processing num_items={item_ids.numel()} | num_clusters={self.num_fuzzy_clusters}")
        return self._calculate_item_loss(item_ids, item_embeddings)

    def _calculate_item_loss(self, item_ids, item_embeddings):
        """Core fuzzy loss computation (dynamic prototypes + MSE)"""
        # Filter invalid item IDs (avoid exceeding fuzzy membership vector range)
        valid_mask = item_ids < self.fuzzy_U.shape[0]
        valid_ids = item_ids[valid_mask]
        valid_emb = item_embeddings[valid_mask]
        
        if valid_ids.numel() == 0:
            return torch.tensor(0.0, device=self.device)
        
        # Compute dynamic fuzzy prototypes
        batch_fuzzy_U = self.fuzzy_U[valid_ids]
        fuzzy_weights = batch_fuzzy_U ** self.fuzzy_m
        prototypes = torch.matmul(
            fuzzy_weights.unsqueeze(1),
            self.hdbscan_cluster_centers.unsqueeze(0)
        ).squeeze(1)
        
        # MSE loss
        item_loss = F.mse_loss(valid_emb, prototypes)
        #print(f"[Fuzzy Loss] Current batch loss={fuzzy_loss.item():.6f}")
        return item_loss

# ---------------------- Original classes below (no changes required) ----------------------
class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)  # Restore shape: (N, Length, C)
        outputs += inputs
        return outputs



class Contrastive_Loss2(nn.Module):
    def __init__(self, tau=1) -> None:
        super().__init__()
        self.temperature = tau

    def forward(self, X, Y):
        logits = (X @ Y.T) / self.temperature
        X_similarity = Y @ Y.T
        Y_similarity = X @ X.T
        targets = F.softmax((X_similarity + Y_similarity) / 2 * self.temperature, dim=-1)
        X_loss = self.cross_entropy(logits, targets, reduction='none')
        Y_loss = self.cross_entropy(logits.T, targets.T, reduction='none')
        loss = (Y_loss + X_loss) / 2.0
        return loss.mean()

    def cross_entropy(self, preds, targets, reduction='none'):
        log_softmax = nn.LogSoftmax(dim=-1)
        loss = (-targets * log_softmax(preds)).sum(1)
        if reduction == "none":
            return loss
        elif reduction == "mean":
            return loss.mean()


class CalculateAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask):
        attention = torch.matmul(Q, torch.transpose(K, -1, -2))
        attention = attention.masked_fill_(mask, -1e9)
        attention = torch.softmax(attention / math.sqrt(Q.size(-1)), dim=-1)
        attention = torch.matmul(attention, V)
        return attention


class Multi_CrossAttention(nn.Module):
    def __init__(self, hidden_size, all_head_size, head_num):
        super().__init__()
        self.hidden_size = hidden_size
        self.all_head_size = all_head_size
        self.num_heads = head_num
        self.h_size = all_head_size // head_num
        assert all_head_size % head_num == 0

        self.linear_q = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_k = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_v = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_output = nn.Linear(all_head_size, hidden_size)
        self.norm = math.sqrt(all_head_size)

    def forward(self, x, y, log_seqs):
        batch_size = x.size(0)
        # Q/K/V
        q_s = self.linear_q(x).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)
        k_s = self.linear_k(y).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)
        v_s = self.linear_v(y).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)

        # generate mask（filter PAD=0）
        attention_mask = (log_seqs == 0).unsqueeze(1).repeat(1, log_seqs.size(1), 1).unsqueeze(1)
        # Caculate cross attention
        attention = CalculateAttention()(q_s, k_s, v_s, attention_mask)
        # multiple head cancat and output
        attention = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.h_size)
        output = self.linear_output(attention)
        return output