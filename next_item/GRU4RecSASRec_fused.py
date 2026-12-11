import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


import gzip
import json
from collections import defaultdict
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

# 1) Build chronological user interaction sequences from Beauty raw logs.
# Group by user_id and sort by ascending timestamp.
raw_path = "../data/beauty/raw/beauty.jsonl.gz"
interactions_by_user = []

fuzzy_U = pickle.load(open("../data/beauty/handled/hdbscan_fuzzy_U.pkl", "rb"))


id_map = json.load(open("../data/beauty/handled/id_map.json", "r"))
item2id_map = id_map["item2id"]
user2id_map = id_map["user2id"]

with gzip.open(raw_path, "rt", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        user = user2id_map.get(obj.get("user_id"), '')
        item = item2id_map.get(obj.get("parent_asin"), '')
        ts = obj.get("timestamp", '')

        if user == '' or item == '' or ts == '':
            continue

        cluster_id = np.argmax(fuzzy_U[int(item)-1])
        interactions_by_user.append({"user_id": user, "item_id": str(item), "timestamp": int(ts), "cluster_id": int(cluster_id)})


# 1. Sample interaction records (timestamp, user_id, item_id, and precomputed cluster_id)
records_df = pd.DataFrame(interactions_by_user, columns=["user_id", "item_id", "timestamp", "cluster_id"])

PAD_IDX = 0
items = sorted(records_df["item_id"].unique().tolist())
item2idx = {item: i + 1 for i, item in enumerate(items)}
idx2item = {i + 1: item for i, item in enumerate(items)}
num_items = len(items)

# Map cluster IDs (e.g., 0..C-1 or -1 for noise) to 1..num_clusters (0 = PAD)
raw_clusters = sorted(records_df["cluster_id"].unique().tolist())
cluster2idx = {c: i + 1 for i, c in enumerate(raw_clusters)}
num_clusters = len(raw_clusters)


class ClusteredSeqDataset(Dataset):
    """Groups by user_id, sorts ascending for causal next-item training, and pairs item + cluster IDs."""

    def __init__(self, df: pd.DataFrame, max_len: int = 6):
        self.samples = []
        for _, grp in df.groupby("user_id", sort=False):
            grp_asc = grp.sort_values("timestamp", ascending=True).reset_index(drop=True)
            item_seq = [item2idx[i] for i in grp_asc["item_id"].tolist()]
            clust_seq = [cluster2idx[c] for c in grp_asc["cluster_id"].tolist()]
            if len(item_seq) < 2:
                continue

            x_items = item_seq[:-1][-max_len:]
            x_clust = clust_seq[:-1][-max_len:]
            y_items = item_seq[1:][-max_len:]

            pad_len = max_len - len(x_items)
            self.samples.append((
                torch.tensor([PAD_IDX] * pad_len + x_items, dtype=torch.long),
                torch.tensor([PAD_IDX] * pad_len + x_clust, dtype=torch.long),
                torch.tensor([PAD_IDX] * pad_len + y_items, dtype=torch.long),
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class ClusterAwareSeqRecommender(nn.Module):
    
    def __init__(
        self,
        num_items: int,
        num_clusters: int,
        max_len: int = 6,
        d_model: int = 32,
        num_heads: int = 2,
        num_blocks: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.max_len = max_len
        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=PAD_IDX)
        self.cluster_emb = nn.Embedding(num_clusters + 1, d_model, padding_idx=PAD_IDX)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.fuse_proj = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)

        self.encoder = nn.GRU(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True)

        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, num_items + 1)

    def forward(self, item_ids: torch.Tensor, cluster_ids: torch.Tensor) -> torch.Tensor:
        # item_ids, cluster_ids: [B, L]
        fused = torch.tanh(
            self.fuse_proj(torch.cat([self.item_emb(item_ids), self.cluster_emb(cluster_ids)], dim=-1))
        )

        out, _ = self.encoder(self.drop(fused))

        h = self.norm(out)
        return self.out_proj(self.drop(h))  # [B, L, num_items + 1]

    @torch.no_grad()
    def recommend_next(self, item_ids: torch.Tensor, cluster_ids: torch.Tensor, top_k: int = 5):
        self.eval()
        logits = self.forward(item_ids, cluster_ids)[:, -1, 1:]  # exclude PAD index 0 -> [B, num_items]
        probs = F.softmax(logits, dim=-1)
        k = min(top_k, probs.size(-1))
        top_probs, top_indices = torch.topk(probs, k=k, dim=-1)
        return top_probs, top_indices + 1  # map back to 1..num_items


def train(loader: DataLoader, epochs: int = 35, model_path: str = "./cluster_aware_seq_model.pkl"):
    torch.manual_seed(42)
    model = ClusterAwareSeqRecommender(
        num_items=num_items,
        num_clusters=num_clusters,
        max_len=6,
        d_model=32,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x_i, x_c, y_i in loader:
            opt.zero_grad()
            logits = model(x_i, x_c)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_i.view(-1), ignore_index=PAD_IDX)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
        if ep in (1, epochs):
            print(f"Epoch {ep:02d} | Loss: {loss_sum / len(loader):.4f}")

    # Save lightweight model artifact as pickle.
    artifact = {
        "state_dict": model.state_dict(),
        "num_items": num_items,
        "num_clusters": num_clusters,
        "max_len": model.max_len,
        "d_model": model.item_emb.embedding_dim,
        "item2idx": item2idx,
        "idx2item": idx2item,
        "cluster2idx": cluster2idx,
    }
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"Saved trained model artifact to: {model_path}")

    return model


def recommend(model: ClusterAwareSeqRecommender, sample_items, sample_clusters, top_k: int = 5):
    model.eval()
    with torch.no_grad():
        top_probs, top_item_idxs = model.recommend_next(
            sample_items.unsqueeze(0), sample_clusters.unsqueeze(0), top_k=top_k
        )
    recs = [(idx2item[idx.item()], round(p.item(), 3)) for idx, p in zip(top_item_idxs[0], top_probs[0])]
    print(f"Next-item Top-{top_k} recommendations (item_id, prob): {recs}\n")
    return recs


def load_model_from_pickle(model_path: str = "./cluster_aware_seq_model.pkl", map_location: str = "cpu"):
    with open(model_path, "rb") as f:
        artifact = pickle.load(f)

    model = ClusterAwareSeqRecommender(
        num_items=artifact["num_items"],
        num_clusters=artifact["num_clusters"],
        max_len=artifact.get("max_len", 6),
        d_model=artifact.get("d_model", 32),
    )
    state_dict = artifact["state_dict"]
    if map_location == "cpu":
        state_dict = {k: v.cpu() if torch.is_tensor(v) else v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()

    return model, artifact


if __name__ == "__main__":
    dataset = ClusteredSeqDataset(records_df, max_len=6)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    sample_x_i, sample_x_c, _ = dataset[0]
    trained_model = train(loader, epochs=35, model_path="./cluster_aware_seq_model.pkl")
    # recommend(trained_model, sample_x_i, sample_x_c, top_k=5)
    loaded_model, metadata = load_model_from_pickle("./cluster_aware_seq_model.pkl")
    recommend(loaded_model, sample_x_i, sample_x_c, top_k=5)