import torch
import torch.nn as nn

from models.BaseModel import BaseSeqModel


class GRU4Rec(BaseSeqModel):
    """GRU sequential backbone used by DualLLMGRU4Rec."""

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.loss_func = nn.BCEWithLogitsLoss()
        self.dropout = nn.Dropout(p=args.dropout_rate)
        self.backbone = nn.GRU(
            input_size=args.hidden_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            batch_first=True,
        )
        self._init_weights()

    def log2feats(self, log_seqs):
        seq_emb = self._get_embedding(log_seqs)
        id_emb = seq_emb[..., : self.backbone.input_size]
        llm_emb = seq_emb[..., self.backbone.input_size :]

        id_emb = self.dropout(id_emb)
        llm_emb = self.dropout(llm_emb)

        id_output, _ = self.backbone(id_emb)
        llm_output, _ = self.backbone(llm_emb)

        id_output *= (log_seqs != 0).unsqueeze(-1)
        llm_output *= (log_seqs != 0).unsqueeze(-1)
        return torch.cat([id_output, llm_output], dim=-1)

    def forward(self, seq, pos, neg, positions, **kwargs):
        log_feats = self.log2feats(seq)[:, -1, :]

        pos_embs = self._get_embedding(pos.unsqueeze(1))
        pos_embs = pos_embs[:, -1, :]
        neg_embs = self._get_embedding(neg)

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats.unsqueeze(1) * neg_embs).sum(dim=-1)

        pos_labels = torch.ones_like(pos_logits)
        neg_labels = torch.zeros_like(neg_logits)
        pos_mask = pos != 0
        pos_loss = self.loss_func(pos_logits[pos_mask], pos_labels[pos_mask])
        neg_loss = self.loss_func(neg_logits[pos_mask], neg_labels[pos_mask])
        return pos_loss + neg_loss

    def predict(self, seq, item_indices, **kwargs):
        final_feat = self.log2feats(seq)[:, -1, :]
        item_embs = self._get_embedding(item_indices)
        return (item_embs * final_feat.unsqueeze(1)).sum(dim=-1)

    def get_user_emb(self, seq, **kwargs):
        return self.log2feats(seq)[:, -1, :]
