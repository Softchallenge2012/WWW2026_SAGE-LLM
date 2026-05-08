# here put the import lib
import torch
import torch.nn as nn
from models.DualLLMSRS import DualLLMSASRec, DualLLMGRU4Rec, DualLLMBert4Rec
from models.utils import Contrastive_Loss2, ClusterHandler  # slim ClusterHandler


class LLMESR_SASRec(DualLLMSASRec):

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.alpha = args.alpha
        self.user_sim_func = args.user_sim_func
        self.item_reg = args.item_reg
        self.gamma = args.gamma  # Fuzzy constraint strength

        # Initialize ClusterHandler (keep only fuzzy logic)
        self.cluster_handler = ClusterHandler(
            dataset=args.dataset,
            hidden_size=args.hidden_size,
            device=device,
            fuzzy_m=args.fuzzy_m 
        )

        if self.user_sim_func == "cl":
            self.align = Contrastive_Loss2()
        elif self.user_sim_func == "kd":
            self.align = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported user similarity function: {self.user_sim_func}")

        self.projector1 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)
        self.projector2 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)

        if self.item_reg:
            self.beta = args.beta
            self.reg = Contrastive_Loss2()

        self._init_weights()


    def forward(self, 
                seq, 
                pos, 
                neg, 
                positions,
                **kwargs):
        
        loss = super().forward(seq, pos, neg, positions,** kwargs)  # basic loss
        
        # caculate user alignment loss
        log_feats = self.log2feats(seq, positions)[:, -1, :]
        sim_seq, sim_positions = kwargs["sim_seq"].view(-1, seq.shape[1]), kwargs["sim_positions"].view(-1, seq.shape[1])
        sim_num = kwargs["sim_seq"].shape[1]
        sim_log_feats = self.log2feats(sim_seq, sim_positions)[:, -1, :]    # (bs*sim_num, hidden_size)
        sim_log_feats = sim_log_feats.detach().view(seq.shape[0], sim_num, -1)  # (bs, sim_num, hidden_size)
        sim_log_feats = torch.mean(sim_log_feats, dim=1)

        # Calculate alignment loss based on similarity function
        if self.user_sim_func == "cl":
            align_loss = self.align(log_feats, sim_log_feats)
        elif self.user_sim_func == "kd":
            align_loss = self.align(log_feats, sim_log_feats)

        # item regularization loss (if enabled)
        if self.item_reg:
            unfold_item_id = torch.masked_select(seq, seq>0)
            llm_item_emb = self.adapter(self.llm_item_emb(unfold_item_id))
            id_item_emb = self.id_item_emb(unfold_item_id)
            reg_loss = self.reg(llm_item_emb, id_item_emb)
            loss += self.beta * reg_loss

        # calculate cluster loss
        item_ids = seq[seq > 0]  # Filter valid item IDs
        item_embeddings = self.id_item_emb(item_ids)  # get item embeddings
        cluster_loss = self.cluster_handler.calculate_cluster_loss(item_ids, item_embeddings)
        loss += self.gamma * cluster_loss

        # consolidate all losses
        loss += self.alpha * align_loss

        return loss


class LLMESR_GRU4Rec(DualLLMGRU4Rec):

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.alpha = args.alpha
        self.user_sim_func = args.user_sim_func
        self.item_reg = args.item_reg
        self.gamma = args.gamma  # fuzzy constraint strength

        # in ClusterHandler
        self.cluster_handler = ClusterHandler(
            dataset=args.dataset,
            hidden_size=args.hidden_size,
            device=device,
            fuzzy_m=args.fuzzy_m
        )

        if self.user_sim_func == "cl":
            self.align = Contrastive_Loss2()
        elif self.user_sim_func == "kd":
            self.align = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported user similarity function: {self.user_sim_func}")

        self.projector1 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)
        self.projector2 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)

        if self.item_reg:
            self.beta = args.beta
            self.reg = Contrastive_Loss2()

        self._init_weights()


    def forward(self, 
                seq, 
                pos, 
                neg, 
                positions,
                **kwargs):
        
        loss = super().forward(seq, pos, neg, positions,** kwargs)  # basic loss
        
        # caculate user alignment loss
        log_feats = self.log2feats(seq)[:, -1, :]
        sim_seq, sim_positions = kwargs["sim_seq"].view(-1, seq.shape[1]), kwargs["sim_positions"].view(-1, seq.shape[1])
        sim_num = kwargs["sim_seq"].shape[1]
        sim_log_feats = self.log2feats(sim_seq)[:, -1, :]    
        sim_log_feats = sim_log_feats.detach().view(seq.shape[0], sim_num, -1)
        sim_log_feats = torch.mean(sim_log_feats, dim=1)

        # according to similarity function to calculate alignment loss
        if self.user_sim_func == "cl":
            align_loss = self.align(log_feats, sim_log_feats)
        elif self.user_sim_func == "kd":
            align_loss = self.align(log_feats, sim_log_feats)

        # item regularization loss (if enabled)
        if self.item_reg:
            unfold_item_id = torch.masked_select(seq, seq>0)
            llm_item_emb = self.adapter(self.llm_item_emb(unfold_item_id))
            id_item_emb = self.id_item_emb(unfold_item_id)
            reg_loss = self.reg(llm_item_emb, id_item_emb)
            loss += self.beta * reg_loss

        # caculate cluster loss
        item_ids = seq[seq > 0]  # filter valid item IDs
        item_embeddings = self.id_item_emb(item_ids)  # get item embeddings
        cluster_loss = self.cluster_handler.calculate_cluster_loss(item_ids, item_embeddings)
        loss += self.gamma * cluster_loss

        # congratulate all losses
        loss += self.alpha * align_loss

        return loss


class LLMESR_Bert4Rec(DualLLMBert4Rec):

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.alpha = args.alpha
        self.user_sim_func = args.user_sim_func
        self.item_reg = args.item_reg
        self.gamma = args.gamma  # fyzy constraint strength

        # ClusterHandler
        self.cluster_handler = ClusterHandler(
            dataset=args.dataset,
            hidden_size=args.hidden_size,
            device=device,
            fuzzy_m=args.fuzzy_m
        )

        if self.user_sim_func == "cl":
            self.align = Contrastive_Loss2()
        elif self.user_sim_func == "kd":
            self.align = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported user similarity function:: {self.user_sim_func}")

        self.projector1 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)
        self.projector2 = nn.Linear(2*args.hidden_size, 2*args.hidden_size)

        if self.item_reg:
            self.reg = Contrastive_Loss2()

        self._init_weights()


    def forward(self, 
                seq, 
                pos, 
                neg, 
                positions,
                **kwargs):
        
        loss = super().forward(seq, pos, neg, positions,** kwargs)  # basic loss
        
        # caculate user alignment loss
        log_feats = self.log2feats(seq, positions)[:, -1, :]
        sim_seq, sim_positions = kwargs["sim_seq"].view(-1, seq.shape[1]), kwargs["sim_positions"].view(-1, seq.shape[1])
        sim_num = kwargs["sim_seq"].shape[1]
        sim_log_feats = self.log2feats(sim_seq, sim_positions)[:, -1, :]
        sim_log_feats = sim_log_feats.detach().view(seq.shape[0], sim_num, -1)
        sim_log_feats = torch.mean(sim_log_feats, dim=1)

        # according to similarity function to calculate alignment loss
        if self.user_sim_func == "cl":
            align_loss = self.align(log_feats, sim_log_feats)
        elif self.user_sim_func == "kd":
            align_loss = self.align(log_feats, sim_log_feats)

        # caculate item regularization loss (if enabled)
        cluster_loss = self.calculate_cluster_loss(seq)

        # congratulate all losses
        loss += self.gamma * cluster_loss  # fuzzy constraint loss
        loss += self.alpha * align_loss    # user alignment loss

        return loss
        
    def calculate_cluster_loss(self, seq):
        """Only retain the fuzzy loss calculation logic and delete the traditional clustering related filtering"""
        # Filter valid item IDs (excluding PAD and MASK)
        valid_mask = (seq > 0) & (seq != self.mask_token)        
        item_ids = seq[valid_mask]                             
        
        # Returns 0 loss when there is no valid item
        if item_ids.numel() == 0:                                
            return torch.tensor(0.0, device=seq.device)
        
        # Directly calculate the fuzzy-density constraint loss
        item_embeddings = self.id_item_emb(item_ids)
        cluster_loss = self.cluster_handler.calculate_cluster_loss(item_ids, item_embeddings)
        return cluster_loss
