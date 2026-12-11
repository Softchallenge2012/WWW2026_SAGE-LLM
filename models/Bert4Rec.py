import torch
import torch.nn as nn

from models.BaseModel import BaseSeqModel


class Bert4Rec(BaseSeqModel):
    """Minimal placeholder so optional Bert imports remain available; not used by GRU training."""

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Bert4Rec backbone is not implemented")
