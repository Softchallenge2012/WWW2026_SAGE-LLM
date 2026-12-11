import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import os
import logging
import math

import torch

from generators.generator import GeneratorAllUser
from trainers.sequence_trainer import SeqTrainer
from utils.utils import set_seed


class NullWriter:
    def add_scalar(self, *args, **kwargs):
        pass


def parse_args():
    parser = argparse.ArgumentParser(description="Train LLMESR-GRU4Rec for Beauty next-item prediction")
    parser.add_argument("--dataset", default="beauty")
    parser.add_argument("--inter_file", default="inter")
    parser.add_argument("--item_embedding", default="pca64_itm_emb_np.pkl",
                        help="Embedding file in data/<dataset>/handled")
    parser.add_argument("--max_len", type=int, default=50)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--test_neg", type=int, default=100)
    parser.add_argument("--train_neg", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--lr_dc_step", type=int, default=1000)
    parser.add_argument("--lr_dc", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--watch_metric", default="NDCG@10")
    parser.add_argument("--output_dir", default="./saved/beauty/llmesr_gru4rec")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--aug", action="store_true")
    parser.add_argument("--aug_seq", action="store_true")
    parser.add_argument("--aug_seq_len", type=int, default=0)
    parser.add_argument("--aug_file", default="inter")
    parser.add_argument("--sim_user_num", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--fuzzy_m", type=float, default=2.0)
    parser.add_argument("--user_sim_func", default="kd")
    parser.add_argument("--item_reg", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--use_cross_att", action="store_true")
    parser.add_argument("--keepon", action="store_true")
    parser.add_argument("--keepon_path", default="normal")
    parser.add_argument("--do_test", action="store_true")
    parser.add_argument("--do_emb", action="store_true")
    parser.add_argument("--do_group", action="store_true")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--ts_user", type=int, default=10)
    parser.add_argument("--ts_item", type=int, default=20)
    parser.add_argument("--trm_num", type=int, default=2)
    parser.add_argument("--test_record", action="store_true",
                        help="Test and evaluate one record instead of the full test set")
    parser.add_argument("--record_index", type=int, default=0,
                        help="Zero-based index in the sequential test loader")
    parser.add_argument("--top_k", type=int, default=10,
                        help="Number of predictions to display")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.model_name = "llmesr_gru4rec"
    args.check_path = ""

    os.makedirs(args.output_dir, exist_ok=True)

    logger = logging.getLogger("llmesr_gru4rec")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s-%(message)s"))
    logger.addHandler(handler)
    writer = NullWriter()
    args.now_str = "pca64_run"

    device = torch.device(
        "cuda:" + str(args.gpu_id)
        if torch.cuda.is_available() and not args.no_cuda
        else "cpu"
    )

    embedding_path = os.path.join("data", args.dataset, "handled", args.item_embedding)
    if not os.path.isfile(embedding_path):
        raise FileNotFoundError("Missing item embedding dataset: " + embedding_path)

    logger.info("Using item embeddings: %s", embedding_path)
    generator = GeneratorAllUser(args, logger, device)
    trainer = SeqTrainer(args, logger, writer, device, generator)

    if args.test_record:
        test_one_record(trainer, record_index=args.record_index, top_k=args.top_k)
    elif args.do_test:
        trainer.test()
    elif args.do_emb:
        trainer.save_user_emb()
    elif args.do_group:
        trainer.test_group()
    else:
        trainer.train()
        test_one_record(trainer, record_index=args.record_index, top_k=args.top_k)


def test_one_record(trainer, record_index=0, top_k=10):
    """Test one record from the sequential test loader."""

    checkpoint_path = os.path.join(trainer.args.output_dir, "pytorch_model.bin")
    checkpoint = torch.load(checkpoint_path, map_location=trainer.device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    trainer.model.load_state_dict(state_dict)
    trainer.model.to(trainer.device)
    trainer.model.eval()

    absolute_index = 0
    selected = None

    for batch in trainer.test_loader:
        batch = tuple(t.to(trainer.device) for t in batch)
        inputs = trainer._prepare_eval_inputs(batch)
        batch_size = inputs["seq"].shape[0]

        if record_index < absolute_index + batch_size:
            local_index = record_index - absolute_index
            selected = {
                name: value[local_index : local_index + 1]
                for name, value in inputs.items()
            }
            break

        absolute_index += batch_size

    if selected is None:
        raise IndexError(
            f"Record index {record_index} is outside test-loader range"
        )

    seq = selected["seq"]
    pos = selected["pos"]
    neg = selected["neg"]
    positions = selected["positions"]

    with torch.no_grad():
        candidates = torch.cat([pos.unsqueeze(1), neg], dim=1)
        pred_logits = -trainer.model.predict(
            seq=seq,
            item_indices=candidates,
            positions=positions,
        )

    ranked_indices = torch.argsort(pred_logits, dim=1)[0].tolist()
    positive_position = ranked_indices.index(0)
    positive_rank = positive_position + 1

    valid_len = int((seq > 0).sum().item())
    history = seq[0, -valid_len:].tolist() if valid_len else []

    print("\n=== ONE-RECORD TEST ===")
    print("History item IDs:", history)
    print("Ground-truth next item ID:", int(pos.item()))
    print(f"Candidate item IDs (top {top_k}):")

    for position, candidate_offset in enumerate(ranked_indices[:top_k], start=1):
        candidate_id = int(candidates[0, candidate_offset].item())
        score = float(pred_logits[0, candidate_offset].item())
        marker = " <-- ground truth" if candidate_offset == 0 else ""
        print(f"  {position}. item_id={candidate_id}, score={score:.6f}{marker}")

    hit_10 = int(positive_rank <= 10)
    hit_20 = int(positive_rank <= 20)
    hit_top_k = int(positive_rank <= top_k)
    ndcg_10 = 1.0 / math.log2(positive_rank + 1) if positive_rank <= 10 else 0.0
    ndcg_top_k = 1.0 / math.log2(positive_rank + 1) if positive_rank <= top_k else 0.0
    mrr = 1.0 / positive_rank

    return {
        "record_index": record_index,
        "history": history,
        "ground_truth": int(pos.item()),
        "positive_rank": positive_rank,
        "candidate_count": int(candidates.shape[1]),
        "hit@10": hit_10,
        "hit@20": hit_20,
        f"hit@{top_k}": hit_top_k,
        "ndcg@10": ndcg_10,
        f"ndcg@{top_k}": ndcg_top_k,
        "mrr": mrr,
    }


if __name__ == "__main__":
    main()
