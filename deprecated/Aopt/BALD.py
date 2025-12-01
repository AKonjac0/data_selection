from utils.utils import *
import torch.nn.functional as F

# def compute_bald_scores(model, embeddings, num_mc=1):
#     """
#     计算每个样本的 BALD 分数
#     Args:
#         model: HuggingFace-style LM, 带 lm_head
#         embeddings: Tensor (N, d)，外部提供的 last_hidden_state 平均后的向量
#         num_mc: dropout 采样次数
#     Returns:
#         bald_scores: Tensor (N,)
#     """
#     N = embeddings.size(0)
#     probs_mc = []

#     # 仅开启 dropout 层
#     def enable_dropout(m):
#         if isinstance(m, torch.nn.Dropout):
#             m.train()
#     model.apply(enable_dropout)
#     B = 128
#     with torch.no_grad():
#         for _ in range(num_mc):
#             probs_b = []
#             for i in tqdm(range(0, N, B), desc='compute pi'):
#                 start, end = i, min(i + B, N)
#                 emb = embeddings[start:end]
#                 logits = model.lm_head(emb)         # (N, C)
#                 probs = F.softmax(logits, dim=-1)          # (N, C)
#                 probs_b.append(probs.cpu())
#             probs_b = torch.cat(probs_b, dim=0)              # (M, N, C)
#             probs_mc.append(probs_b)
#     probs_mc = torch.stack(probs_mc, dim=0)              # (M, N, C)
#     print(probs_mc.shape)

#     # 平均分布
#     mean_probs = probs_mc.mean(dim=0)                  # (N, C)
#     pred_entropy = -(mean_probs * mean_probs.log()).sum(dim=-1)  # (N,)
#     cond_entropy = -(probs_mc * probs_mc.log()).sum(dim=-1).mean(dim=0)  # (N,)
    

#     return pred_entropy - cond_entropy

# def compute_bald_scores(model, embeddings, num_mc=20, batch_size=256):
#     """
#     内存友好的 BALD 计算
#     Args:
#         model: HuggingFace-style LM, 带 lm_head
#         embeddings: Tensor (N, d)
#         num_mc: dropout 采样次数
#         batch_size: 每次处理多少样本，防止显存爆掉
#     Returns:
#         bald_scores: Tensor (N,)
#     """
#     N = embeddings.size(0)
#     device = embeddings.device
#     C = model.lm_head.out_features

#     # 累积器
#     sum_probs = torch.zeros((N, C), device="cpu")
#     sum_entropies = torch.zeros(N, device=device)

#     # 启用 dropout
#     def enable_dropout(m):
#         if isinstance(m, torch.nn.Dropout):
#             m.train()
#     model.apply(enable_dropout)

#     with torch.no_grad():
#         for _ in range(num_mc):
#             for start in tqdm(range(0, N, batch_size)):
#                 end = min(start + batch_size, N)
#                 logits = model.lm_head(embeddings[start:end])   # (B, C)
#                 probs = F.softmax(logits, dim=-1)               # (B, C)

#                 # 累加 mean_probs
#                 sum_probs[start:end] += probs.cpu()

#                 # 累加 conditional entropy
#                 sum_entropies[start:end] += -(probs * probs.log()).sum(dim=-1)

#     # 平均化
#     mean_probs = sum_probs / num_mc
#     print("ok")
#     cond_entropy = sum_entropies / num_mc

#     # predictive entropy
#     pred_entropy = -(mean_probs * mean_probs.log()).sum(dim=-1)

#     bald_scores = pred_entropy - cond_entropy.cpu()
#     return bald_scores
def compute_bald_scores(model, embeddings, num_mc=20, batch_size=256, topk=10000):
    """
    内存友好的 BALD (用 top-k 近似 vocab)
    Args:
        model: HuggingFace-style LM, 带 lm_head
        embeddings: Tensor (N, d)
        num_mc: dropout 采样次数
        batch_size: 每次处理多少样本
        topk: 只保留 topk 个 logit，近似计算熵
    Returns:
        bald_scores: Tensor (N,)
    """
    N = embeddings.size(0)
    device = embeddings.device

    # 累积器
    cond_entropy = torch.zeros(N, device=device)
    sum_probs = torch.zeros((N, topk), device=device)
    all_topk_idx = None

    def enable_dropout(m):
        if isinstance(m, torch.nn.Dropout):
            m.train()
    model.apply(enable_dropout)

    with torch.no_grad():
        for _ in range(num_mc):
            for start in tqdm(range(0, N, batch_size)):
                end = min(start + batch_size, N)
                logits = model.lm_head(embeddings[start:end])  # (B, V)
                probs = F.softmax(logits, dim=-1)

                # 取 topk vocab
                topk_probs, topk_idx = probs.topk(topk, dim=-1)  # (B, k)

                # 第一次记录下 index（确保所有 mc 次数一致）
                if all_topk_idx is None:
                    all_topk_idx = topk_idx

                # 对 cond_entropy (scalar) 累加
                cond_entropy[start:end] += -(topk_probs * topk_probs.log()).sum(dim=-1)

                # 对 mean_probs (只保留 topk) 累加
                sum_probs[start:end] += topk_probs

    # 平均化
    mean_probs = sum_probs / num_mc
    cond_entropy = cond_entropy / num_mc

    # 预测熵（只在 topk vocab 上近似）
    pred_entropy = -(mean_probs * mean_probs.log()).sum(dim=-1)

    bald_scores = pred_entropy - cond_entropy
    return bald_scores
    
def greedy_bald_subset(model, embeddings, subset_size, num_mc=1):
    N = embeddings.size(0)
    selected_indices = []
    remaining = torch.arange(N)

    bald_scores = compute_bald_scores(model, embeddings[remaining], num_mc=num_mc, batch_size=128)
    # print(bald_scores)
    # print(bald_scores.shape)
    topk_scores, topk_indices = torch.topk(bald_scores, k=subset_size)

    return topk_indices


if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy Aopt on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    
    selected = greedy_bald_subset(model, embeddings, subset_size=args.num_select)
    
    print("selected indices:", selected)
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)

# python BALD.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_BALD_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda
