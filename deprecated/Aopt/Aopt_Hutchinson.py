from utils.utils import *
import torch
import math
import time



# ==== 假设我们有一个函数，可以按批次从磁盘加载 π_i ====
# 返回形状 [batch_size, C] 的概率向量 (float32)
def load_pi_batch(embeddings, model, start, N, batch_size):
    end = min(start + batch_size, N)
    batch_emb = embeddings[start:end].to(device)       # [B, d]
    logits = model.lm_head(batch_emb)                   # [B, vocab_size]
    probs = torch.softmax(logits, dim=-1)               # [B, vocab_size]
    return probs


# ==== 辅助函数 ====
def compute_trace_estimate(Az, z):
    # Hutchinson: tr(A^{-1}) ≈ mean(z^T Az)
    return (z * Az).sum(dim=1).mean().item()

# ==== 核心 rank-1 更新 ====
def rank1_update(Az, pi_vec):
    # pi_vec: [C]，概率向量
    # D = diag(pi_vec)
    # A += D - pi pi^T
    # 我们只用 Sherman-Morrison 更新 Az
    # Step 1: 对角更新 Az = (I + D)^{-1} Az
    denom = 1.0 + pi_vec  # [C]
    Az /= denom.unsqueeze(0)

    # Step 2: rank-1 更新 for -pi pi^T
    Api = (Az * pi_vec.unsqueeze(0)).sum(dim=1, keepdim=True)  # shape [m,1]
    coeff = -pi_vec / (1.0 - (pi_vec * pi_vec).sum())  # 这里简化，实际需稳定化
    Az += Api @ coeff.unsqueeze(0)  # outer product 更新



def Aopt_sketch_Hutchinson(model, embeddings, batch_size=512, m=32, k=1000, device=None, dtype=torch.float32):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
        
    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings, dtype=dtype, device="cpu")
    else:
        embeddings = embeddings.to(device="cpu", dtype=dtype)    
    
    N, d = embeddings.shape
    C = model.lm_head.out_features

    # Hutchinson 向量常驻 GPU
    z = torch.randint(0, 2, (m, C), dtype=dtype, device=device) * 2 - 1
    Az = z.clone()  # A^{-1} z_r，初始化为 z_r

    selected_indices = []

    for step in tqdm(range(k), desc='selecting'):
        best_idx = None
        best_score = float("inf")
        t = 0.0
        for start in tqdm(range(0, N, batch_size), desc='estimating pi', leave=False):
            end = min(start + batch_size, N)
            
            # 只搬当前 batch
            batch_emb = embeddings[start:end].to(device, dtype=dtype)

            with torch.no_grad():
                logits = model.lm_head(batch_emb)  # [B, C]
                pi_batch = torch.softmax(logits, dim=-1)  # [B, C]
            
            for i in range(pi_batch.size(0)):
                pi_vec = pi_batch[i]  # [C]
                Az_tmp = Az.clone()
                t0 = time.time()
                rank1_update(Az_tmp, pi_vec)  # 用 π_i 更新
                
                t1 = time.time()

                t = t + t1 - t0
                score = compute_trace_estimate(Az_tmp, z)
                
                if score < best_score:
                    best_score = score
                    best_idx = start + i

            del batch_emb, logits, pi_batch
            torch.cuda.empty_cache()
        print("estimate time:" + str(t))
        # 确认选中样本
        selected_indices.append(best_idx)

        # 更新 Az
        emb_sel = embeddings[best_idx:best_idx+1].to(device, dtype=dtype)
        with torch.no_grad():
            pi_sel = torch.softmax(model.lm_head(emb_sel), dim=-1)[0]
        rank1_update(Az, pi_sel)

        del emb_sel, pi_sel
        torch.cuda.empty_cache()

        # print(f"Step {step+1}/{k}, chosen idx={best_idx}, trace={best_score:.4f}")

    return selected_indices

# --------------------
@torch.no_grad()
def Aopt_sketch_Hutchinson_iter(model, embeddings, batch_size=512, m=32, k=10, device=None, dtype=torch.float32):
    """
    A-optimal 数据选择 (Hutchinson 迹估计)，逐轮选一个样本
    - embeddings: [N, d] numpy 或 torch.Tensor
    - model: 含 lm_head 的 LLM 模型
    """
    # device auto-select
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    print(device)

    # embeddings 先放 CPU，防止一次性占满显存
    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
    else:
        embeddings = embeddings.to(device=device, dtype=dtype)

    N, d = embeddings.shape
    C = model.lm_head.out_features

    # Hutchinson 随机向量（全程放 GPU）
    z = torch.randint(0, 2, (m, C), device=device, dtype=dtype) * 2 - 1

    remaining_mask = torch.ones(N, dtype=torch.bool, device=device)
    selected_idx = []

    for _ in tqdm(range(k)):
        scores = torch.zeros(N, device=device, dtype=dtype).contiguous()
        t = 0.0
        # 批量计算剩余样本分数
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            
            xb = embeddings[start:end]
            
            # logits -> softmax 得到 π_i
            logits = model.lm_head(xb)  # [B, C]
            pi = torch.softmax(logits, dim=-1)  # [B, C]
            # 初始化累加器
            # contrib_sum = torch.zeros(xb.size(0), device=device, dtype=dtype)
            
            # for zi in z:  # m 次
            #     pz = torch.sum(pi * zi, dim=1, keepdim=True)  # [B, 1]
            #     Hz_i = pi * (zi - pz)  # [B, C]
            #     contrib_sum += (Hz_i ** 2).sum(dim=1)  # 累加每个样本的平方和
            t0 = time.time()
            pi_exp = pi.unsqueeze(0)                     # [1, B, C]
            z_exp  = z.unsqueeze(1)                       # [m, 1, C]
            pz     = (pi_exp * z_exp).sum(dim=2, keepdim=True)  # [m, B, 1]
            Hz     = pi_exp * (z_exp - pz)                # [m, B, C]
            
            # 直接求平方和并在 m 维度平均
            contrib_sum = (Hz ** 2).sum(dim=2).sum(dim=0) / m  # [B]
            t1 = time.time()
            t = t + t1 - t0
            # 平均化得到 Hutchinson 估计
            
            contrib = contrib_sum / m
            
            scores[start:end] = contrib
            
            # # Hutchinson 向量化计算 (diag(pi) - pi pi^T) z
            # Hz = []
            
            # for zi in z:  # m 次
            #     pz = torch.sum(pi * zi, dim=1, keepdim=True)  # [B, 1]
            #     Hz_i = pi * (zi - pz)  # [B, C]
            #     Hz.append(Hz_i)
            # Hz = torch.stack(Hz, dim=0)  # [m, B, C]
            # t0 = time.time()
            # # Hutchinson 迹估计
            # contrib = (Hz ** 2).sum(dim=(0, 2)) / m  # [B]
            # scores[start:end] = contrib.to("cpu")
            # t1 = time.time()
            # t = t + t1 - t0
            del xb, logits, pi, contrib, contrib_sum
        
        print(scores.device)
        
        
        scores[~remaining_mask] = float("inf")
        # 选择当前分数最小的样本
        # t0 = t1
        best_local = torch.argmin(scores)
        # t1 = time.time()
        # t = t1 - t0
        best_local = best_local.item()
        
        print("time: " + str(t))
        
        selected_idx.append(best_local)

        # 从剩余集合中去掉这个样本
        remaining_mask[best_local] = False

    return selected_idx



@torch.no_grad()
def Aopt_sketch_Hutchinson_gpu(model, embeddings, batch_size=512, m=32, k=1000, dtype=torch.float32, device=None):
    """
    高效 GPU 版本 A-optimal 数据选择 (逐轮选一个样本)
    - embeddings: [N, d] torch.Tensor，已经在 GPU 上
    - model: 含 lm_head 的线性分类层
    """
    # device auto-select
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    print(device)

    # embeddings 先放 CPU，防止一次性占满显存
    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
    else:
        embeddings = embeddings.to(device=device, dtype=dtype)

    N, d = embeddings.shape
    C = model.lm_head.out_features

    # 初始化 Hutchinson 随机向量
    z = torch.randint(0, 2, (m, C), device=device, dtype=dtype) * 2 - 1

    # 分数张量在 GPU 上
    scores = torch.zeros(N, device=device, dtype=dtype).contiguous()
    selected_idx = []

    # mask 表示剩余未选择的样本
    mask = torch.ones(N, device=device, dtype=torch.bool)

    for step in tqdm(range(k)):
        # 流式计算 scores
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            idx_batch = torch.arange(start, end, device=device)
            # 只计算未选择的样本
            valid = mask[idx_batch]
            if valid.sum() == 0:
                continue
            batch_ids = idx_batch[valid]

            xb = embeddings[batch_ids]  # [B, d]
            logits = model.lm_head(xb)  # [B, C]
            pi = torch.softmax(logits, dim=1)  # [B, C]

            # 向量化 Hutchinson 计算
            # pi: [B, C], z: [m, C]
            pz = pi @ z.T                  # [B, m]
            Hz = pi.unsqueeze(0) * (z.unsqueeze(1) - pz.T.unsqueeze(2))  # [m, B, C]
            contrib = torch.einsum('mbc,mbc->b', Hz, Hz) / m            # [B]

            scores[batch_ids] = contrib  # in-place 更新 GPU scores

        # 选出当前最优样本
        remaining_scores = scores.clone()  # 避免影响 scores 原值
        remaining_scores[~mask] = float('inf')  # 非剩余样本设 inf
        best = torch.argmin(remaining_scores).item()

        selected_idx.append(best)
        mask[best] = False  # 更新 mask

    return selected_idx

@torch.no_grad()
def Aopt_sketch_Hutchinson_fast(model, embeddings, batch_size=512, m=32, k=1000, dtype=torch.float32, device=None):
    """
    高速 GPU 版本 A-optimal 数据选择 (逐轮选一个样本)
    - embeddings: [N, d] 已在 GPU 上
    - model: 含 lm_head 的线性分类层
    """
    # device auto-select
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    print(device)

    # embeddings 先放 CPU，防止一次性占满显存
    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
    else:
        embeddings = embeddings.to(device=device, dtype=dtype)
    N, d = embeddings.shape
    C = model.lm_head.out_features

    # 初始化 Hutchinson 随机向量 (+1/-1)
    z = torch.randint(0, 2, (m, C), device=device, dtype=dtype) * 2 - 1

    # scores 在 GPU 上连续
    scores = torch.zeros(N, device=device, dtype=dtype).contiguous()
    selected_idx = []

    # mask 管理剩余样本
    mask = torch.ones(N, device=device, dtype=torch.bool)

    for step in tqdm(range(k)):
        # 流式计算 scores
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            idx_batch = torch.arange(start, end, device=device)
            valid = mask[idx_batch]
            if valid.sum() == 0:
                continue
            batch_ids = idx_batch[valid]

            xb = embeddings[batch_ids]           # [B, d]
            logits = model.lm_head(xb)           # [B, C]
            pi = torch.softmax(logits, dim=1)    # [B, C]

            # 矩阵乘法 Hutchinson 估计
            pi2 = pi ** 2
            term1 = (pi2 @ (z ** 2).T).sum(dim=1) / m    # [B]
            term2 = ((pi @ z.T) ** 2).sum(dim=1) / m     # [B]
            contrib = term1 - term2

            scores[batch_ids] = contrib

        # 选当前最优样本
        remaining_scores = scores.clone()
        remaining_scores[~mask] = float('inf')
        best = torch.argmin(remaining_scores).item()

        selected_idx.append(best)
        mask[best] = False

    return selected_idx
if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy TokenOD on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer,
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca
    )
    
    # selected = Aopt_sketch_Hutchinson(model, embeddings, k=args.num_select, m=32, batch_size=128, device=args.device, dtype=torch.float32)
    selected = Aopt_sketch_Hutchinson_fast(model, embeddings, k=args.num_select, m=16, batch_size=656, dtype=torch.float32)

    
    print("selected indices:", selected)

    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)
    
# python Aopt_Hutchinson.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_Hutchinson_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 10 --device cuda
