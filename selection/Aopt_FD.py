import torch
from utils.utils import *
import time



def fast_frequent_directions(P, r, device=None, batch_size=256):
    """
    Batch Frequent Directions sketch.
    P: [N, C] tensor
    r: target sketch dimension
    batch_size: streaming batch size
    Returns: Q [r, C]
    """
    N, C = P.shape
    B_size = min(batch_size, N)

    # buffer: 2r x C
    buf = torch.zeros((2*r, C), device=device)
    filled = 0

    for start in tqdm(range(0, N, B_size), desc='FD'):
        end = min(start + B_size, N)
        P_batch = P[start:end]          # [B, C]
        for i in range(P_batch.shape[0]):
            buf[filled] = P_batch[i]
            filled += 1
            if filled == 2*r:
                # compress buffer
                U, S, Vh = torch.linalg.svd(buf, full_matrices=False)
                delta = S[r]**2
                S_shrink = torch.sqrt(torch.clamp(S[:r]**2 - delta, min=0.0))
                buf[:r] = (torch.diag(S_shrink) @ Vh[:r, :])  # [r, C]
                filled = r  # keep top-r rows, 下次继续填充

    # 最后一次 SVD
    if filled > r:
        U, S, Vh = torch.linalg.svd(buf[:filled], full_matrices=False)
        Q = Vh[:r, :]  # [r, C]
    else:
        Q = buf[:filled]  # 如果不足 r 行直接返回
    # torch.save(Q, "saves/FD_Q_64.pt")
    # print("FD_Q_64.pt saved")
    return Q

def a_optimal(model, embeddings, k, r, batch=1024, dtype=torch.float32, device=None, eps=1e-6, reg=1e-3):
    """
    A-optimal greedy selection with Frequent Directions + batching.
    
    Args:
        P: [N, C] tensor
        k: number of selections
        r: sketch rank
        batch: number of candidates evaluated per batch
    """
    N, d = embeddings.shape
    
    print(N, d)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) compute pi_all to CPU (flowing in batches)
    P = []
    model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
    with torch.no_grad():
        for i in tqdm(range(0, N, batch), desc='pi'):
            emb_b = embeddings[i : i + batch].to(device=model_device, dtype=dtype)
            logits = model.lm_head(emb_b)  # (B, C)
            logits = logits.to(device=device, dtype=dtype)
            pi_b = torch.softmax(logits, dim=-1)
            P.append(pi_b.cpu())
            del emb_b, logits, pi_b
            if device == "cuda":
                torch.cuda.empty_cache()
    P = torch.cat(P, dim=0)
    N, C = P.shape
    print(N, C)

    Q = fast_frequent_directions(P, r, device, batch) 
    # Q = torch.load("saves/FD_Q_64.pt")
    # print("load FD_Q_64.pt")
    Q = Q # (C, r)
    print(Q.shape)
    Y = []
    for i in tqdm(range(0, N, batch), desc='compute Y'):
        start = i
        end = min(N, i + batch)
        Y_b = P[start:end].to(device) @ Q.T  # (N, r)
        Y.append(Y_b)
    Y = torch.cat(Y, dim=0)

    C = []
    for i in tqdm(range(0, N), desc='compute C'):
        P_b = P[i].to(device)   # [B, C]
        C_r = P_b * Q
        # print(C_r.shape)
        C_b = Q @ C_r.T
        C.append(C_b.cpu())

    C = torch.stack(C, dim=0)
    print(C.shape)

    S = []
    
    F = torch.zeros((r, r), device=device)   # Fisher approx


    X = embeddings.transpose(0, 1)
    d, n = X.shape
    print(d, n)
    assert k <= n

    # initialize A = reg * I -> A_inv = (1/reg) I
    # but we will *not* store full A_inv; we only need V = A_inv @ X initially
    V = (1.0 / reg) * X.clone()   # shape (d, n)
    trace_Ainv = float(d / reg)

    for _ in tqdm(range(k), desc='Aopt'):
        best_score = float("inf")
        best_idx = None

        # 分批扫描候选
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[S] = False
        cand_idx_all = torch.nonzero(mask, as_tuple=False).squeeze(1)
        t = 0
        traceB = []
        for start in tqdm(range(0, cand_idx_all.numel(), batch), desc='batch', leave=False):
            end = min(start + batch, cand_idx_all.numel())
            
            batch_idx = cand_idx_all[start:end]
            
            # batch_idx 是当前批次的下标
            Cb = C[batch_idx.to("cpu")].to(device)  # [B, r, r]
            Yb = Y[batch_idx]             # [B, r]
            
            # outer_term: y_i y_i^T 批量
            outer_term = Yb.unsqueeze(2) * Yb.unsqueeze(1)  # [B, r, r]
            
            # Fi_batch: C_i - y_i y_i^T + eps*I
            Fi_batch = Cb - outer_term + eps * torch.eye(r, device=device).unsqueeze(0)  # [B, r, r]
            
            # 扩展 F 并加上 Fi_batch
            F_exp = F.unsqueeze(0).expand(Fi_batch.shape[0], -1, -1)  # [B, r, r]
            F_cand = F_exp + Fi_batch  # [B, r, r]
            inv = torch.linalg.inv(F_cand)          # [B, r, r]
            traceB_b = inv.diagonal(dim1=-2, dim2=-1).sum(-1)   # [B]
            traceB.append(traceB_b)
            
            

            
            # min_score, local_idx = traces.min(0)
            # if min_score < best_score:
            #     best_score = min_score.item()
            #     best_idx = batch_idx[local_idx].item()
        
        # --------------------------
        
        traceB = torch.cat(traceB, dim=0)
        
        # compute per-candidate inner = x_i^T (A^{-1} x_i) = sum_over_rows X * V
        inner = (X * V).sum(dim=0)           # shape (n,)
        normsq = (V * V).sum(dim=0)         # ||v||^2, shape (n,)
        # compute marginal decrease: (alpha * normsq) / (1 + alpha * inner)
        denom = 1.0 + inner
        # avoid division by zero or negative denom: set those decreases to -inf to skip
        valid = denom > eps
        # compute decreases safely
        decreases = torch.zeros(n, dtype=dtype, device=device)
        decreases[valid] = normsq[valid] / denom[valid]

        # mask out already selected
        decreases = decreases[cand_idx_all]
        traceA = trace_Ainv - decreases
        
        print(decreases)
        
        print(traceB)
        
        traces = traceA * traceB
        min_score, local_idx = traces.min(0)
        best_idx = cand_idx_all[local_idx].item()
        
        best_decrease = float(decreases[local_idx].item())
        v = V[:, best_idx]           # shape (d,)
        x = X[:, best_idx]
        denom_star = float(1.0 + (x.dot(v)).item())
        s = v.unsqueeze(0).matmul(X)   # shape (1, n)
        factor = float(1.0 / denom_star)
        V = V - (factor * v).unsqueeze(1) * s   # broadcasting: (d,1) * (1,n) -> (d,n)
        trace_Ainv -= best_decrease
        
        # 更新 F
        y_best = Y[best_idx]
        F = F + C[best_idx].to(device) - torch.outer(y_best, y_best)
        S.append(best_idx)

    return S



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

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    
    selected = a_optimal(model, embeddings, k=args.num_select, device=args.device, batch=8192, r=128, reg=1e-1)
    
    print("selected indices:", selected)
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)

# python Aopt.py --input data/tuluv2/tuluv2_data_en_326k.json --output results/tuluv2_Aopt_10k.json --save_embeddings saves/embeddings_tuluv2.pt --model model/qwen2.5-3B-Instruct --num_select 10000 --device cuda

# python Aopt_FD.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_FD_128_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

# python Aopt_FD.py --input data/alpaca/alpaca_data_en_1k.json --output results/alpaca_Aopt_FD_10.json --cached_embeddings saves/embeddings_alpaca_small.pt --model model/qwen2.5-0.5B-Instruct --num_select 10 --device cuda