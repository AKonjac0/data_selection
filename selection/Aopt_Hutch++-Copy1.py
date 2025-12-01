import torch
from torch import nn
import torch.nn.functional as F
from utils.utils import *
# # CG solver
# def cg_solve(matvec, b, tol=1e-6, maxiter=1000):
#     x = torch.zeros_like(b)
#     r, p = b - matvec(x), None
#     rs_old = torch.sum(r*r, dim=0)
#     p = r.clone()
#     for _ in range(maxiter):
#         Ap = matvec(p)
#         alpha = rs_old / (torch.sum(p*Ap, dim=0) + 1e-30)
#         x, r = x + alpha*p, r - alpha*Ap
#         rs_new = torch.sum(r*r, dim=0)
#         if torch.all(torch.sqrt(rs_new) < tol): break
#         p = r + (rs_new/rs_old)*p
#         rs_old = rs_new
#     return x

# # Hutch++
# def hutchpp_trace(A_matvec, dim, m=50, device="cuda"):
#     p, r = m//2, m - m//2
#     S = torch.randn(dim, p, device=device)
#     AS = A_matvec(S)
#     Q, _ = torch.linalg.qr(AS, mode="reduced")
#     trace_Q = torch.sum(Q * A_matvec(Q)).item()
#     if r == 0: return trace_Q
#     G = torch.randn(dim, r, device=device)
#     AG = A_matvec(G)
#     Resid = AG - Q @ (Q.T @ AG)
#     trace_res = torch.sum(G * Resid).item() / r
#     return trace_Q + trace_res

# # A-optimal greedy
# def a_optimal_selection(model, embeddings, k, m=50, eps=1e-6, device="cuda"):
#     softmax = nn.Softmax(dim=-1)
#     embeddings = embeddings.to(device)
#     logits = model.lm_head(embeddings)       # [n, V]
    
#     probs = softmax(logits)                  # [n, V]
#     n, V = probs.shape
#     print(n, V)
#     S = []
#     print("ok")
#     def make_matvec(S_extra):
#         def Mv(v):
#             out = eps * v
#             for idx in (S + S_extra):
#                 pi = probs[idx]
#                 pv = pi.unsqueeze(-1) * v
#                 dot = torch.sum(pi.unsqueeze(-1) * v, dim=0)
#                 out = out + pv - pi.unsqueeze(-1) * dot
#             return out
#         return Mv

#     for _ in tqdm(range(k), desc="select"):
#         best_i, best_val = None, float("inf")
#         for i in tqdm(range(n)):
#             if i in S: continue
#             A_matvec = lambda v: cg_solve(make_matvec([i]), v, tol=1e-6, maxiter=500)
#             tr_est = hutchpp_trace(A_matvec, V, m=m, device=device)
#             if tr_est < best_val:
#                 best_val, best_i = tr_est, i
#         S.append(best_i)
#         print(f"Round {len(S)}: chose {best_i}, trace={best_val:.4f}")
#     return S

# =============== Batched Conjugate Gradient ===============
def cg_solve(matvec, B, tol=1e-6, maxiter=500):
    """
    解 M X = B，B: [V, r]，返回 X: [V, r]
    matvec: callable(V) -> M @ V，接受 [V, r]，返回 [V, r]
    """
    X = torch.zeros_like(B)
    R = B - matvec(X)
    P = R.clone()
    rs_old = torch.sum(R * R, dim=0)  # [r]
    for _ in range(maxiter):
        AP = matvec(P)
        pAp = torch.sum(P * AP, dim=0) + 1e-30  # [r]
        alpha = rs_old / pAp                     # [r]
        X = X + P * alpha
        R = R - AP * alpha
        rs_new = torch.sum(R * R, dim=0)        # [r]
        if torch.all(torch.sqrt(rs_new) < tol):
            break
        beta = rs_new / rs_old                   # [r]
        P = R + P * beta
        rs_old = rs_new
    return X

# =============== Hutch++ for trace(A^{-1}) ===============
def hutchpp_trace(Ainv_matvec, dim, m=50, device="cuda"):
    """
    估计 tr(A^{-1})，其中 Ainv_matvec(V) = A^{-1} @ V
    返回 Python float
    """
    p = m // 2
    r = m - p
    # 1) 子空间部分
    S = torch.randn(dim, p, device=device)
    AS = Ainv_matvec(S)                 # [dim, p]
    Q, _ = torch.linalg.qr(AS, mode="reduced")   # [dim, p]
    trace_Q = torch.sum(Q * Ainv_matvec(Q)).item()

    # 2) 残差部分
    if r > 0:
        G = torch.randn(dim, r, device=device)
        Z = G - Q @ (Q.T @ G)           # 投影到正交补
        AZ = Ainv_matvec(Z)             # 只做一次 A^{-1} 调用
        trace_res = torch.sum(Z * AZ).item() / r
    else:
        trace_res = 0.0

    return trace_Q + trace_res

# =============== 矩阵化 matvec：叠加已选 + 候选 ===============
def make_matvec(P_all, extra_pi=None, eps=1e-6):
    """
    P_all: [s, V]（可能为 None 或 shape[0]==0）
    extra_pi: [V] 或 None
    返回: Mv(v) = (M v)，v: [V, r] 或 [V]
    实现：M v = eps*v + (sum_pis ⊙ v) - P^T (P v)，其中 P 把 extra 拼进去
    """
    if P_all is None or P_all.numel() == 0:
        if extra_pi is None:
            # 只有 eps*I
            def Mv(v):
                if v.dim() == 1: v = v[:, None]
                out = eps * v
                return out if out.shape[1] > 1 else out[:, 0]
            return Mv
        P = extra_pi.unsqueeze(0)              # [1, V]
    else:
        P = P_all if extra_pi is None else torch.cat([P_all, extra_pi.unsqueeze(0)], dim=0)  # [s(+1), V]

    sum_pis = P.sum(dim=0)                     # [V]

    def Mv(v):
        single = False
        if v.dim() == 1:
            v = v[:, None]; single = True      # [V, 1]
        Pv = P @ v                              # [s, r]
        term1 = sum_pis[:, None] * v           # [V, r]
        term2 = P.T @ Pv                        # [V, r]
        out = eps * v + term1 - term2
        return out[:, 0] if single else out

    return Mv

# =============== A-optimal 贪心（流式 logits/probs） ===============
def a_optimal_selection_streaming(
    model,
    embeddings: torch.Tensor,   # [n, d]
    k: int,
    m: int = 50,
    eps: float = 1e-6,
    batch_logits: int = 80,
    device: str = "cuda",
    cg_tol: float = 1e-6,
    cg_maxiter: int = 500,
):
    """
    每轮：遍历所有 i∉S，估计 tr((M + M_i + eps I)^{-1})，选最小者加入 S。
    - M_i = diag(pi_i) - pi_i pi_i^T
    - 概率向量 pi_i 由 logits=lm_head(embedding_i) 后 softmax 得到
    - logits/probs 流式计算，不常驻 GPU
    - 仅把已选的 pi（最多 k 条）保存在 GPU 上用于后续 matvec

    返回：已选下标列表 S（长度 k）
    """
    model.eval().to(device)
    n, d = embeddings.shape
    softmax = torch.nn.Softmax(dim=-1)

    selected = []
    selected_set = set()
    P_all = None          # [s, V] on GPU（仅存已选的 pi）
    vocab_size = None

    for round_id in tqdm(range(1, k + 1), desc='select'):
        best_i, best_val, best_pi = None, float("inf"), None

        # 手动分批计算 logits -> probs（流式）
        for i0 in tqdm(range(0, n, batch_logits), desc='estimate', leave=False):
            i1 = min(n, i0 + batch_logits)
            # 跳过本批若全部已被选中过
            if all((idx in selected_set) for idx in range(i0, i1)):
                continue

            batch = embeddings[i0:i1].to(device)          # [B, d]
            with torch.no_grad():
                logits = model.lm_head(batch)              # [B, V]
                probs = softmax(logits)                    # [B, V]
                if vocab_size is None:
                    vocab_size = probs.shape[1]

            # 逐个候选评估（但 M^{-1}·V 和 Hutch++ 的列是一次性批量算）
            for j in range(probs.size(0)):
                idx = i0 + j
                if idx in selected_set:
                    continue
                pi = probs[j]                              # [V] on GPU

                # 组装 M 的 matvec（含已选 + 候选）
                Mv = make_matvec(P_all, extra_pi=pi, eps=eps)

                # 定义 A^{-1} 运算：解 M X = B
                def Ainv_V(B):  # B: [V, r]
                    return cg_solve(Mv, B, tol=cg_tol, maxiter=cg_maxiter)

                # Hutch++ 估计 tr(M^{-1})
                tr_est = hutchpp_trace(Ainv_V, dim=pi.numel(), m=m, device=device)

                if tr_est < best_val:
                    best_val, best_i, best_pi = tr_est, idx, pi.detach().clone()

            # 释放本批显存
            del batch, logits, probs
            torch.cuda.empty_cache()

        # 将最优样本加入 S，并缓存其 pi
        selected.append(best_i)
        selected_set.add(best_i)

        if P_all is None:
            P_all = best_pi.unsqueeze(0)                   # [1, V]
        else:
            P_all = torch.cat([P_all, best_pi.unsqueeze(0)], dim=0)  # [s+1, V]

        print(f"[Round {round_id}/{k}] chose idx={best_i}, est trace={best_val:.6f}")

    return selected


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
    
    selected = a_optimal_selection_streaming(model, embeddings, k=args.num_select, eps=1e-6, device=args.device)
    
    print("selected indices:", selected)
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)

# python Aopt.py --input data/tuluv2/tuluv2_data_en_326k.json --output results/tuluv2_Aopt_10k.json --save_embeddings saves/embeddings_tuluv2.pt --model model/qwen2.5-3B-Instruct --num_select 10000 --device cuda

# python Aopt_Hutch++.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_Hutch++_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 10 --device cuda


