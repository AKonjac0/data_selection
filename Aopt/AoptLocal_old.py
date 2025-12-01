from utils.utils import *
import torch.nn.functional as F
import random


def capping(X, Delta, max_iter=1000, eps=1e-12):
    """
    X: torch.Tensor, shape (d, N), 列向量是样本
    Delta: float, 阈值 (所有向量最终长度 <= sqrt(Delta))
    返回: capped 向量矩阵 U (d, N)
    """
    U = X.clone()
    d, N = U.shape
    eye_d = torch.eye(d, device=U.device, dtype=U.dtype)

    for _ in range(max_iter):
        norms2 = (U ** 2).sum(0)           # 各列 ||u_i||^2
        max_norm2, t = torch.max(norms2, dim=0)
        if max_norm2 <= Delta + eps:
            break
        v_t = U[:, t]                      # 当前最长向量
        denom = (v_t @ v_t).clamp_min(eps) # 避免除零
        # 矩阵变换 M = I - 0.5 * (v_t v_t^T / ||v_t||^2)
        M = eye_d - 0.5 * torch.ger(v_t, v_t) / denom
        U = M @ U                          # 更新所有向量
    return U
    
def gaussian_sketch(X, d_new, device=None, dtype=torch.float32):
    """
    Random Gaussian projection sketch.
    Args:
      X: (d, N) original features
      d_new: target dimension (d_new << d)
    Returns:
      X_sketch: (d_new, N)
    """
    if device is None:
        device = X.device
    d, n = X.shape
    R = torch.randn(d_new, d, device=device, dtype=dtype) / (d_new ** 0.5)
    X_sketch = R @ X
    return X_sketch
    
def pca_sketch(X, d_new):
    """
    PCA-based sketch using SVD.
    Args:
      X: (d, N)
      d_new: target dimension
    Returns:
      X_sketch: (d_new, N)
    """
    # center columns
    Xc = X - X.mean(dim=1, keepdim=True)
    # SVD
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    # project onto top d_new PCs
    X_sketch = U[:, :d_new].T @ Xc
    return X_sketch

def randomly_pivoted_qr_batch(X_tilde, m, seed=42, dtype=torch.float64):
    torch.manual_seed(seed)
    N, m_dim = X_tilde.shape
    S = []  # 选择的样本索引
    X_current = X_tilde.clone()
    
    for t in tqdm(range(m), desc='random pivoted QR'):
        # 计算剩余样本的平方范数
        remaining_indices = [i for i in range(N) if i not in S]
        norms_squared = torch.sum(X_current[remaining_indices]**2, dim=1)
        total_norm_squared = torch.sum(norms_squared)
        
        # 计算采样概率
        if total_norm_squared > 0:
            probs = norms_squared / total_norm_squared
        else:
            # 如果所有范数都为0，均匀采样
            print("所有范数都为0，均匀采样")
            probs = torch.ones(len(remaining_indices), device=X_tilde.device, dtype=dtype) / len(remaining_indices)
        
        # 处理概率中的无效值
        probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
        probs = torch.clamp(probs, min=0.0, max=1.0)
        
        # 确保概率和为1
        if torch.sum(probs) > 0:
            probs = probs / torch.sum(probs)
        else:
            # 如果所有概率都为0，使用均匀分布
            print("所有概率都为0，使用均匀分布")
            probs = torch.ones(len(remaining_indices), device=X_tilde.device, dtype=dtype) / len(remaining_indices)
        
        # 采样下一个枢轴
        i_t_idx = torch.multinomial(probs, 1).item()
        i_t = remaining_indices[i_t_idx]
        S.append(i_t)
        
        # 更新矩阵（Gram-Schmidt过程）
        if t < m - 1:
            x_i_t = X_current[i_t]
            norm_i_t_squared = torch.sum(x_i_t**2)
            if norm_i_t_squared > 0:
                remaining_mask = torch.ones(N, dtype=torch.bool, device=X_tilde.device)
                remaining_mask[S] = False
                X_rem = X_current[remaining_mask]  # [N_rem, d]
                coeffs = (X_rem @ x_i_t) / norm_i_t_squared  # [N_rem]
                X_current[remaining_mask] = X_rem - coeffs.unsqueeze(1) * x_i_t
    
    return S





def greedy_a_optimal(X, k, S0, alphas, device=None, dtype=torch.float32, verbose=False, early_stop=False, eps=1e-12, lam=0, add_S0=False):
    """
    Greedy selection minimizing tr(A^{-1}), A = sum_{i in S} alpha_i x_i x_i^T + reg*I,
    vectorized and runs on GPU (PyTorch).

    Args:
      X: (d, n) numpy array or torch tensor (columns are samples)
      alphas: (n,) numpy array or torch tensor, nonnegative
      k: int, number to select
      reg: float, ridge regularizer
      device: 'cuda' or torch.device or None (auto choose cuda if available)
      dtype: torch.dtype (torch.float32 or torch.float64)
      verbose: bool

    Returns:
      selected: list of selected indices
      traces: list of trace(A^{-1}) after each selection (python floats)
    """
    # device auto-select
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    if not torch.is_tensor(alphas):
        alphas = torch.tensor(alphas, dtype=dtype, device=device)
    else:
        alphas = alphas.to(device=device, dtype=dtype)
    
    X = X.transpose(0, 1).to(device, dtype=dtype)
    d, n = X.shape
    print(d, n)
    assert k <= n

    # initialize A = reg * I -> A_inv = (1/reg) I
    # but we will *not* store full A_inv; we only need V = A_inv @ X initially
    if S0 is None:
        S0 = []
    A = (X[:, S0] * alphas[S0]) @ X[:, S0].T
    regI = lam * torch.eye(A.shape[0], device=X.device)
    A_inv = torch.linalg.inv(A + regI)
    trace_Ainv = torch.trace(A_inv).item()
    V = A_inv @ X            # shape (d, n)

    print(f"initial S_0 trace: {trace_Ainv:.6f}")
    
    selected = []
    traces = []

    # boolean mask for remaining candidates (True = remaining)
    remaining_mask = torch.ones(n, dtype=torch.bool, device=device)
    if add_S0:
        remaining_mask[S0] = False
    num = k - len(S0) if add_S0 else k
    pbar = tqdm(range(num), desc='Select')
    for t in pbar:
        
        # compute per-candidate inner = x_i^T (A^{-1} x_i) = sum_over_rows X * V
        inner = (X * V).sum(dim=0)           # shape (n,)
        normsq = (V * V).sum(dim=0)         # ||v||^2, shape (n,)
        # compute marginal decrease: (alpha * normsq) / (1 + alpha * inner)
        denom = 1.0 + alphas * inner
        # avoid division by zero or negative denom: set those decreases to -inf to skip
        valid = denom > eps
        # compute decreases safely
        decreases = torch.zeros(n, dtype=dtype, device=device)
        decreases[valid] = (alphas[valid] * normsq[valid]) / denom[valid]

        # mask out already selected
        decreases[~remaining_mask] = -float('inf')
        # pick best
        best_idx = int(torch.argmax(decreases).item())
        best_decrease = float(decreases[best_idx].item())

        # obtain v = V[:, best_idx], x = X[:, best_idx], alpha_star, denom_star
        v = V[:, best_idx]           # shape (d,)
        x = X[:, best_idx]
        alpha_star = alphas[best_idx]
        denom_star = float(1.0 + alpha_star * (x.dot(v)).item())

        # Sherman-Morrison rank-1 update for V:
        # V <- V - (alpha_star / denom_star) * v * (v^T @ X)
        # compute s = v^T @ X -> shape (n,)
        s = v.unsqueeze(0).matmul(X)   # shape (1, n)
        factor = float(alpha_star / denom_star)
        # V = V - factor * v[:,None] * s[None,:]
        V = V - (factor * v).unsqueeze(1) * s   # broadcasting: (d,1) * (1,n) -> (d,n)

        # update trace
        trace_Ainv -= best_decrease

        # record
        selected.append(best_idx)
        traces.append(trace_Ainv)
        remaining_mask[best_idx] = False
        
        # pbar.set_postfix(state=f"iter {t+1}: pick {best_idx}, decrease={best_decrease:.6e}, trace={trace_Ainv:.6e}")
        
    final_selected = S0 + selected if add_S0 else selected
    return final_selected, traces


# def local_search_a_optimal_full(X, selected, max_iters=100, F_inv=None, device=None, eps=1e-8, delta=1e-3):
#     """
#     Local search for A-optimal design with Woodbury updates.
#     Vectorized over both i in selected and j in not-selected.

#     Args:
#         X: [N, d] data matrix.
#         selected: list or tensor of indices for current selection.
#         max_iters: number of local search rounds.
#         F_inv: current inverse Fisher matrix (d, d) or None.
#         device: torch device.
#         eps: numerical stability.
#     Returns:
#         selected: updated indices after local search
#         F_inv: updated inverse Fisher matrix
#     """
#     X = X.to(device) if device else X
#     N, d = X.shape
#     selected = torch.tensor(selected, dtype=torch.long, device=X.device)

#     if F_inv is None:
#         F = X[selected].T @ X[selected]
#         regI = eps * torch.eye(d, device=X.device)
#         F_inv = torch.linalg.inv(F)

#     for _ in tqdm(range(max_iters), desc='local search'):
#         trace_old = torch.trace(F_inv)

#         # --- Step 1: compute all Fi_removed for i in S ---
#         X_sel = X[selected]               # [k, d]
#         U = F_inv @ X_sel.T               # [d, k]
#         denom_i = 1.0 - torch.sum(X_sel * U.T, dim=1)  # [k]
#         valid_mask = denom_i.abs() > eps

#         Fi_removed_list = []
#         trace_removed = []
#         for idx, ok in enumerate(tqdm(valid_mask, desc='compute Fi_removed', leave=False)):
#             if not ok:
#                 Fi_removed_list.append(None)
#                 trace_removed.append(float('inf'))
#                 continue
#             x_i = X_sel[idx]
#             ui = U[:, idx:idx+1]  # [d,1]
#             Fi_removed = F_inv + (ui @ ui.T) / denom_i[idx]
#             Fi_removed_list.append(Fi_removed)
#             trace_removed.append(torch.trace(Fi_removed))
#         trace_removed = torch.tensor(trace_removed, device=X.device)

#         # --- Step 2: evaluate all candidate j for each Fi_removed ---
#         mask = torch.ones(N, dtype=torch.bool, device=X.device)
#         mask[selected] = False
#         candidates = torch.nonzero(mask, as_tuple=False).flatten()
#         X_cand = X[candidates]  # [Nc, d]

#         best_val = trace_old
#         best_pair = None
#         best_Finv_new = None

#         for i_idx, Fi_removed in enumerate(tqdm(Fi_removed_list, desc='evaluate candidates', leave=False)):
#             if Fi_removed is None:
#                 continue
#             # [d, Nc]
#             Uj = Fi_removed @ X_cand.T
#             denom_j = 1.0 + torch.sum(X_cand * Uj.T, dim=1)  # [Nc]
#             num_j = torch.sum(Uj * Uj, dim=0)                # [Nc]

#             delta_tr = - num_j / (denom_j + eps)
#             trace_new_all = trace_removed[i_idx] + delta_tr  # [Nc]

#             val, j_idx = torch.min(trace_new_all, dim=0)
#             if val <= (1 - delta) * best_val:
#                 # store best swap
#                 best_val = val
#                 j = candidates[j_idx]
#                 x_j = X[j]
#                 denom_j_scalar = 1.0 + x_j @ (Fi_removed @ x_j)
#                 Fi_new = Fi_removed - (Fi_removed @ x_j[:, None] @ x_j[None, :] @ Fi_removed) / denom_j_scalar
#                 best_pair = (i_idx, j.item())
#                 best_Finv_new = Fi_new

#         if best_pair is None:
#             print("No improvement!")
#             break  # no improvement
#         else:
#             # apply swap
#             i_idx, j = best_pair
#             print(f"swap {selected[i_idx]} with {j}, trace: {trace_old} -> {torch.trace(F_inv)}, diff = {trace_old - torch.trace(F_inv)}")
#             selected[i_idx] = j
#             F_inv = best_Finv_new
            

#     return selected, F_inv

def compute_alpha(X, C, sigma):
    """
    X: shape (n, d), 每一行是一个 x_i
    C: 常数 (int 或 float)
    sigma2: sigma^2, 方差 (float)
    return: shape (n,) 的 alpha 向量
    """
    # ||x_i||_2^2 = sum over columns
    norms_sq = torch.sum(X**2, dim=1)
    print(norms_sq)
    alpha = 1.0 - ((sigma**2) * norms_sq) / C
    return alpha


if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy Aopt on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output_1', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--output_2', type=str, default='selected_Aopt.json', help='File to write selected indices')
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
        no_alpaca=args.no_alpaca, dtype=torch.float64, batch_size=16
    )
    sketch_dim = 256
    emb = embeddings.transpose(0, 1)
    X = pca_sketch(emb, sketch_dim).transpose(0, 1)
    n, d = X.shape
    print(n, d)
    # S0 = randomly_pivoted_qr_batch(X, d, seed=42)
    # random.seed(42)
    # init = range(n)
    # S0 = random.sample(init, 768)
    # print("selected initial indices:", S0)
    
    alphas = torch.ones(n, dtype=torch.float64)
    selected, traces = greedy_a_optimal(X=X, k=args.num_select, S0=None, alphas=alphas, dtype=torch.float64, device=args.device, verbose=False, early_stop=False, lam=1e6, add_S0=False)
    
    print("selected indices:", selected)
    print("traces:", traces)
    get_sample_json(data_list=data, output_file_path = args.output_2, indices=selected)

    # selected_new = local_search_a_optimal_full(X, selected)
    # print("selected indices:", selected_new)
    # get_sample_json(data_list=data, output_file_path = args.output, indices=selected_new)


# python AoptLocal_old.py --input data/alpaca/alpaca_data_en_52k.json --output_2 results/alpaca_Aopt_noInit_lam1e6.json --cached_embeddings saves/embeddings_alpaca_bert_CLS_clean.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

# python AoptLocal_old.py --input data/imdb/train.json --output_2 results/imdb_Aopt_noPCA.json --cached_embeddings saves/embeddings_imdb_bert_CLS_clean.pt --model model/qwen2.5-0.5B-Instruct --num_select 2000 --device cuda
