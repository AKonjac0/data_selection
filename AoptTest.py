from utils.utils import *
import torch.nn.functional as F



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
    X_sketch = U[:, -d_new:].T @ Xc
    return X_sketch




def fast_fd(X: torch.Tensor, l: int, device='cuda'):
    """
    Strict batch Fast-FD following Algorithm 3.1
    X: [N x d] data matrix
    l: target sketch rank
    Returns:
        B: [2l x d] sketch matrix
    """
    N, d = X.shape
    B = torch.zeros((2*l, d), device=device, dtype=X.dtype)
    
    zero_rows = torch.arange(2*l)  # index of zero rows
    zero_count = 2*l  # number of zero rows currently

    batch_size = l  # each batch fills exactly the zero rows to trigger SVD

    for start in tqdm(range(0, N, batch_size), desc='fast FD'):
        end = min(start + batch_size, N)
        batch = X[start:end].to(device)  # [b x d]
        b_rows = batch.shape[0]

        # find zero rows to insert
        insert_idx = zero_rows[:b_rows]
        B[insert_idx] = batch

        # update zero rows
        zero_rows = zero_rows[b_rows:]
        zero_count -= b_rows

        # if no zero rows left, compress
        if zero_count == 0:
            # SVD
            U, S, Vh = torch.linalg.svd(B, full_matrices=False)
            delta = S[l-1]**2  # sigma_l^2
            S_shrink = torch.sqrt(torch.clamp(S[:l]**2 - delta, min=0.0))
            # shrink and update B
            B[:l] = torch.diag(S_shrink) @ Vh[:l, :]
            B[l:] = 0  # last l rows zero
            # reset zero rows
            zero_rows = torch.arange(l, 2*l)
            zero_count = l

    return B

def fd_sketch(X: torch.Tensor, r: int, l: int = None, device='cuda'):
    """
    Full FD pipeline using strict batch Fast-FD + SVD projection
    X: [N x d]
    r: target reduced dimension
    l: sketch rank, default 2*r
    Returns:
        X_reduced: [N x r]
    """
    if l is None:
        l = max(2*r, r+1)
    # compute sketch
    B = fast_fd(X, l, device=device)
    # take non-zero rows for SVD (first l rows)
    B_nonzero = B[:l]
    U, S, Vh = torch.linalg.svd(B_nonzero, full_matrices=False)
    V_r = Vh[:r].T  # [d x r]
    # project original data
    X_reduced = X.to(device) @ V_r  # [N x r]
    return X_reduced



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

def init_local_batch(X, m, F_inv=None, seed=42, dtype=torch.float32, reg=1e-3, eps=1e-14, delta=1e-6, max_iters=1000, device='cuda'):
    X = X.to(device=device, dtype=dtype)
    N, d = X.shape
    torch.manual_seed(seed)
    selected = torch.randperm(N)[:m]
    # print("selected:", selected)
    if F_inv is None:
        F = X[selected].T @ X[selected]
        regI = reg * torch.eye(d, device=device, dtype=dtype)
        F_inv = torch.linalg.inv(F + regI)
        
    traces = []
    
    for _ in tqdm(range(max_iters), desc='init local search'):
        trace_old = torch.trace(F_inv)
        
        traces.append(trace_old)
        # --- Step 1: compute all Fi_removed for i in S ---
        X_sel = X[selected]               # [k, d]
        U = F_inv @ X_sel.T               # [d, k]
        denom_i = 1.0 - torch.sum(X_sel * U.T, dim=1)  # [k]
        valid_mask = denom_i.abs() > eps

        Fi_removed_list = []
        trace_removed = []
        for idx, ok in enumerate(tqdm(valid_mask, desc='compute Fi_removed', leave=False)):
            if not ok:
                Fi_removed_list.append(None)
                trace_removed.append(float('inf'))
                continue
            x_i = X_sel[idx]
            ui = U[:, idx:idx+1]  # [d,1]
            Fi_removed = F_inv + (ui @ ui.T) / denom_i[idx]
            Fi_removed_list.append(Fi_removed)
            trace_removed.append(torch.trace(Fi_removed))
            # Fi_removed_origin = torch.linalg.inv()
            # print(f"error: {trace_old}, {torch.trace(Fi_removed).item()}, {torch.trace(Fi_removed_origin).item()}")
        trace_removed = torch.tensor(trace_removed, device=device, dtype=dtype)
        # --- Step 2: evaluate all candidate j for each Fi_removed ---
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[selected] = False
        candidates = torch.nonzero(mask, as_tuple=False).flatten()
        X_cand = X[candidates]  # [Nc, d]

        best_val = trace_old
        best_pair = None
        best_Finv_new = None

        for i_idx, Fi_removed in enumerate(tqdm(Fi_removed_list, desc='evaluate candidates', leave=False)):
            if Fi_removed is None:
                continue
            # [d, Nc]
            Uj = Fi_removed @ X_cand.T
            denom_j = 1.0 + torch.sum(X_cand * Uj.T, dim=1)  # [Nc]
            num_j = torch.sum(Uj * Uj, dim=0)                # [Nc]

            delta_tr = - num_j / (denom_j + eps)
            trace_new_all = trace_removed[i_idx] + delta_tr  # [Nc]

            val, j_idx = torch.min(trace_new_all, dim=0)
            if val < (1.0 - delta) * best_val:
                # store best swap
                best_val = val
                j = candidates[j_idx]
                x_j = X[j]
                denom_j_scalar = 1.0 + x_j @ (Fi_removed @ x_j)
                Fi_new = Fi_removed - (Fi_removed @ x_j[:, None] @ x_j[None, :] @ Fi_removed) / denom_j_scalar
                best_pair = (i_idx, j.item())
                best_Finv_new = Fi_new

        if best_pair is None:
            print("No improvement!")
            break  # no improvement
        else:
            # apply swap
            i_idx, j = best_pair
            F_inv = best_Finv_new
            print(f"swap {selected[i_idx]} with {j}, trace: {trace_old:.20f} -> {torch.trace(F_inv):.20f}, diff = {(trace_old - torch.trace(F_inv)):.20f}")
            selected[i_idx] = j
        
    return selected
    


def greedy_a_optimal(X, k, S0, device=None, dtype=torch.float32, verbose=False, early_stop=False, eps=1e-12, lam=0, add_S0=False):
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
    
    X = X.transpose(0, 1).to(device, dtype=dtype)
    d, n = X.shape
    print(d, n)
    assert k <= n

    # initialize A = reg * I -> A_inv = (1/reg) I
    # but we will *not* store full A_inv; we only need V = A_inv @ X initially
    A = X[:, S0] @ X[:, S0].T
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
        denom = 1.0 + inner
        # avoid division by zero or negative denom: set those decreases to -inf to skip
        valid = denom > eps
        # compute decreases safely
        decreases = torch.zeros(n, dtype=dtype, device=device)
        decreases[valid] = (normsq[valid]) / denom[valid]

        # mask out already selected
        decreases[~remaining_mask] = -float('inf')
        # pick best
        best_idx = int(torch.argmax(decreases).item())
        best_decrease = float(decreases[best_idx].item())

        # obtain v = V[:, best_idx], x = X[:, best_idx], alpha_star, denom_star
        v = V[:, best_idx]           # shape (d,)
        x = X[:, best_idx]
        denom_star = float(1.0 + (x.dot(v)).item())

        # Sherman-Morrison rank-1 update for V:
        # V <- V - (alpha_star / denom_star) * v * (v^T @ X)
        # compute s = v^T @ X -> shape (n,)
        s = v.unsqueeze(0).matmul(X)   # shape (1, n)
        factor = float(1.0 / denom_star)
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


def local_search_a_optimal_full(X, selected, data, output_dir="results/local_delta{0}/{1}.json", max_iters=100, F_inv=None, device="cuda", eps=1e-20, delta=1e-3, reg=1e7, dtype=torch.float32, mode="best"):
    """
    Local search for A-optimal design with Woodbury updates.
    Vectorized over both i in selected and j in not-selected.

    Args:
        X: [N, d] data matrix.
        selected: list or tensor of indices for current selection.
        max_iters: number of local search rounds.
        F_inv: current inverse Fisher matrix (d, d) or None.
        device: torch device.
        eps: numerical stability.
    Returns:
        selected: updated indices after local search
        F_inv: updated inverse Fisher matrix
    """
    
    X = X.to(device=device, dtype=dtype)
    N, d = X.shape
    selected = torch.tensor(selected, dtype=torch.long, device=device)

    if F_inv is None:
        F = X[selected].T @ X[selected]
        regI = reg * torch.eye(d, device=device, dtype=dtype)
        F_inv = torch.linalg.inv(F + regI)
        
    traces = []
    visited = torch.zeros(N, device=device, dtype=torch.bool)
    
    for _ in tqdm(range(max_iters), desc='local search'):
        trace_old = torch.trace(F_inv)
        traces.append(trace_old)
        # --- Step 1: compute all Fi_removed for i in S ---
        X_sel = X[selected]               # [k, d]
        U = F_inv @ X_sel.T               # [d, k]
        denom_i = 1.0 - torch.sum(X_sel * U.T, dim=1)  # [k]
        valid_mask = denom_i.abs() > eps

        Fi_removed_list = []
        trace_removed = []
        for idx, ok in enumerate(tqdm(valid_mask, desc='compute Fi_removed', leave=False)):
            if not ok:
                Fi_removed_list.append(None)
                trace_removed.append(float('inf'))
                continue
            x_i = X_sel[idx]
            ui = U[:, idx:idx+1]  # [d,1]
            Fi_removed = F_inv + (ui @ ui.T) / denom_i[idx]
            Fi_removed_list.append(Fi_removed)
            trace_removed.append(torch.trace(Fi_removed))
        trace_removed = torch.tensor(trace_removed, device=device, dtype=dtype)

        # --- Step 2: evaluate all candidate j for each Fi_removed ---
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[selected] = False
        candidates = torch.nonzero(mask, as_tuple=False).flatten()
        X_cand = X[candidates]  # [Nc, d]

        best_val = trace_old
        best_pair = None
        best_Finv_new = None

        for i_idx, Fi_removed in enumerate(tqdm(Fi_removed_list, desc='evaluate candidates', leave=False)):
            if Fi_removed is None:
                continue
            # [d, Nc]
            Uj = Fi_removed @ X_cand.T
            denom_j = 1.0 + torch.sum(X_cand * Uj.T, dim=1)  # [Nc]
            num_j = torch.sum(Uj * Uj, dim=0)                # [Nc]

            delta_tr = - num_j / (denom_j + eps)
            trace_new_all = trace_removed[i_idx] + delta_tr  # [Nc]

            val, j_idx = torch.min(trace_new_all, dim=0)
            if val < (1.0 - delta) * best_val:
                # store best swap
                best_val = val
                j = candidates[j_idx]
                x_j = X[j]
                denom_j_scalar = 1.0 + x_j @ (Fi_removed @ x_j)
                Fi_new = Fi_removed - (Fi_removed @ x_j[:, None] @ x_j[None, :] @ Fi_removed) / denom_j_scalar
                best_pair = (i_idx, j.item())
                best_Finv_new = Fi_new
                if mode == "first":
                    break
                
        if best_pair is None:
            print("No improvement!")
            break  # no improvement
        else:
            # apply swap
            i_idx, j = best_pair
            F_inv = best_Finv_new
            print(f"swap {selected[i_idx]} with {j}, trace: {trace_old:.20f} -> {torch.trace(F_inv):.20f}, diff = {(trace_old - torch.trace(F_inv)):.20f}")
            
            
            if visited[selected[i_idx]] == True:
                print(f"repeated swap: {selected[i_idx]}")
            visited[j] = True
            
            selected[i_idx] = j
        
        if (_ + 1) % 50 == 0:
            if not os.path.exists(f"results/local_delta{delta}"):
                os.mkdir(f"results/local_delta{delta}")
            print(f"saving checkpoint {_ + 1}")
            get_sample_json(data_list=data, output_file_path=output_dir.format(delta, _ + 1), indices=selected)

    return selected, traces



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
    weight = model.lm_head.weight.detach().cpu()
    print(weight, weight.shape)
    sum = torch.sum(weight).item()
    
    print(sum)
    d = int(weight.shape[1])
    C = int(weight.shape[0])
    print(d, C)
    mean = sum / d / C
    print(mean)
    weight = weight - mean
    print(weight)
    weight = weight * weight
    print(weight)
    from math import sqrt
    std = sqrt(torch.sum(weight).item() / d / C)
    print(std)


# python AoptTest.py --input data/tuluv2/tuluv2_data_en_80k.json --output results/tuluv2_AoptLocal_greedy_2k.json --output_2 results/tuluv2_AoptLocal_greedy_2k.json --cached_embeddings saves/embeddings_tuluv2_80k.pt --model model/Llama3.2-1B-Instruct --num_select 2000 --device cuda
