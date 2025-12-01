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


def random_pivot_qr(X_tilde, seed=None, eps=1e-12, device="cuda", dtype=torch.float32):
    """
    Randomly pivoted QR (Algorithm 3.1 style)
    Inputs:
      X_tilde: (N, m) torch tensor
      seed: int or None, for reproducibility
    Returns:
      S0: list of selected indices of length <= m
    """
    N, d = X_tilde.shape
    U = X_tilde.clone()
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    S = []
    taken = torch.zeros(N, dtype=torch.bool, device=device)

    for _ in tqdm(range(d), desc='random QR pivoting'):
        # (i) 计算各行范数^2，并在未选集合上按 p_i ∝ ||u_i||^2 采样
        row_norm2 = (U * U).sum(dim=1)                 # (N,)
        row_norm2 = row_norm2.masked_fill(taken, 0.0)
        total = row_norm2.sum()
        if total <= eps:
            break
        probs = row_norm2 / total
        i = torch.multinomial(probs, 1, replacement=False, generator=gen).item()

        # (ii) 更新 S 与残差矩阵
        S.append(i)
        taken[i] = True
        x = U[i]                                        # (m,)
        denom = x.dot(x).clamp_min(eps)                 # scalar
        c = U @ x.unsqueeze(1)                          # (N,1)
        U = U - (c / denom) @ x.unsqueeze(0)            # N×m  -  (N×1)(1×m)

    return S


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


# def solve_relaxation(X, k, lr=1e-2, steps=500, eps=1e-6):
#     """
#     Deterministic convex relaxation solver for A-optimal design.
#     Args:
#         X: (d, N) data matrix, columns are samples
#         k: number of points to select (sum constraint on w)
#         lr: learning rate
#         steps: gradient descent steps
#     Returns:
#         w: optimized weights (N,)
#     """
#     d, N = X.shape
#     device, dtype = X.device, X.dtype
    
#     # 初始化 w 参数 (logits)
#     logits = torch.zeros(N, device=device, dtype=dtype, requires_grad=True)
#     opt = torch.optim.Adam([logits], lr=lr)

#     for t in range(steps):
#         # simplex 约束：w >= 0, sum = k
#         w = torch.softmax(logits, dim=0) * k

#         # A(w) = X diag(w) X^T
#         A = X @ (w.unsqueeze(0) * X.T)  # d×d
#         regI = eps * torch.eye(d, device=device, dtype=dtype)
#         A = A + regI

#         # 确定性 trace
#         A_inv = torch.linalg.inv(A)
#         loss = torch.trace(A_inv)

#         opt.zero_grad()
#         loss.backward()
#         opt.step()

#     w = torch.softmax(logits, dim=0) * k
#     return w.detach()

# def volume_sampling(X, k, is_topk=False, eps=1e-6):
#     """
#     Projected Volume Sampling (PVS) with optional top-k deterministic selection.
    
#     Args:
#         X: (d, N) data matrix, columns are samples
#         k: number of points to select
#         is_topk: if True, select top-k by probability instead of sampling
#         eps: numerical stability
#     Returns:
#         idx: list of selected indices
#     """
#     d, N = X.shape
#     device, dtype = X.device, X.dtype

#     # Compute probabilities proportional to leverage scores (||X^T (XX^T)^{-1/2}||^2)
#     # First compute Gram matrix
#     G = X @ X.T + eps * torch.eye(d, device=device, dtype=dtype)
#     G_inv = torch.linalg.inv(G)

#     # Leverage scores
#     scores = torch.sum((X.T @ G_inv) * X.T, dim=1)  # shape (N,)
#     probs = scores / scores.sum()

#     if is_topk:
#         # deterministic top-k selection
#         idx = torch.topk(probs, k).indices.tolist()
#     else:
#         # stochastic sampling without replacement
#         idx = torch.multinomial(probs, k, replacement=False).tolist()
    
#     return idx

def greedy_a_optimal(X, k, S0=None, reg=None, device=None, dtype=torch.float32, verbose=False, early_stop=False, eps=1e-12, recompute=20):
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
    
    X = X.transpose(0, 1).to(device=device, dtype=dtype)
    d, n = X.shape
    print(d, n)
    assert k <= n

    # initialize A = reg * I -> A_inv = (1/reg) I
    # but we will *not* store full A_inv; we only need V = A_inv @ X initially
    if S0 is None:
        S0 = []
        A = torch.zeros(d, d, device=device, dtype=dtype)
    else:
        print("found initial set S0")
        A = X[:, S0] @ X[:, S0].T
    regI = reg * torch.eye(A.shape[0], device=device, dtype=dtype)
    A_inv = torch.linalg.inv(A + regI)
    trace_Ainv = torch.trace(A_inv).item()
    V = A_inv @ X            # shape (d, n)

    print(f"initial trace: {trace_Ainv}")
    
    selected = []
    traces = []

    # boolean mask for remaining candidates (True = remaining)
    remaining_mask = torch.ones(n, dtype=torch.bool, device=device)

    
    for t in tqdm(range(k - len(S0)), desc='Select'):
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

        if (best_decrease <= 0 or not remaining_mask[best_idx]) and early_stop:
            if verbose:
                print(f"stop at iter {t}: no positive decrease found")
            break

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

        if verbose:
            print(f"iter {t+1}: pick {best_idx}, decrease={best_decrease:.6e}, trace={trace_Ainv:.6e}")

    return S0 + selected, traces


def local_search_a_optimal_full(X, selected, max_iters=100, F_inv=None, device="cuda", eps=1e-20, delta=1e-3, reg=1e7, dtype=torch.float32):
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

        if best_pair is None:
            print("No improvement!")
            break  # no improvement
        else:
            # apply swap
            i_idx, j = best_pair
            F_inv = best_Finv_new
            print(f"swap {selected[i_idx]} with {j}, trace: {trace_old:.20f} -> {torch.trace(F_inv):.20f}, diff = {(trace_old - torch.trace(F_inv)):.20f}")
            selected[i_idx] = j

        
            

    return selected, traces


def greedy_a_optimal_origin(X, k, reg=1e-6, device=None, dtype=torch.float32, verbose=False, early_stop=False):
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

    # convert inputs to torch on device
    if not torch.is_tensor(X):
        X = torch.tensor(X, dtype=dtype, device=device)
    else:
        X = X.to(device=device, dtype=dtype)
    
    
    X = X.transpose(0, 1)
    d, n = X.shape
    print(d, n)
    
    assert k <= n

    # initialize A = reg * I -> A_inv = (1/reg) I
    # but we will *not* store full A_inv; we only need V = A_inv @ X initially
    V = (1.0 / reg) * X.clone()   # shape (d, n)
    trace_Ainv = float(d / reg)

    selected = []
    traces = []

    # boolean mask for remaining candidates (True = remaining)
    remaining_mask = torch.ones(n, dtype=torch.bool, device=device)

    eps = 1e-12

    for t in tqdm(range(k), desc='Select'):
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

        if (best_decrease <= 0 or not remaining_mask[best_idx]) and early_stop:
            if verbose:
                print(f"stop at iter {t}: no positive decrease found")
            break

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

        if verbose:
            print(f"iter {t+1}: pick {best_idx}, decrease={best_decrease:.6e}, trace={trace_Ainv:.6e}")

    return selected, traces



def greedy_a_optimal_token(X, k, S0=None, reg=None, device=None, dtype=torch.float32, verbose=False, early_stop=False, eps=1e-12):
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
    n = len(X)
    d = X[0].shape[1]
    assert k <= n

    A = torch.zeros(d, d, device=device, dtype=dtype)
    if S0 is None:
        S0 = []
    else:
        print("found initial set S0")
        # A = X[:, S0] @ X[:, S0].T
        for xi in tqdm(X):
            A = A + xi.T @ xi
    regI = reg * torch.eye(d, device=device, dtype=dtype)
    A_inv = torch.linalg.inv(A + regI)
    trace_Ainv = torch.trace(A_inv).item()
    

    print(f"initial trace: {trace_Ainv}")
    
    selected = []
    traces = []

    # boolean mask for remaining candidates (True = remaining)
    remaining_mask = torch.ones(n, dtype=torch.bool, device=device)

    decreases = torch.zeros(n, dtype=dtype, device=device)
    for t in tqdm(range(k - len(S0)), desc='Select'):
        for i, xi in enumerate(tqdm(X, desc='evaluate candidates')):
            xiAinv = xi @ A_inv # L x d
            Ainvxi = A_inv @ xi.T # d x L
            mid = torch.linalg.inv(torch.eye(xi.shape[0], device=device, dtype=dtype) + xiAinv @ xi.T)
            delta = Ainvxi @ mid
            delta = delta @ xiAinv
            tr = torch.trace(delta).item()
            if remaining_mask[i]:
                decreases[i] = tr
            else:
                decreases[i] = float('inf')
            
        # pick best
        best_idx = int(torch.argmax(decreases).item())
        best_decrease = float(decreases[best_idx].item())
        x = X[best_idx]
        trace_Ainv -= best_decrease
        
        xAinv = x @ A_inv 
        Ainvx = A_inv @ x.T 
        mid = torch.linalg.inv(torch.eye(x.shape[0], device=device, dtype=dtype) + xAinv @ x.T)
        delta = Ainvx @ mid
        delta = delta @ xAinv
        A_inv = A_inv - delta
        

        # record
        selected.append(best_idx)
        traces.append(trace_Ainv)
        remaining_mask[best_idx] = False

    return S0 + selected, traces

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

    # model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_tokenlist(
        model=None, tokenizer=None, 
        data_path=args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    
        # sketch_dim = 64
        # emb = embeddings.transpose(0, 1)
        # X = pca_sketch(emb, sketch_dim).transpose(0, 1)
        # n, d = X.shape
            # x_star = solve_relaxation(X, k=args.num_select, step=5000, lr=0.05)
            # U = X * x_star.sqrt().unsqueeze(1)
            
            # S0 = volume_sampling(U, t=args.num_select)  # |S0| = k
            # print("CP solution:", x_star)
            # print("selected initial:", S0)
            # print("selected number:", len(S0))
            # get_sample_json(data_list=data, output_file_path = args.output_1, indices=S0)
            
            
            # S0 = volume_sampling(U, t=d)  # |S0| = d
            # print("CP solution:", x_star)
            # print("selected initial:", S0)
            # print("selected number:", len(S0))
        
        # print("start QR decomposition")
        # S0 = random_pivot_qr(X)
        # print("finish QR decomposition")
        # print("selected initial indices:", S0)
    reg=1e7
    X = embeddings
    selected, traces = greedy_a_optimal_token(X=X, k=args.num_select, S0=None, reg=reg, dtype=torch.float32, device=args.device, verbose=False, early_stop=False, eps=1e-12)
        # selected, traces = greedy_a_optimal_origin(X=embeddings, k=args.num_select, reg=1e8, dtype=torch.float64, verbose=False, early_stop=False)
    print("selected indices:", selected)
    print("traces:", traces)
    get_sample_json(data_list=data, output_file_path = args.output_2, indices=selected)

        # selected_new, traces = local_search_a_optimal_full(X, selected, dtype=torch.float32, device=args.device, delta=1e-8, eps=1e-14, reg=reg, max_iters=20)
        # print("selected indices:", selected_new)
        # print("traces:", traces)
        # get_sample_json(data_list=data, output_file_path = args.output, indices=selected_new)


# python Aopt_PCA_PVS_greedy_local.py --input data/alpaca/alpaca_data_en_52k.json  --output_2 results/alpaca_Aopt_1k_reg1e7_greedy.json --output results/alpaca_Aopt_1k_reg1e7_greedy_local20.json --cached_embeddings saves/tokenlist_alpaca.pt --model model/bert-base-uncased --num_select 1000 --device cuda
