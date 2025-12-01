from utils.utils import *
import torch.nn.functional as F
from time import time
import random
# def pca_sketch(X, d_new):
#     """
#     PCA-based sketch using SVD.
#     Args:
#       X: (d, N)
#       d_new: target dimension
#     Returns:
#       X_sketch: (d_new, N)
#     """
#     # center columns
#     Xc = X - X.mean(dim=1, keepdim=True)
#     # SVD
#     U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
#     # project onto top d_new PCs
#     X_sketch = U[:, :d_new].T @ Xc
#     return X_sketch


def compute_sequence_U(x, omega_pca):
    """
    x: [batch, seq_len, hidden_size]
    omega_pca: [r, hidden_size]
    return: U [batch, r, r], 每个序列累加后的 Fisher 矩阵平方根
    """
    batch_size, seq_len, d = x.shape
    r = omega_pca.shape[0]
    # 1. logits: z = x @ omega_pca^T
    z = torch.einsum("bsd,rd->bsr", x, omega_pca)   # [batch, seq_len, r]
    
    # 2. softmax 得到 pi
    pi = F.softmax(z, dim=-1)  # [batch, seq_len, r]
    
    # 3. M = diag(pi) - pi pi^T
    diag_pi = torch.diag_embed(pi)                          # [batch, seq_len, r, r]
    outer = pi.unsqueeze(-1) @ pi.unsqueeze(-2)             # [batch, seq_len, r, r]
    M = diag_pi - outer                                     # [batch, seq_len, r, r]

    # 4. 对 seq_len 累加
    M_sum = M.sum(dim=1)                                    # [batch, r, r]
    
    # 5. 对每个样本的 M_sum 取平方根 (SVD)
    U_, S, Vh = torch.linalg.svd(M_sum)                     # 批量 SVD
    
    sqrt_S = torch.sqrt(S)                                  # [batch, r]
    U = U_ @ torch.diag_embed(sqrt_S) @ Vh                  # [batch, r, r]
    
    return U


def compute_kron(x, U):
    # 5. 批量计算 Kronecker product U_i ⊗ x_i
    #    每个样本的结果: (r, r) ⊗ (d,) = (r*d, r)
    kron_list = []
    batch_size = int(U.shape[0])
    
    for i in tqdm(range(batch_size), desc='Kronecker'):
        kron_list.append(torch.kron(U[i], x[i].unsqueeze(0)))  # (r*d, r)

    kron = torch.stack(kron_list, dim=0)                       # [batch_size, r*d, r]

    return kron

def load_U(model, tokenizer, data_path, model_name='model/qwen2.5-0.5B-Instruct', device=None, dtype=torch.float32, cached_embeddings=None, save_embeddings_path=None, no_alpaca=False, batch_size=16, r=8):
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
        
    # Load data based on format
    if no_alpaca:
        # Load parquet file for Wikipedia data
        print(f"Loading other data from {data_path}")
        data = None
    else:
        # Load JSON file for Alpaca data
        print(f"Loading Alpaca data from {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    
    # 优先从缓存加载embedding
    if cached_embeddings is not None and os.path.exists(cached_embeddings):
        print(f"Loading cached embeddings from {cached_embeddings}")
        U = load_embeddings(cached_embeddings, device=device)
        if not torch.is_tensor(U):
            U = torch.tensor(U, dtype=dtype, device=device)
        else:
            U = U.to(device=device, dtype=dtype)
        return U
    
    # 否则重新计算
    print(f"no U cache found, recomputing U using {model_name}")
    max_len = tokenizer.model_max_length
    U = []
    K = []
    omega = model.lm_head.weight.data    # (C, d)
    print(omega.shape)
    omega_pca = pca_sketch(omega, r)       # (r, d)
    print(omega_pca.shape)
    
    # 先构造 full_text 列表
    texts = []
    for item in tqdm(data, desc='Preprocess'):
        if no_alpaca:
            # Handle other data format
            # Assuming Wikipedia parquet has 'text' column
            text = item.get('text', '').strip()
            if not text:
                continue
            full_text = text
        else:
            instruction = item.get('instruction', '')
            input = item.get('input', '')
            output = item.get('output', '')
            # 组合instruction、input和output
            full_text = f"Instruction: {instruction} Input: {input} Output: {output}"
        texts.append(full_text)


    
    # for text in tqdm(texts, desc="Embedding"):
    #     inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False, truncation=True, padding=True, max_length=max_len)
    #     input_ids = inputs['input_ids'].to(device)
    #     attention_mask = inputs['attention_mask'].to(device)
    #     with torch.no_grad():
    #         outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    #         last_hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
    #         # 根据attention_mask进行池化
    #         mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size())
    #         masked_hidden = last_hidden_states * mask_expanded
    #         # 计算平均池化
    #         sum_hidden = masked_hidden.sum(dim=1)  # [batch_size, hidden_size]
    #         count_mask = attention_mask.sum(dim=1, keepdim=True)  # [batch_size, 1]
    #         avg_embedding = sum_hidden / count_mask  # [batch_size, hidden_size]
    #     embeddings.append(avg_embedding.squeeze(0).cpu().numpy())
    

    print("max_len: ", max_len)
    tokenizer.pad_token = tokenizer.eos_token
    for start in tqdm(range(0, len(texts), batch_size), desc="Embeddings"):
        end = min(start + batch_size, len(texts))
        batch_texts = texts[start:end]

        inputs = tokenizer(
            batch_texts,
            return_tensors='pt',
            # add_special_tokens=False,
            truncation=True,
            padding=True,
            max_length=256
        ).to(device)

        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']

        with torch.no_grad():
            # t0 = time()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            # t1 = time()
            # print(t1-t0)
            # t0=t1
            last_hidden_states = outputs.hidden_states[-1] # [batch, seq_len, hidden_size]
            U_i = compute_sequence_U(last_hidden_states, omega_pca)
            U.append(U_i.cpu())
    
    U = torch.cat(U, dim=0)
    U = np.array(U.cpu())
    if save_embeddings_path is not None:
        if not torch.is_tensor(U):
            U = torch.tensor(U, dtype=dtype, device=device)
        else:
            U = U.to(device=device, dtype=dtype)
        save_embeddings(U, save_embeddings_path)
        print(f"Saved embeddings to {save_embeddings_path}")
    return U

    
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
    print(S)
    import numpy as np
    import matplotlib.pyplot as plt
    y = S.cpu().numpy()
    # 示例数组
    
    # 如果你只给 y，横坐标会默认是 0,1,2,...
    plt.plot(y, marker='o')   # marker='o' 表示把点画出来
    
    plt.title("sigular value of linear layer omega")
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.grid(True)
    plt.savefig("saves/omega_sigular.png")
    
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

def pivoted_cholesky(K, k):
    """
    Pivoted Cholesky style initialization.
    Args:
      K: [N, r, rd], each sample matrix
      k: number of selections
    Returns:
      selected: list of indices
    """
    N, m, r = K.shape
    # flatten each K_i to vector for simplicity
    K_flat = K.reshape(N, -1)  # [N, r*m]

    # initial diagonal = squared norm
    delta = (K_flat ** 2).sum(dim=1)  # [N]

    selected = []
    for _ in tqdm(range(k), desc='cholesky'):
        # pick max residual
        idx = torch.argmax(delta).item()
        selected.append(idx)

        # pivot vector
        pivot = K_flat[idx]  # [r*m]
        pivot_norm = delta[idx].clamp(min=1e-12)  # avoid /0

        # update residuals
        proj = (K_flat @ pivot) / pivot_norm.sqrt()  # [N]
        delta = delta - proj**2
        delta = torch.clamp(delta, min=0.0)

    return selected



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


def greedy_a_optimal_kronecker(K, k, S0=None, device=None, dtype=torch.float32,
                               verbose=False, early_stop=False, eps=1e-12, lam=0.0, add_S0=False):
    """
    Greedy A-optimal selection for K \in R^{N x (rd) x r}, each sample K_i is (rd x r).
    Select k indices to minimize trace((sum_{i in S} K_i K_i^T + lam I)^{-1}).

    Args:
      K: tensor [N, rd, r]
      k: number to select (final selection size if add_S0=False, otherwise additional)
      S0: list of initial indices (can be None or empty)
      device, dtype: torch device/dtype
      eps: small jitter for S inversion
      lam: regularization weight (A <- A + lam * I)
      add_S0: if True, treat entries in S0 as already selected and select additional (k - len(S0))
    Returns:
      final_selected: list of selected indices
      traces: list of trace(A_inv) after each selection step (starting from initial)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    K = K.to(device=device, dtype=dtype)
    N, rd, r = K.shape
    assert k <= N, "k must be <= N"

    if S0 is None:
        S0 = []

    # 1) 初始化 A = sum_{i in S0} K_i K_i^T
    A = torch.zeros((rd, rd), device=device, dtype=dtype)
    if len(S0) > 0:
        for idx in S0:
            Ki = K[idx]  # [rd, r]
            A += Ki @ Ki.T
    # add regularization
    if lam != 0:
        A = A + lam * torch.eye(rd, device=device, dtype=dtype)

    # 2) A_inv
    # ensure A is PD by adding small jitter if needed
    try:
        A_inv = torch.linalg.inv(A)
    except RuntimeError:
        print("A not inversible")
        A = A + 1e-3 * torch.eye(rd, device=device, dtype=dtype)
        A_inv = torch.linalg.inv(A)

    trace_Ainv = float(torch.trace(A_inv).item())
    print("initial trace:", trace_Ainv)
    # 3) precompute V_all = A_inv @ K_i  for all i  -> shape [N, rd, r]
    #    (so V_all[i] = A_inv @ K[i])
    A_inv_unsq = A_inv.unsqueeze(0)            # [1, rd, rd]
    V_all = torch.matmul(A_inv_unsq, K)        # broadcasting -> [N, rd, r]

    if verbose:
        print(f"Initial trace(A_inv): {trace_Ainv:.6e}, A shape: {A.shape}, V_all shape: {V_all.shape}")

    # mask of remaining candidates
    remaining_mask = torch.ones(N, dtype=torch.bool, device=device)
    if add_S0:
        for idx in S0:
            remaining_mask[idx] = False

    num_to_select = k - len(S0) if add_S0 else k
    num_to_select = max(0, num_to_select)
    selected = []
    traces = [trace_Ainv]

    pbar = tqdm(range(num_to_select), desc="Select") if num_to_select > 0 else []

    for _ in pbar:
        # 4) For all candidates i, compute:
        #    M_i = K_i^T @ V_i  ( = K_i^T @ A_inv @ K_i )  -> [N, r, r]
        #    S_i = I_r + M_i
        #    VtV_i = V_i^T @ V_i -> [N, r, r]
        #    decrease_i = trace( S_i^{-1} @ VtV_i )

        # batch M: K.transpose(0,2,1) shape [N, r, rd]  @ V_all [N, rd, r] -> [N, r, r]
        M = torch.matmul(K.transpose(1, 2), V_all)   # [N, r, r]
        # assert M.shape[1] == r
        # S = I + M
        I_r = torch.eye(r, device=device, dtype=dtype).unsqueeze(0)  # [1, r, r]
        S = M + I_r  # [N, r, r]

        # VtV
        VtV = torch.matmul(V_all.transpose(1, 2), V_all)  # [N, r, r]

        # safe invert S with jitter if needed
        # add eps to diagonal for numerical stability before inversion
        S_reg = S + eps * I_r

        # compute S_inv in batch
        # if r is small, direct batch inverse is OK
        try:
            S_inv = torch.linalg.inv(S_reg)  # [N, r, r]
        except RuntimeError:
            # as fallback, invert per-sample (slower) with try/except
            S_inv = torch.zeros_like(S_reg)
            for i in range(N):
                try:
                    S_inv[i] = torch.linalg.inv(S_reg[i])
                except RuntimeError:
                    S_inv[i] = torch.linalg.pinv(S_reg[i])

        # compute decreases: temp = S_inv @ VtV -> [N, r, r], decrease = trace(temp)
        temp = torch.matmul(S_inv, VtV)                     # [N, r, r]
        decreases = torch.diagonal(temp, dim1=1, dim2=2).sum(dim=1)  # [N]

        # mask out already selected / invalid candidates
        decreases[~remaining_mask] = -float('inf')

        # pick best candidate (max decrease)
        best_idx = int(torch.argmax(decreases).item())
        best_decrease = float(decreases[best_idx].item())

        if best_decrease == -float('inf'):
            # no viable candidate left
            break

        # 5) Update A_inv and V_all using Woodbury:
        #    A_inv_new = A_inv - V_i @ S_i^{-1} @ V_i^T
        # where V_i = V_all[best_idx] [rd, r]
        V_i = V_all[best_idx]            # [rd, r]
        S_inv_i = S_inv[best_idx]        # [r, r]
        K_i = K[best_idx]                # [rd, r]

        # update A_inv
        # delta = V_i @ (S_inv_i @ V_i.T)  -> [rd, rd]
        delta = V_i @ (S_inv_i @ V_i.transpose(0,1))
        A_inv = A_inv - delta

        # update trace
        trace_Ainv = trace_Ainv - best_decrease

        # update V_all for all j:
        # V_all_new_j = V_all_j - V_i @ S_inv_i @ (K_i^T @ V_all_j)
        # compute G_all_j = K_i^T @ V_all_j  -> [N, r, r]
        K_i_T = K_i.transpose(0,1).unsqueeze(0)   # [1, r, rd]
        G_all = torch.matmul(K_i_T, V_all)        # [N, r, r]

        # H_all = S_inv_i @ G_all  -> [N, r, r]   (S_inv_i broadcasted)
        H_all = torch.matmul(S_inv_i.unsqueeze(0), G_all)  # [N, r, r]

        # V_all <- V_all - V_i @ H_all  ;  V_i.unsqueeze(0) shape [1, rd, r] will broadcast
        V_all = V_all - torch.matmul(V_i.unsqueeze(0), H_all)  # [N, rd, r]

        # mark selected
        selected.append(best_idx)
        remaining_mask[best_idx] = False
        traces.append(trace_Ainv)

        if verbose:
            pbar.set_postfix({'best_idx': best_idx, 'decrease': best_decrease, 'trace': trace_Ainv})

        # optional early stop based on small improvement
        # if early_stop and best_decrease <= 1e-12:
        #     break

    final_selected = (S0 + selected) if add_S0 else selected
    return final_selected, traces








if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy Aopt on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output_1', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--output_2', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--U_model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--cached_U', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_U', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    # U_model, U_tokenizer = load_model(args.U_model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float64, batch_size=16
    )
    n, d = embeddings.shape
    # print(embeddings, n, d)
    # embeddings = embeddings * embeddings
    # print(embeddings)
    # embedding = torch.sum(embeddings, dim=1)
    # print(embedding)

    # embedding = torch.sqrt(embedding)
    # print(embedding)
    # sum = torch.sum(embedding) / n
    # print(sum)

    # U = load_U(
    #     U_model, U_tokenizer, 
    #     args.input, model_name=args.U_model, device=args.device,
    #     cached_embeddings=args.cached_U, save_embeddings_path=args.save_U,
    #     no_alpaca=args.no_alpaca, dtype=torch.float64, batch_size=32
    # )
        
    # X_sketch_dim = 256
    # emb = embeddings.transpose(0, 1)
    # X = pca_sketch(emb, X_sketch_dim).transpose(0, 1)
    # random.seed(42)
    # init = range(n)
    # S0 = random.sample(init, X_sketch_dim)

    
    # save_embeddings(kron, "saves/K_alpaca_r=8.pt")

    # n, d = X.shape
    # print(n, d)
    # S0 = randomly_pivoted_qr_batch(X, d, seed=42)
    # print("selected initial indices:", S0)
    
    alphas = torch.ones(n, dtype=torch.float64) 
    selected, traces = greedy_a_optimal(X=X, k=args.num_select, S0=S0, alphas=alphas, dtype=torch.float64, device=args.device, verbose=False, early_stop=False, lam=0, add_S0=False)
    
    # selected, traces = greedy_a_optimal_kronecker(K=kron, k=args.num_select, S0=S0, dtype=torch.float32, device=args.device, verbose=False, early_stop=False, lam=0, add_S0=False)
    print("selected indices:", selected)
    print("traces:", traces)
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)


# python AoptLocal.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_1k_U8.json --cached_U saves/U_alpaca_r=8.pt --cached_embeddings saves/embeddings_alpaca_bert_CLS_clean.pt --model model/bert-base-uncased --U_model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda



# python AoptLocal.py --input data/alpaca/alpaca_data_en_52k.json --output results/test.json --cached_embeddings saves/embeddings_alpaca_bert_CLS_clean.pt --model model/bert-base-uncased --num_select 1000 --device cuda

# python AoptLocal.py --input data/tuluv2/tuluv2_data_en_80k.json --output results/tuluv2_AoptLocal_greedy_2k.json --output_2 results/tuluv2_AoptLocal_greedy_2k.json --cached_embeddings saves/embeddings_tuluv2_80k.pt --model model/bert-base-uncased --num_select 2000 --device cuda
