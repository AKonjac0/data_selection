from utils.utils import *
import torch.nn.functional as F
from time import time
import random

def compute_sequence_diag(x, omega_sketch):
    """
    x: [batch, seq_len, hidden_size]
    omega_pca: [r, hidden_size]
    return: U [batch, r, r], 每个序列累加后的 Fisher 矩阵平方根
    """
    batch_size, seq_len, d = x.shape
    r = omega_sketch.shape[0]
    # 1. logits: z = x @ omega_pca^T
    z = torch.einsum("bsd,rd->bsr", x, omega_sketch)   # [batch, seq_len, r]
    
    # 2. softmax 得到 pi
    pi = F.softmax(z, dim=-1)  # [batch, seq_len, r]
    
    # 3. M = diag(pi) - pi pi^T
    diag_pi = torch.diag_embed(pi)                          # [batch, seq_len, r, r]
    outer = pi.unsqueeze(-1) @ pi.unsqueeze(-2)             # [batch, seq_len, r, r]
    M = diag_pi - outer                                     # [batch, seq_len, r, r]

    # 4. 对 seq_len 累加
    M_sum = M.sum(dim=1)                                    # [batch, r, r]
    
    return M_sum

def load_diag(model, tokenizer, data_path, model_name='model/qwen2.5-0.5B-Instruct', device=None, dtype=torch.float32, cached_embeddings=None, save_embeddings_path=None, no_alpaca=False, batch_size=16, r=64):
    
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
        diag = load_embeddings(cached_embeddings, device=device)
        if not torch.is_tensor(diag):
            diag = torch.tensor(diag, dtype=dtype, device=device)
        else:
            diag = diag.to(device=device, dtype=dtype)
        return diag
    
    # 否则重新计算
    print(f"no diag cache found, recomputing diag using {model_name}")
    max_len = tokenizer.model_max_length
    diag = []
    K = []
    omega = model.lm_head.weight.data    # (C, d)
    print(omega.shape)
    omega_sketch = gaussian_sketch(omega, r)       # (r, d)
    print(omega_sketch.shape)
    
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
            max_length=max_len
        ).to(device)

        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )

            last_hidden_states = outputs.hidden_states[-1] # [batch, seq_len, hidden_size]
            diag_i = compute_sequence_diag(last_hidden_states, omega_sketch)
            diag.append(diag_i.cpu())
    
    diag = torch.cat(diag, dim=0)
    diag = np.array(diag.cpu())
    if save_embeddings_path is not None:
        if not torch.is_tensor(diag):
            diag = torch.tensor(diag, dtype=dtype, device=device)
        else:
            diag = diag.to(device=device, dtype=dtype)
        save_embeddings(diag, save_embeddings_path)
        print(f"Saved embeddings to {save_embeddings_path}")
    return diag

    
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
    sumX=0.0
    sumx=0.0

    import numpy as np
    import matplotlib.pyplot as plt

    
    # for i, sigma in enumerate(S):
    #     sumx += sigma*sigma

    # lst = []
    # for i, sigma in enumerate(S):
    #     sumX += sigma*sigma
    #     sumx -= sigma*sigma
    #     lst.append(sumx / sumX)

    # y = torch.tensor(lst).cpu().numpy()
    
    y = S.cpu().numpy()
    S = torch.log(S)
    z = S[10:-10].cpu().numpy()
    # print(y)
    # # 示例数组
    
    # # 如果你只给 y，横坐标会默认是 0,1,2,...
    # plt.plot(y, marker='o')   # marker='o' 表示把点画出来
    # plt.title("singular value of data X")
    # plt.xlabel("Index")
    # plt.ylabel("Value")
    # plt.grid(True)
    # plt.savefig("saves/imdb_X_singular.png")

    plt.plot(z, marker='o')   # marker='o' 表示把点画出来
    plt.xscale('log', base=2)
    plt.title("log-log singular value of data X")
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.grid(True)
    plt.savefig("saves/alpaca_X_singular_log-log.png")
    
    X_sketch = U[:, :d_new].T @ Xc
    return X_sketch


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


def greedy_a_optimal_diag(X, D, k, S0=None, device=None, dtype=torch.float32, verbose=False, early_stop=False, eps=1e-12, lam=0.0, add_S0=False):
    # device auto-select
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    X = X.transpose(0, 1).to(device, dtype=dtype)
    d, n = X.shape
    print(d, n)
    assert k <= n
    N, r, r_ = D.shape
    print(N, r)
    # initialize A = reg * I -> A_inv = (1/reg) I
    # but we will *not* store full A_inv; we only need V = A_inv @ X initially
    A = (X[:, S0]) @ X[:, S0].T
    B_S = D[S0].sum(0)
    regI = lam * torch.eye(A.shape[0], device=X.device)
    A_inv = torch.linalg.inv(A + regI)
    trace_Ainv = torch.trace(A_inv).item()
    V = A_inv @ X            # shape (d, n)

    print(f"initial S_0 trace: {trace_Ainv:.6f}")
    
    selected = []
    res_traces = []

    # boolean mask for remaining candidates (True = remaining)
    remaining_mask = torch.ones(n, dtype=torch.bool, device=device)
    if add_S0:
        remaining_mask[S0] = False
    num = k - len(S0) if add_S0 else k
    pbar = tqdm(range(num), desc='Select')
    for t in pbar:


        mats = B_S.unsqueeze(0) + D       # (M,r,r)
        # 正则化以防奇异
        # mats = mats + lam * I.unsqueeze(0)
        # 批量求逆
        mats_inv = torch.linalg.inv(mats)               # (M,r,r)
        # 计算 trace
        traceB = mats_inv.diagonal(offset=0, dim1=-2, dim2=-1).sum(-1)  # (M,)
        # 选择使 trace 最小的 candidate
        traceB[~remaining_mask] = float('inf')
# -----------------------------

        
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
        # decreases[~remaining_mask] = -float('inf')
        traceA = trace_Ainv - decreases
        traceA[~remaining_mask] = float('inf')
        
        traces = traceA * traceB
        # pick best
        
        
        best_idx = int(torch.argmin(traces).item())
        best_decrease = float(decreases[best_idx].item())

# -----------------------------
        B_S = B_S + D[best_idx]

# -----------------------------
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
        res_traces.append(traces[best_idx])
        remaining_mask[best_idx] = False
        
        # pbar.set_postfix(state=f"iter {t+1}: pick {best_idx}, decrease={best_decrease:.6e}, trace={trace_Ainv:.6e}")
        
    final_selected = S0 + selected if add_S0 else selected
    return final_selected, res_traces

# import torch

def reverse_greedy_a_opt(X, k, reg=1e-6, device=None, verbose=True, dtype=torch.float64):
    """
    反向贪心 A-optimal design。
    Args:
        X: torch.Tensor, shape (N, d), data rows are x_i (列向量视为 x_i)
        k: int, 希望最后保留的样本数
        reg: float, 初始正则化项，确保可逆
        device: str or torch.device, 若为 None 使用 X.device
        verbose: bool, 是否打印过程摘要
    Returns:
        kept_idx: list of indices (长度 k) to keep (sorted ascending)
        removed_order: list of indices removed in order
        tr_history: list of trace values after each removal (len N-k+1, first is initial trace)
    """
    if device is None:
        device = X.device
    X = X.to(device, dtype=dtype)
    N, d = X.shape
    assert 0 <= k < N, "需要 0 <= k < N"
    # 初始 A = X^T X + reg * I
    A = X.t() @ X
    A = A + reg * torch.eye(d, device=device, dtype=dtype)
    # 计算 A^{-1}
    A_inv = torch.linalg.inv(A)  # (d, d)
    trace_Ainv = torch.trace(A_inv).item()
    if verbose:
        print(f"初始 A 维度 {d}×{d}, trace(A^-1) = {trace_Ainv:.6f}")

    active = torch.arange(N, device=device)  # 当前 S 的索引（相对于原 X）
    removed_order = []
    tr_history = [trace_Ainv]

    # 每轮删除一个直到 len(active) == k
    iters = N - k
    eps = 1e-12
    for t in tqdm(range(iters), desc='reverse greedy'):
        m = active.shape[0]
        # X_active: (m, d)
        X_active = X[active]  # (m, d)
        # 计算 V = A_inv @ X_active.T  -> (d, m)
        V = A_inv @ X_active.t()  # (d, m)
        # alphas = x_j^T A_inv x_j  -> (m,)
        # compute via elementwise: each column j of V corresponds to A_inv @ x_j
        alphas = (X_active * V.t()).sum(dim=1)  # (m,)
        # numerators = ||A_inv x_j||^2 = sum of squares of each column of V
        numerators = (V**2).sum(dim=0)  # (m,)

        denoms = 1.0 - alphas  # (m,)
        # 避免数值问题：对于非常小的 denom，使用阈值（这相当于拒绝删除导致奇异的样本）
        small_mask = denoms.abs() < 1e-12
        # 对小 denom，我们把 delta 设置为 +inf 来避免选中（或可以加一个小偏移）
        denoms_safe = denoms.clone()
        denoms_safe[small_mask] = 1e-12 * torch.sign(denoms_safe[small_mask] + 1e-12)

        delta = numerators / denoms_safe  # (m,)
        # 若出现 denom 非正且很小，delta 可能为负/极大，通常删除会增大 trace; 
        # 为安全起见对 denoms <= 0 ，把 delta 设为 +inf （避免选择导致非正定 A）
        invalid_mask = denoms <= 0
        delta[invalid_mask] = float('inf')

        # 选取使 trace 增量最小的索引（在 active 中的位置）
        min_pos = int(torch.argmin(delta).item())
        chosen_idx = int(active[min_pos].item())  # 原始索引
        # 获取对应向量 v = A_inv @ x_j (长度 d)
        v = V[:, min_pos]  # (d,)
        alpha = alphas[min_pos].item()
        denom = 1.0 - alpha
        if denom <= 1e-12:
            # 极端数值情形: 为了继续算法，添加一点正则化再计算
            if verbose:
                print(f"iter {t}: denom ~ {denom:.3e}, 增加正则化并重算 A_inv")
            # 增加 reg
            jitter = max(1e-6, 1e-3 * abs(denom))
            A_inv = torch.linalg.inv(A + jitter * torch.eye(d, device=device))
            trace_Ainv = torch.trace(A_inv).item()
            tr_history.append(trace_Ainv)
            continue

        # 更新 A_inv: A_inv_new = A_inv + (v v^T) / (1 - alpha)
        outer = v.unsqueeze(1) @ v.unsqueeze(0)  # (d, d)
        A_inv = A_inv + outer / denom
        # 更新 trace
        delta_trace = (v @ v) / denom  # = numerators[min_pos]/denom
        trace_Ainv = trace_Ainv + float(delta_trace)
        # 记录并删除 chosen index from active
        removed_order.append(chosen_idx)
        active = torch.cat([active[:min_pos], active[min_pos+1:]]) if active.numel() > 1 else torch.empty(0, dtype=torch.long, device=device)
        tr_history.append(trace_Ainv)
        if verbose and ((t+1) % 100 == 0 or t == iters-1):
            print(f"iter {t+1}/{iters}: removed {chosen_idx}, new trace = {trace_Ainv:.6f}, remaining = {active.shape[0]}")

    kept_idx = sorted([int(i) for i in active.tolist()])  # 还剩下的索引（按升序）
    return kept_idx, removed_order, tr_history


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




if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy Aopt on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output_1', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--output_2', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--diag_model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--cached_diag', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_diag', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    # diag_model, diag_tokenizer = load_model(args.diag_model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float64, batch_size=16
    )
    n, d = embeddings.shape
    
        
    X_sketch_dim = 256
    emb = embeddings.transpose(0, 1)
    X = pca_sketch(emb, X_sketch_dim).transpose(0, 1)
    # X = embeddings
    # s = 1000
    # random.seed(42)
    # init = range(n)
    # S0 = random.sample(init, s)


    # print(omega_pca)
    # n, d = X.shape
    # print(n, d)
    # S0 = randomly_pivoted_qr_batch(X, d, seed=42)
    # print("selected initial indices:", S0)
    
    # alphas = torch.ones(n, dtype=torch.float64) 
    # selected, removed, traces = reverse_greedy_a_opt(X=X, k=args.num_select, reg=0, device=args.device, verbose=False, dtype=torch.float32)
    
    # print("selected indices:", selected)
    # # print("traces:", traces)
    # get_sample_json(data_list=data, output_file_path = args.output, indices=selected)


# python AoptLocal.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_1k_diag64.json --cached_diag saves/diag_alpaca_r=64.pt --cached_embeddings saves/embeddings_alpaca_bert_CLS_clean.pt --model model/bert-base-uncased --diag_model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda



# python AoptLocal.py --input data/tuluv2/tuluv2_data_en_80k.json --output results/alpaca_reverse_greedy_Aopt_1k.json --cached_embeddings saves/embeddings_alpaca_bert_CLS_clean.pt --model model/bert-base-uncased --num_select 1000 --device cuda

# python AoptLocal.py --input data/tuluv2/tuluv2_data_en_80k.json --output results/tuluv2_AoptLocal_greedy_2k.json --output_2 results/tuluv2_AoptLocal_greedy_2k.json --cached_embeddings saves/embeddings_tuluv2_80k.pt --model model/bert-base-uncased --num_select 2000 --device cuda
