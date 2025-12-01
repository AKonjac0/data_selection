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
    # print(S)
    # sumX=0.0
    # sumx=0.0

    # import numpy as np
    # import matplotlib.pyplot as plt

    
    # for i, sigma in enumerate(S):
    #     sumx += sigma*sigma

    # lst = []
    # for i, sigma in enumerate(S):
    #     sumX += sigma*sigma
    #     sumx -= sigma*sigma
    #     lst.append(sumx / sumX)

    # y = torch.tensor(lst[100:]).cpu().numpy()
    # print(y)
    # # # 示例数组
    
    # # # 如果你只给 y，横坐标会默认是 0,1,2,...
    # plt.plot(y, marker='o')   # marker='o' 表示把点画出来
    
    # plt.title("percent of energy preserved")
    # plt.xlabel("Index")
    # plt.ylabel("Value")
    # plt.grid(True)
    # plt.savefig("saves/energy.png")
    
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
    
    n = len(X)
    assert k <= n

    # initialize A = reg * I -> A_inv = (1/reg) I
    # but we will *not* store full A_inv; we only need V = A_inv @ X initially
    
    A = (X[:, S0]) @ X[:, S0].T
    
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


def greedy_a_optimal_token(X, k, S0, alphas, device=None, dtype=torch.float32, verbose=False, early_stop=False, eps=1e-12, lam=0, add_S0=False):
    """
    Greedy A-optimal selection (minimize trace((sum x x^T)^{-1})).
    Uses Woodbury to evaluate and update inverses efficiently.
    Returns: selected index list S (initial indices kept), final A matrix, final A_inv.
    """
    # prepare U_j = x_j.T (d x L_j)
    U_list = []
    for x in X:
        t = x.to(device).T
        U_list.append(t.contiguous())  # shape (d, L_i)
    d = U_list[0].shape[0]

    # initialize A = sum_{i in S0} U U^T + eps I
    if S0 is None:
        S0 = []
    S = []
    A = torch.eye(d, device=device) * lam
    for i in tqdm(S0, desc='init S0'):
        U = U_list[i]
        A = A + U @ U.T
    A_inv = torch.linalg.inv(A)
    traceA = float(A_inv.trace())
    print("init traveA: ", traceA)

    candidates = set(range(len(U_list)))
    for _ in tqdm(range(k), desc='aopt token'):
        best_j = None
        best_trace = float("inf")
        best_update = None  # cache for chosen candidate: (C, B_inv)
        # evaluate each candidate with Woodbury formula
        for j in tqdm(list(candidates), desc='evaluate candidates'):
            U = U_list[j]  # d x L
            C = A_inv @ U                # d x L
            # small matrix to invert: (I + U^T C) of size L x L
            B = torch.eye(U.shape[1], device=device) + U.T @ C
            try:
                B_inv = torch.linalg.inv(B)
            except RuntimeError:
                print("B not inversible")
                B_inv = torch.linalg.pinv(B)
            # delta trace = trace( C @ B_inv @ C.T )
            M = C @ (B_inv @ C.T)
            candidate_trace = traceA - float(M.trace())
            if candidate_trace < best_trace:
                best_trace = candidate_trace
                best_j = j
                best_update = (C, B_inv)
        if best_j is None:
            break
        # perform update: A_inv <- A_inv - C @ B_inv @ C.T
        C, B_inv = best_update
        A_inv = A_inv - C @ (B_inv @ C.T)
        # update A too (if user needs it)
        U = U_list[best_j]
        A = A + U @ U.T
        traceA = best_trace
        S.append(best_j)
        candidates.remove(best_j)
    return S, A, A_inv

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
    data, embeddings = load_data_and_tokenlist(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    X = embeddings
    n = len(X)
    L = 1024
    s = 512
    random.seed(42)
    init = range(n)
    S0 = random.sample(init, s)
    
    alphas = torch.ones(n, dtype=torch.float64) 
    selected, traces = greedy_a_optimal_token(X=X, k=args.num_select, S0=S0, alphas=alphas, dtype=torch.float32, device=args.device, verbose=False, early_stop=False, lam=0, add_S0=False)
    
    print("selected indices:", selected)
    print("traces:", traces)
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)


# python AoptLocal.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_1k_U8.json --cached_U saves/U_alpaca_r=8.pt --cached_embeddings saves/embeddings_alpaca_bert_CLS_clean.pt --model model/bert-base-uncased --U_model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda



# python AoptToken.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_AoptToken_1k.json --cached_embeddings saves/tokenlist_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

# python AoptLocal.py --input data/tuluv2/tuluv2_data_en_80k.json --output results/tuluv2_AoptLocal_greedy_2k.json --output_2 results/tuluv2_AoptLocal_greedy_2k.json --cached_embeddings saves/embeddings_tuluv2_80k.pt --model model/bert-base-uncased --num_select 2000 --device cuda
