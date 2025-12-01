import torch.nn.functional as F
import json
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from tqdm import tqdm
import os
import math
import numpy as np
import time
import pandas as pd

MODEL = None
TOKENIZER = None


# --------------------

def load_model(model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None):
    global MODEL, TOKENIZER
    if MODEL is not None and TOKENIZER is not None:
        return MODEL, TOKENIZER
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading model {model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    model.to(device)
    MODEL = model
    TOKENIZER = tokenizer
    return model, tokenizer

def save_embeddings(embeddings, save_path):
    torch.save(embeddings, save_path)

def load_embeddings(load_path, device=None):
    return torch.load(load_path, map_location=device)

def load_data_and_embeddings(data_path, model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None, cached_embeddings=None, save_embeddings_path=None, no_alpaca=False):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load data based on format
    if no_alpaca:
        # Load parquet file for Wikipedia data
        print(f"Loading Wikipedia data from {data_path}")
        df = pd.read_parquet(data_path)
        # Convert DataFrame to list of dictionaries
        data = df.to_dict('records')
    else:
        # Load JSON file for Alpaca data
        print(f"Loading Alpaca data from {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    
    # 优先从缓存加载embedding
    if cached_embeddings is not None and os.path.exists(cached_embeddings):
        print(f"Loading cached embeddings from {cached_embeddings}")
        embeddings = load_embeddings(cached_embeddings, device=device)
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        return data, embeddings
    
    # 否则重新计算
    print(f"no embedding cache found, recomputing embedding using {model_name}")
    model = MODEL
    tokenizer = TOKENIZER
    max_len = tokenizer.model_max_length
    embeddings = []
    
    for item in tqdm(data, desc='Embedding'):
        if no_alpaca:
            # Handle Wikipedia data format
            # Assuming Wikipedia parquet has 'text' column
            text = item.get('text', '').strip()
            if not text:
                continue
            full_text = text
        else:
            # Handle Alpaca data format
            instruction = item.get('instruction', '').strip()
            input_text = item.get('input', '').strip()
            output_text = item.get('output', '').strip()
            if input_text:
                prompt = instruction + '\n' + input_text
            else:
                prompt = instruction
            full_text = prompt + '\n' + output_text
        
        # 获取最后一层的hidden states
        inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=max_len)
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            # 获取最后一层的hidden states
            last_hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
            # 使用平均池化获取整个序列的embedding
            # 根据attention_mask进行平均池化
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size())
            masked_hidden = last_hidden_states * mask_expanded
            # 计算平均池化
            sum_hidden = masked_hidden.sum(dim=1)  # [batch_size, hidden_size]
            count_mask = attention_mask.sum(dim=1, keepdim=True)  # [batch_size, 1]
            avg_embedding = sum_hidden / count_mask  # [batch_size, hidden_size]
            embedding = avg_embedding.squeeze(0).cpu().numpy()
        embeddings.append(embedding)
    embeddings = np.stack(embeddings)
    if save_embeddings_path is not None:
        save_embeddings(torch.from_numpy(embeddings), save_embeddings_path)
        print(f"Saved embeddings to {save_embeddings_path}")
    return data, embeddings


# def a_optimal_greedy_selection_fullbatch(X, model, t=1000, k=10240, lambda_reg=1e-3, device='cuda',
#                                          dtype=torch.float32, batch_size=4, batch_candidates=8):
#     """
#     Args:
#         X: torch.Tensor [n, d], embeddings
#         model: AutoModelForCausalLM object
#         t: number of points to select
#         k: sketch dimension
#         lambda_reg: regularization
#         device: 'cuda' or 'cpu'
#         batch_size: batch size for computing B_i sketch
#         batch_candidates: batch size for candidate evaluation in greedy
#     Returns:
#         selected_indices: list of length t
#     """
#     # device auto-select
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     elif isinstance(device, str):
#         device = torch.device(device)

#     # convert inputs to torch on device
#     if not torch.is_tensor(X):
#         X = torch.tensor(X, dtype=dtype, device=device)
#     else:
#         X = X.to(device=device, dtype=dtype)
#     n, d = X.shape
#     print(n, d)
#     X = X.to(device)
    


#     # print(model.config.vocab_size)
#     # print(model.lm_head)
    

    
#     linear_layer = model.lm_head
    
#     W = linear_layer.weight.to(device)  # [C, d]
#     C = W.shape[0]

#     print(C, W.shape[1])

#     # 随机投影矩阵 R: k x C
#     R = torch.randn(k, C, device=device) / (k ** 0.5)

#     # 计算 B_i sketch
#     B_sketch_list = []
#     for start in tqdm(range(0, n, batch_size), desc='Sketching'):
#         end = min(n, start + batch_size)
#         X_batch = X[start:end]  # [b, d]
#         logits = X_batch @ W.T  # [b, C]
#         pi = F.softmax(logits, dim=1)  # [b, C]

#         # 投影
#         R_pi = R @ pi.T           # [k, b]
#         diag_term = (R ** 2) @ pi.T  # [k, b]

#         B_i_sketch = torch.zeros(end - start, k, k, device=device)
#         for j in tqdm(range(end - start), desc='compute batch B_i', leave=False):
#             diag_matrix = torch.diag(diag_term[:, j])
#             outer_matrix = torch.outer(R_pi[:, j], R_pi[:, j])
#             B_i_sketch[j] = diag_matrix - outer_matrix
#         B_sketch_list.append(B_i_sketch)
#         del X_batch, logits, pi, R_pi, diag_term  # 释放显存
#         torch.cuda.empty_cache()
#     B_sketch = torch.cat(B_sketch_list, dim=0)  # [n, k, k]

#     # 贪心选择 t 个点
#     selected_indices = []
#     M = lambda_reg * torch.eye(k, device=device)
#     M_inv = (1 / lambda_reg) * torch.eye(k, device=device)
#     remaining = torch.arange(n, device=device)

#     for step in tqdm(range(t), desc='Selecting'):
#         max_gain = -float('inf')
#         best_i = None

#         # 分批计算候选增益
#         for start in range(0, len(remaining), batch_candidates):
#             end = min(len(remaining), start + batch_candidates)
#             batch_idx = remaining[start:end]
#             B_batch = B_sketch[batch_idx]  # [b, k, k]

#             I_k = torch.eye(k, device=device)
#             MB = torch.matmul(M_inv.unsqueeze(0), B_batch)  # [b, k, k]
#             temp_inv = torch.linalg.inv(I_k.unsqueeze(0) + MB)  # [b, k, k]
#             M_new_inv = M_inv.unsqueeze(0) - torch.matmul(MB, torch.matmul(temp_inv, M_inv.unsqueeze(0)))  # [b, k, k]
#             gains = torch.trace(M_inv).repeat(len(batch_idx)) - M_new_inv.diagonal(dim1=1, dim2=2).sum(dim=1)

#             batch_max, batch_argmax = torch.max(gains, dim=0)
#             if batch_max > max_gain:
#                 max_gain = batch_max.item()
#                 best_i = batch_idx[batch_argmax].item()

#             del B_batch, MB, temp_inv, M_new_inv, gains
#             torch.cuda.empty_cache()

#         # 更新 M 和 M_inv
#         B_best = B_sketch[best_i]
#         MB = M_inv @ B_best
#         temp_inv = torch.linalg.inv(I_k + MB)
#         M_inv = M_inv - MB @ temp_inv @ M_inv
#         M = M + B_best

#         selected_indices.append(best_i)
#         remaining = remaining[remaining != best_i]

#         # 释放显存
#         del B_best, MB, temp_inv
#         torch.cuda.empty_cache()

#     return selected_indices
# def a_optimal_greedy_selection_(X, model, t, k=4096, lambda_reg=1e-3, device='cuda',
#                                          batch_size=8, batch_candidates=8, C_block=8192, dtype=torch.float32):
#     """
#     完全 GPU 并行 A-optimal 贪心选择，B_i sketch 分块计算 diag_term 避免显存爆炸
#     Args:
#         X: torch.Tensor [n, d], embeddings
#         model: AutoModelForCausalLM
#         t: number of points to select
#         k: sketch dimension
#         lambda_reg: RAOD 初始正则化
#         batch_size: 每次处理样本数量
#         batch_candidates: 候选增益批量大小
#         C_block: 分块计算 vocab 投影大小
#     Returns:
#         selected_indices: list of length t
#     """
#     # device auto-select
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     elif isinstance(device, str):
#         device = torch.device(device)

#     # convert inputs to torch on device
#     if not torch.is_tensor(X):
#         X = torch.tensor(X, dtype=dtype, device=device)
#     else:
#         X = X.to(device=device, dtype=dtype)
#     n, d = X.shape
#     print(n, d)
#     X = X.to(device)

    
#     # 获取最后分类线性层
#     linear_layer = model.lm_head  # 通用方式
#     W = linear_layer.weight.to(device)  # [C, d]
#     C = W.shape[0]

#     # 随机投影矩阵 R: [k, C]
#     # R = torch.randn(k, C, device=device) / (k ** 0.5)

#     B_sketch_list = []

#     for start in range(0, n, batch_size):
#         end = min(n, start + batch_size)
#         X_batch = X[start:end]  # [b, d]
#         logits = X_batch @ W.T
#         pi = F.softmax(logits, dim=1)  # [b, C]
#         b = end - start

#         diag_term = torch.zeros(k, b, device=device)
#         R_pi = torch.zeros(k, b, device=device)

#         # k 次循环，每次生成一行随机向量
#         for kk in range(k):
#             r = torch.randn(1, C, device=device) / (k ** 0.5)

#             # 分块计算 diag_term
#             diag_row = torch.zeros(1, b, device=device)
#             for c_start in range(0, C, C_block):
#                 c_end = min(C, c_start + C_block)
#                 diag_row += torch.einsum('1c,bc->1b', r[:, c_start:c_end]**2, pi[:, c_start:c_end])
#             diag_term[kk] = diag_row

#             # 分块计算 R_pi
#             R_pi_row = torch.zeros(1, b, device=device)
#             for c_start in range(0, C, C_block):
#                 c_end = min(C, c_start + C_block)
#                 R_pi_row += torch.einsum('1c,bc->1b', r[:, c_start:c_end], pi[:, c_start:c_end])
#             R_pi[kk] = R_pi_row

#         # 生成 B_i_sketch
#         diag_matrix_batch = torch.stack([torch.diag(diag_term[:, j]) for j in range(b)], dim=0)  # [b,k,k]
#         outer_matrix_batch = torch.matmul(R_pi.T.unsqueeze(2), R_pi.T.unsqueeze(1))  # [b,k,k]
#         B_i_sketch = diag_matrix_batch - outer_matrix_batch
#         B_sketch_list.append(B_i_sketch)

#         # 释放显存
#         del X_batch, logits, pi, diag_term, R_pi, diag_matrix_batch, outer_matrix_batch
#         torch.cuda.empty_cache()

#     B_sketch = torch.cat(B_sketch_list, dim=0)  # [n, k, k]

#     # 以下贪心选择逻辑保持不变
#     selected_indices = []
#     M = lambda_reg * torch.eye(k, device=device)
#     M_inv = (1 / lambda_reg) * torch.eye(k, device=device)
#     remaining = torch.arange(n, device=device)
#     I_k = torch.eye(k, device=device)

#     for step in tqdm(range(t)):
#         max_gain = -float('inf')
#         best_i = None

#         for start in range(0, len(remaining), batch_candidates):
#             end = min(len(remaining), start + batch_candidates)
#             batch_idx = remaining[start:end]
#             B_batch = B_sketch[batch_idx]  # [b, k, k]

#             MB = torch.matmul(M_inv.unsqueeze(0), B_batch)  # [b,k,k]
#             temp_inv = torch.linalg.inv(I_k.unsqueeze(0) + MB)  # [b,k,k]
#             M_new_inv = M_inv.unsqueeze(0) - torch.matmul(MB, torch.matmul(temp_inv, M_inv.unsqueeze(0)))  # [b,k,k]
#             gains = torch.trace(M_inv).repeat(len(batch_idx)) - M_new_inv.diagonal(dim1=1, dim2=2).sum(dim=1)

#             batch_max, batch_argmax = torch.max(gains, dim=0)
#             if batch_max > max_gain:
#                 max_gain = batch_max.item()
#                 best_i = batch_idx[batch_argmax].item()

#             del B_batch, MB, temp_inv, M_new_inv, gains
#             torch.cuda.empty_cache()

#         # 更新 M 和 M_inv
#         B_best = B_sketch[best_i]
#         MB = M_inv @ B_best
#         temp_inv = torch.linalg.inv(I_k + MB)
#         M_inv = M_inv - MB @ temp_inv @ M_inv
#         M = M + B_best

#         selected_indices.append(best_i)
#         remaining = remaining[remaining != best_i]

#         del B_best, MB, temp_inv
#         torch.cuda.empty_cache()

#     return selected_indices

def _get_output_weight(model):
    # Try common attribute names
    if hasattr(model, "lm_head") and getattr(model, "lm_head") is not None:
        W = model.lm_head.weight  # shape (C, d)
    elif hasattr(model, "get_output_embeddings"):
        out = model.get_output_embeddings()
        if out is None:
            raise RuntimeError("Model has no output embeddings / lm_head.")
        W = out.weight
    else:
        raise RuntimeError("Cannot find final linear classification layer (lm_head/output_embeddings).")
    return W  # torch Parameter or Tensor

def _softmax_logits_to_probs(logits):
    # logits: 1D torch tensor
    # stable softmax
    maxv = logits.max()
    ex = torch.exp(logits - maxv)
    return (ex / ex.sum()).cpu().numpy()

def _init_count_sketch(C, r, seed=None):
    # Count-Sketch: each class c maps to bucket h[c] in [0,r)
    # and sign s[c] in {-1, +1}
    rng = np.random.RandomState(seed)
    h = rng.randint(0, r, size=C, dtype=np.int32)
    s = rng.choice(np.array([1.0, -1.0], dtype=np.float32), size=C)
    return h, s

def _project_pi_count_sketch(pi, h, s, r):
    # pi: 1D numpy array length C
    # returns:
    #   r_pi = R^T pi  (shape r,) where R[c, h[c]] = s[c]
    #   diag_bucket = sum of pi per bucket (shape r,)
    # Because R has exactly one nonzero per row, we can compute both by bincount.
    # r_pi_j = sum_{c:h[c]==j} s[c] * pi[c]
    # diag_bucket_j = sum_{c:h[c]==j} pi[c]
    r_pi = np.bincount(h, weights=s * pi, minlength=r).astype(np.float64)
    diag_bucket = np.bincount(h, weights=pi, minlength=r).astype(np.float64)
    return r_pi, diag_bucket

def _tilde_B_from_sketch(r_pi, diag_bucket):
    # \tilde B = diag(diag_bucket) - r_pi r_pi^T
    # returns symmetric r x r numpy array
    # Note: we will compute eigen-decomposition (or low-rank) of this matrix when needed.
    D = np.diag(diag_bucket)
    outer = np.outer(r_pi, r_pi)
    Btilde = D - outer
    # numerical stabilization: ensure symmetry
    Btilde = 0.5 * (Btilde + Btilde.T)
    # clip tiny negatives on diagonal
    return Btilde

def _sqrt_via_eigh_low_rank(M, tol=1e-12):
    # compute eigen-decomp, keep positive eigenvalues (numerical)
    # returns U (r x t) where columns scaled by sqrt(lambda): so M = U U^T
    w, V = np.linalg.eigh(M)
    # keep non-negl eigenvalues
    pos = w > tol
    if not np.any(pos):
        return np.zeros((M.shape[0], 0), dtype=float)  # zero-rank
    w_pos = w[pos]
    V_pos = V[:, pos]
    S_sqrt = np.sqrt(w_pos)
    U = V_pos * S_sqrt[np.newaxis, :]
    return U  # r x t

def select_a_optimal_indices(embeddings, model, k=1000, r=10000, lambda_reg=1e-3, device=None, seed=42, verbose=True, batch_size=64):
    # embeddings: np.array (n,d) or torch.Tensor (n,d)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ensure numpy array
    if isinstance(embeddings, torch.Tensor):
        embeddings_np = embeddings.detach().cpu().numpy()
    else:
        embeddings_np = np.asarray(embeddings)
    n, d = embeddings_np.shape

    # get final linear weight W: shape (C, d)
    W = _get_output_weight(model)
    Wt = W.detach().to(device)  # Tensor
    C = Wt.shape[0]

    # setup Count-Sketch
    if r > 200000:
        # sanity cap to avoid accidental huge memory; user requested r ~ 1e4 normally
        raise ValueError("r too large: choose r smaller (e.g. 1e4).")
    h, s = _init_count_sketch(C, r, seed=seed)

    # Precompute per-sample compressed Btilde matrices
    # WARNING: computing C-length softmax per sample can be expensive if C large and n large.
    # We compute sample-by-sample and store the r x r Btilde (dense) -> memory O(n * r^2) will blow up.
    # Instead we'll store for each sample the compressed representation (r_pi, diag_bucket) (each length r).
    # That costs O(n * r) memory. For n large and r=1e4, this may be big (n*r floats).
    # Alternative: compute r_pi and diag_bucket on the fly during candidate evaluation (recompute pi each iteration).
    # Here we'll compute and store compressed vectors to avoid repeated forward passes.
    # If memory is a concern, set store_compressed=False and recompute per eval.
    store_compressed = True

    compressed = []  # list of (r_pi, diag_bucket) numpy arrays
    model_device = next(model.parameters()).device if any(p.requires_grad for p in model.parameters()) else device
    model.to(device)
    model.eval()

    with torch.no_grad():
        # We will compute pi for each embedding via final linear: logits = W @ f
        # embeddings may be many; we do in batches
        for i0 in tqdm(range(0, n, batch_size), disable=not verbose, desc="compute pi and sketches"):
            b = embeddings_np[i0:i0+batch_size]
            b_t = torch.tensor(b, dtype=Wt.dtype, device=device)  # (bs, d)
            logits = torch.matmul(b_t, Wt.T)  # (bs, C)
            # compute softmax per row (stable)
            logits = logits.cpu()
            for row in logits:
                pi = _softmax_logits_to_probs(row)  # numpy (C,)
                r_pi, diag_bucket = _project_pi_count_sketch(pi, h, s, r)
                if store_compressed:
                    compressed.append((r_pi, diag_bucket))
                else:
                    # store None placeholders or only minimal info
                    compressed.append((r_pi, diag_bucket))
    # compressed length n
    assert len(compressed) == n

    # initial M = lambda I_r
    M_inv = np.eye(r) / lambda_reg  # inverse of M
    M = np.eye(r) * lambda_reg
    selected = []
    history_traces = [np.trace(M_inv)]

    # Precompute per-sample sqrt factors: for each sample compute low-rank U_i s.t. Btilde_i = U_i U_i^T
    # We keep U_i as r x t_i arrays (t_i may vary). This allows using Woodbury quickly.
    U_list = []
    for i in tqdm(range(n), desc='computing sqrt of Btilde'):
        r_pi, diag_bucket = compressed[i]
        Btilde = _tilde_B_from_sketch(r_pi, diag_bucket)
        # numerical stabilization: tiny negatives -> clip
        # compute low-rank sqrt U: Btilde = U U^T
        U = _sqrt_via_eigh_low_rank(Btilde, tol=1e-12)
        U_list.append(U)

    # Greedy selection loop
    # At each step, for each unselected sample i, compute delta_trace = tr((M + Btilde_i)^{-1})
    # We can compute efficiently via Woodbury:
    #   (M + U U^T)^{-1} = M^{-1} - M^{-1} U (I + U^T M^{-1} U)^{-1} U^T M^{-1}
    # trace of that is tr(M^{-1}) - tr( M^{-1} U (I + U^T M^{-1} U)^{-1} U^T M^{-1} )
    # So we compute t = U^T M^{-1} U (small t x t), then compute S = (I + t)^{-1}, and compute reduction = tr(M^{-1} U S U^T M^{-1})
    # which can be computed as tr( S @ (U^T M^{-1} M^{-1} U) ) but easier compute via small matrices.

    remaining = set(range(n))
    for step in tqdm(range(k), desc='Selecting'):
        best_i = None
        best_delta = -np.inf  # we want largest decrease in trace = tr(M^{-1}) - tr((M + B_i)^{-1})
        best_new_inv = None
        # cache current trace
        cur_trace = np.trace(M_inv)
        # evaluate each candidate (this is O(n) per step)
        for i in remaining:
            U = U_list[i]  # r x t
            t_rank = U.shape[1]
            if t_rank == 0:
                # Btilde is numerically zero -> no change
                delta = 0.0
            else:
                # compute small matrices
                # A = U^T M_inv U  (t x t)
                A = U.T @ (M_inv @ U)  # (t,t)
                # S = (I + A)^{-1}
                try:
                    S = np.linalg.inv(np.eye(t_rank) + A)
                except np.linalg.LinAlgError:
                    # add jitter
                    S = np.linalg.inv(np.eye(t_rank) + A + 1e-12 * np.eye(t_rank))
                # compute reduction = tr( M_inv U S U^T M_inv )
                # Let V = M_inv @ U  (r x t)
                V = M_inv @ U
                # small_matrix = U.T @ V = A
                # reduction = tr( V^T V S )?? Derive:
                # reduction = tr( M_inv U S U^T M_inv ) = tr( S U^T M_inv^2 U ) = tr( S (U^T M_inv U_hat) ) where U_hat = M_inv U
                # we'll compute Bsmall = U.T @ (M_inv @ (M_inv @ U)) = U.T @ (M_inv^2 @ U)
                Bsmall = U.T @ (M_inv @ (M_inv @ U))
                reduction = np.trace(S @ Bsmall)
                delta = reduction  # how much tr(M^{-1}) reduces
            if delta > best_delta:
                best_delta = delta
                best_i = i
        if best_i is None:
            break
        # update M_inv using Woodbury for chosen best_i
        Ubest = U_list[best_i]
        t_rank = Ubest.shape[1]
        if t_rank > 0:
            A = Ubest.T @ (M_inv @ Ubest)
            # compute S = (I + A)^{-1}
            try:
                S = np.linalg.inv(np.eye(t_rank) + A)
            except np.linalg.LinAlgError:
                S = np.linalg.inv(np.eye(t_rank) + A + 1e-12*np.eye(t_rank))
            # apply Woodbury: M_inv <- M_inv - M_inv U S U^T M_inv
            update = (M_inv @ Ubest) @ (S @ (Ubest.T @ M_inv))
            M_inv = M_inv - update
            # update M as well if desired:
            M = M + (Ubest @ Ubest.T)
        # finalize selection
        selected.append(best_i)
        remaining.remove(best_i)
        history_traces.append(np.trace(M_inv))
        if verbose:
            print(f"step {step+1}/{k}: pick {best_i}, trace reduction {best_delta:.6e}, new trace {np.trace(M_inv):.6e}")

    return selected, history_traces



if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy TokenOD on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch Size')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()

    load_model(args.model, args.device)
    data, embeddings = load_data_and_embeddings(
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca
    )
    # if not torch.is_tensor(embeddings):
    #     embeddings = torch.stack(embeddings, dim=0)
    

    selected = select_a_optimal_indices(embeddings=embeddings, model=MODEL, k=args.num_select, r=8192, lambda_reg=1e-3, device=args.device,  
                    batch_size=args.batch_size)
    print("selected indices:", selected)

    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)

# python greedyAopt_KFAC.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_KFAC_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda --batch_size 8

# python greedyAopt_KFAC.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_KFAC_100.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 100 --device cuda --batch_size 8