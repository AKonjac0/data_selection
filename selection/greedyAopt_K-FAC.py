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


def a_optimal_greedy_selection_fullbatch(X, model, t=1000, k=10240, lambda_reg=1e-3, device='cuda',
                                         dtype=torch.float32, batch_size=4, batch_candidates=8):
    """
    Args:
        X: torch.Tensor [n, d], embeddings
        model: AutoModelForCausalLM object
        t: number of points to select
        k: sketch dimension
        lambda_reg: regularization
        device: 'cuda' or 'cpu'
        batch_size: batch size for computing B_i sketch
        batch_candidates: batch size for candidate evaluation in greedy
    Returns:
        selected_indices: list of length t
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
    n, d = X.shape
    print(n, d)
    X = X.to(device)
    


    # print(model.config.vocab_size)
    # print(model.lm_head)
    

    
    linear_layer = model.lm_head
    
    W = linear_layer.weight.to(device)  # [C, d]
    C = W.shape[0]

    print(C, W.shape[1])

    # 随机投影矩阵 R: k x C
    R = torch.randn(k, C, device=device) / (k ** 0.5)

    # 计算 B_i sketch
    B_sketch_list = []
    for start in tqdm(range(0, n, batch_size), desc='Sketching'):
        end = min(n, start + batch_size)
        X_batch = X[start:end]  # [b, d]
        logits = X_batch @ W.T  # [b, C]
        pi = F.softmax(logits, dim=1)  # [b, C]

        # 投影
        R_pi = R @ pi.T           # [k, b]
        diag_term = (R ** 2) @ pi.T  # [k, b]

        B_i_sketch = torch.zeros(end - start, k, k, device=device)
        for j in tqdm(range(end - start), desc='compute batch B_i', leave=False):
            diag_matrix = torch.diag(diag_term[:, j])
            outer_matrix = torch.outer(R_pi[:, j], R_pi[:, j])
            B_i_sketch[j] = diag_matrix - outer_matrix
        B_sketch_list.append(B_i_sketch)
        del X_batch, logits, pi, R_pi, diag_term  # 释放显存
        torch.cuda.empty_cache()
    B_sketch = torch.cat(B_sketch_list, dim=0)  # [n, k, k]

    # 贪心选择 t 个点
    selected_indices = []
    M = lambda_reg * torch.eye(k, device=device)
    M_inv = (1 / lambda_reg) * torch.eye(k, device=device)
    remaining = torch.arange(n, device=device)

    for step in tqdm(range(t), desc='Selecting'):
        max_gain = -float('inf')
        best_i = None

        # 分批计算候选增益
        for start in range(0, len(remaining), batch_candidates):
            end = min(len(remaining), start + batch_candidates)
            batch_idx = remaining[start:end]
            B_batch = B_sketch[batch_idx]  # [b, k, k]

            I_k = torch.eye(k, device=device)
            MB = torch.matmul(M_inv.unsqueeze(0), B_batch)  # [b, k, k]
            temp_inv = torch.linalg.inv(I_k.unsqueeze(0) + MB)  # [b, k, k]
            M_new_inv = M_inv.unsqueeze(0) - torch.matmul(MB, torch.matmul(temp_inv, M_inv.unsqueeze(0)))  # [b, k, k]
            gains = torch.trace(M_inv).repeat(len(batch_idx)) - M_new_inv.diagonal(dim1=1, dim2=2).sum(dim=1)

            batch_max, batch_argmax = torch.max(gains, dim=0)
            if batch_max > max_gain:
                max_gain = batch_max.item()
                best_i = batch_idx[batch_argmax].item()

            del B_batch, MB, temp_inv, M_new_inv, gains
            torch.cuda.empty_cache()

        # 更新 M 和 M_inv
        B_best = B_sketch[best_i]
        MB = M_inv @ B_best
        temp_inv = torch.linalg.inv(I_k + MB)
        M_inv = M_inv - MB @ temp_inv @ M_inv
        M = M + B_best

        selected_indices.append(best_i)
        remaining = remaining[remaining != best_i]

        # 释放显存
        del B_best, MB, temp_inv
        torch.cuda.empty_cache()

    return selected_indices
def a_optimal_greedy_selection_(
        X, model, t, k=10000, lambda_reg=1e-3, device='cuda',
        batch_size=128, batch_candidates=512, C_block=20000, r_chunk=4, dtype=torch.float32):
    """
    row-R 版本（修正 einsum 错误），r_chunk 控制一次生成多少行 r（r_chunk=1 严格按 1xC 行生成）
    WARNING: 当 k 大（例如 1e4）时，单个 B_i（k x k）会非常大，请在真实跑规模前确认内存可用性或要求进一步优化。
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
    n, d = X.shape
    print(n, d)
    X = X.to(device)
    


    
    linear_layer = model.lm_head
    
    W = linear_layer.weight.to(device)  # [C, d]
    C = W.shape[0]

    B_sketch_list = []
    for start in tqdm(range(0, n, batch_size), desc='sketch'):
        end = min(n, start + batch_size)
        X_batch = X[start:end]               # [b, d]
        logits = X_batch @ W.T               # [b, C]
        pi = F.softmax(logits, dim=1)        # [b, C]
        b = end - start

        # 准备存放 k x b 的 diag_term 和 R_pi
        diag_term = torch.zeros(k, b, device=device, dtype=pi.dtype)  # [k, b]
        R_pi = torch.zeros(k, b, device=device, dtype=pi.dtype)      # [k, b]

        # 按 r_chunk 批量生成 r 行（r_chunk 默认 1）
        kk = 0
        while kk < k:
            cur = min(r_chunk, k - kk)  # 当前生成多少行
            # 生成 cur x C 的随机投影行
            # note: 除以 sqrt(k) 保持无偏缩放（和之前方案一致）
            r_block = torch.randn(cur, C, device=device, dtype=pi.dtype) / (k ** 0.5)  # [cur, C]

            # 分块按 C_block 处理，避免一次性 (cur x C) @ (C x b) 导致显存峰值
            # 对每个 c-block 做 matmul 并累加
            for c_start in range(0, C, C_block):
                c_end = min(C, c_start + C_block)
                r_sub = r_block[:, c_start:c_end]           # [cur, C_block]
                pi_sub = pi[:, c_start:c_end]               # [b, C_block]

                # diag 部分： (r_sub**2) @ pi_sub.T  -> [cur, b]
                diag_piece = torch.matmul(r_sub.pow(2), pi_sub.T)   # [cur, b]
                # R_pi 部分： r_sub @ pi_sub.T -> [cur, b]
                Rpi_piece = torch.matmul(r_sub, pi_sub.T)           # [cur, b]

                diag_term[kk:kk+cur] += diag_piece
                R_pi[kk:kk+cur] += Rpi_piece

            kk += cur
            # 及时释放 r_block / pieces（Python 会在下一步覆盖）
            del r_block
            torch.cuda.empty_cache()

        # 现在对该 batch 生成 B_i_sketch: B_i = diag(diag_term[:,j]) - R_pi[:,j] R_pi[:,j]^T
        # 下面的构造会耗大量显存当 k 很大；仅在你确认 k 合理时使用。
        diag_matrix_batch = torch.stack([torch.diag(diag_term[:, j]) for j in range(b)], dim=0)  # [b, k, k]
        outer_matrix_batch = torch.matmul(R_pi.T.unsqueeze(2), R_pi.T.unsqueeze(1))               # [b, k, k]
        B_i_sketch = diag_matrix_batch - outer_matrix_batch                                      # [b, k, k]

        B_sketch_list.append(B_i_sketch)

        # 及时释放大中间量
        del X_batch, logits, pi, diag_term, R_pi, diag_matrix_batch, outer_matrix_batch
        torch.cuda.empty_cache()

    B_sketch = torch.cat(B_sketch_list, dim=0)  # [n, k, k]

    # ------- 贪心选择（与之前相同） -------
    selected_indices = []
    M = lambda_reg * torch.eye(k, device=device)
    M_inv = (1 / lambda_reg) * torch.eye(k, device=device)
    remaining = torch.arange(n, device=device)
    I_k = torch.eye(k, device=device)

    for step in tqdm(range(t)):
        max_gain = -float('inf')
        best_i = None

        for start in range(0, len(remaining), batch_candidates):
            end = min(len(remaining), start + batch_candidates)
            batch_idx = remaining[start:end]
            B_batch = B_sketch[batch_idx]  # [b, k, k]

            MB = torch.matmul(M_inv.unsqueeze(0), B_batch)  # [b,k,k]
            temp_inv = torch.linalg.inv(I_k.unsqueeze(0) + MB)  # [b,k,k]
            M_new_inv = M_inv.unsqueeze(0) - torch.matmul(MB, torch.matmul(temp_inv, M_inv.unsqueeze(0)))  # [b,k,k]
            gains = torch.trace(M_inv).repeat(len(batch_idx)) - M_new_inv.diagonal(dim1=1, dim2=2).sum(dim=1)

            batch_max, batch_argmax = torch.max(gains, dim=0)
            if batch_max > max_gain:
                max_gain = batch_max.item()
                best_i = batch_idx[batch_argmax].item()

            del B_batch, MB, temp_inv, M_new_inv, gains
            torch.cuda.empty_cache()

        # 更新 M 和 M_inv（选中 best_i）
        B_best = B_sketch[best_i]
        MB = M_inv @ B_best
        temp_inv = torch.linalg.inv(I_k + MB)
        M_inv = M_inv - MB @ temp_inv @ M_inv
        M = M + B_best

        selected_indices.append(best_i)
        remaining = remaining[remaining != best_i]

        del B_best, MB, temp_inv
        torch.cuda.empty_cache()

    return selected_indices

import torch.nn.functional as F
from tqdm import trange

def compute_u_batch_from_pi(pi, k, C_block=20000, r_chunk=8, device='cuda'):
    """
    给定 pi: [b, C], 逐行生成 k 个随机投影行（每次 r_chunk 个），返回 u_batch: [b, k]
    - k: 投影维度
    - C_block: 对 vocab 维度按块处理的大小，避免一次性 (r_block @ pi_sub.T) 占用过多显存
    - r_chunk: 每次生成多少行 r（>1 利于吞吐）
    """
    b, C = pi.shape
    dtype = pi.dtype
    # R_pi 临时存放 shape [k, b]，最后转置为 [b, k]
    R_pi = torch.zeros((k, b), device=device, dtype=dtype)

    kk = 0
    sqrt_k = (k ** 0.5)
    while kk < k:
        cur = min(r_chunk, k - kk)  # 当前生成行数
        # 生成 cur x C 的随机行（按标准做法除以 sqrt(k) 以保证无偏）
        r_block = torch.randn((cur, C), device=device, dtype=dtype) / sqrt_k  # [cur, C]

        # 分块与 pi 相乘，避免 r_block @ pi.T 一次性的大内存
        # 每一块产生 shape [cur, b] 的部分贡献，累加到 R_pi[kk:kk+cur]
        for c_start in range(0, C, C_block):
            c_end = min(C, c_start + C_block)
            r_sub = r_block[:, c_start:c_end]     # [cur, C_block]
            pi_sub = pi[:, c_start:c_end]         # [b, C_block]
            # r_sub @ pi_sub.T  -> [cur, b]
            part = torch.matmul(r_sub, pi_sub.T)
            R_pi[kk:kk+cur] += part

        # 清理
        del r_block
        kk += cur

    # 返回 [b, k]
    u_batch = R_pi.transpose(0, 1).contiguous()
    return u_batch  # [b, k]


def a_optimal_greedy_online_u(
    X,           # [n, d] embeddings, torch.Tensor (on CPU or device)
    model,       # AutoModelForCausalLM: must be on same device as we use
    t,           # number to select
    k=10000,     # sketch dimension
    lambda_reg=1e-3,
    device='cuda',
    batch_size=128,            # for computing logits/pi for many samples if needed
    batch_candidates=256,      # how many candidates to evaluate in parallel during greedy
    C_block=20000,
    r_chunk=8,
    dtype=torch.float32
):
    """
    Greedy A-optimal selection using rank-1 B_i ~= u_i u_i^T (u_i = R pi_i), 
    but *not* storing all u_i: compute u_batch on the fly for candidate batches.
    Returns: selected_indices (list)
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
    n, d = X.shape
    print(n, d)
    X = X.to(device)
    


    
    linear_layer = model.lm_head
    
    W = linear_layer.weight.to(device)  # [C, d]
    C = W.shape[0]

    # 初始化 M_inv = (1/lambda) I_k
    k = int(k)
    I_k = torch.eye(k, device=device)
    M_inv = (1.0 / lambda_reg) * I_k  # [k, k]
    trace_M_inv = torch.trace(M_inv).item()

    remaining = torch.arange(n, device=device)
    selected = []

    # precompute X @ W.T in batches? We'll compute logits per candidate batch on the fly.
    # Main greedy loop
    for step in tqdm(range(t), desc='selecting'):
        best_gain = -1.0
        best_idx = -1

        # iterate remaining indices in batches to avoid storing all u
        num_remaining = remaining.numel()
        start_idx = 0
        while start_idx < num_remaining:
            end_idx = min(num_remaining, start_idx + batch_candidates)
            batch_idx = remaining[start_idx:end_idx]           # indices on device
            b = batch_idx.numel()

            # compute logits and pi for this candidate batch in sub-batches if necessary
            # gather embeddings
            X_batch = X[batch_idx]  # [b, d]
            logits = torch.matmul(X_batch, W.T)  # [b, C]; may be large but manageable if b small
            pi = F.softmax(logits, dim=1)        # [b, C]

            # compute u_batch = R @ pi^T (but via compute_u_batch_from_pi, returning [b, k])
            u_batch = compute_u_batch_from_pi(pi, k=k, C_block=C_block, r_chunk=r_chunk, device=device)  # [b, k]

            # compute v = M_inv @ u for each sample efficiently:
            # M_inv: [k, k], u_batch.T: [k, b] -> v_mat: [k, b]
            v_mat = torch.matmul(M_inv, u_batch.T)  # [k, b]

            # norm_sq = sum(v^2) per column
            norm_sq = v_mat.pow(2).sum(dim=0)  # [b]

            # u^T v  (per sample) = (u_batch * v_mat.T).sum(dim=1) but compute efficient:
            # v_mat.T is [b, k], u_batch [b, k]
            u_dot_v = (u_batch * v_mat.T).sum(dim=1)  # [b]

            denom = 1.0 + u_dot_v  # [b], should be positive
            # guard tiny denom
            denom = torch.clamp(denom, min=1e-12)

            gains = norm_sq / denom  # [b]  (this equals tr(M_inv) - tr((M+uu^T)^{-1}))

            # find local max
            local_max_val, local_arg = torch.max(gains, dim=0)
            local_max_val = local_max_val.item()
            local_best_idx = batch_idx[local_arg].item()

            if local_max_val > best_gain:
                best_gain = local_max_val
                best_idx = local_best_idx
                # store for update: corresponding u and v and denom
                best_u = u_batch[local_arg].clone()   # [k]
                best_v = v_mat[:, local_arg].clone()  # [k]
                best_denom = denom[local_arg].item()

            # cleanup to free GPU memory before next candidate batch
            del X_batch, logits, pi, u_batch, v_mat, norm_sq, u_dot_v, denom, gains
            torch.cuda.empty_cache()

            start_idx = end_idx

        if best_idx < 0:
            # no candidate found (shouldn't happen), break
            break

        # Update M_inv via Sherman-Morrison (rank-1 Woodbury):
        # M_inv <- M_inv - (v v^T) / (1 + u^T v)
        vvT = torch.ger(best_v, best_v)  # [k, k]
        M_inv = M_inv - vvT / best_denom
        trace_M_inv = torch.trace(M_inv).item()

        selected.append(int(best_idx))
        # remove from remaining
        remaining = remaining[remaining != best_idx]

        # free
        del best_u, best_v, vvT
        torch.cuda.empty_cache()

    return selected



def load_json(file_path):
    """加载 JSON 文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data, file_path):
    """保存数据到 JSON 文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def get_sample_json(data_list, output_file_path, indices):

    # 提取数据
    filtered_data = [data_list[i] for i in indices if 0 <= i < len(data_list)]

    # 保存到新文件
    save_json(filtered_data, output_file_path)
    print(f"Filtered data has been saved to {output_file_path}")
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
    

    # selected = a_optimal_greedy_selection_(X=embeddings, model=MODEL, t=args.num_select, k=128, lambda_reg=1e-3, device=args.device,  
    #                 batch_size=args.batch_size)

    selected = a_optimal_greedy_online_u(X=embeddings, model=MODEL, t=args.num_select, k=128, lambda_reg=1e-3, device=args.device,  
                    batch_size=args.batch_size)
    # selected = a_optimal_greedy_selection_fullbatch(X=embeddings, model=MODEL, t=args.num_select, k=128, lambda_reg=1e-3, device=args.device,  
    #                 batch_size=args.batch_size)
    print("selected indices:", selected)

    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)

# python greedyAopt_K-FAC.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_K-FAC_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

