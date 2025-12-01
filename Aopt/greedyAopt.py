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



def greedy_a_optimal_naive(X, alphas, k, reg=1e-6, verbose=False):
    """
    Greedy selection to minimize tr(A^{-1}) where
    A = sum_{i in S} alpha_i x_i x_i^T + reg * I

    Args:
      X: np.ndarray, shape (d, n) -- column i is x_i
      alphas: np.ndarray, shape (n,) -- alpha_i >= 0
      k: int -- number of items to select
      reg: float -- ridge regularizer for numerical stability
      verbose: bool -- print progress

    Returns:
      selected: list of selected indices (length <= k)
      traces: list of tr(A^{-1}) after each selection (len = len(selected))
    """
    d, n = X.shape
    assert alphas.shape[0] == n
    assert k <= n
    print(d, n)
    
    # Initialize A = reg * I  (so A_inv = (1/reg) * I)
    A_inv = (1.0 / reg) * np.eye(d)
    trace_Ainv = d / reg  # trace of A_inv initially
    selected = []
    traces = []

    remaining = set(range(n))

    for t in tqdm(range(k), desc='Select'):
        best_i = None
        best_decrease = -np.inf  # we want max decrease in trace
        best_v = None
        best_inner = None

        # evaluate marginal decrease for each candidate
        for i in remaining:
            x = X[:, i]
            alpha = alphas[i]

            # v = A^{-1} x
            v = A_inv.dot(x)                  # O(d^2) per candidate
            inner = x.dot(v)                  # scalar = x^T A^{-1} x
            normsq = v.dot(v)                 # ||v||^2

            denom = 1.0 + alpha * inner
            if denom <= 0:
                # numerical guard; skip this candidate (or treat specially)
                continue

            # decrease in trace = (alpha * ||v||^2) / (1 + alpha * x^T A^{-1} x)
            decrease = (alpha * normsq) / denom

            if decrease > best_decrease:
                best_decrease = decrease
                best_i = i
                best_v = v
                best_inner = inner

        if best_i is None:
            # no valid candidate found (possible if all denom <=0)
            if verbose:
                print("No valid candidate found at iteration", t)
            break

        # perform Sherman-Morrison update for A_inv
        alpha_star = alphas[best_i]
        denom = 1.0 + alpha_star * best_inner
        # A_inv <- A_inv - (alpha * v v^T) / denom
        A_inv = A_inv - (alpha_star / denom) * np.outer(best_v, best_v)

        # update trace
        trace_Ainv = trace_Ainv - best_decrease

        # record selection
        selected.append(best_i)
        traces.append(trace_Ainv)
        remaining.remove(best_i)

        if verbose:
            print(f"iter {t+1}: pick {best_i}, decrease={best_decrease:.6e}, trace={trace_Ainv:.6e}")

    return selected, traces


def greedy_a_optimal(X, alphas, k, reg=1e-6, device=None, dtype=torch.float32, verbose=False, early_stop=False):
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
    if not torch.is_tensor(alphas):
        alphas = torch.tensor(alphas, dtype=dtype, device=device)
    else:
        alphas = alphas.to(device=device, dtype=dtype)
    
    X = X.transpose(0, 1)
    d, n = X.shape
    print(d, n)
    assert alphas.shape[0] == n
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
        alpha_star = alphas[best_idx]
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
    
    n, d = embeddings.shape
    # print(n, d)
    
    alphas = np.ones(n, dtype=np.float32)  # can be arbitrary nonnegative weights

    selected, traces = greedy_a_optimal(X=embeddings, alphas=alphas, k=args.num_select, reg=1e-3, dtype=torch.float64, verbose=False, early_stop=False)
    print("selected indices:", selected)
    print("traces:", traces)

    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)


# python Aopt/greedyAopt.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda 

# python greedyAopt.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_1k_2.json --cached_embeddings saves/embeddings_alpaca.pt --model bert-base-uncased --num_select 1000 --device cuda 

# python greedyAopt.py --input data/AGNews/train.json --output results/selected_Aopt_2k.json --save_embeddings saves/embeddings_AGNews.pt --model bert-base-uncased --num_select 2000 --device cuda 

# python greedyAopt.py --input data/AGNews/train.json --output results/selected_Aopt_2k_full.json --cached_embeddings saves/embeddings_AGNews_bert.pt --model bert-base-uncased --num_select 2000 --device cuda

# python greedyAopt.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_1k_JVP.json --save_embeddings saves/alpaca_JVP_embeddings.pt --model bert-base-uncased --num_select 1000 --device cuda 

# python greedyAopt.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_1k_JVP.json --cached_embeddings saves/alpaca_JVP_embeddings_4096.pt --model bert-base-uncased --num_select 1000 --device cuda 