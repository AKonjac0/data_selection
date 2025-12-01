from utils.utils import *

def calculate_weight(model, embeddings, batch=64, device='cuda', dtype=torch.float32):
    alphas = []
    model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
    N, d = embeddings.shape
    # C = model.lm_head.features
    print(f"embeddings: {N} x {d}")
    with torch.no_grad():
        for i in tqdm(range(0, N, batch), desc='pi'):
            start, end = i, min(i + batch, N)
            emb_b = embeddings[start:end].to(device=model_device, dtype=dtype)
            logits = model.lm_head(emb_b)  # (B, C)
            logits = logits.to(device=device, dtype=dtype)
            C = logits.shape[1]
            pi_b = torch.softmax(logits, dim=-1)
            pi_norm_sq = (pi_b ** 2).sum(dim=1)
            alpha_b = (1 - pi_norm_sq)
            del emb_b, logits, pi_b
            if device == "cuda":
                torch.cuda.empty_cache()
            alphas.append(alpha_b)
    alphas = torch.cat(alphas, dim=0)
    return alphas


def greedy_a_optimal(model, X, k, reg=1e-6, device=None, dtype=torch.float32, verbose=False, early_stop=False):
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

    alphas = calculate_weight(model, X, 64, device)
    print(alphas)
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
        denom = 1.0 / alphas + inner
        # avoid division by zero or negative denom: set those decreases to -inf to skip
        # valid = denom > eps
        # compute decreases safely
        decreases = torch.zeros(n, dtype=dtype, device=device)
        # decreases[valid] = normsq[valid] / denom[valid]
        decreases = normsq / denom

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
        denom_star = float(1.0 / alpha_star + (x.dot(v)).item())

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

    model, tokenizer = load_model(args.model, args.device)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer,
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca
    )
    n, d = embeddings.shape
    

    selected, traces = greedy_a_optimal(model=model, X=embeddings, k=args.num_select, reg=1e-3, dtype=torch.float32, verbose=False, early_stop=False)
    print("selected indices:", selected)
    print("traces:", traces)

    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)


# python AoptW.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_AoptW_1k.json --save_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda 

# python AoptW.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_AoptW_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda 


# 43906, 26087, 45908, 11211, 42455, 4181, 49509, 46343, 43825, 2135, 745, 6875, 22277, 24541, 9258, 27106
# 43906, 26087, 45908, 11211, 42455, 4181, 49509, 46343, 43825, 2135, 745, 6875, 33060
