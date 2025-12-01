from tqdm import trange
from utils.utils import *
import time
def greedy_a_optimal_sketch_softmax(model, embeddings, k, r=8192, batch_size=128, device='cuda', dtype=torch.float64, epsilon=1e-12, reg=1e-6):
    """
    Approximate A-optimal greedy selection using sketching + Woodbury, 
    with p_i = softmax(logits) as vectors in B.
    
    Args:
        model: AutoModelForCausalLM loaded from transformers
        embeddings: [N, d] torch.Tensor
        k: number of selections
        r: sketch dimension
        batch_size: batch size for logits computation
        device: 'cuda' or 'cpu'
    Returns:
        selected_indices: list of selected candidate indices
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
    else:
        embeddings = embeddings.to(device=device, dtype=dtype)

    # init
    X = embeddings.transpose(0, 1)
    N, d = embeddings.shape
    n = N
    if dtype == torch.float64:
        model = model.double().to(device)
    else:
        model = model.to(device)
    model.eval()
    vocab_size = model.lm_head.out_features
    

    # Random projection (shared)
    torch.manual_seed(42)
    R = torch.randn((vocab_size, r), dtype=dtype, device=device) / np.sqrt(r)

    # Step 1: Compute sketched p_i = softmax(logits) @ R
    sketched_p = torch.empty((N, r), dtype=dtype, device=device)
    with torch.no_grad():
        for start in trange(0, N, batch_size, desc="Sketching p_i"):
            end = min(start + batch_size, N)
            batch_emb = embeddings[start:end].to(device)       # [B, d]
            logits = model.lm_head(batch_emb)                   # [B, vocab_size]
            probs = torch.softmax(logits, dim=-1)               # [B, vocab_size]
            sketched = probs @ R                                # [B, r]
            sketched_p[start:end] = sketched

    # Step 2: Initialize
    selected = []
    
    # --------diag(pi) - pi * pi^T--------

    G = torch.zeros((0, r), dtype=dtype, device=device)  # selected sketched p_i
    diag_term = torch.mean(sketched_p ** 2, dim=0)              # approx diag term
    D_inv = torch.diag(1.0 / (diag_term + epsilon))                 # [r, r]

    # --------------x * x^T---------------
    
    V = (1.0 / reg) * X.clone()   # shape (d, n)
    trace_Ainv = float(d / reg)
    # ------------------------------------

    
    # Step 3: Greedy selection with batched trace computation
    for _ in trange(k, desc="Greedy selection"):
        # Candidates mask
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[selected] = False
        candidates = torch.nonzero(mask, as_tuple=False).squeeze(-1)  # [N - |S|]
        # --------diag(pi) - pi * pi^T--------
        
        Vsp = sketched_p[candidates]  # [M, r], M = #remaining

        if len(selected) == 0:
            # (D + v v^T)^{-1} via Woodbury for all v in batch
            Dv = Vsp @ D_inv                    # [M, r]
            vDinvv = torch.sum(Dv * Vsp, dim=1) # [M]
            traceB = torch.trace(D_inv) - (torch.sum(Dv * Dv, dim=1) / (1 + vDinvv))
        else:
            # Current Gram = G
            GT_Dinv = G @ D_inv                # [m, r]
            small_inv = torch.inverse(torch.eye(G.size(0), dtype=dtype, device=device) + GT_Dinv @ G.T)  # [m, m]
            D_inv_G = D_inv @ G.T               # [r, m]
            inv_B = D_inv - D_inv_G @ small_inv @ GT_Dinv  # [r, r]

            # Batch Woodbury for (inv_B + v v^T)^{-1}
            Dv = Vsp @ inv_B                      # [M, r]
            vDinvv = torch.sum(Dv * Vsp, dim=1)   # [M]
            traceB = torch.trace(inv_B) - (torch.sum(Dv * Dv, dim=1) / (1 + vDinvv))

        # --------------x * x^T---------------
        # compute per-candidate inner = x_i^T (A^{-1} x_i) = sum_over_rows X * V
        inner = (X * V).sum(dim=0)           # shape (n,)
        normsq = (V * V).sum(dim=0)         # ||v||^2, shape (n,)
        # compute marginal decrease: (alpha * normsq) / (1 + alpha * inner)
        denom = 1.0 + inner
        # avoid division by zero or negative denom: set those decreases to -inf to skip
        valid = denom > epsilon
        # compute decreases safely
        decreases = torch.zeros(n, dtype=dtype, device=device)
        decreases[valid] = normsq[valid] / denom[valid]

        # mask out already selected
        decreases = decreases[candidates]
        traceA = trace_Ainv - decreases
        
        traces = traceA * traceB
        
        print(decreases, traceA)
        print(traceB)
        best_idx = torch.argmin(traces).item()
        best_global = candidates[best_idx].item()
        selected.append(best_global)
        best_decrease = float(decreases[best_idx].item())

        # obtain v = V[:, best_idx], x = X[:, best_idx], alpha_star, denom_star
        v = V[:, best_global]           # shape (d,)
        x = X[:, best_global]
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
        G = torch.cat([G, sketched_p[best_global][None, :]], dim=0)

    return selected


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
    
    selected = greedy_a_optimal_sketch_softmax(model, embeddings, k=args.num_select, r=16384, batch_size=128, device=args.device, reg=1e-1, dtype=torch.float32)

    
    print("selected indices:", selected)

    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)
    
# python Aopt/Aopt_sketch.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_sketch_1k_Aonly_1.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

# python Aopt_sketch.py --input data/AGNews/train.json --output results/AGNews_Aopt_sketch_2k.json --save_embeddings saves/embeddings_AGNews.pt --model model/qwen2.5-0.5B-Instruct --num_select 2000 --device cuda 
