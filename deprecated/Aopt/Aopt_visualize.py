import torch
from utils.utils import *
import time
import numpy as np
import matplotlib.pyplot as plt
# Frequent Directions (simple variant)
def frequent_directions(P, r, device=None):
    # P: (N, C) tensor (CPU or GPU); r: target sketch rows
    # P.to(device)
    N, C = P.shape
    B = torch.zeros((r, C), device=device)  # sketch rows
    next_row = 0
    for i in tqdm(range(N), desc='FD'):
        a = P[i].to(device)
        # insert into next zero row
        if next_row < r:
            B[next_row].copy_(a)
            next_row += 1
            continue
        # no zero row: compress
        # SVD of B (r x C) -> U (r x r), S (r,), Vt (r x C)
        # compute on device
        U, S, Vt = torch.svd(B)  # U: r x r, S: r, Vt: C x r as V; torch.svd returns V (C x r)
        # shrink by smallest singular value squared
        delta = S[-1].pow(2)
        S_shr = torch.sqrt(torch.clamp(S.pow(2) - delta, min=0.0))
        # rebuild B = diag(S_shr) @ Vt.T (=> r x C)
        B = (S_shr.unsqueeze(1) * Vt.t()).clone()
        # now there is at least one zero row (last rows may be zero)
        next_row = (S_shr > 0).sum().item()
        # insert current vector into next zero row (or overwrite last if none)
        if next_row < r:
            B[next_row].copy_(a)
            next_row += 1
        else:
            # all positive (rare if delta is tiny) -> overwrite last row
            B[-1].copy_(a)
            next_row = r
    # final SVD to produce basis Q (C x r)
    U, S, Vt = torch.svd(B)
    Q = Vt.t()  # (C x r)
    torch.save(Q, "saves/FD_Q_512.pt")
    print("FD_Q_512.pt saved")
    return Q  # basis columns are Q


def fast_frequent_directions(P, r, device=None, batch_size=256):
    """
    Batch Frequent Directions sketch.
    P: [N, C] tensor
    r: target sketch dimension
    batch_size: streaming batch size
    Returns: Q [r, C]
    """
    N, C = P.shape
    B_size = min(batch_size, N)

    # buffer: 2r x C
    buf = torch.zeros((2*r, C), device=device)
    filled = 0

    for start in tqdm(range(0, N, B_size), desc='FD'):
        end = min(start + B_size, N)
        P_batch = P[start:end]          # [B, C]
        for i in range(P_batch.shape[0]):
            buf[filled] = P_batch[i]
            filled += 1
            if filled == 2*r:
                # compress buffer
                U, S, Vh = torch.linalg.svd(buf, full_matrices=False)
                delta = S[r]**2
                S_shrink = torch.sqrt(torch.clamp(S[:r]**2 - delta, min=0.0))
                buf[:r] = (torch.diag(S_shrink) @ Vh[:r, :])  # [r, C]
                filled = r  # keep top-r rows, 下次继续填充

    # 最后一次 SVD
    if filled > r:
        U, S, Vh = torch.linalg.svd(buf[:filled], full_matrices=False)
        Q = Vh[:r, :]  # [r, C]
    else:
        Q = buf[:filled]  # 如果不足 r 行直接返回
    # torch.save(Q, "saves/FD_Q_512.pt")
    # print("FD_Q_512.pt saved")
    return Q



def visualize_matrices(A: np.ndarray):
    # if A.ndim != 2:
    #     raise ValueError("Only 2D matrices are supported.")

    # plt.figure(figsize=(6,5))
    # imA = plt.imshow(A, aspect='auto', vmin=A.min(), vmax=A.max())
    # plt.title("Matrix A")
    # plt.xlabel("Column index")
    # plt.ylabel("Row index")
    # plt.colorbar(imA, fraction=0.046, pad=0.04)
    # plt.savefig('saves/MatrixA.png')
    # 随机生成一个矩阵
    
    plt.figure(figsize=(12, 8), dpi=1000)
    # 用 imshow 显示，cmap 选择你喜欢的颜色图（如 'viridis', 'seismic', 'coolwarm' 等）
    
    im = plt.imshow(A, cmap='seismic', vmin=A.min(), vmax=A.max())
    print(A.min(), A.max())
    # 加上颜色条，表示数值与颜色的对应关系
    plt.colorbar(im)
    
    plt.title("Matrix Visualization")
    plt.xlabel("Columns")
    plt.ylabel("Rows")
    plt.savefig("saves/MatrixA.png")
    


@torch.no_grad()
def trace_inv_diag_minus_xxt_torch(x, block=1_000_000, eps=1e-6, dtype=torch.float64):
    x = x.detach().to(dtype)
    n = x.numel()

    if eps is not None:
        x = torch.where(x.abs() < eps, x.sign()*eps, x)

    S1 = torch.zeros((), dtype=dtype, device=x.device)
    Sx = torch.zeros((), dtype=dtype, device=x.device)

    for start in range(0, n, block):
        xi = x.narrow(0, start, min(block, n-start))
        S1 = S1 + (1.0 / xi).sum()
        Sx = Sx + xi.sum()

    denom = 1.0 - Sx
    if torch.equal(denom, torch.zeros_like(denom)):
        raise RuntimeError("diag(x) - x x^T 不可逆（∑x_i = 1）。")

    return (S1 + n / denom).item()
    

def visualize(model, embeddings, k, r, batch=1024, dtype=torch.float32, device=None, eps=1e-6):
    """
    A-optimal greedy selection with Frequent Directions + batching.
    
    Args:
        P: [N, C] tensor
        k: number of selections
        r: sketch rank
        batch: number of candidates evaluated per batch
    """
    
    N, d = embeddings.shape
    print(N, d)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) compute pi_all to CPU (flowing in batches)
    P = []
    model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
    for i in range(0, 1):
        logits = model.lm_head(embeddings[114])
        pi = torch.softmax(logits, dim=-1)
        print(torch.topk(pi, k=100))
        
        
        

    
    # visualize_matrices(Y_ex.cpu().numpy(), Z.cpu().numpy(), show=False)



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

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    
    visualize(model, embeddings, k=args.num_select, device=args.device, batch=1800, r=512)
    

# python Aopt_FD.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_FD_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

# python Aopt_visualize.py --input data/alpaca/alpaca_data_en_1k.json --output results/alpaca_Aopt_nothing.json --cached_embeddings saves/embeddings_alpaca_small.pt --model model/qwen2.5-0.5B-Instruct --num_select 10 --device cuda