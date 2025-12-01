import torch
from utils.utils import *
def random_pivoted_qr(X, m, seed=3407, device="cuda"):
    """
    Randomly pivoted QR selection (Algorithm 3.1 in the paper).
    X: (N, d) torch tensor
    m: number of points to select
    """
    # torch.manual_seed(seed)
    X = X.to(device)
    N, d = X.shape

    # Working copy of X~
    X_t = X.clone()
    selected = []

    for t in range(m):
        # row norms squared
        row_norms = X_t.pow(2).sum(dim=1)   # (N,)
        frob_norm = row_norms.sum()
        probs = row_norms / (frob_norm + 1e-12)

        # sample index i_t
        idx = torch.multinomial(probs, 1).item()
        selected.append(idx)

        # chosen row vector
        u = X_t[idx]  # (d,)
        u_norm2 = u.dot(u) + 1e-12

        # projection update: X <- X - (X u) u^T / ||u||^2
        Xu = X_t @ u  # (N,)
        X_t = X_t - torch.outer(Xu / u_norm2, u)

    return selected

def randomly_pivoted_qr_batch(X_tilde, m):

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
            probs = torch.ones(len(remaining_indices), device=X_tilde.device) / len(remaining_indices)
        
        # 处理概率中的无效值
        probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
        probs = torch.clamp(probs, min=0.0, max=1.0)
        
        # 确保概率和为1
        if torch.sum(probs) > 0:
            probs = probs / torch.sum(probs)
        else:
            # 如果所有概率都为0，使用均匀分布
            print("所有概率都为0，使用均匀分布")
            probs = torch.ones(len(remaining_indices), device=X_tilde.device) / len(remaining_indices)
        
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


def trace_inv_and_grad(A):
    """返回 tr(A^{-1}) 以及对 A 的导数 d tr(A^{-1}) / dA = -(A^{-2})^T = -A^{-2} (A symmetric)"""
    # A is symmetric PD
    invA = torch.linalg.inv(A)
    tr = torch.trace(invA)
    gradA = - invA @ invA  # symmetric
    return tr, gradA

# -------------------------
# 1) Solve relaxation by PGD (minimize tr( (sum_i x_i v_i v_i^T + lambda I)^{-1} ))
# -------------------------
def solve_relaxation_pgd(V, k, lambd=1e-3, iters=500, lr=1e-1, device='cpu', verbose=False):
    """
    V: tensor (n, d)  (note: in previous text V was d x n; here we use n x d)
    k: target cardinality
    lambd: regularization lambda
    returns x (n,) with sum(x) = k, 0<=x<=1
    """
    n, d = V.shape
    V = V.to(device)
    # init x as uniform mass
    x = torch.full((n,), float(k) / n, device=device, requires_grad=False)

    for t in range(iters):
        # build A = sum_i x_i v_i v_i^T + lambda I
        A = (V.T * x) @ V  # (d,d) ; broadcasting: V.T * x expands x over rows of V.T
        A = A + lambd * torch.eye(d, device=device)

        trAinv, gradA = trace_inv_and_grad(A)  # gradA is dxd matrix: d tr(A^{-1}) / dA
        # compute gradient wrt x_i: d tr(A^{-1})/d x_i = <gradA, v_i v_i^T> = v_i^T gradA v_i
        # since gradA is -A^{-2}, this equals v_i^T (-A^{-2}) v_i
        # we compute scores g_i = v_i @ gradA @ v_i
        # vectorized:
        # first compute M = gradA @ V.T  -> d x n
        M = gradA @ V.T  # (d, n)
        g = (V * M.T).sum(dim=1)  # (n,)  since (V * (gradA @ V.T).T).sum(dim=1)
        # gradient descent step (note gradient is g; we move opposite sign)
        x = x - lr * g
        # project onto [0,1] and sum(x)=k: simple projection onto simplex with box
        # first clip to [0,1]
        x = x.clamp(0.0, 1.0)
        # then project to sum = k using standard simplex projection (when necessary)
        s = x.sum().item()
        if s == 0:
            x = torch.full_like(x, float(k) / n)
        else:
            # adjust to meet sum k while keeping in [0,1] via clipped simplex projection:
            # we use simple algorithm: project onto simplex then clamp repeatedly (few iterations)
            # Implementation: projection onto simplex (no upper bound), then clamp to <=1 and repeat if needed
            def proj_simplex(v, k_):
                # Duchi et al. projection onto simplex
                v_sorted, _ = torch.sort(v, descending=True)
                cssv = torch.cumsum(v_sorted, dim=0)
                rho = torch.nonzero(v_sorted * torch.arange(1, len(v)+1, device=v.device) > (cssv - k_), as_tuple=False)
                if rho.numel() == 0:
                    theta = 0.0
                else:
                    rho = rho[-1].item()
                    theta = (cssv[rho] - k_) / (rho + 1)
                return torch.clamp(v - theta, min=0.0)

            x = proj_simplex(x, float(k))
            # ensure clipping to 1
            x = torch.clamp(x, 0.0, 1.0)

        if verbose and (t % (iters//5 + 1) == 0 or t==iters-1):
            with torch.no_grad():
                A = (V.T * x) @ V + lambd * torch.eye(d, device=device)
                val = torch.trace(torch.linalg.inv(A)).item()
                print(f"iter {t:4d}, objective tr(A^-1) = {val:.6e}, sum(x)={x.sum().item():.6f}")

    return x.detach()

# -------------------------
# 2) compute beta and z
# -------------------------
def compute_beta_and_z(V, x, k, lambd, eps=1e-8):
    """
    V: (n,d)
    x: (n,)
    returns beta, z (n,)
    """
    n, d = V.shape
    # compute spectral norm of A = V(x)V(x)^T
    A = (V.T * x) @ V  # dxd
    # spectral norm:
    eigs = torch.linalg.eigvalsh(A)
    spec = eigs.max().clamp(min=0.0).item()
    lambda_prime = lambd / (spec + eps)
    # paper uses beta = 1 + (eps/4)*sqrt(1 + lambda')
    # Here `eps` in paper is approximation param; to avoid name clash use alpha_eps
    # We'll use a default small alpha_eps, but we allow passing different eps if needed.
    alpha_eps = 0.1  # you can tune
    beta = 1.0 + (alpha_eps / 4.0) * ((1.0 + lambda_prime) ** 0.5)
    # compute z
    # guard against beta - x small or negative
    denom = (beta - x).clamp(min=1e-8)
    z = x / denom
    return beta, z

# -------------------------
# 3) Sequential PVS sampler (practical approximate sampler)
#    Maintains Z = sum_{i in S} v_i v_i^T + lambda I and its inverse via SM update.
# -------------------------
def pvs_sequential_sampler(V, z, k, lambd, device='cpu'):
    """
    V: (n,d), z: (n,), sample k indices S according to distribution proportional to
       mu(S) * det(Z_S) where mu(S) = prod_{i in S} z_i
    Sequential approximation:
      at each step pick i with probability proportional to z_i * (1 + v_i^T Z^{-1} v_i)
    Returns list of indices
    """
    n, d = V.shape
    V = V.to(device)
    z = z.to(device)
    selected = []
    remaining = torch.ones(n, dtype=torch.bool, device=device)
    # initialize Z and invZ
    Z = lambd * torch.eye(d, device=device)
    invZ = (1.0 / lambd) * torch.eye(d, device=device)  # inverse of lambda I

    for t in range(k):
        # compute scores for remaining items: s_i = z_i * (1 + v_i^T invZ v_i)
        V_rem = V[remaining]  # m x d
        z_rem = z[remaining]  # m
        # compute q = (V_rem @ invZ) * V_rem  -> m (via rowwise)
        M = (V_rem @ invZ)  # (m, d)
        q = (M * V_rem).sum(dim=1)  # (m,)  = v_i^T invZ v_i
        scores = z_rem * (1.0 + q)
        # numerical safety
        scores = scores.clamp(min=0.0)
        ssum = scores.sum().item()
        if ssum <= 0:
            # fall back: uniform pick among remaining
            idx_in_rem = torch.randint(0, remaining.sum().item(), (1,)).item()
        else:
            probs = (scores / ssum).cpu()
            idx_in_rem = torch.multinomial(probs, 1).item()
        # map to global index
        rem_idx_tensor = torch.nonzero(remaining, as_tuple=False).view(-1)
        chosen = int(rem_idx_tensor[idx_in_rem].item())
        selected.append(chosen)
        # update Z and invZ via Sherman-Morrison:
        v = V[chosen].unsqueeze(1)  # d x 1
        # invZ_new = invZ - (invZ v v^T invZ) / (1 + v^T invZ v)
        invZ_v = invZ @ v  # d x 1
        denom = (1.0 + (v.T @ invZ_v)).squeeze()
        if denom.abs() < 1e-12:
            # numerical guard: recompute inverse directly (more expensive)
            Z = Z + v @ v.T
            invZ = torch.linalg.inv(Z)
        else:
            invZ = invZ - (invZ_v @ invZ_v.T) / denom
            Z = Z + v @ v.T
        remaining[chosen] = False

    return selected

# -------------------------
# Full pipeline wrapper
# -------------------------
def raod_pvs_pipeline(V, k, lambd=1e-3, pgd_iters=400, pgd_lr=1e-1, device='cpu', verbose=False):
    """
    End-to-end pipeline:
      - solve relaxation with PGD
      - compute beta, z
      - sequential PVS sampling returning K indices
    """
    V = V.to(device)
    x = solve_relaxation_pgd(V, k, lambd=lambd, iters=pgd_iters, lr=pgd_lr, device=device, verbose=verbose)
    beta, z = compute_beta_and_z(V, x, k, lambd)
    S = pvs_sequential_sampler(V, z, k, lambd, device=device)
    return {
        'x': x,
        'beta': beta,
        'z': z,
        'S': S
    }



def a_optimal_design(X, k, m, tau, lam=1e-6, seed=3407, device="cuda"):
    """
    A-optimal design with Gaussian embedding + random pivoted QR init + soft sampling.
    X: (N, d) data matrix
    k: total coreset size
    m: embedding dimension (m < k)
    tau: temperature (e.g. exp(-3))
    """
    torch.manual_seed(seed)
    X = X.to(device)
    N, d = X.shape

    # Step 1: Gaussian embedding
    Gamma = torch.randn(d, m, device=device) / (m**0.5)
    X_tilde = X @ Gamma  # (N, m)

    # Step 2: initial selection via random pivoted QR
    S = randomly_pivoted_qr_batch(X_tilde, m, seed=seed, device=device)
    mask = torch.zeros(N, dtype=torch.bool, device=device)
    mask[S] = True

    # Step 3: init A and A_inv
    X_init = X_tilde[S]  # (m, m)
    A = X_init.T @ X_init + lam * torch.eye(m, device=device)
    A_inv = torch.linalg.inv(A)
    traces = []
    # Step 4: main loop
    pbar = tqdm(range(k - m), desc='select')
    for _ in pbar:
        traces.append(torch.trace(A_inv).item())
        cand_idx = torch.where(~mask)[0]
        X_cand = X_tilde[cand_idx]   # (Nc, m)

        # compute decreases using vectorized Woodbury
        AX = A_inv @ X_cand.T        # (m, Nc)
        quad = (X_cand * AX.T).sum(1)      # (Nc,)
        norm2 = AX.pow(2).sum(0)           # (Nc,)
        decreases = norm2 / (1.0 + quad)   # Δ(i)

            # sampling
            # weights = torch.exp(decreases / tau)
            # probs = weights / weights.sum()
            # chosen_rel = torch.multinomial(probs, 1).item()
        
        # decreases = decreases.clamp(max=1e6)   # 防止极大值
        max_val = decreases.max()
        stable_exp = torch.exp((decreases - max_val) / tau)
        probs = stable_exp / stable_exp.sum()
        chosen_rel = torch.multinomial(probs, 1).item()
        chosen = cand_idx[chosen_rel].item()

        # update A_inv
        u = X_tilde[chosen]
        Au = A_inv @ u
        denom = 1.0 + u @ Au
        A_inv = A_inv - torch.outer(Au, Au) / denom

        mask[chosen] = True
        S.append(chosen)

    return S, traces

def v_optimal_design(X, k, m, tau, lam=1e-6, seed=42, device="cuda", eps=1e-10, batch_size=16):
    """
    V-optimal design using Gaussian embedding + random pivoted QR + soft sampling
    X: (N, d) data matrix
    n: total coreset size
    m: embedding dimension / initial sketch size
    tau: temperature
    """
    torch.manual_seed(seed)
    X = X.to(device)
    N, d = X.shape

    # Step 1: Gaussian embedding
    Gamma = torch.randn(d, m, device=device) / (m**0.5)
    X_tilde = X @ Gamma  # (N, m)

    # Step 2: initial selection via random pivoted QR
    S = randomly_pivoted_qr_batch(X_tilde, m)
    print("random pivoted QR:", S)
    mask = torch.zeros(N, dtype=torch.bool, device=device)
    mask[S] = True

    # Step 3: initialize Y
    X_init = X_tilde[S]  # (m, m)
    XTX_inv = torch.linalg.inv(X_init.T @ X_init + lam*torch.eye(m, device=device))
    Y = X_tilde @ XTX_inv   # (N, m)
    
    # Step 4: main loop (t = m+1 to n)
    for _ in tqdm(range(k - m), desc='select'):
        cand_idx = torch.where(~mask)[0]
        p_list = []
        for start in tqdm(range(0, len(cand_idx), batch_size), desc='evaluate candidates', leave=False):
            end = min(start + batch_size, len(cand_idx))
            cand_batch = cand_idx[start:end]
            X_cand = X_tilde[cand_batch]   # (Nc, m)
        

            # compute decreases Δ
            YX = Y @ X_cand.T            # (N, Nc)
            diag = Y[cand_batch] * X_cand  # (Nc, m) elementwise multiplication
            eYX = (Y[cand_batch] * X_cand).sum(1)  # e_i^T Y x_i
            norm2 = YX.pow(2).sum(0)           # ||Y x_i||^2 for each candidate
        
            denom = 1.0 + eYX
            small_denominator_mask = torch.abs(denom) < eps
            denom = torch.where(small_denominator_mask, torch.tensor(eps, device=X.device), denom)
            decreases = norm2 / denom

            delta_mean = torch.mean(decreases)
            delta_std = torch.std(decreases)
            if delta_std > eps:
                delta_normalized = (decreases - delta_mean) / delta_std
            else:
                delta_normalized = decreases - delta_mean
        
            # 使用更保守的指数范围
            exp_values = torch.clamp(delta_normalized / tau, min=-50.0, max=50.0)
            p_values = torch.exp(exp_values)
            p_values = torch.nan_to_num(p_values, nan=0.0, posinf=1e10, neginf=0.0)
            p_values = torch.clamp(p_values, min=0.0)
            p_list.append(p_values)
        p_list = torch.cat(p_list)
        # print(p_list.shape)
        p_sum = torch.sum(p_list)
        if p_sum > 0:
            p_normalized = p_values / p_sum
            p_normalized = p_normalized / torch.sum(p_normalized) # redundant
            selected_idx = torch.multinomial(p_normalized, 1).item()

        # max_val = decreases.max()
        # stable_exp = torch.exp((decreases - max_val) / tau)
        # probs = stable_exp / stable_exp.sum()
        # chosen_rel = torch.multinomial(probs, 1).item()
        # chosen = cand_idx[chosen_rel].item()
        chosen = cand_idx[selected_idx].item()

        # update S and mask
        S.append(chosen)
        mask[chosen] = True

        # update Y: Y <- Y - (Y x_i)(e_i^T Y) / (1 + e_i^T Y x_i)
        u = X_tilde[chosen]              # (m,)
        Yu = Y @ u                        # (N,)
        ei_Y = Y[chosen]                  # (m,)
        denom = 1.0 + (ei_Y @ u)
        Y = Y - torch.outer(Yu, ei_Y) / denom

    return S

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

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings_bert(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    # torch.exp(torch.tensor(-3.0))
    # selected, traces = a_optimal_design(X=embeddings, k=args.num_select, tau=0.0497871, m=32, lam=0, device=args.device, seed=3407)
    selected = v_optimal_design(X=embeddings, k=args.num_select, tau=0.0497871, m=256, lam=0, device=args.device, seed=42, batch_size=2048)
    print("selected indices:", selected)
    # print("traces:", traces)
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)


# python RPAopt.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_RPVopt_1k_bert_Gauss256_lam0_seed42.json --cached_embeddings saves/embeddings_alpaca_bert_CLS_clean.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

# python RPAopt.py --input data/IMDB/train.json --output results/AGNews_RPVopt_4k.json --save_embeddings saves/embeddings_IMDB_bert_CLS_clean.pt --model model/bert-base-uncased --num_select 4000 --device cuda

# python RPAopt.py --input data/tuluv2/tuluv2_data_en_80k.json --output results/tuluv2_RPVopt_2k_new.json --output_2 results/tuluv2_RPVopt_2k_new.json --cached_embeddings saves/embeddings_tuluv2_bert_CLS_clean.pt --model model/bert-base-uncased --num_select 2000 --device cuda