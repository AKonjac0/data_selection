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

def init_local_batch(X, m, F_inv=None, seed=42, dtype=torch.float32, reg=1e-3, eps=1e-14, delta=1e-6, max_iters=1000, device='cuda'):
    X = X.to(device=device, dtype=dtype)
    N, d = X.shape
    torch.manual_seed(seed)
    selected = torch.randperm(N)[:m]
    # print("selected:", selected)
    if F_inv is None:
        F = X[selected].T @ X[selected]
        regI = reg * torch.eye(d, device=device, dtype=dtype)
        F_inv = torch.linalg.inv(F + regI)
        
    traces = []
    
    for _ in tqdm(range(max_iters), desc='init local search'):
        trace_old = torch.trace(F_inv)
        
        traces.append(trace_old)
        # --- Step 1: compute all Fi_removed for i in S ---
        X_sel = X[selected]               # [k, d]
        U = F_inv @ X_sel.T               # [d, k]
        denom_i = 1.0 - torch.sum(X_sel * U.T, dim=1)  # [k]
        valid_mask = denom_i.abs() > eps

        Fi_removed_list = []
        trace_removed = []
        for idx, ok in enumerate(tqdm(valid_mask, desc='compute Fi_removed', leave=False)):
            if not ok:
                Fi_removed_list.append(None)
                trace_removed.append(float('inf'))
                continue
            x_i = X_sel[idx]
            ui = U[:, idx:idx+1]  # [d,1]
            Fi_removed = F_inv + (ui @ ui.T) / denom_i[idx]
            Fi_removed_list.append(Fi_removed)
            trace_removed.append(torch.trace(Fi_removed))
            # Fi_removed_origin = torch.linalg.inv()
            # print(f"error: {trace_old}, {torch.trace(Fi_removed).item()}, {torch.trace(Fi_removed_origin).item()}")
        trace_removed = torch.tensor(trace_removed, device=device, dtype=dtype)
        # --- Step 2: evaluate all candidate j for each Fi_removed ---
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[selected] = False
        candidates = torch.nonzero(mask, as_tuple=False).flatten()
        X_cand = X[candidates]  # [Nc, d]

        best_val = trace_old
        best_pair = None
        best_Finv_new = None

        for i_idx, Fi_removed in enumerate(tqdm(Fi_removed_list, desc='evaluate candidates', leave=False)):
            if Fi_removed is None:
                continue
            # [d, Nc]
            Uj = Fi_removed @ X_cand.T
            denom_j = 1.0 + torch.sum(X_cand * Uj.T, dim=1)  # [Nc]
            num_j = torch.sum(Uj * Uj, dim=0)                # [Nc]

            delta_tr = - num_j / (denom_j + eps)
            trace_new_all = trace_removed[i_idx] + delta_tr  # [Nc]

            val, j_idx = torch.min(trace_new_all, dim=0)
            if val < (1.0 - delta) * best_val:
                # store best swap
                best_val = val
                j = candidates[j_idx]
                x_j = X[j]
                denom_j_scalar = 1.0 + x_j @ (Fi_removed @ x_j)
                Fi_new = Fi_removed - (Fi_removed @ x_j[:, None] @ x_j[None, :] @ Fi_removed) / denom_j_scalar
                best_pair = (i_idx, j.item())
                best_Finv_new = Fi_new

        if best_pair is None:
            print("No improvement!")
            break  # no improvement
        else:
            # apply swap
            i_idx, j = best_pair
            F_inv = best_Finv_new
            print(f"swap {selected[i_idx]} with {j}, trace: {trace_old:.20f} -> {torch.trace(F_inv):.20f}, diff = {(trace_old - torch.trace(F_inv)):.20f}")
            selected[i_idx] = j
        
    return selected
    





def local_search_a_optimal_full(X, selected, data, output_dir="results/local_delta{0}/{1}.json", max_iters=100, F_inv=None, device="cuda", eps=1e-20, delta=1e-3, reg=1e7, dtype=torch.float32, mode="best"):
    """
    Local search for A-optimal design with Woodbury updates.
    Vectorized over both i in selected and j in not-selected.

    Args:
        X: [N, d] data matrix.
        selected: list or tensor of indices for current selection.
        max_iters: number of local search rounds.
        F_inv: current inverse Fisher matrix (d, d) or None.
        device: torch device.
        eps: numerical stability.
    Returns:
        selected: updated indices after local search
        F_inv: updated inverse Fisher matrix
    """
    
    X = X.to(device=device, dtype=dtype)
    N, d = X.shape
    selected = torch.tensor(selected, dtype=torch.long, device=device)

    if F_inv is None:
        F = X[selected].T @ X[selected]
        regI = reg * torch.eye(d, device=device, dtype=dtype)
        F_inv = torch.linalg.inv(F + regI)
        
    traces = []
    visited = torch.zeros(N, device=device, dtype=torch.bool)
    
    for _ in tqdm(range(max_iters), desc='local search'):
        trace_old = torch.trace(F_inv)
        traces.append(trace_old)
        # --- Step 1: compute all Fi_removed for i in S ---
        X_sel = X[selected]               # [k, d]
        U = F_inv @ X_sel.T               # [d, k]
        denom_i = 1.0 - torch.sum(X_sel * U.T, dim=1)  # [k]
        valid_mask = denom_i.abs() > eps

        Fi_removed_list = []
        trace_removed = []
        for idx, ok in enumerate(tqdm(valid_mask, desc='compute Fi_removed', leave=False)):
            if not ok:
                Fi_removed_list.append(None)
                trace_removed.append(float('inf'))
                continue
            x_i = X_sel[idx]
            ui = U[:, idx:idx+1]  # [d,1]
            Fi_removed = F_inv + (ui @ ui.T) / denom_i[idx]
            Fi_removed_list.append(Fi_removed)
            trace_removed.append(torch.trace(Fi_removed))
        trace_removed = torch.tensor(trace_removed, device=device, dtype=dtype)

        # --- Step 2: evaluate all candidate j for each Fi_removed ---
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[selected] = False
        candidates = torch.nonzero(mask, as_tuple=False).flatten()
        X_cand = X[candidates]  # [Nc, d]

        best_val = trace_old
        best_pair = None
        best_Finv_new = None

        for i_idx, Fi_removed in enumerate(tqdm(Fi_removed_list, desc='evaluate candidates', leave=False)):
            if Fi_removed is None:
                continue
            # [d, Nc]
            Uj = Fi_removed @ X_cand.T
            denom_j = 1.0 + torch.sum(X_cand * Uj.T, dim=1)  # [Nc]
            num_j = torch.sum(Uj * Uj, dim=0)                # [Nc]

            delta_tr = - num_j / (denom_j + eps)
            trace_new_all = trace_removed[i_idx] + delta_tr  # [Nc]

            val, j_idx = torch.min(trace_new_all, dim=0)
            if val < (1.0 - delta) * best_val:
                # store best swap
                best_val = val
                j = candidates[j_idx]
                x_j = X[j]
                denom_j_scalar = 1.0 + x_j @ (Fi_removed @ x_j)
                Fi_new = Fi_removed - (Fi_removed @ x_j[:, None] @ x_j[None, :] @ Fi_removed) / denom_j_scalar
                best_pair = (i_idx, j.item())
                best_Finv_new = Fi_new
                if mode == "first":
                    break
                
        if best_pair is None:
            print("No improvement!")
            break  # no improvement
        else:
            # apply swap
            i_idx, j = best_pair
            F_inv = best_Finv_new
            print(f"swap {selected[i_idx]} with {j}, trace: {trace_old:.20f} -> {torch.trace(F_inv):.20f}, diff = {(trace_old - torch.trace(F_inv)):.20f}")
            
            
            if visited[selected[i_idx]] == True:
                print(f"repeated swap: {selected[i_idx]}")
            visited[j] = True
            
            selected[i_idx] = j
        
        if (_ + 1) % 50 == 0:
            if not os.path.exists(f"results/local_delta{delta}"):
                os.mkdir(f"results/local_delta{delta}")
            print(f"saving checkpoint {_ + 1}")
            get_sample_json(data_list=data, output_file_path=output_dir.format(delta, _ + 1), indices=selected)

    
    return selected, traces


def fast_fd(X: torch.Tensor, l: int, device='cuda'):
    """
    Strict batch Fast-FD following Algorithm 3.1
    X: [N x d] data matrix
    l: target sketch rank
    Returns:
        B: [2l x d] sketch matrix
    """
    N, d = X.shape
    B = torch.zeros((2*l, d), device=device, dtype=X.dtype)
    
    zero_rows = torch.arange(2*l)  # index of zero rows
    zero_count = 2*l  # number of zero rows currently

    batch_size = l  # each batch fills exactly the zero rows to trigger SVD

    for start in tqdm(range(0, N, batch_size), desc='fast FD'):
        end = min(start + batch_size, N)
        batch = X[start:end].to(device)  # [b x d]
        b_rows = batch.shape[0]

        # find zero rows to insert
        insert_idx = zero_rows[:b_rows]
        B[insert_idx] = batch

        # update zero rows
        zero_rows = zero_rows[b_rows:]
        zero_count -= b_rows

        # if no zero rows left, compress
        if zero_count == 0:
            # SVD
            U, S, Vh = torch.linalg.svd(B, full_matrices=False)
            delta = S[l-1]**2  # sigma_l^2
            S_shrink = torch.sqrt(torch.clamp(S[:l]**2 - delta, min=0.0))
            # shrink and update B
            B[:l] = torch.diag(S_shrink) @ Vh[:l, :]
            B[l:] = 0  # last l rows zero
            # reset zero rows
            zero_rows = torch.arange(l, 2*l)
            zero_count = l

    return B

def fd_sketch(X: torch.Tensor, r: int, l: int = None, device='cuda'):
    """
    Full FD pipeline using strict batch Fast-FD + SVD projection
    X: [N x d]
    r: target reduced dimension
    l: sketch rank, default 2*r
    Returns:
        X_reduced: [N x r]
    """
    if l is None:
        l = max(2*r, r+1)
    # compute sketch
    B = fast_fd(X, l, device=device)
    # take non-zero rows for SVD (first l rows)
    B_nonzero = B[:l]
    U, S, Vh = torch.linalg.svd(B_nonzero, full_matrices=False)
    V_r = Vh[:r].T  # [d x r]
    # project original data
    X_reduced = X.to(device) @ V_r  # [N x r]
    return X_reduced