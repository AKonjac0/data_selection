import torch

def fisher_trace(N=5, d=6, C=10, seed=0, eps=1e-15):
    torch.manual_seed(seed)
    
    # -------------------- 数据生成 --------------------
    x = torch.randn(N, d)
    omega = torch.randn(C, d)
    pi = torch.softmax(x @ omega.T, dim=1)  # [N, C]
    
    # -------------------- 原始 Fisher 矩阵 F_S --------------------
    F_S = torch.zeros(C*d, C*d)
    for i in range(N):
        # 分类协方差矩阵
        M_i = torch.diag(pi[i]) - pi[i][:, None] @ pi[i][None, :]
        # Kronecker 构造 F_i = M_i ⊗ (x_i x_i^T)
        F_S += torch.kron(M_i, x[i][:, None] @ x[i][None, :])
    
    F_S_inv = torch.linalg.inv(F_S + eps*torch.eye(C*d))
    
    
    tr_F_S_inv = torch.trace(F_S_inv)

    print(F_S @ F_S_inv)
    
    # -------------------- 近似 Fisher 矩阵 F_S' --------------------
    # α_i = tr(M_i)/(C-1)
    alpha = torch.zeros(N)
    for i in range(N):
        M_i = torch.diag(pi[i]) - pi[i][:, None] @ pi[i][None, :]
        alpha[i] = torch.trace(M_i) / (C - 1)
    
    # F_S' = sum_i α_i x_i x_i^T ⊗ I_C
    F_S_prime = torch.zeros(d, d)
    for i in range(N):
        F_S_prime += alpha[i] * torch.outer(x[i], x[i])
    
    F_S_prime_inv = torch.linalg.inv(F_S_prime + eps*torch.eye(d))
    
    print(F_S_prime @ F_S_prime_inv)
    tr_F_S_prime_inv = C * torch.trace(F_S_prime_inv)

    print(tr_F_S_prime_inv, tr_F_S_inv)


fisher_trace()