import torch

# 假设设置
B = 2       # batch size
L = 5       # token length
C = 3       # 标签类别数
d = 4       # hidden size

# 随机生成 token hidden states [B, L, d] 和 softmax 概率 [B, L, C]
torch.manual_seed(0)
h = torch.randn(B, L, d)
pi = torch.softmax(torch.randn(B, L, C), dim=-1)

# 构建原始 Fisher 矩阵 F
F_list = []
for i in range(B):
    F_i = torch.zeros(C*d, C*d)
    for t in range(L):
        C_i_t = torch.diag(pi[i,t]) - pi[i,t][:,None] @ pi[i,t][None,:]  # [C,C]
        H_i_t = h[i,t][:,None] @ h[i,t][None,:]                           # [d,d]
        F_i += torch.kron(C_i_t, H_i_t)                                   # [C*d, C*d]
    F_list.append(F_i)
F = sum(F_list)

# --- Kronecker rank-1 近似 pooling ---
x_FA_list = []
for i in range(B):
    # 标签侧 C_i 聚合为平均
    C_i_sum = sum(torch.diag(pi[i,t]) - pi[i,t][:,None] @ pi[i,t][None,:] for t in range(L))
    # 主特征向量 u_i
    lambda_C, u_C = torch.linalg.eigh(C_i_sum)
    u_C = u_C[:, -1]             # 最大特征值对应向量
    lambda_C_max = lambda_C[-1]

    # 表示侧 H_i 聚合为 Fisher-aware pooling
    H_i_sum = sum(h[i,t][:,None] @ h[i,t][None,:] for t in range(L))
    lambda_H, u_H = torch.linalg.eigh(H_i_sum)
    u_H = u_H[:, -1]
    lambda_H_max = lambda_H[-1]

    # Kronecker rank-1 近似
    x_FA = torch.sqrt(lambda_C_max * lambda_H_max) * torch.kron(u_C, u_H)  # [C*d]
    x_FA_list.append(x_FA)
x_FA_tensor = torch.stack(x_FA_list, dim=0)  # [B, C*d]

# 构建近似 Fisher 矩阵 F'
F_prime = sum(x[:,None] @ x[None,:] for x in x_FA_tensor)

# 计算 Frobenius 范数误差
error = torch.norm(F - F_prime, p='fro')
print(F, F_prime)
print(torch.norm(F, p='fro'), torch.norm(F_prime, p='fro'))
print("Frobenius norm error:", error.item())