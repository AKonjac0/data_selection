# from utils.utils import *
# import time
# # (此处应包含上一回答中定义的 calculate_objective_trace_torch 函数)
# # def calculate_objective_trace_torch(D_current, U_current, pi_candidate, epsilon=1e-9):
# #     """
# #     高效计算 tr((D_new - U_new @ U_new.T)^-1) 的值，使用 PyTorch。
# #     (此函数与上一版本相同)
# #     """
# #     device = D_current.device
# #     D_new_diag = D_current + pi_candidate
# #     pi_col = pi_candidate.unsqueeze(1)
# #     if U_current.shape[1] == 0:
# #         U_new = pi_col
# #     else:
# #         U_new = torch.hstack([U_current, pi_col])
# #     k_new = U_new.shape[1]
# #     D_new_inv_diag = 1.0 / (D_new_diag + epsilon)
# #     trace_diag_part = torch.sum(D_new_inv_diag)
# #     D_new_inv_sq_diag = D_new_inv_diag.pow(2)
# #     term_G = U_new.T @ (D_new_inv_diag.unsqueeze(1) * U_new)
# #     G = torch.eye(k_new, device=device) - term_G
# #     term_W = U_new.T @ (D_new_inv_sq_diag.unsqueeze(1) * U_new)
# #     W = term_W
# #     try:
# #         G_inv = torch.linalg.inv(G)
# #         trace_low_rank_part = torch.trace(G_inv @ W)
# #     except torch.linalg.LinAlgError:
# #         return torch.tensor(float('inf'), device=device)
# #     return trace_diag_part + trace_low_rank_part


# # def select_vectors(embeddings, model, k_to_select=1000, batch_size=32, device=None, dtype=torch.float32):
    
# #     # device auto-select
# #     if device is None:
# #         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #     elif isinstance(device, str):
# #         device = torch.device(device)

# #     # convert inputs to torch on device
# #     if not torch.is_tensor(embeddings):
# #         embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
# #     else:
# #         embeddings = embeddings.to(device=device, dtype=dtype)
# #     n, d = embeddings.shape
# #     print(n, d)
# #     embeddings = embeddings.to(device)
# #     vocab_size = model.config.vocab_size
    
# #     # 提取 lm_head 层，这是我们唯一需要的模型部分
# #     lm_head = model.get_output_embeddings()
# #     if lm_head is None or not isinstance(lm_head, torch.nn.Linear):
# #          raise TypeError("无法从模型中获取有效的 lm_head (nn.Linear)。请检查模型结构。")

# #     # 初始化状态变量，存储在GPU上
# #     D_selected = torch.zeros(vocab_size, device=device, dtype=embeddings.dtype)
# #     U_selected = torch.empty((vocab_size, 0), device=device, dtype=embeddings.dtype)
    
# #     candidate_indices = list(range(n))
# #     selected_indices = []

# #     print(f"开始高效选择... 维度 C={vocab_size}, 候选总数={n}, 计划选择 k={k_to_select}")
# #     print("优化：直接使用 LM Head 计算 Logits。")

# #     # --- 2. 迭代选择过程 ---
# #     for k_round in range(k_to_select):
# #         print(f"\n--- 第 {k_round + 1}/{k_to_select} 轮选择 ---")
        
# #         min_trace_in_round = torch.tensor(float('inf'), device=device)
# #         best_candidate_idx_in_round = -1

# #         pbar = tqdm(range(0, len(candidate_indices), batch_size), desc="评估候选者")
# #         for i in pbar:
# #             batch_indices = candidate_indices[i:i + batch_size]
# #             batch_hidden_states = embeddings[batch_indices]

# #             # --- 优化点：直接使用 lm_head 计算 logits ---
# #             with torch.no_grad():
# #                 logits = lm_head(batch_hidden_states)
# #                 pi_batch = torch.softmax(logits, dim=-1)

# #             # --- 评估批次中的每一个候选者 ---
# #             for j, original_idx in enumerate(batch_indices):
# #                 pi_candidate = pi_batch[j]
# #                 trace = calculate_objective_trace_torch(D_selected, U_selected, pi_candidate)
                
# #                 if trace < min_trace_in_round:
# #                     min_trace_in_round = trace
# #                     best_candidate_idx_in_round = original_idx
# #                     pbar.set_postfix({"min_trace": f"{min_trace_in_round.item():.4f}"})

# #         # --- 3. 更新状态 ---
# #         if best_candidate_idx_in_round == -1:
# #             print("警告: 未能找到有效的候选向量。提前终止。")
# #             break

# #         print(f"本轮最优选择: 索引 {best_candidate_idx_in_round}, 最小迹 = {min_trace_in_round.item():.4f}")

# #         # 为更新状态，重新计算最优的pi
# #         with torch.no_grad():
# #             best_hidden_state = embeddings[best_candidate_idx_in_round].unsqueeze(0) # Shape: [1, d]
# #             logits = lm_head(best_hidden_state) # Shape: [1, vocab_size]
# #             pi_best = torch.softmax(logits, dim=-1).squeeze(0) # Shape: [vocab_size]

# #         # 更新 D 和 U
# #         D_selected += pi_best
# #         U_selected = torch.hstack([U_selected, pi_best.unsqueeze(1)])
        
# #         selected_indices.append(best_candidate_idx_in_round)
# #         candidate_indices.remove(best_candidate_idx_in_round)

# #     print("\n" + "="*20 + " 选择完成 " + "="*20)
# #     return selected_indices

# def calculate_objective_trace_batch(D_current, U_current, pi_batch, epsilon=1e-9):
#     """
#     高效、并行地计算一批候选向量的目标函数值。

#     参数:
#     D_current (torch.Tensor): [C] 维张量，当前已选向量之和。
#     U_current (torch.Tensor): [C, k_current] 张量，存储当前已选向量。
#     pi_batch (torch.Tensor): [B, C] 张量，B是批大小，代表一批候选向量。
#     epsilon (float): 用于防止除以零的小数。

#     返回:
#     torch.Tensor: [B] 维张量，包含每个候选向量对应的 tr(M_inv) 的值。
#     """
#     device = D_current.device
#     B, C = pi_batch.shape
#     k_current = U_current.shape[1]
#     k_new = k_current + 1

#     # --- 步骤 1: 构造批量的 D_new 和 U_new ---
#     # D_new_diag: [B, C]. 利用广播机制 (D_current 的 [C] -> [1, C])
#     D_new_diag = D_current.unsqueeze(0) + pi_batch

#     # U_new: [B, C, k_new]. 这是最技巧性的部分。
#     # 将 U_current 扩展B次
#     U_current_batch = U_current.unsqueeze(0).expand(B, -1, -1)
#     # 将 pi_batch 变为列向量形式
#     pi_batch_cols = pi_batch.unsqueeze(2)
#     # 沿着 k 维度拼接
#     U_new = torch.cat([U_current_batch, pi_batch_cols], dim=2)
    
#     # --- 步骤 2: 计算批量的 D_new_inv 和迹 ---
#     D_new_inv_diag = 1.0 / (D_new_diag + epsilon)
#     # 沿 C 维度求和，得到每个样本的迹
#     trace_diag_part = torch.sum(D_new_inv_diag, dim=1) # Shape: [B]
#     D_new_inv_sq_diag = D_new_inv_diag.pow(2)

#     # --- 步骤 3: 构建批量的 k x k 小矩阵 G 和 W ---
#     # 使用 torch.bmm (Batch Matrix Multiply)
#     U_new_T = U_new.transpose(1, 2) # Shape: [B, k_new, C]

#     # U.T @ D_inv @ U => (U.T * D_inv_diag) @ U
#     # D_new_inv_diag shape is [B, C], unsqueeze to [B, 1, C] for broadcasting
#     term_G = torch.bmm(U_new_T * D_new_inv_diag.unsqueeze(1), U_new)
#     G = torch.eye(k_new, device=device, dtype=D_current.dtype).unsqueeze(0) - term_G

#     term_W = torch.bmm(U_new_T * D_new_inv_sq_diag.unsqueeze(1), U_new)
#     W = term_W

#     # --- 步骤 4: 批量计算逆和最终的迹 ---
#     try:
#         # linalg.inv 支持批处理
#         G_inv = torch.linalg.inv(G)
#         # 批量矩阵乘法
#         prod = torch.bmm(G_inv, W)
#         # 批量计算迹: 取出对角线元素并沿最后一个维度求和
#         trace_low_rank_part = prod.diagonal(dim1=-2, dim2=-1).sum(-1)
#     except torch.linalg.LinAlgError:
#         # 如果批次中任何一个矩阵是奇异的，为整个批次返回无穷大
#         # 也可以更精细地处理，但这是最简单安全的做法
#         return torch.full((B,), float('inf'), device=device, dtype=D_current.dtype)
        
#     return trace_diag_part + trace_low_rank_part

# def select_vectors(embeddings, model, k_to_select=1000, batch_size=32, device=None, dtype=torch.float32, sketch_dim=512):
#     """
#     在GPU上迭代选择向量，以最小化目标函数。完全并行化版本。

#     参数:
#     embeddings (Tensor or array-like): [n x d] 张量，代表 last_hidden_state。
#     model (AutoModelForCausalLM): HuggingFace预训练语言模型。
#     k_to_select (int): 需要选择的向量总数。
#     batch_size (int): 处理候选向量的批大小。
#     device (str or torch.device): 运行设备。自动检测GPU。
#     dtype (torch.dtype): 计算使用的数据类型。
#     """
#     # --- 1. 初始化和设备/类型处理 ---
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     elif isinstance(device, str):
#         device = torch.device(device)

#     if not torch.is_tensor(embeddings):
#         embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
#     else:
#         embeddings = embeddings.to(device=device, dtype=dtype)
    
#     n, d = embeddings.shape
#     vocab_size = model.config.vocab_size
#     C = sketch_dim
#     # C = vocab_size
#     lm_head = model.get_output_embeddings()
    
#     D_selected = torch.zeros(C, device=device, dtype=dtype)
#     U_selected = torch.empty((C, 0), device=device, dtype=dtype)
    
#     candidate_indices = list(range(n))
#     selected_indices = []


#     S_T = torch.randn(vocab_size, sketch_dim, device=device, dtype=dtype)
#     S_T /= torch.sqrt(torch.tensor(sketch_dim, device=device, dtype=dtype))

    
#     print(f"开始全并行选择... 设备: {device}, DType: {dtype}")
#     print(f"维度 C={vocab_size}, 候选总数={n}, 计划选择 k={k_to_select}")
    
#     # --- 2. 迭代选择过程 ---
#     for k_round in range(k_to_select):
#         print(f"\n--- 第 {k_round + 1}/{k_to_select} 轮选择 ---")
        
#         min_trace_in_round = torch.tensor(float('inf'), device=device)
#         best_candidate_idx_in_round = -1

#         pbar = tqdm(range(0, len(candidate_indices), batch_size), desc="并行评估批次")
#         t_total = 0.0
#         t = 0.0
#         for i in pbar:
#             batch_indices = candidate_indices[i:i + batch_size]
#             batch_hidden_states = embeddings[batch_indices]

#             with torch.no_grad():
#                 t0 = time.time()
#                 logits = lm_head(batch_hidden_states)
#                 pi_batch = torch.softmax(logits, dim=-1) @ S_T
#                 t1 = time.time()
#                 t_total = t_total + t1 - t0
#                 t0 = t1
#                 # --- 全并行计算迹 ---
#                 traces_batch = calculate_objective_trace_batch(D_selected, U_selected, pi_batch)
#                 t1 = time.time()

#                 t = t + t1 - t0
#                 # 在批次结果中找到最小值及其索引
#                 min_trace_in_batch, min_idx_in_batch = torch.min(traces_batch, dim=0)

#                 # 与全局最小值比较并更新
#                 if min_trace_in_batch < min_trace_in_round:
#                     min_trace_in_round = min_trace_in_batch
#                     # 获取该最小值在原始索引列表中的位置
#                     best_candidate_idx_in_round = batch_indices[min_idx_in_batch.item()]
#                     pbar.set_postfix({"min_trace": f"{min_trace_in_round.item():.4f}"})
#         print("softmax time:" + str(t_total) + ", trace time:" + str(t))
#         # --- 3. 更新状态 ---
#         if best_candidate_idx_in_round == -1:
#             print("警告: 未能找到有效的候选向量。提前终止。")
#             break

#         print(f"本轮最优选择: 索引 {best_candidate_idx_in_round}, 最小迹 = {min_trace_in_round.item():.4f}")

#         with torch.no_grad():
#             best_hidden_state = embeddings[best_candidate_idx_in_round].unsqueeze(0)
#             logits = lm_head(best_hidden_state)
#             pi_best = torch.softmax(logits, dim=-1).squeeze(0) @ S_T

#         D_selected += pi_best
#         U_selected = torch.hstack([U_selected, pi_best.unsqueeze(1)])
        
#         selected_indices.append(best_candidate_idx_in_round)
#         candidate_indices.remove(best_candidate_idx_in_round)

#     print("\n" + "="*20 + " 选择完成 " + "="*20)
#     return selected_indices

# def select_vectors_sketched(embeddings, 
#                             model, 
#                             k_to_select: int, 
#                             sketch_dim: int,
#                             batch_size: int = 32, 
#                             device=None, 
#                             dtype=torch.float32):
#     """
#     在GPU上通过低维素描(sketching)迭代选择向量，以最小化近似目标函数。
#     此版本完全并行，并且计算成本极低。

#     参数:
#     embeddings (Tensor or array-like): [n x d] 张量，代表 last_hidden_state。
#     model (AutoModelForCausalLM): HuggingFace预训练语言模型。
#     k_to_select (int): 需要选择的向量总数。
#     sketch_dim (int): 降维后的目标维度 r (r << C)。
#     batch_size (int): 处理候选向量的批大小。
#     device (str or torch.device): 运行设备。自动检测GPU。
#     dtype (torch.dtype): 计算使用的数据类型。
#     """
#     # --- 1. 初始化和设备/类型处理 ---
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     elif isinstance(device, str):
#         device = torch.device(device)

#     if not torch.is_tensor(embeddings):
#         embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
#     else:
#         embeddings = embeddings.to(device=device, dtype=dtype)
    
#     n, d = embeddings.shape
#     vocab_size = model.config.vocab_size
#     lm_head = model.get_output_embeddings()

#     print(f"开始全并行(素描)选择... 设备: {device}, DType: {dtype}")
#     print(f"词汇表维 C={vocab_size}, 降维至 r={sketch_dim}")
#     print(f"候选总数={n}, 计划选择 k={k_to_select}")

#     # --- 2. 创建固定的随机投影矩阵 S ---
#     # 这是此方法的核心。S 在整个过程中保持不变。
#     # S 的形状是 [r, C]，我们存储其转置以便于矩阵乘法
#     S_T = torch.randn(vocab_size, sketch_dim, device=device, dtype=dtype)
#     S_T /= torch.sqrt(torch.tensor(sketch_dim, device=device, dtype=dtype))

#     # --- 3. 初始化低维(r-space)的状态 ---
#     # B_s 是 r x r 的矩阵
#     B_s = torch.zeros((sketch_dim, sketch_dim), device=device, dtype=dtype)
    
#     candidate_indices = list(range(n))
#     selected_indices = []

#     # --- 4. 迭代选择过程 ---
#     for k_round in range(k_to_select):
#         print(f"\n--- 第 {k_round + 1}/{k_to_select} 轮选择 ---")
        
#         min_trace_in_round = torch.tensor(float('inf'), device=device)
#         best_candidate_idx_in_round = -1

#         pbar = tqdm(range(0, len(candidate_indices), batch_size), desc="并行评估(素描)")
#         for i in pbar:
#             batch_indices = candidate_indices[i:i + batch_size]
#             batch_hidden_states = embeddings[batch_indices]

#             with torch.no_grad():
#                 logits = lm_head(batch_hidden_states)
#                 pi_batch_full = torch.softmax(logits, dim=-1) # Shape: [B, C]

#                 # --- 核心步骤: 将高维 pi 投影到低维 r-space ---
#                 pi_s_batch = pi_batch_full @ S_T # Shape: [B, r]

#                 # --- 全并行计算: 直接在 r-space 中构建和求逆 ---
#                 # 广播 B_s 到批次维度: [r, r] -> [1, r, r]
#                 B_s_batch = B_s.unsqueeze(0)
                
#                 # M_s = B_s + diag(pi_s) - pi_s * pi_s^T
#                 # 使用 torch.diag_embed 进行批量对角化
#                 # 使用 torch.bmm 进行批量外积
#                 M_s_batch = B_s_batch + torch.diag_embed(pi_s_batch) - \
#                             torch.bmm(pi_s_batch.unsqueeze(2), pi_s_batch.unsqueeze(1))
                
#                 try:
#                     # 批量求逆和求迹
#                     inv_M_s_batch = torch.linalg.inv(M_s_batch)
#                     traces_batch = inv_M_s_batch.diagonal(dim1=-2, dim2=-1).sum(-1)
#                 except torch.linalg.LinAlgError:
#                     traces_batch = torch.full((len(batch_indices),), float('inf'), device=device, dtype=dtype)
                
#                 min_trace_in_batch, min_idx_in_batch = torch.min(traces_batch, dim=0)

#                 if min_trace_in_batch < min_trace_in_round:
#                     min_trace_in_round = min_trace_in_batch
#                     best_candidate_idx_in_round = batch_indices[min_idx_in_batch.item()]
#                     pbar.set_postfix({"min_trace": f"{min_trace_in_round.item():.4f}"})
        
#         # --- 5. 更新状态 ---
#         if best_candidate_idx_in_round == -1:
#             print("警告: 未能找到有效的候选向量。提前终止。")
#             break

#         print(f"本轮最优选择: 索引 {best_candidate_idx_in_round}, 最小迹(近似) = {min_trace_in_round.item():.4f}")

#         # 重新计算最优的 pi_s 并更新 B_s
#         with torch.no_grad():
#             best_hidden_state = embeddings[best_candidate_idx_in_round].unsqueeze(0)
#             pi_best_full = torch.softmax(lm_head(best_hidden_state), dim=-1)
#             pi_s_best = (pi_best_full @ S_T).squeeze(0) # Shape: [r]

#         # 更新低维的 B 矩阵
#         B_s += torch.diag(pi_s_best) - torch.outer(pi_s_best, pi_s_best)
        
#         selected_indices.append(best_candidate_idx_in_round)
#         candidate_indices.remove(best_candidate_idx_in_round)

#     print("\n" + "="*20 + " 选择完成 " + "="*20)
#     return selected_indices


# if __name__ == "__main__":
#     np.random.seed(0)

#     import argparse

#     parser = argparse.ArgumentParser(description='Run Greedy TokenOD on Alpaca dataset')
#     parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
#     parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
#     parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
#     parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
#     parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
#     parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
#     parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
#     parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
#     args = parser.parse_args()

#     model, tokenizer = load_model(args.model, args.device)
#     data, embeddings = load_data_and_embeddings(
#         model, tokenizer,
#         args.input, model_name=args.model, device=args.device,
#         cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
#         no_alpaca=args.no_alpaca
#     )
#     selected = select_vectors(
#         embeddings=embeddings,
#         model=model,
#         k_to_select=args.num_select,
#         sketch_dim=4096,
#         batch_size=2048
#     )
    

    
#     print("selected indices:", selected)

#     get_sample_json(data_list=data, output_file_path = args.output, indices=selected)
    
# # python Aopt.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_kronecker_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 10 --device cuda











import torch
import math

# ==== 配置 ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
C = 150000  # 类别数
N = 52000   # 样本总数
k = 1000    # 选择数量
batch_size = 512  # 每次加载的样本数
m = 32      # Hutchinson 迹估计向量数

# ==== 假设我们有一个函数，可以按批次从磁盘加载 π_i ====
# 返回形状 [batch_size, C] 的概率向量 (float32)
def load_pi_batch(start, batch_size):
    # 模拟加载（实际中应该是 np.load / memmap / hdf5 / arrow）
    torch.manual_seed(start)
    pi = torch.rand(batch_size, C, dtype=torch.float32)
    pi /= pi.sum(dim=1, keepdim=True)  # softmax 概率化
    return pi

# ==== 初始化 Hutchinson 向量 ====
z = torch.randint(0, 2, (m, C), dtype=torch.float32, device=device) * 2 - 1
# A^{-1} z_r 的当前值（初始化为 z_r，因为 A 初始为 I）
Az = z.clone()

# ==== 当前选择集合 ====
selected_indices = []

# ==== 辅助函数 ====
def compute_trace_estimate(Az, z):
    # Hutchinson: tr(A^{-1}) ≈ mean(z^T Az)
    return (z * Az).sum(dim=1).mean().item()

# ==== 核心 rank-1 更新 ====
def rank1_update(Az, pi_vec):
    # pi_vec: [C]，概率向量
    # D = diag(pi_vec)
    # A += D - pi pi^T
    # 我们只用 Sherman-Morrison 更新 Az
    # Step 1: 对角更新 Az = (I + D)^{-1} Az
    denom = 1.0 + pi_vec  # [C]
    Az /= denom.unsqueeze(0)

    # Step 2: rank-1 更新 for -pi pi^T
    Api = (Az * pi_vec.unsqueeze(0)).sum(dim=1, keepdim=True)  # shape [m,1]
    coeff = -pi_vec / (1.0 - (pi_vec * pi_vec).sum())  # 这里简化，实际需稳定化
    Az += Api @ coeff.unsqueeze(0)  # outer product 更新

# ==== 贪心选择 ====
for step in range(k):
    best_idx = None
    best_score = math.inf

    for start in range(0, N, batch_size):
        pi_batch = load_pi_batch(start, min(batch_size, N - start)).to(device)

        for i in range(pi_batch.shape[0]):
            pi_vec = pi_batch[i]  # [C]
            # 临时复制当前 Az
            Az_tmp = Az.clone()
            rank1_update(Az_tmp, pi_vec)
            score = compute_trace_estimate(Az_tmp, z)
            if score < best_score:
                best_score = score
                best_idx = start + i

        del pi_batch  # 释放显存
        torch.cuda.empty_cache()

    # 选中 best_idx
    selected_indices.append(best_idx)

    # 更新 Az
    pi_vec = load_pi_batch(best_idx, 1).to(device)[0]
    rank1_update(Az, pi_vec)

    print(f"Step {step+1}/{k}, chosen idx={best_idx}, trace={best_score:.4f}")

print("Selected indices:", selected_indices)






def greedy_a_optimal_sketch_softmax(model, embeddings, k, r=8192, batch_size=128, device='cuda', dtype=torch.float32, epsilon=1e-12):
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

    
    N, d = embeddings.shape
    model = model.to(device)
    model.eval()

    vocab_size = model.lm_head.out_features

    # Random projection (shared)
    torch.manual_seed(42)
    R = torch.randn((vocab_size, r), device=device) / np.sqrt(r)

    # Step 1: Compute sketched p_i = softmax(logits) @ R
    sketched_p = torch.empty((N, r), dtype=torch.float32, device=device)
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
    G = torch.zeros((0, r), device=device)  # selected sketched p_i
    diag_term = torch.mean(sketched_p ** 2, dim=0)              # approx diag term
    D_inv = torch.diag(1.0 / (diag_term + epsilon))                 # [r, r]

    # Step 3: Greedy selection with batched trace computation
    for _ in trange(k, desc="Greedy selection"):
        # Candidates mask
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[selected] = False
        candidates = torch.nonzero(mask, as_tuple=False).squeeze(-1)  # [N - |S|]

        V = sketched_p[candidates]  # [M, r], M = #remaining

        if len(selected) == 0:
            # (D + v v^T)^{-1} via Woodbury for all v in batch
            Dv = V @ D_inv                    # [M, r]
            vDinvv = torch.sum(Dv * V, dim=1) # [M]
            traces = torch.trace(D_inv) - (torch.sum(Dv * Dv, dim=1) / (1 + vDinvv))
        else:
            # Current Gram = G
            GT_Dinv = G @ D_inv                # [m, r]
            small_inv = torch.inverse(torch.eye(G.size(0), device=device) + GT_Dinv @ G.T)  # [m, m]
            D_inv_G = D_inv @ G.T               # [r, m]
            inv_B = D_inv - D_inv_G @ small_inv @ GT_Dinv  # [r, r]

            # Batch Woodbury for (inv_B + v v^T)^{-1}
            Dv = V @ inv_B                      # [M, r]
            vDinvv = torch.sum(Dv * V, dim=1)   # [M]
            traces = torch.trace(inv_B) - (torch.sum(Dv * Dv, dim=1) / (1 + vDinvv))

        best_idx = torch.argmin(traces)
        best_global = candidates[best_idx].item()
        selected.append(best_global)
        G = torch.cat([G, sketched_p[best_global][None, :]], dim=0)

    return selected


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

