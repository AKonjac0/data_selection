

import numpy as np
from typing import List, Tuple, Union, Dict, Any
import scipy.linalg as la
import argparse
import json
import os
from transformers import AutoTokenizer, AutoModel
import torch
from tqdm import tqdm

def extract_selected_data(data: Union[List[Dict[str, Any]], Dict[str, Any]], selected_indices: List[int]) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
    """
    从原始数据中提取选中的样本
    
    Args:
        data: 原始数据，可以是列表格式或单个样本格式
        selected_indices: 选中的样本索引列表
    
    Returns:
        选中的样本数据，保持原始格式
    """
    if isinstance(data, list):
        # 列表格式：提取选中的索引对应的样本
        selected_data = [data[i] for i in selected_indices if i < len(data)]
        return selected_data
    elif isinstance(data, dict):
        # 单个样本格式：如果只有一个样本被选中，返回该样本
        if len(selected_indices) == 1 and selected_indices[0] == 0:
            return data
        else:
            # 多个样本被选中但原始数据是单个样本，返回列表格式
            return [data] * len(selected_indices)
    else:
        # 其他格式：尝试转换为列表
        try:
            data_list = list(data)
            selected_data = [data_list[i] for i in selected_indices if i < len(data_list)]
            return selected_data
        except:
            raise ValueError(f"不支持的数据格式: {type(data)}")


def randomly_pivoted_qr(X_tilde: torch.Tensor, m: int) -> List[int]:
    """
    执行随机枢轴QR分解来选择前m个样本
    
    Args:
        X_tilde: 嵌入后的数据矩阵 [N x m] (GPU tensor)
        m: 要选择的样本数量
    
    Returns:
        选择的样本索引列表
    """
    N, m_dim = X_tilde.shape
    S = []  # 选择的样本索引
    X_current = X_tilde.clone()
    
    for t in tqdm(range(m), desc='random pivoted QR'):
        # 计算剩余样本的平方范数
        # print(f"random pivoted QR step {t}")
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
        if t < m - 1:  # 不是最后一步
            x_i_t = X_current[i_t]
            norm_i_t_squared = torch.sum(x_i_t**2)
            
            if norm_i_t_squared > 0:
                # 更新所有剩余样本
                for i in range(N):
                    if i not in S:
                        projection = torch.dot(X_current[i], x_i_t) / norm_i_t_squared
                        X_current[i] = X_current[i] - projection * x_i_t
    
    return S

def randomly_pivoted_qr_batch(X_tilde, m):
    """
    执行随机枢轴QR分解来选择前m个样本
    
    Args:
        X_tilde: 嵌入后的数据矩阵 [N x m] (GPU tensor)
        m: 要选择的样本数量
    
    Returns:
        选择的样本索引列表
    """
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

def rpvopt(X: torch.Tensor, n: int, tau: float, m: int, verbose: bool = False) -> List[int]:
    """
    Randomly Pivoted V-optimal Design (RPVopt) 算法
    
    Args:
        X: 输入数据矩阵 [N x d] (GPU tensor)
        n: coreset大小
        tau: 温度参数
        m: 嵌入维度 (m < n)
    
    Returns:
        选择的样本索引列表 S_n
    
    算法复杂度分析:
    - 步骤1-2: O(Ndm) - 高斯嵌入和sketching
    - 步骤3: O(Nm²) - 随机枢轴QR分解
    - 步骤4: O(Nm² + m³) - 矩阵求逆和更新
    - 步骤5-10: O((n-m)Nm) - 迭代选择剩余样本
      总复杂度: O(Ndm + Nm² + m³ + (n-m)Nm) = O(Ndm + Nm² + (n-m)Nm)
    
    优化后的步骤6-8复杂度:
    - 步骤6: O(Nm) - 批量计算所有剩余样本的Delta值
    - 步骤7: O(N) - 批量计算采样概率
    - 步骤8: O(N) - 采样选择
    - 步骤10: O(Nm) - 更新Y矩阵
    """
    N, d = X.shape
    
    # 步骤1: 生成高斯嵌入矩阵
    # torch.manual_seed(torch.randint(0, 10000, (1,)).item())  # 确保随机性
    torch.manual_seed(42)
    Gamma = torch.randn(d, m, device=X.device) / torch.sqrt(torch.tensor(m, device=X.device))
    
    # 步骤2: 计算sketching
    X_tilde = X @ Gamma  # [N x m]
    
    # 步骤3: 通过随机枢轴QR选择前m个样本
    S_m = randomly_pivoted_qr_batch(X_tilde, m)
    print("random pivoted QR:", S_m)
    
    # 步骤4: 更新矩阵 Y_{(m)}
    X_S_m = X_tilde[S_m]  # [m x m]
    gram_matrix = X_S_m.T @ X_S_m
    
    # 检查Gram矩阵的条件数，避免数值不稳定
    try:
        # 计算 (X_S_m^T X_S_m)^(-1)
        inv_matrix = torch.inverse(gram_matrix)
        Y_m = X_tilde @ inv_matrix  # [N x m]
    except torch.linalg.LinAlgError:
        # 如果矩阵奇异，使用伪逆
        print("Gram矩阵奇异，使用伪逆")
        inv_matrix = torch.linalg.pinv(gram_matrix)
        Y_m = X_tilde @ inv_matrix
    
    # 检查Y_m是否包含无效值
    if torch.any(torch.isnan(Y_m)) or torch.any(torch.isinf(Y_m)):
        print("警告: Y_m包含NaN或无穷大值，使用正则化")
        # 添加正则化项
        reg_matrix = gram_matrix + 1e-6 * torch.eye(gram_matrix.shape[0], device=X.device)
        inv_matrix = torch.inverse(reg_matrix)
        Y_m = X_tilde @ inv_matrix
    
    # 步骤5: 迭代选择剩余样本
    S_t = S_m.copy()
    Y_t = Y_m.clone()
    
    for t in tqdm(range(m + 1, n + 1), desc='selecting'):
        # 计算剩余样本的索引
        # print(f"selecting data {t}")
        remaining_indices = [i for i in range(N) if i not in S_t]
        num_remaining = len(remaining_indices)
        
        # 步骤6: 计算增量 (复杂度: O(Nm))
        # 根据Woodbury矩阵恒等式，直接计算所有剩余样本的Delta值
        # Delta_S(x_i) = ||Y_t @ x_i||_2^2 / (1 + e_i^T @ Y_t @ x_i)
        # 其中 Y_t = X_tilde @ (X_S_t^T @ X_S_t)^(-1)
        
        # 获取剩余样本的embedding矩阵 [num_remaining x m]
        X_remaining = X_tilde[remaining_indices]  # [num_remaining x m]
        
        # 计算 Y_t @ X_remaining [N x m] @ [num_remaining x m]^T = [N x num_remaining]
        Y_X_remaining = Y_t @ X_remaining.T  # [N x num_remaining]
        
        # 计算 ||Y_t @ x_i||_2^2 for all remaining i
        # 即 Y_X_remaining 的每一列的平方和
        numerator = torch.sum(Y_X_remaining**2, dim=0)  # [num_remaining]
        
        # 计算 e_i^T @ Y_t @ x_i for all remaining i
        # 即 Y_t 的第i行与 X_remaining 的第i行的点积
        Y_remaining = Y_t[remaining_indices]  # [num_remaining x m]
        denominator_terms = torch.sum(Y_remaining * X_remaining, dim=1)  # [num_remaining]
        denominator = 1 + denominator_terms
        
        # 安全计算Delta，避免除零和无效值
        # 检查分母是否为零或接近零
        small_denominator_mask = torch.abs(denominator) < 1e-10
        denominator = torch.where(small_denominator_mask, torch.tensor(1e-10, device=X.device), denominator)
        
        # 计算Delta值
        delta_values = numerator / denominator
        
        # 检查Delta中是否有无效值
        if torch.any(torch.isnan(delta_values)) or torch.any(torch.isinf(delta_values)):
            print(f"警告: Delta中包含NaN或无穷大值，步骤 {t}")
            delta_values = torch.nan_to_num(delta_values, nan=0.0, posinf=1e10, neginf=0.0)
        
        # 步骤7: 计算采样概率 (复杂度: O(N))
        # 添加调试信息
        if verbose:
            print(f"步骤 {t}: Delta值范围 [{delta_values.min().item():.6f}, {delta_values.max().item():.6f}]")
            print(f"步骤 {t}: 温度参数 tau = {tau}")
        
        # 检查Delta值是否都为零或接近零
        if torch.all(torch.abs(delta_values) < 1e-10):
            print(f"步骤 {t}: 所有Delta值都接近零，使用均匀分布")
            p_values = torch.ones(num_remaining, device=X.device)
        else:
            # 使用更安全的指数计算，避免溢出
            # 首先对Delta值进行标准化，避免数值问题
            delta_mean = torch.mean(delta_values)
            delta_std = torch.std(delta_values)
            if delta_std > 1e-10:
                delta_normalized = (delta_values - delta_mean) / delta_std
            else:
                delta_normalized = delta_values - delta_mean
            
            # 使用更保守的指数范围
            exp_values = torch.clamp(delta_normalized / tau, min=-50.0, max=50.0)
            p_values = torch.exp(exp_values)
        
        # 添加调试信息
        if verbose:
            print(f"步骤 {t}: 指数值范围 [{exp_values.min().item():.6f}, {exp_values.max().item():.6f}]")
            print(f"步骤 {t}: 原始概率值范围 [{p_values.min().item():.6f}, {p_values.max().item():.6f}]")
        
        # 处理无穷大、NaN和负值
        p_values = torch.nan_to_num(p_values, nan=0.0, posinf=1e10, neginf=0.0)
        p_values = torch.clamp(p_values, min=0.0)
        
        # 添加调试信息
        if verbose:
            print(f"步骤 {t}: 处理后概率值范围 [{p_values.min().item():.6f}, {p_values.max().item():.6f}]")
        
        # 步骤8: 采样下一个样本 (复杂度: O(N))
        p_sum = torch.sum(p_values)
        
        if verbose:
            print(f"步骤 {t}: 概率总和 = {p_sum.item():.6f}")
        
        if p_sum > 0:
            p_normalized = p_values / p_sum
            # 再次检查概率是否有效
            if torch.any(torch.isnan(p_normalized)) or torch.any(torch.isinf(p_normalized)):
                print(f"步骤 {t}: 概率包含NaN或无穷大，使用均匀分布")
                p_normalized = torch.ones(num_remaining, device=X.device) / num_remaining
            
            # 最终安全检查：确保概率分布有效
            if torch.any(torch.isnan(p_normalized)) or torch.any(torch.isinf(p_normalized)) or torch.sum(p_normalized) == 0:
                print(f"步骤 {t}: 最终概率检查失败，使用随机选择")
                print(f"  p_sum: {p_sum.item()}")
                print(f"  p_values范围: [{p_values.min().item():.6f}, {p_values.max().item():.6f}]")
                print(f"  p_normalized范围: [{p_normalized.min().item():.6f}, {p_normalized.max().item():.6f}]")
                print(f"  p_normalized和: {torch.sum(p_normalized).item():.6f}")
                selected_idx = torch.randint(0, num_remaining, (1,)).item()
            else:
                # 确保概率和为1
                p_normalized = p_normalized / torch.sum(p_normalized)
                selected_idx = torch.multinomial(p_normalized, 1).item()
        else:
            # 如果所有概率都为0，随机选择
            print(f"步骤 {t}: 所有概率都为0，随机选择")
            print(f"  delta_values范围: [{delta_values.min().item():.6f}, {delta_values.max().item():.6f}]")
            print(f"  exp_values范围: [{exp_values.min().item():.6f}, {exp_values.max().item():.6f}]")
            print(f"  p_values范围: [{p_values.min().item():.6f}, {p_values.max().item():.6f}]")
            selected_idx = torch.randint(0, num_remaining, (1,)).item()
        
        # 获取选中的样本索引
        i_t = remaining_indices[selected_idx]
        
        # 步骤9: 更新选择的样本集合
        S_t.append(i_t)
        
        # 步骤10: 更新Y矩阵 (复杂度: O(Nm))
        Y_x_i_t = Y_t @ X_tilde[i_t]  # [m] - 复杂度: O(Nm)
        e_i_t_Y_x_i_t = Y_t[i_t] @ X_tilde[i_t]  # 标量 - 复杂度: O(m)
        
        # 安全更新Y矩阵，避免除零
        denominator = 1 + e_i_t_Y_x_i_t
        if torch.abs(denominator) > 1e-10:  # 检查分母是否足够大
            update_term = torch.outer(Y_x_i_t, Y_t[i_t]) / denominator  # 复杂度: O(Nm)
            Y_t = Y_t - update_term  # 复杂度: O(Nm)
        else:
            # 如果分母太小，跳过更新以避免数值不稳定
            print(f"步骤 {t}: 跳过Y矩阵更新，分母太小 ({denominator})")
    
    return S_t


def rpvopt_with_validation(X: torch.Tensor, n: int, tau: float, m: int, 
                          verbose: bool = False) -> List[int]:
    """
    带验证的RPVopt算法实现
    
    Args:
        X: 输入数据矩阵 [N x d] (GPU tensor)
        n: coreset大小
        tau: 温度参数
        m: 嵌入维度 (m < n)
        verbose: 是否打印详细信息
    
    Returns:
        选择的样本索引列表
    """
    # 输入验证
    if n > X.shape[0]:
        raise ValueError(f"n ({n}) 不能大于数据样本数 ({X.shape[0]})")
    
    if m >= n:
        raise ValueError(f"m ({m}) 必须小于 n ({n})")
    
    if m > X.shape[1]:
        raise ValueError(f"m ({m}) 不能大于数据维度 ({X.shape[1]})")
    
    if tau <= 0:
        raise ValueError(f"tau ({tau}) 必须大于0")
    
    if verbose:
        print(f"RPVopt算法参数:")
        print(f"  数据矩阵形状: {X.shape}")
        print(f"  Coreset大小: {n}")
        print(f"  温度参数: {tau}")
        print(f"  嵌入维度: {m}")
        print(f"  设备: {X.device}")
    
    # 执行算法
    selected_indices = rpvopt(X, n, tau, m)
    
    if verbose:
        print(f"选择的样本索引: {selected_indices}")
        print(f"选择的样本数量: {len(selected_indices)}")
    
    return selected_indices


# 示例使用函数
def example_usage(n: int = 100, tau: float = 1.0, m: int = 20, data_path: str = "data/sample.json", 
                  batch_size: int = None, embedding_path: str = None, save_embedding: bool = True,
                  result_path: str = None, save_result: bool = True, save_selected_data: bool = True):
    """
    示例：如何使用RPVopt算法
    
    Args:
        n: coreset大小
        tau: 温度参数
        m: 嵌入维度
        data_path: 本地数据文件路径
        batch_size: BERT embedding的batch大小，None表示自动调整
        embedding_path: embedding保存/加载路径，None表示自动生成路径
        save_embedding: 是否保存embedding到文件
        result_path: 结果保存路径，None表示自动生成路径
        save_result: 是否保存选择结果到文件
        save_selected_data: 是否保存选中的数据集到JSON文件
    """
    # 加载本地数据
    print(f"加载数据从: {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained('model/bert-base-uncased')
    model = AutoModel.from_pretrained('model/bert-base-uncased')

    # 检查GPU可用性并设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 将模型移动到GPU
    model = model.to(device)
    
    # 设置为评估模式
    model.eval()
    # 提取Alpaca格式的文本数据
    if isinstance(data, list):
        # 处理列表格式的Alpaca数据
        texts = []
        for item in data:
            instruction = item.get('instruction', '')
            input_text = item.get('input', '')
            output = item.get('output', '')
            # 组合instruction、input和output
            combined_text = f"Instruction: {instruction} Input: {input_text} Output: {output}"
            texts.append(combined_text)
    elif isinstance(data, dict):
        # 处理单个Alpaca格式数据
        instruction = data.get('instruction', '')
        input_text = data.get('input', '')
        output = data.get('output', '')
        combined_text = f"Instruction: {instruction} Input: {input_text} Output: {output}"
        texts = [combined_text]
    else:
        texts = [str(data)]
    
    print(f"加载了 {len(texts)} 个Alpaca格式样本")
    
    # 检查是否可以直接加载embedding
    if embedding_path and os.path.exists(embedding_path):
        print(f"发现已存在的embedding文件: {embedding_path}")
        print("加载已保存的embedding...")
        try:
            embedding_data = torch.load(embedding_path, map_location='cpu')
            X_cpu = embedding_data['embeddings']
            print(f"成功加载embedding，形状: {X_cpu.shape}")
            
            # 验证embedding数量是否与文本数量匹配
            if X_cpu.shape[0] != len(texts):
                print(f"警告: embedding数量 ({X_cpu.shape[0]}) 与文本数量 ({len(texts)}) 不匹配")
                print("重新计算embedding...")
                X_cpu = None
            else:
                print("embedding数量匹配，直接使用已保存的embedding")
        except Exception as e:
            print(f"加载embedding失败: {e}")
            print("重新计算embedding...")
            X_cpu = None
    else:
        X_cpu = None
    
        # 如果没有可用的embedding，重新计算
    if X_cpu is None:
        print("使用BERT进行embedding...")
        
    
        # 根据显存大小动态调整batch_size
        if batch_size is None:
            if device.type == 'cuda':
                # 对于24GB显存，使用较小的batch_size
                batch_size = 8  # 从32减少到8
                print(f"自动设置batch_size: {batch_size}")
            else:
                batch_size = 16
        else:
            print(f"使用指定的batch_size: {batch_size}")
        
        embeddings = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc='embedding'):
                batch_texts = texts[i:i+batch_size]
                
                # 对文本进行编码
                inputs = tokenizer(batch_texts, padding=True, truncation=True, 
                                 max_length=256, return_tensors='pt')  # 减少max_length从512到256
                
                # 将输入移动到GPU
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # 获取BERT输出
                outputs = model(**inputs)
                
                # 使用[CLS]标记的输出作为句子表示
                batch_embeddings = outputs.last_hidden_state[:, 0, :]
                
                # 立即将embeddings移到CPU以释放GPU显存
                batch_embeddings_cpu = batch_embeddings.cpu()
                embeddings.append(batch_embeddings_cpu)
                
                # 清理GPU缓存
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                
                # 打印进度
                # if (i + batch_size) % (batch_size * 10) == 0 or i + batch_size >= len(texts):
                #     print(f"已处理 {min(i + batch_size, len(texts))}/{len(texts)} 个样本")
        
        # 将所有embeddings连接
        X_cpu = torch.cat(embeddings, dim=0)
        print(f"数据矩阵形状: {X_cpu.shape}")
        
        # 保存embedding到文件
        if save_embedding and embedding_path:
            print(f"保存embedding到: {embedding_path}")
            # 确保目录存在
            os.makedirs(os.path.dirname(embedding_path), exist_ok=True)
            # 保存embedding和元数据
            embedding_data = {
                'embeddings': X_cpu,
                'text_count': len(texts),
                'embedding_dim': X_cpu.shape[1],
                'data_path': data_path,
                'model_name': 'bert-base-uncased',
                'max_length': 256
            }
            torch.save(embedding_data, embedding_path)
            print("embedding保存成功")
    
    # 将最终结果移动到GPU
    X = X_cpu.to(device)
    print(f"数据已移动到设备: {X.device}")
    torch.save(X, "saves/embeddings_imdb_bert_CLS_clean.pt")
    # print("saving X")
    print("RPVopt算法示例")
    print("=" * 50)
    
    # 执行算法
    selected_indices = rpvopt_with_validation(X, n, tau, m, verbose=False)
    
    # 验证结果
    print(f"\n验证结果:")
    print(f"  选择的样本数量: {len(selected_indices)}")
    print(f"  唯一样本数量: {len(set(selected_indices))}")
    print(f"  是否有重复: {len(selected_indices) != len(set(selected_indices))}")
    
    # 保存选择结果
    if save_result and result_path:
        print(f"\n保存选择结果到: {result_path}")
        # 确保目录存在
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        
        # 准备保存的数据
        result_data = {
            'selected_indices': selected_indices,
            'algorithm_params': {
                'n': n,
                'tau': tau,
                'm': m,
                'data_path': data_path,
                'embedding_path': embedding_path
            },
            'result_stats': {
                'total_selected': len(selected_indices),
                'unique_selected': len(set(selected_indices)),
                'has_duplicates': len(selected_indices) != len(set(selected_indices)),
                'selection_ratio': len(selected_indices) / X.shape[0]
            },
            'timestamp': str(torch.tensor(0).device)  # 简单的设备信息
        }
        
        # 保存为JSON格式（更易读）
        try:
            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(result_data, f, indent=2, ensure_ascii=False)
            print("选择结果保存成功 (JSON格式)")
        except Exception as e:
            print(f"JSON保存失败: {e}")
            # 如果JSON保存失败，尝试保存为pickle格式
            try:
                import pickle
                with open(result_path + '.pkl', 'wb') as f:
                    pickle.dump(result_data, f)
                print("选择结果保存成功 (Pickle格式)")
            except Exception as e2:
                print(f"Pickle保存也失败: {e2}")
    
    # 保存选中的数据集
    if save_selected_data:
        # 生成选中数据集的保存路径
        data_name = os.path.splitext(os.path.basename(data_path))[0]
        selected_data_path = f"selected_data/{data_name}_selected_n{n}_tau{tau}_m{m}.json"
        
        print(f"\n保存选中的数据集到: {selected_data_path}")
        # 确保目录存在
        os.makedirs(os.path.dirname(selected_data_path), exist_ok=True)
        
        try:
            # 提取选中的样本
            selected_data = extract_selected_data(data, selected_indices)
            
            # 保存为JSON文件
            with open(selected_data_path, 'w', encoding='utf-8') as f:
                json.dump(selected_data, f, indent=2, ensure_ascii=False)
            
            print(f"选中数据集保存成功，包含 {len(selected_data)} 个样本")
            
        except Exception as e:
            print(f"保存选中数据集失败: {e}")
            import traceback
            traceback.print_exc()
    
    return selected_indices


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='RPVopt算法示例')
    parser.add_argument('--n', type=int, default=1000, help='coreset大小')
    parser.add_argument('--tau', type=float, default=1.0, help='温度参数')
    parser.add_argument('--m', type=int, default=20, help='嵌入维度')
    parser.add_argument('--data_path', type=str, default='data/sample.json', help='本地数据文件路径')
    parser.add_argument('--batch_size', type=int, default=None, help='BERT embedding的batch大小，None表示自动调整')
    parser.add_argument('--embedding_path', type=str, default=None, help='embedding保存/加载路径，None表示自动生成路径')
    parser.add_argument('--no_save_embedding', action='store_true', help='不保存embedding到文件')
    parser.add_argument('--result_path', type=str, default=None, help='结果保存路径，None表示自动生成路径')
    parser.add_argument('--no_save_result', action='store_true', help='不保存选择结果到文件')
    parser.add_argument('--no_save_selected_data', action='store_true', help='不保存选中的数据集到JSON文件')
    
    args = parser.parse_args()
    
    # 如果没有指定embedding路径，自动生成
    if args.embedding_path is None:
        # 基于数据路径生成embedding路径
        data_name = os.path.splitext(os.path.basename(args.data_path))[0]
        args.embedding_path = f"embeddings/{data_name}_embeddings.pt"
    
    # 如果没有指定结果路径，自动生成
    if args.result_path is None:
        # 基于数据路径和参数生成结果路径
        data_name = os.path.splitext(os.path.basename(args.data_path))[0]
        args.result_path = f"results/{data_name}_n{args.n}_tau{args.tau}_m{args.m}_result.json"
    
    # 运行示例
    example_usage(
        n=args.n, 
        tau=args.tau, 
        m=args.m, 
        data_path=args.data_path, 
        batch_size=args.batch_size,
        embedding_path=args.embedding_path,
        save_embedding=not args.no_save_embedding,
        result_path=args.result_path,
        save_result=not args.no_save_result,
        save_selected_data=not args.no_save_selected_data
    )





# python RPVopt.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_RPVopt_1k_new.json --tau 0.0497871  --m 32 --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda

# python RPVopt.py --data_path data/imdb/train.json --tau 0.04978710  --m 256 --n 2000 --embedding_path saves/embeddings_imdb_bert_CLS.pt --batch_size 128

# python Aopt.py --input data/AGNews/train.json --output results/AGNews_Aopt_4k.json --save_embeddings saves/embeddings_AGNews.pt --model model/bert-base-uncased --num_select 4000 --device cuda

# python RPVopt.py --data_path data/tuluv2/tuluv2_data_en_80k.json --tau 0.04978710  --m 32 --n 2000 --embedding_path saves/embeddings_tuluv2_bert.pt --batch_size 16