import json
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from tqdm import tqdm
import os
import math
import numpy as np
import time
import pandas as pd
from utils.utils import *
MODEL = None
TOKENIZER = None


# --------------------

# def load_model(model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None):
#     global MODEL, TOKENIZER
#     if MODEL is not None and TOKENIZER is not None:
#         return MODEL, TOKENIZER
#     if device is None:
#         device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     print(f"Loading model {model_name} on {device}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
#     model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
#     model.eval()
#     model.to(device)
#     MODEL = model
#     TOKENIZER = tokenizer
#     return model, tokenizer

# def save_embeddings(embeddings, save_path):
#     torch.save(embeddings, save_path)

# def load_embeddings(load_path, device=None):
#     return torch.load(load_path, map_location=device)

# def load_data_and_embeddings(data_path, model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None, cached_embeddings=None, save_embeddings_path=None, no_alpaca=False):
#     if device is None:
#         device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
#     # Load data based on format
#     if no_alpaca:
#         # Load parquet file for Wikipedia data
#         print(f"Loading Wikipedia data from {data_path}")
#         df = pd.read_parquet(data_path)
#         # Convert DataFrame to list of dictionaries
#         data = df.to_dict('records')
#     else:
#         # Load JSON file for Alpaca data
#         print(f"Loading Alpaca data from {data_path}")
#         with open(data_path, 'r', encoding='utf-8') as f:
#             data = json.load(f)
    
#     # 优先从缓存加载embedding
#     if cached_embeddings is not None and os.path.exists(cached_embeddings):
#         print(f"Loading cached embeddings from {cached_embeddings}")
#         embeddings = load_embeddings(cached_embeddings, device=device)
#         if isinstance(embeddings, torch.Tensor):
#             embeddings = embeddings.cpu().numpy()
#         return data, embeddings
    
#     # 否则重新计算
#     print(f"no embedding cache found, recomputing embedding using {model_name}")
#     model = MODEL
#     tokenizer = TOKENIZER
#     max_len = tokenizer.model_max_length
#     embeddings = []
    
#     for item in tqdm(data, desc='Embedding'):
#         if no_alpaca:
#             # Handle Wikipedia data format
#             # Assuming Wikipedia parquet has 'text' column
#             text = item.get('text', '').strip()
#             if not text:
#                 continue
#             full_text = text
#         else:
#             # Handle Alpaca data format
#             instruction = item.get('instruction', '').strip()
#             input_text = item.get('input', '').strip()
#             output_text = item.get('output', '').strip()
#             if input_text:
#                 prompt = instruction + '\n' + input_text
#             else:
#                 prompt = instruction
#             full_text = prompt + '\n' + output_text
        
#         # 获取最后一层的hidden states
#         inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=max_len)
#         input_ids = inputs['input_ids'].to(device)
#         attention_mask = inputs['attention_mask'].to(device)
#         with torch.no_grad():
#             outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
#             # 获取最后一层的hidden states
#             last_hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
#             # 使用平均池化获取整个序列的embedding
#             # 根据attention_mask进行平均池化
#             mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size())
#             masked_hidden = last_hidden_states * mask_expanded
#             # 计算平均池化
#             sum_hidden = masked_hidden.sum(dim=1)  # [batch_size, hidden_size]
#             count_mask = attention_mask.sum(dim=1, keepdim=True)  # [batch_size, 1]
#             avg_embedding = sum_hidden / count_mask  # [batch_size, hidden_size]
#             embedding = avg_embedding.squeeze(0).cpu().numpy()
#         embeddings.append(embedding)
#     embeddings = np.stack(embeddings)
#     if save_embeddings_path is not None:
#         save_embeddings(torch.from_numpy(embeddings), save_embeddings_path)
#         print(f"Saved embeddings to {save_embeddings_path}")
#     return data, embeddings


# -----------------------------

def greedy_od(input, n, device=None, batch_size=2048, is_sentence=False):
    """
    基于 TokenOD 算法的 Greedy 选句实现，全部操作在 GPU 上完成。
    输入：
      - X_list: List[Tensor], 每个元素形状为 (M_i, d)，已在 device 上
      - n: 要选择的句子数
      - device: 'cuda' 或 'cpu'
      - batch_size: 每次并行计算增益的 batch 大小 B
    输出：
      - selected: List[int] 被选中句子的全局索引列表
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"selecting on {device}")
    X_list = []
    print(f"input is " + str(type(input[0])))
    # if not isinstance(input[0], torch.Tensor):
    #     print("transform numpy to torch.Tensor")
    #     for i in input:
    #         X_list.append(torch.from_numpy(i))
    # else:
    #     X_list = input
    
    if isinstance(input[0], torch.Tensor):
        X_list = [i.to(device) for i in input]
    else:  # 假定输入是 numpy 数组
        # 使用 torch.from_numpy 将 numpy 数组转换为 Tensor，然后移动到 device
        X_list = [torch.from_numpy(i).to(device) for i in input]
    
    
    N = len(X_list)
    d = X_list[0].shape[-1]
    print(N, d)

    
    # 初始化 V = I_d
    V = torch.eye(d, device=device)
    # 已选索引
    selected = []
    # 缓存增益 g_i，初始为 +inf
    g = torch.full((N,), float('inf'), device=device)
    print("start selecting")
    t = 0
    for t in tqdm(range(n), desc='Select'):
        # 本轮的当前最高增益
        g_max = torch.tensor(0., device=device)

        # 按 batch 分块更新 g_i
        num_batches = math.ceil(N / batch_size)
        sign_V, logdet_V = torch.slogdet(V)
        
        for b in tqdm(range(num_batches), desc='Batch'):
            start = b * batch_size
            end = min((b + 1) * batch_size, N)
            idx_block = torch.arange(start, end, device=device)

            # 对于尚未更新过且可能超过 g_max 的样本，计算其真实增益
            mask = g[idx_block] > g_max
            
            # 先算 det(V)
            
            
            if mask.any():
                idx_masked = idx_block[mask]
                # 计算这些样本的 C_i = X_i^T X_i
                C_list = []
                for i in idx_masked.tolist():
                    Xi = X_list[i] if not is_sentence else X_list[i].unsqueeze(0)
                    Ci = Xi.transpose(0, 1) @ Xi  # (d, d)
                    C_list.append(Ci)
                C_batch = torch.stack(C_list, dim=0)  # (B', d, d)
                
                
                

                # 并行算 det(V + C_i)
                M = V.unsqueeze(0) + C_batch       # (B', d, d)
                signs, logdets = torch.slogdet(M.to(device))  # (B',), (B',)
                gains = logdets - logdet_V         # (B',)
                
                # 写回 g
                g[idx_masked] = gains

            # 更新 g_max
            block_max = g[idx_block].max()
            g_max = torch.max(g_max, block_max)

        # 在所有未选样本中选出最大增益样本 k
        g_tmp = g.clone()
        if selected:
            g_tmp[torch.tensor(selected, device=device)] = float('-inf')
        k = int(torch.argmax(g_tmp).item())

        # 记录并更新 V
        selected.append(k)
        Xk = X_list[k] if not is_sentence else X_list[k].unsqueeze(0)
            
        Ck = Xk.transpose(0, 1) @ Xk   # (d, d)
        V = V + Ck
        
    return selected




# --------------------------------------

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

# ------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy TokenOD on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/AGNews/test.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_TokenOD.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=2000, help='Number of sentences to select n')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    parser.add_argument('--is_sentence', action='store_true', help='Use sentence embedding')
    
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device)
    if args.is_sentence:
        data, X_list = load_data_and_embeddings_bert(
            model, tokenizer,
            args.input, model_name=args.model, device=args.device,
            cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
            no_alpaca=args.no_alpaca
        )
    else:
        data, X_list = load_data_and_tokenlist(
            model, tokenizer, 
            args.input, model_name=args.model, device=args.device,
            cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
            no_alpaca=args.no_alpaca
        )

    selected = greedy_od(X_list, n=args.num_select, device=args.device, is_sentence=args.is_sentence)
    
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)

# 0. 建议用这个小的计算 embedding + 选择算法先跑下试试, 能出结果再跑前两条的正式计算 embedding 和选择
# python TokenOD.py --input data/alpaca/alpaca_data_en_52k.json --save_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --is_sentence --device cuda 

# 1. 用这条指令跑 embedding, 大概 13~15h 左右, 跑之前确认文件夹和模型, 数据文件都存在
# python TokenOD.py --input data/tuluv2/tuluv2_data_en_326k.json --save_embeddings saves/embeddings_tuluv2.pt --model model/qwen2.5-3B-Instruct --num_select 10000 --is_sentence --device cuda 

# 2. 用这条指令跑选择算法
# python TokenOD.py --output results/imdb_TokenOD_2k.json --input data/imdb/train.json --cached_embeddings saves/embeddings_imdb_bert_CLS_clean.pt --model model/bert-base-uncased --num_select 2000 --is_sentence --device cuda 


