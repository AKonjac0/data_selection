import json
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from tqdm import tqdm
import os
import math
import numpy as np
import time
import pandas as pd


# --------------------

def load_model(model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None, dtype=torch.float32):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading model {model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True)
    model.eval()
    model.to(device)
    return model, tokenizer

def save_embeddings(embeddings, save_path):
    torch.save(embeddings, save_path)

def load_embeddings(load_path, device=None):
    return torch.load(load_path, map_location=device)

def load_data_and_embeddings(model, tokenizer, data_path, model_name='bert-base-uncased', device=None, dtype=torch.float32, cached_embeddings=None, save_embeddings_path=None, no_alpaca=False):
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
        
    # Load data based on format
    if no_alpaca:
        # Load parquet file for Wikipedia data
        print(f"Loading Wikipedia data from {data_path}")
        df = pd.read_parquet(data_path)
        # Convert DataFrame to list of dictionaries
        data = df.to_dict('records')
    else:
        # Load JSON file for Alpaca data
        print(f"Loading Alpaca data from {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    
    # 优先从缓存加载embedding
    if cached_embeddings is not None and os.path.exists(cached_embeddings):
        print(f"Loading cached embeddings from {cached_embeddings}")
        embeddings = load_embeddings(cached_embeddings, device=device)
        if not torch.is_tensor(embeddings):
            embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
        else:
            embeddings = embeddings.to(device=device, dtype=dtype)
        return data, embeddings
    
    # 否则重新计算
    print(f"no embedding cache found, recomputing embedding using {model_name}")
    max_len = tokenizer.model_max_length
    embeddings = []
    # 先构造 full_text 列表
    texts = []
    for item in tqdm(data, desc='Preprocess'):
        if no_alpaca:
            # Handle Wikipedia data format
            # Assuming Wikipedia parquet has 'text' column
            text = item.get('text', '').strip()
            if not text:
                continue
            full_text = text
        else:
            instruction = item.get('instruction', '').strip()
            input_text = item.get('input', '').strip()
            output_text = item.get('output', '').strip()
            if input_text:
                prompt = instruction + '\n' + input_text
            else:
                prompt = instruction
            full_text = prompt + '\n' + output_text
        texts.append(full_text)
        
    for text in tqdm(texts, desc="Embedding"):
        
        # 获取最后一层的hidden states
        inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False, truncation=True, padding=True, max_length=max_len)
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            # 获取最后一层的hidden states
            last_hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
            # 使用平均池化获取整个序列的embedding
            # 根据attention_mask进行平均池化
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size())
            masked_hidden = last_hidden_states * mask_expanded
            # 计算平均池化
            sum_hidden = masked_hidden.sum(dim=1)  # [batch_size, hidden_size]
            count_mask = attention_mask.sum(dim=1, keepdim=True)  # [batch_size, 1]
            avg_embedding = sum_hidden / count_mask  # [batch_size, hidden_size]
        embeddings.append(avg_embedding.squeeze(0).cpu().numpy())
    embeddings = np.stack(embeddings)
    if save_embeddings_path is not None:
        if not torch.is_tensor(embeddings):
            embeddings = torch.tensor(embeddings, dtype=dtype, device=device)
        else:
            embeddings = embeddings.to(device=device, dtype=dtype)
        save_embeddings(embeddings, save_embeddings_path)
        print(f"Saved embeddings to {save_embeddings_path}")
    return data, embeddings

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


def load_data_and_tokenlist(model, tokenizer, data_path, model_name="bert-base-uncased", device=None, cached_embeddings=None, save_embeddings_path=None, no_alpaca=False):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load JSON file for Alpaca data
    print(f"Loading Alpaca data from {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 优先从缓存加载embedding
    if cached_embeddings is not None and os.path.exists(cached_embeddings):
        print(f"Loading cached embeddings from {cached_embeddings}")
        X_list = load_embeddings(cached_embeddings, device=device)
        # if isinstance(X_list, torch.Tensor):
        #     X_list = X_list.cpu().numpy()
        return data, X_list
    
    # 否则重新计算
    print(f"no embedding cache found, recomputing embedding using {model_name}")
    
    tokenizer = TOKENIZER
    model = MODEL
    
    X_list = []

    max_len = tokenizer.model_max_length
    
    for item in tqdm(data, desc='Embedding'):
        if no_alpaca:
            # Handle Wikipedia data format
            # Assuming Wikipedia parquet has 'text' column
            text = item.get('text', '').strip()
            if not text:
                continue
            full_text = text
        else:
            # Handle Alpaca data format
            instruction = item.get('instruction', '').strip()
            input_text = item.get('input', '').strip()
            output_text = item.get('output', '').strip()
            if input_text:
                prompt = instruction + '\n' + input_text
            else:
                prompt = instruction
            full_text = prompt + '\n' + output_text
        
        # 获取最后一层的hidden states
        inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=max_len)
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            # 获取最后一层的hidden states
            hidden = outputs.hidden_states[-1].squeeze(0)
            seq_len, d = hidden.size()
            X_i = torch.zeros((seq_len, d), device=device)
            X_i[1:] = hidden[:-1]
            X_i = X_i.cpu()
        
        X_list.append(X_i)
    
    if save_embeddings_path is not None:
        save_embeddings(X_list, save_embeddings_path)
        print(f"Saved embeddings to {save_embeddings_path}")
    return data, X_list