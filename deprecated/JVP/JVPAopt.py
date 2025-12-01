# from torch.func import functional_call, jvp, vmap
import json
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from tqdm import tqdm
import os
import math
import numpy as np
import time
import pandas as pd
from functorch import make_functional_with_buffers, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel


MODEL = None
TOKENIZER = None


# --------------------

def load_model(model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None):
    global MODEL, TOKENIZER
    if MODEL is not None and TOKENIZER is not None:
        return MODEL, TOKENIZER
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading model {model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    model.to(device)
    MODEL = model
    TOKENIZER = tokenizer
    return model, tokenizer

def save_embeddings(embeddings, save_path):
    torch.save(embeddings, save_path)

def load_embeddings(load_path, device=None):
    return torch.load(load_path, map_location=device)

def load_data(data_path, model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None, no_alpaca=False):
    # Load JSON file for Alpaca data
    print(f"Loading Alpaca data from {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def load_data_and_embeddings(data_path, model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None, cached_embeddings=None, save_embeddings_path=None, no_alpaca=False):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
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
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        return data, embeddings
    
    # 否则重新计算
    print(f"no embedding cache found, recomputing embedding using {model_name}")
    model = MODEL
    tokenizer = TOKENIZER
    max_len = tokenizer.model_max_length
    embeddings = []
    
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
            last_hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
            # 使用平均池化获取整个序列的embedding
            # 根据attention_mask进行平均池化
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size())
            masked_hidden = last_hidden_states * mask_expanded
            # 计算平均池化
            sum_hidden = masked_hidden.sum(dim=1)  # [batch_size, hidden_size]
            count_mask = attention_mask.sum(dim=1, keepdim=True)  # [batch_size, 1]
            avg_embedding = sum_hidden / count_mask  # [batch_size, hidden_size]
            embedding = avg_embedding.squeeze(0).cpu().numpy()
        embeddings.append(embedding)
    embeddings = np.stack(embeddings)
    if save_embeddings_path is not None:
        save_embeddings(torch.from_numpy(embeddings), save_embeddings_path)
        print(f"Saved embeddings to {save_embeddings_path}")
    return data, embeddings


def compute_jvp_embeddings(model, dataset, device=None):
    # from functorch import jvp
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # 转换成 functional 模型（参数和buffers分离）
    fmodel, params, buffers = make_functional_with_buffers(model)

    # 获取类别数
    with torch.no_grad():
        first_batch = {
            "input_ids": dataset[0]["input_ids"].unsqueeze(0).to(device),
            "attention_mask": dataset[0]["attention_mask"].unsqueeze(0).to(device)
        }
        logits = model(**first_batch).logits
    C = logits.shape[-1]
    n = len(dataset)

    U_all = torch.empty((n, C), dtype=torch.float32, device="cpu")

    for idx, sample in enumerate(dataset):
        inputs = {
            "input_ids": sample["input_ids"].unsqueeze(0).to(device),
            "attention_mask": sample["attention_mask"].unsqueeze(0).to(device)
        }

        # 生成参数空间随机向量 v（Rademacher ±1）
        v_params = [torch.empty_like(p, device=device).bernoulli_(0.5) * 2 - 1 for p in params]

        # 定义纯函数 f：直接调用 functional 模型
        def f(*model_params):
            return fmodel(model_params, buffers, **inputs).logits

        # 计算 J_x v
        with sdpa_kernel(SDPBackend.MATH):
            u, _ = jvp(f, tuple(params), tuple(v_params), strict=True)  # u: [1, C]

        U_all[idx] = u.squeeze(0).detach().cpu()

        del inputs, v_params, u
        torch.cuda.empty_cache()

    # 保存为 .pt 文件
    return U_all

def load_alpaca_json(file_path):
    data = None
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f) 

    def preprocess_data(item):
        tokenizer = TOKENIZER
        max_len = tokenizer.model_max_length
        # Handle Alpaca data format
        instruction = item.get('instruction', '').strip()
        input_text = item.get('input', '').strip()
        output_text = item.get('output', '').strip()
        if input_text:
            prompt = instruction + '\n' + input_text
        else:
            prompt = instruction
        full_text = prompt + '\n' + output_text
        inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=max_len)
        
        return {
            "input_ids": inputs["input_ids"].squeeze(0),          # shape [seq_len]
            "attention_mask": inputs["attention_mask"].squeeze(0)
        }
    
    data_dicts = [preprocess_data(e) for e in tqdm(data, desc='tokenize')]

    return data_dicts


    
if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy TokenOD on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()

    load_model(args.model, args.device)
    data = load_alpaca_json(args.input)

    U_all = compute_jvp_embeddings(MODEL, data, args.device)

    
    torch.save(U_all, args.output)



# python JVPAopt.py --input data/alpaca/alpaca_data_en_1k.json --output saves/alpaca_JVP.pt --model model/qwen2.5-0.5B-Instruct --device cuda 