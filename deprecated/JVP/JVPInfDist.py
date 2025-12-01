import json
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from tqdm import tqdm
import os
import math
import numpy as np
import time
import pandas as pd
from datasets import load_dataset, Dataset
import infdist
from torch.nn.attention import SDPBackend, sdpa_kernel
# from datasets.arrow_dataset import table_from_list_of_dicts
# from pyarrow import Table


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



class AlpacaDataset(Dataset):
    # def __init__(self, alpaca_data, tokenizer):
    #     self.tokenizer = tokenizer
    #     self.max_length = tokenizer.model_max_length
    #     self.dataset = []
        
    #     for item in tqdm(alpaca_data, desc='tokenize'):
    #         instruction = item.get('instruction', '').strip()
    #         input_text = item.get('input', '').strip()
    #         output_text = item.get('output', '').strip()
    #         if input_text:
    #             prompt = instruction + '\n' + input_text
    #         else:
    #             prompt = instruction
    #         full_text = prompt + '\n' + output_text
            
    #         inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=self.max_length)
    #         # Tokenize
    #         self.dataset.append({
    #             "input_ids": inputs["input_ids"].squeeze(0),  # 移除batch维度
    #             "attention_mask": inputs["attention_mask"].squeeze(0)
    #         })



    #  # ==================== 代码更改开始 ====================

    #     # 1. 将 Python 的字典列表 (list of dicts) 转换为 Hugging Face 的 Dataset 对象
    #     #    这个对象是基于 Arrow table 的，并且拥有 .column_names 属性
    #     # self._data = Dataset.from_list(self.dataset)

    #     arrow_table: Table = table_from_list_of_dicts(self.dataset)
        
    #     # 步骤 3: 【关键】调用父类的构造函数，并传入 Arrow Table
    #     # 这将正确地初始化数据集的所有内部状态
    #     super().__init__(arrow_table)

    #     # 2. (可选) 如果你希望 __getitem__ 返回 PyTorch 张量, 可以设置数据集的格式
    #     #    这会让 self._data[idx] 直接返回 torch.Tensor
    #     # self._data.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    #     self.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    @classmethod
    def from_alpaca_data(cls, alpaca_data, tokenizer):
        """
        这是一个工厂方法，负责从原始 alpaca 数据创建 AlpacaDataset 的实例。
        """
        # 步骤 1: 执行你自己的数据处理和分词逻辑，得到一个 Python 字典列表
        dataset_list = []
        for item in tqdm(alpaca_data, desc='tokenize'):
            instruction = item.get('instruction', '').strip()
            input_text = item.get('input', '').strip()
            output_text = item.get('output', '').strip()
            
            if input_text:
                prompt = instruction + '\n' + input_text
            else:
                prompt = instruction
            full_text = prompt + '\n' + output_text
            
            inputs = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=tokenizer.model_max_length)
            
            dataset_list.append({
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
                "labels": inputs["input_ids"].copy()
            })

        # 步骤 2: 【关键】使用父类的公共 API `from_list` 来创建实例
        # cls 会自动指向 AlpacaDataset 类。
        # 这个方法会处理所有复杂的内部初始化，返回一个功能完备的实例。
        dataset = cls.from_list(dataset_list)
        
        # 步骤 3: (可选) 对新创建的实例进行后续配置
        dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
        
        return dataset
    
    # def __len__(self):
    #     return len(self.dataset)
    
    # def __getitem__(self, idx):
    #     return self.dataset[idx]


def create_JVP(train_loader, output_path, batch_size=8):

    jvp_embeddings = None
    with sdpa_kernel(SDPBackend.MATH):
        jvp_embeddings = infdist.create_jvp_store(
            MODEL,
            train_loader.dataset,
            num_blocks=24,
            num_tangents=1,
            proj_dim=4096,
            seed=43
        )
    
    torch.save(jvp_embeddings, output_path)
    return jvp_embeddings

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

if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy TokenOD on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--batch', type=int, default=8, help='Batch Size')
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device)
    train_data = load_data(args.input, args.model, args.device, args.no_alpaca)
    target_data = load_data("/root/LLaMA-Factory/data/alpaca_en_demo.json", args.model, args.device, args.no_alpaca)
    
    train_dataset = AlpacaDataset.from_alpaca_data(train_data, tokenizer)
    target_dataset = AlpacaDataset.from_alpaca_data(target_data, tokenizer)

    # 创建 DataLoader
    batch_size = args.batch  # 根据GPU内存调整
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=batch_size, shuffle=False)

    # optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    optimizer = None
    
    jvp_embeddings = None
    if args.save_embeddings is not None:
        jvp_embeddings = create_JVP(train_loader, args.save_embeddings, args.batch)
    elif args.cached_embeddings is not None:
        jvp_embeddings = torch.load(args.cached_embeddings, map_location=args.device)

    # selected_idx = infdist.pick_first_order(
    #     MODEL,
    #     train_loader,
    #     target_loader,
    #     optimizer,
    #     embeddings=jvp_embeddings,
    #     k=1000,
    #     proj_subset='down_proj',
    #     param_mask_numel=1_000_000_000,
    #     num_landmarks=4096,
    #     seed=43
    # )
    
    selected_idx = infdist.pick_first_order(
        MODEL,
        train_loader,
        target_loader,
        optimizer,
        embeddings=jvp_embeddings,
        k=1000,
        proj_subset='down_proj',
        param_mask_numel=1_000_000_000,
        num_landmarks=512,
        seed=43
    )
    
    get_sample_json(train_data, args.output, selected_idx)


# python JVPInfDist.py --input data/alpaca/alpaca_data_en_52k.json --save_embeddings saves/alpaca_JVP_embeddings_4096.pt --output results/alpaca_1k_infdist.json --model model/qwen2.5-0.5B-Instruct --device cuda --batch 512

# python JVPInfDist.py --input data/alpaca/alpaca_data_en_52k.json --cached_embeddings saves/alpaca_JVP_embeddings.pt --output results/alpaca_1k_infdist.json --model model/qwen2.5-0.5B-Instruct --device cuda --batch 512