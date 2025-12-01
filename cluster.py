from utils.utils import *
from sklearn.cluster import KMeans, DBSCAN

def compute_loss(example, device=None, no_alpaca=False):
    model = QWEN_MODEL 
    tokenizer = QWEN_TOKENIZER
    
    if no_alpaca:
        # Handle Wikipedia data format
        text = example.get('text', '').strip()
        if not text:
            return float('inf')  # Return high loss for empty text
        full_text = text
        # For Wikipedia data, we compute loss on the entire text
        inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=2048)
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        
        # For Wikipedia, we compute loss on the entire text (no prompt/output separation)
        labels = input_ids.clone()
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss.item()
        return loss
    else:
        # Handle Alpaca data format
        instruction = example.get('instruction', '').strip()
        input_text = example.get('input', '').strip()
        output_text = example.get('output', '').strip()
        if input_text:
            prompt = instruction + '\n' + input_text
        else:
            prompt = instruction
        full_text = prompt + '\n' + output_text
        
        # 使用与embedding计算相同的方式
        inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=2048)
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        
        # 计算prompt部分的长度
        prompt_inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=2048)
        prompt_len = prompt_inputs['input_ids'].shape[1]
        
        # 创建labels，prompt部分设为-100
        labels = input_ids.clone()
        labels[:, :prompt_len] = -100
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss.item()
        return loss

def save_embeddings(embeddings, save_path):
    torch.save(embeddings, save_path)

def load_embeddings(load_path, device=None):
    return torch.load(load_path, map_location=device)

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
    model = QWEN_MODEL
    tokenizer = QWEN_TOKENIZER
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
        inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=2048)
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





def cluster_and_select(data, embeddings, k=1000, z=2, model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None, no_alpaca=False):
    k_centers = int(0.2 * k) # cluster centers
    k_prime = 0 # int(0.2 * k) # pretraining
    all_indices = np.arange(len(data))
    pretrain_indices = np.random.choice(all_indices, size=k_prime, replace=False)
    pretrain_set = [data[i] for i in pretrain_indices]
    
    remaining_indices = np.array(list(set(all_indices) - set(pretrain_indices)))
    embeddings_remain = embeddings[remaining_indices]
    data_remain = [data[i] for i in remaining_indices]
    print("running clustering")
    kmeans = KMeans(n_clusters=k_centers, random_state=42, init='k-means++')
    labels = kmeans.fit_predict(embeddings_remain)
    print("finish running clustering")
    centers = kmeans.cluster_centers_
    def find_closest_idx(center, embeddings):
        dists = np.linalg.norm(embeddings - center, axis=1, ord=z)  # 使用欧几里得距离
        return np.argmin(dists)
    center_indices_local = [find_closest_idx(center, embeddings_remain) for center in centers]
    center_indices = [remaining_indices[i] for i in center_indices_local]
    center_points = [data[i] for i in center_indices]
    # 计算中心点loss
    print("computing loss of centers")
    center_losses = []
    cnt = 0
    for i in center_indices:
        center_losses.append(compute_loss(data[i], device=device, no_alpaca=no_alpaca))
        print(f"computing center {cnt} / {k_centers}")
        cnt += 1
        
    Lambda = np.zeros(k_centers)
    print("computing Lambda of clusters")
    for i in range(k_centers):
        print(f"computing center {i} / {k_centers}")
        idx = np.where(labels == i)[0]
        if len(idx) == 0:
            Lambda[i] = 1.0
            continue
        c_idx_local = center_indices_local[i]
        c_idx = center_indices[i]
        c_loss = center_losses[i]
        n_sample = int(np.ceil(np.log(100 * k) / np.log(1/0.9)))
        sample_idx = np.random.choice(idx, min(n_sample, len(idx)), replace=False)
        ratios = []
        for j in sample_idx:
            x_idx = remaining_indices[j]
            x_loss = compute_loss(data[x_idx], device=device, no_alpaca=no_alpaca)
            dist = np.linalg.norm(embeddings[x_idx] - embeddings[c_idx], ord=z) ** z
            if dist > 1e-8:
                ratios.append(abs(x_loss - c_loss) / dist)
        Lambda[i] = max(ratios) if ratios else 1.0
    tilde_l = np.zeros(len(remaining_indices))
    print("preparing loss of all nodes")
    for i in range(len(remaining_indices)):
        cluster = labels[i]
        c_idx_local = center_indices_local[cluster]
        c_idx = center_indices[cluster]
        c_loss = center_losses[cluster]
        dist = np.linalg.norm(embeddings[remaining_indices[i]] - embeddings[c_idx], ord=z) ** z
        tilde_l[i] = c_loss + Lambda[cluster] * dist
    selected_indices = set(center_indices)
    remaining_for_sample = list(set(remaining_indices) - selected_indices)
    remaining_for_sample_local = [np.where(remaining_indices == idx)[0][0] for idx in remaining_for_sample]
    probs = tilde_l[remaining_for_sample_local] / tilde_l[remaining_for_sample_local].sum()
    n_remaining = k - k_prime - k_centers
    print("sampling")
    sampled_local = np.random.choice(remaining_for_sample_local, size=n_remaining, replace=False, p=probs)
    sampled = [remaining_indices[i] for i in sampled_local]
    final_indices = list(pretrain_indices) + list(selected_indices) + list(sampled)
    sampled_data = [data[i] for i in final_indices]
    return sampled_data, final_indices

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Cluster-based sensitivity sampling for data selection')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Input file (JSON for Alpaca, parquet for Wikipedia)')
    parser.add_argument('--output', type=str, default='cluster_data.json', help='Output JSON file')
    parser.add_argument('--k', type=int, default=1000, help='Number of samples to select')
    parser.add_argument('--model', type=str, default="Qwen/Qwen2.5-0.5B-Instruct", help='HuggingFace model name')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached embedding file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save embedding file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()
    load_qwen_model(args.model, args.device)
    data, embeddings = load_data_and_embeddings(
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca
    )
    sampled_data, final_indices = cluster_and_select(
        data, embeddings, k=args.k, model_name=args.model, device=args.device,
        no_alpaca=args.no_alpaca
    )
    
    with open(args.output, 'w', encoding='utf-8') as f:
        for d in sampled_data:
            if args.no_alpaca:
                # For Wikipedia data, output JSON format with "text" key
                text = d.get('text', '').strip()
                if text:
                    wiki_obj = {"text": text}
                    f.write(json.dumps(wiki_obj, ensure_ascii=False) + '\n')
            else:
                # For Alpaca data, output JSON format
                f.write(json.dumps(d, ensure_ascii=False) + '\n')
    print(f"Wrote {len(sampled_data)} samples to {args.output}")
    

if __name__ == '__main__':
    main()

# 在 DataSelection 目录下启动终端, 运行命令, 输出在这个目录下的 cluster_data.json

# 把下面两个命令复制到终端中, 第一次跑用第一条命令, 如果已经保存了一个文件 embeddings_cluster.pt (路径在 --save_embeddings 和 --cached_embeddings 后面改, 确保这两个路径一样), 之后再跑就可以用第二个命令, 可以读取这个文件, 节省时间

# 跑之前确保 --input 后面是数据存放的路径, --model 是模型存放的路径, 数据和模型镜像里有默认的 Qwen2.5-0.5B-Instruct 和 alpaca_52k, 也可以自己下载传到服务器上

# 如果跑 alpaca, k 需要设成 1000 或更大; 如果跑 tuluv2, k 需要设成 10000 或更大



# python cluster.py --input data/alpaca/alpaca_data_en_52k.json --save_embeddings saves/embeddings_cluster.pt --model model/qwen2.5-0.5B-Instruct --k 1000

# python cluster.py --input data/alpaca/alpaca_data_en_52k.json --cached_embeddings saves/embeddings_cluster.pt --model model/qwen2.5-0.5B-Instruct --k 1000
# python cluster.py --input data/tuluv2/tuluv2_data_en_326k.json --save_embeddings saves/embeddings_tuluv2.pt --model model/qwen2.5-3B-Instruct --k 10000
# -------------------------------------

# wiki 只上传了字典序 ab ~ als 的数据, 大概 40MB. 目前还没想好怎么训练

# 如果跑 wiki, 需要加上 --no_alpaca 参数

# 例如:

# python cluster.py --input data/wiki/wikipedia-ab.parquet --save_embeddings saves/embeddings_cluster_wiki.pt --model model/qwen2.5-0.5B-Instruct --output cluster_data_wiki.json --k 400 --no_alpaca

# -------------------------------------

# 数据集: 
#     小: alpaca_data_en_52k.json 20MB
#         wikipedia-ab.parquet 1MB
#         wikipedia-als.parquet 40MB
#     中: tuluv2_data_en_326k.json 600MB

# 模型: 
#     小: Qwen2.5-0.5B-Instruct 1GB
#     中: Qwen2.5-3B-Instruct (自行下载)




# -------------以下未完成---------------

def minkowski_distance(x1, x2, p=2):
    """
    计算闵可夫斯基距离
    p=1: 曼哈顿距离
    p=2: 欧几里得距离
    p=inf: 切比雪夫距离
    """
    return np.linalg.norm(x1 - x2, ord=p)

def scatter_3d(x, y, z, cc):
    # 散点图
    print("drawing")
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # s：marker标记的大小
    # c: 颜色  可为单个，可为序列
    # depthshade: 是否为散点标记着色以呈现深度外观。对 scatter() 的每次调用都将独立执行其深度着色。
    # marker：样式
    ax.scatter(xs=x, ys=y, zs=z, zdir='z', s=30, c=cc, depthshade=True, cmap="jet", marker="o")
    plt.savefig('saves/KMeans.png')
    plt.show()

def CosineDistance(x, y):
    x = np.array(x)
    y = np.array(y)
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))


def cluster_only(data, embeddings, k=1000, z=2, model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None):
    k_centers = int(0.2 * k) # cluster centers
    k_prime = 0 # int(0.2 * k) # pretraining
    all_indices = np.arange(len(data))
    pretrain_indices = np.random.choice(all_indices, size=k_prime, replace=False)
    pretrain_set = [data[i] for i in pretrain_indices]
    
    remaining_indices = np.array(list(set(all_indices) - set(pretrain_indices)))
    embeddings_remain = embeddings[remaining_indices]
    data_remain = [data[i] for i in remaining_indices]
    print("running clustering")
    # print(CosineDistance(embeddings_remain[0], embeddings_remain[1]))
    # kmeans = KMeans(n_clusters=k_centers, random_state=42, init='k-means++')
    # labels = kmeans.fit_predict(embeddings_remain)
    z = []
    for i in range(1, 11):
        if i < 5:
            z.append(np.array([i, i+1]))    
        else:
            z.append(np.array([i+1, i+2]))    
    
    z = np.stack(z)
    
    dbscan = DBSCAN(eps=0.07, min_samples=5, metric='cosine')
    labels = dbscan.fit_predict(embeddings_remain)
    lab = set(labels)
    print(lab)
    tmp = []
    for i in range(len(labels)):
        if labels[i] == -1:
            tmp.append(i)
    print("噪点:" + str(len(tmp)))
    label_num = len(lab)
    print("number of clusters: " + str(label_num))
    # plt.scatter(z[:, 0], z[:, 1], c=labels)
    # plt.savefig('saves/KMeans.png')
    # plt.show()
    scatter_3d(x=embeddings_remain[:, 3], y=embeddings_remain[:, 1], z=embeddings_remain[:, 2], cc=labels)
    print("finish running clustering")

