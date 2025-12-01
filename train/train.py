import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from utils.utils import *
import argparse
import random
from typing import Tuple
# def pca_reduce_second_dim(K, r):
#     """
#     对 (N, Cd, C) 张量的第二维 (Cd) 做 PCA 降维到 r 维
#     Args:
#         K: (N, Cd, C)
#         r: target dimension
#     Returns:
#         K_reduced: (N, r, C)
#     """
#     N, Cd, C = K.shape

#     # 1. reshape: 每列视作一个样本
#     X = K.permute(0, 2, 1).reshape(N * C, Cd)  # (N*C, Cd)

#     # 2. 中心化
#     X_mean = X.mean(0, keepdim=True)
#     X_centered = X - X_mean

#     # 3. SVD
#     U, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)  # Vh: (Cd, Cd)

#     # 4. 取前 r 主成分
#     P = Vh[:r].T   # (Cd, r)

#     # 5. 投影回去
#     K_reduced = torch.einsum("ncd,dr->nrc", K, P)  # (N, r, C)

#     return K_reduced, P

def pca_reduce_second_dim_incremental(
    K: torch.Tensor,
    r: int,
    batch_n: int = 16,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    return_projected: bool = True,
    verbose: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    在第二维 (Cd) 上对 K (N, Cd, C) 做 PCA，采用增量（批量）计算协方差并在 GPU 上运算。

    Args:
        K: (N, Cd, C) 输入张量（可以在 CPU 或 GPU；函数内部会把它转到 device）
        r: 目标维度 (r <= Cd)
        batch_n: 每个 batch 取多少个原始样本 N（不是展开后的样本数）。展开后每个 batch 的样本数是 batch_n * C
        device: "cuda" 或 "cpu"
        dtype: 计算用的数据类型（建议 torch.float32）
        return_projected: 是否返回投影后的 K_reduced (N, r, C)
        verbose: 是否打印进度

    Returns:
        P: (Cd, r) 主成分矩阵（列为主成分，已按特征值从大到小排序）
        K_reduced: (N, r, C) 或 None（如果 return_projected=False）
    """
    assert K.dim() == 3, "K must be (N, Cd, C)"
    N, Cd, C = K.shape
    assert Cd > 0 and C > 0
    assert r <= Cd

    dev = torch.device(device)
    K = K.to(device=dev, dtype=dtype)

    # 总样本数 M = N * C
    M = N * C

    # 累加量：sum_x (Cd,), sum_outer = X^T X (Cd x Cd)
    sum_x = torch.zeros(Cd, device=dev, dtype=dtype)
    sum_outer = torch.zeros((Cd, Cd), device=dev, dtype=dtype)

    # 批量遍历原始 N，避免展开全体数据到 (N*C, Cd)
    n_idx = 0
    while n_idx < N:
        n_end = min(N, n_idx + batch_n)
        # batch_K: (b, Cd, C) -> 展开为 (b*C, Cd)
        batch_K = K[n_idx:n_end]                          # (b, Cd, C)
        b = batch_K.shape[0]
        # permute -> (b, C, Cd) -> reshape (b*C, Cd)
        X_batch = batch_K.permute(0, 2, 1).reshape(b * C, Cd)  # (b*C, Cd)

        # accumulate
        sum_x += X_batch.sum(dim=0)                      # (Cd,)
        # X^T X: (Cd, b*C) @ (b*C, Cd) -> (Cd, Cd)
        sum_outer += X_batch.T @ X_batch                 # (Cd, Cd)

        if verbose:
            processed = n_end
            print(f"[cov accumulate] processed {processed}/{N} original samples", end="\r")

        n_idx = n_end

    if verbose:
        print()

    # 计算均值和协方差
    mu = sum_x / M           # (Cd,)
    Cov = (sum_outer / M) - mu[:, None] @ mu[None, :]  # (Cd, Cd), 对称

    # 特征分解：取 top-r eigenvectors
    # 使用 eigh (对称矩阵)
    if verbose:
        print("Computing eigen-decomposition of covariance (Cd x Cd)...")
    # eigh 返回升序特征值，向量按列
    vals, vecs = torch.linalg.eigh(Cov)  # vals: (Cd,), vecs: (Cd, Cd)
    # 选取 top r largest eigenvalues
    top_idx = torch.argsort(vals, descending=True)[:r]
    P = vecs[:, top_idx]   # (Cd, r)

    if verbose:
        print(f"Selected top {r} components. Eigenvalues (top): {vals[top_idx].cpu().numpy()}")

    K_reduced = None
    if return_projected:
        # 再次按 batch 投影原始 K 到 r 维： K_reduced[n] = P^T @ K[n]  -> shape (r, C)
        K_reduced = torch.empty((N, r, C), device=dev, dtype=dtype)

        n_idx = 0
        while n_idx < N:
            n_end = min(N, n_idx + batch_n)
            batch_K = K[n_idx:n_end]                       # (b, Cd, C)
            b = batch_K.shape[0]
            # reshape为 (b*C, Cd)
            X_batch = batch_K.permute(0, 2, 1).reshape(b * C, Cd)  # (b*C, Cd)
            # 投影 -> (b*C, r)
            proj = X_batch @ P                                # (b*C, r)
            # reshape回 (b, C, r) -> permute成 (b, r, C)
            proj = proj.reshape(b, C, r).permute(0, 2, 1)     # (b, r, C)
            K_reduced[n_idx:n_end] = proj
            if verbose:
                print(f"[project] processed {n_end}/{N} original samples", end="\r")
            n_idx = n_end
        if verbose:
            print()
    
    return P, K_reduced
    
def compute_K(x, omega):
    """
    计算 K_i = U_i ⊗ x_i
    Args:
        x: (N, d) CLS embeddings
        omega: (d, C) 分类层权重
    Returns:
        Ks: list of tensors, 每个 K_i 形状 (C*d, C)
    """
    device = x.device
    N, d = x.shape
    C = omega.shape[1]

    # 计算 softmax 概率
    logits = x @ omega  # (N, C)
    pi = torch.softmax(logits, dim=1)  # (N, C)

    Ks = []
    for i in tqdm(range(N), desc='compute K'):
        # Fisher-like 矩阵
        M_i = torch.diag(pi[i]) - torch.outer(pi[i], pi[i])  # (C, C)

        # SVD
        U, S, Vh = torch.linalg.svd(M_i)
        # 半正定 -> sqrt 分解
        U_i = U @ torch.diag(S.sqrt())  # (C, C)

        # Kronecker: (C*d, C)
        K_i = torch.kron(U_i, x[i].unsqueeze(0))  # (C*d, C)

        Ks.append(K_i.cpu())
    Ks = torch.stack(Ks, dim=0)
    return Ks.transpose(1, 2)

def greedy_a_optimal_kronecker(K, k, S0=None, device="cuda", dtype=torch.float32,
                               verbose=True, early_stop=False, eps=1e-12, lam=0.0, add_S0=False):
    """
    Greedy A-optimal selection for K \in R^{N x (rd) x r}, each sample K_i is (rd x r).
    Select k indices to minimize trace((sum_{i in S} K_i K_i^T + lam I)^{-1}).

    Args:
      K: tensor [N, rd, r]
      k: number to select (final selection size if add_S0=False, otherwise additional)
      S0: list of initial indices (can be None or empty)
      device, dtype: torch device/dtype
      eps: small jitter for S inversion
      lam: regularization weight (A <- A + lam * I)
      add_S0: if True, treat entries in S0 as already selected and select additional (k - len(S0))
    Returns:
      final_selected: list of selected indices
      traces: list of trace(A_inv) after each selection step (starting from initial)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    K = K.to(device=device, dtype=dtype)
    N, rd, r = K.shape
    print(K.dtype)
    assert k <= N, "k must be <= N"

    if S0 is None:
        S0 = []

    # 1) 初始化 A = sum_{i in S0} K_i K_i^T
    A = torch.zeros((rd, rd), device=device, dtype=dtype)
    if len(S0) > 0:
        for idx in S0:
            Ki = K[idx]  # [rd, r]
            A += Ki @ Ki.T
    # add regularization
    if lam != 0:
        A = A + lam * torch.eye(rd, device=device, dtype=dtype)

    # 2) A_inv
    # ensure A is PD by adding small jitter if needed
    try:
        A_inv = torch.linalg.inv(A)
    except RuntimeError:
        print("A not inversible")
        A = A + 1e-3 * torch.eye(rd, device=device, dtype=dtype)
        A_inv = torch.linalg.inv(A)

    trace_Ainv = float(torch.trace(A_inv).item())
    print("initial trace:", trace_Ainv)
    # 3) precompute V_all = A_inv @ K_i  for all i  -> shape [N, rd, r]
    #    (so V_all[i] = A_inv @ K[i])
    A_inv_unsq = A_inv.unsqueeze(0)            # [1, rd, rd]
    V_all = torch.matmul(A_inv_unsq, K)        # broadcasting -> [N, rd, r]

    if verbose:
        print(f"Initial trace(A_inv): {trace_Ainv:.6e}, A shape: {A.shape}, V_all shape: {V_all.shape}")

    # mask of remaining candidates
    remaining_mask = torch.ones(N, dtype=torch.bool, device=device)
    if add_S0:
        for idx in S0:
            remaining_mask[idx] = False

    num_to_select = k - len(S0) if add_S0 else k
    num_to_select = max(0, num_to_select)
    selected = []
    traces = [trace_Ainv]

    pbar = tqdm(range(num_to_select), desc="Select") if num_to_select > 0 else []
    print("start")
    for _ in pbar:
        # 4) For all candidates i, compute:
        #    M_i = K_i^T @ V_i  ( = K_i^T @ A_inv @ K_i )  -> [N, r, r]
        #    S_i = I_r + M_i
        #    VtV_i = V_i^T @ V_i -> [N, r, r]
        #    decrease_i = trace( S_i^{-1} @ VtV_i )

        # batch M: K.transpose(0,2,1) shape [N, r, rd]  @ V_all [N, rd, r] -> [N, r, r]
        M = torch.matmul(K.transpose(1, 2), V_all)   # [N, r, r]
        # assert M.shape[1] == r
        # S = I + M
        I_r = torch.eye(r, device=device, dtype=dtype).unsqueeze(0)  # [1, r, r]
        S = M + I_r  # [N, r, r]

        # VtV
        VtV = torch.matmul(V_all.transpose(1, 2), V_all)  # [N, r, r]

        # safe invert S with jitter if needed
        # add eps to diagonal for numerical stability before inversion
        S_reg = S + eps * I_r

        # compute S_inv in batch
        # if r is small, direct batch inverse is OK
        try:
            S_inv = torch.linalg.inv(S_reg)  # [N, r, r]
        except RuntimeError:
            print("not inversible!!!!!")
            # as fallback, invert per-sample (slower) with try/except
            S_inv = torch.linalg.pinv(S_reg)
            

        # compute decreases: temp = S_inv @ VtV -> [N, r, r], decrease = trace(temp)
        temp = torch.matmul(S_inv, VtV)                     # [N, r, r]
        decreases = torch.diagonal(temp, dim1=1, dim2=2).sum(dim=1)  # [N]

        # mask out already selected / invalid candidates
        decreases[~remaining_mask] = -float('inf')

        # pick best candidate (max decrease)
        best_idx = int(torch.argmax(decreases).item())
        best_decrease = float(decreases[best_idx].item())

        if best_decrease == -float('inf'):
            # no viable candidate left
            break

        # 5) Update A_inv and V_all using Woodbury:
        #    A_inv_new = A_inv - V_i @ S_i^{-1} @ V_i^T
        # where V_i = V_all[best_idx] [rd, r]
        V_i = V_all[best_idx]            # [rd, r]
        S_inv_i = S_inv[best_idx]        # [r, r]
        K_i = K[best_idx]                # [rd, r]

        # update A_inv
        # delta = V_i @ (S_inv_i @ V_i.T)  -> [rd, rd]
        delta = V_i @ (S_inv_i @ V_i.transpose(0,1))
        A_inv = A_inv - delta

        # update trace
        trace_Ainv = trace_Ainv - best_decrease

        # update V_all for all j:
        # V_all_new_j = V_all_j - V_i @ S_inv_i @ (K_i^T @ V_all_j)
        # compute G_all_j = K_i^T @ V_all_j  -> [N, r, r]
        K_i_T = K_i.transpose(0,1).unsqueeze(0)   # [1, r, rd]
        G_all = torch.matmul(K_i_T, V_all)        # [N, r, r]

        # H_all = S_inv_i @ G_all  -> [N, r, r]   (S_inv_i broadcasted)
        H_all = torch.matmul(S_inv_i.unsqueeze(0), G_all)  # [N, r, r]

        # V_all <- V_all - V_i @ H_all  ;  V_i.unsqueeze(0) shape [1, rd, r] will broadcast
        V_all = V_all - torch.matmul(V_i.unsqueeze(0), H_all)  # [N, rd, r]

        # mark selected
        selected.append(best_idx)
        remaining_mask[best_idx] = False
        traces.append(trace_Ainv)

        if verbose:
            pbar.set_postfix({'best_idx': best_idx, 'decrease': best_decrease, 'trace': trace_Ainv})

        # optional early stop based on small improvement
        # if early_stop and best_decrease <= 1e-12:
        #     break

    final_selected = (S0 + selected) if add_S0 else selected
    return final_selected, traces




parser = argparse.ArgumentParser(description='Run on AGNews dataset')
parser.add_argument('--input', type=str, default='data/imdb/test.json', help='Path to input JSON dataset')
parser.add_argument('--output', type=str, default='selected_TokenOD.json', help='File to write selected indices')
parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
args = parser.parse_args()

# ============ Step 1: 定义 Dataset ============
class AGNewsAlpacaDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=512):
        self.samples = []
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in tqdm(data, desc=f"loading dataset {path}"):
                text = "intruction: " + item["instruction"] + "\ninput: " + item["input"]  # 新闻标题
                label = int(item["output"]) - 1# 0~3
                self.samples.append((text, label))
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.long)
        }

# ============ Step 2: 模型准备 ============
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained("/root/autodl-tmp/DataSelection/model/bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("/root/autodl-tmp/DataSelection/model/bert-base-uncased", num_labels=4)
model.to(device)
omega = torch.tensor(model.classifier.weight.data.clone(), device=device, dtype=torch.float64)
print(omega, omega.dtype)


data, X = load_data_and_embeddings(
        model, tokenizer, 
        "/root/autodl-tmp/DataSelection/data/AGNews/train.json", device=device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=False, dtype=torch.float64, batch_size=16
    )

omega = omega.T
K = compute_K(X, omega)
print(K.shape)


n, d = X.shape
print(n, d)
random.seed(42)
init = range(n)
s = int(768 * 16 * 1.25)
S0 = random.sample(init, s)
print("selected initial indices:", S0)


# selected, traces = greedy_a_optimal_kronecker_batched(K, k=args.num_select, S0=S0, dtype=torch.float32, batch_size=45000)
selected, traces = greedy_a_optimal_kronecker(K, k=args.num_select, S0=S0, dtype=torch.float32)
print("selected indices:", selected)
print("traces:", traces)
get_sample_json(data_list=data, output_file_path = args.input, indices=selected)
# ============ Step 3: DataLoader ============

train_dataset = AGNewsAlpacaDataset(args.input, tokenizer)
val_dataset = AGNewsAlpacaDataset("/root/autodl-tmp/DataSelection/data/AGNews/test.json", tokenizer)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

# ============ Step 4: 优化器 ============
optimizer = AdamW(model.parameters(), lr=2e-5)

# ============ Step 5: 训练 + 验证 ============
for epoch in tqdm(range(3), desc='train epoches'):
    # --- Train ---
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader, desc='train batches', leave=False):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        optimizer.step()

    avg_loss = total_loss / len(train_loader)


    # print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | Val Acc: {acc:.4f} | Val F1: {f1:.4f}")
    print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f}")



# --- Validate ---
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch in tqdm(val_loader, desc='test batches'):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        preds = torch.argmax(outputs.logits, dim=-1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

acc = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average="macro")

print(f"Val Acc: {acc:.4f} | Val F1: {f1:.4f}")



# ============ Step 6: 保存模型 ============
model.save_pretrained(args.output)
tokenizer.save_pretrained(args.output)


# python train.py --output model/results/AGNews_Aopt_4k_K --input /root/autodl-tmp/DataSelection/results/AGNews_Aopt_4k_K.json --cached_embeddings /root/autodl-tmp/DataSelection/saves/embeddings_AGNews_bert.pt --num_select 4000


# python train.py --output model/results/imdb_Aopt_2k_new_1 --input /root/autodl-tmp/DataSelection/results/imdb_Aopt_2k.json --cached_embeddings /root/autodl-tmp/DataSelection/saves/embeddings_imdb_bert_CLS_clean.pt --num_select 2000















