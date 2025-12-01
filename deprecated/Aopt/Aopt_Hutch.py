import torch
from sklearn.decomposition import PCA
from utils.utils import *

class AOptSelectorPCA_MemSafe:
    def __init__(self, p_list, x_list, sketch=False, k=2048, device='cuda', cached=False):
        """
        p_list: list of N tensors, each C-dim
        x_list: list of N tensors, each d-dim
        sketch: whether to use PCA projection
        k: PCA dimension
        """
        self.device = device
        self.N = len(p_list)
        self.C = p_list[0].shape[0]
        self.d = x_list[0].shape[0]
        self.sketch = sketch
        self.k = k

        # PCA 投影
        if sketch:
            if cached:
                if not os.path.exists("saves/PCA_pi.pt"):
                    P_mat = p_list.cpu().numpy()  # N x C
                    pca = PCA(n_components=k)
                    P_proj = pca.fit_transform(P_mat)  # N x k
                    torch.save(P_proj, "saves/PCA_pi.pt")
                    print("PCA_pi.pt saved")
                else:
                    P_proj = torch.load("saves/PCA_pi.pt")
                    print("PCA_pi.pt loaded")
            else:
                P_mat = p_list.cpu().numpy()  # N x C
                pca = PCA(n_components=k)
                P_proj = pca.fit_transform(P_mat)  # N x k
            
            self.p_proj = [torch.tensor(P_proj[i], device=device, dtype=torch.float32) for i in range(self.N)]
            self.C_proj = k
        else:
            self.p_proj = [p.to(device) for p in p_list]
            self.C_proj = self.C

        self.x_list = [x.to(device) for x in x_list]
        self.S_indices = []

    def matvec_increment(self, v, indices):
        """
        Compute F_S @ v incrementally for subset indices
        v: tensor of shape (C_proj*d,)
        """
        V = v.view(self.C_proj, self.d)
        result = torch.zeros_like(V)
        for idx in indices:
            p_i = self.p_proj[idx].to(self.device).view(-1,1)
            x_i = self.x_list[idx].view(-1,1)
            AV = p_i * V - torch.mm(p_i, torch.mm(p_i.T, V))
            result += torch.mm(AV, x_i @ x_i.T)
        return result.view(-1)

    def hutchinson_trace_batch(self, indices, m=20, cg_iters=50, tol=1e-4, batch_size=4):
        """
        Batch Hutchinson trace estimation for multiple random vectors
        indices: list of selected sample indices
        m: total number of Hutchinson vectors
        batch_size: number of vectors processed in parallel (小 batch)
        """
        trace_est = 0.0
        dim = self.C_proj * self.d
        device = self.device
        n_batches = (m + batch_size - 1) // batch_size

        for b in range(n_batches):
            current_batch = min(batch_size, m - b*batch_size)
            # 生成 float 类型 Rademacher 向量
            z = torch.randint(0, 2, (current_batch, dim), device=device, dtype=torch.float32)*2 - 1  # [batch, dim]
            y = torch.zeros_like(z)
            r = z.clone()
            p = r.clone()
            rsold = torch.sum(r*r, dim=1)  # [batch]

            for _ in range(cg_iters):
                # matvec 对 batch 中每个向量
                Ap_list = []
                for i in range(current_batch):
                    Ap_list.append(self.matvec_increment(p[i], indices))
                Ap = torch.stack(Ap_list)  # [batch, dim]

                alpha = (rsold / (torch.sum(p*Ap, dim=1) + 1e-12)).view(-1,1)
                y += alpha * p
                r -= alpha * Ap
                rsnew = torch.sum(r*r, dim=1)
                mask = (torch.sqrt(rsnew) >= tol)
                if not mask.any():
                    break
                p = r + ((rsnew/rsold).view(-1,1) * p)
                rsold = rsnew

            trace_est += torch.sum(torch.sum(z*y, dim=1))  # 累加 batch 内 trace
        return trace_est / m

    def select(self, k_select, m=20, cg_iters=50, tol=1e-4, batch_size=4, cheap_topk=None):
        """
        Greedy A-opt selection
        k_select: number of samples to select
        cheap_topk: optional, first do cheap norm-based filtering to reduce candidates
        """
        candidate_pool = set(range(self.N)) - set(self.S_indices)

        for _ in tqdm(range(k_select), desc='select'):
            # Optional cheap bound filtering
            candidate_list = list(candidate_pool)
            if cheap_topk is not None:
                bounds = torch.tensor([torch.norm(self.p_proj[i])**2 * torch.norm(self.x_list[i])**2
                                       for i in candidate_list], device=self.device)
                topk_idx = torch.topk(bounds, k=min(cheap_topk, len(bounds)), largest=False).indices
                candidate_list = [candidate_list[i] for i in topk_idx]

            # Evaluate candidates one by one (内存可控)
            best_trace = float('inf')
            best_idx = None
            for idx in tqdm(candidate_list, desc='candidate', leave=False):
                trace_est = self.hutchinson_trace_batch(self.S_indices + [idx],
                                                        m=m, cg_iters=cg_iters, tol=tol,
                                                        batch_size=batch_size)
                if trace_est < best_trace:
                    best_trace = trace_est
                    best_idx = idx

            self.S_indices.append(best_idx)
            candidate_pool.remove(best_idx)
            print(f"Selected {best_idx}, est tr(F^-1)={best_trace:.2f}")

        return self.S_indices



# class AOptSelectorPCA:
#     def __init__(self, p_list, x_list, sketch=False, k=2048, device='cuda', cached=False):
#         self.p_list = p_list
#         self.x_list = x_list
#         self.sketch = sketch
#         self.k = k
#         self.device = device
#         if self.p_list == None:
#             self.C = 0
#         else: 
#             self.C = p_list[0].shape[0]
            
#         self.d = x_list[0].shape[0]
#         self.N = len(p_list)

#         # PCA 投影
#         if sketch:
#             if cached:
#                 if not os.path.exists("saves/PCA_pi.pt"):
#                     P_mat = p_list.cpu().numpy()  # N x C
#                     pca = PCA(n_components=k)
#                     P_proj = pca.fit_transform(P_mat)  # N x k
#                     torch.save(P_proj, "saves/PCA_pi.pt")
#                     print("PCA_pi.pt saved")
#                 else:
#                     P_proj = torch.load("saves/PCA_pi.pt")
#                     print("PCA_pi.pt loaded")
#             else:
#                 P_mat = p_list.cpu().numpy()  # N x C
#                 pca = PCA(n_components=k)
#                 P_proj = pca.fit_transform(P_mat)  # N x k

            
#             self.p_proj = [torch.tensor(P_proj[i], device=device, dtype=torch.float32) for i in range(self.N)]
#             self.C_proj = k
#         else:
#             self.p_proj = p_list
#             self.C_proj = self.C

#         self.x_list = [x.to(device) for x in x_list]
#         self.S_indices = []

#     def batch_matvec(self, V_batch, indices):
#         """
#         V_batch: B x (C_proj*d)
#         indices: list of selected samples
#         Returns: same shape as V_batch
#         """
#         B = V_batch.shape[0]
#         result = torch.zeros_like(V_batch)
#         for idx in indices:
#             p_i = self.p_proj[idx].to(self.device).view(-1,1)  # C_proj x 1
#             x_i = self.x_list[idx].view(-1,1)  # d x 1
#             # vec(A_i V B_i) = vec( (diag(p_i)-p_i p_i^T) V (x_i x_i^T) )
#             # V_batch: B x (C_proj*d)
#             V = V_batch.view(B, self.C_proj, self.d)
#             AV = p_i * V - torch.einsum('ci,bij->bij', p_i, torch.einsum('ci,bij->bij', p_i.T, V))
#             result += (AV @ (x_i @ x_i.T)).reshape(B, -1)
#         return result

#     def hutchinson_trace_batch(self, candidate_indices, m=20, cg_iters=50, tol=1e-4):
#         """
#         Batch Hutchinson trace estimation for multiple candidates
#         candidate_indices: list of indices to evaluate
#         Returns: trace_estimates, list of length len(candidate_indices)
#         """
#         B = len(candidate_indices)
#         trace_estimates = torch.zeros(B, device=self.device)
#         for _ in range(m):
#             z = torch.randint(0,2,(B, self.C_proj*self.d), device=self.device)*2-1  # B x (C_proj*d)
#             y = torch.zeros_like(z)
#             r = z.clone()
#             p = r.clone()
#             rsold = torch.sum(r*r, dim=1)
#             for _ in range(cg_iters):
#                 Ap = torch.stack([self.batch_matvec(p[b:b+1], self.S_indices + [candidate_indices[b]])[0]
#                                   for b in range(B)])
#                 alpha = rsold / torch.sum(p*Ap, dim=1)
#                 alpha = alpha.view(-1,1)
#                 y += alpha * p
#                 r -= alpha * Ap
#                 rsnew = torch.sum(r*r, dim=1)
#                 mask = torch.sqrt(rsnew) >= tol
#                 if not mask.any():
#                     break
#                 p = r + (rsnew/rsold).view(-1,1) * p
#                 rsold = rsnew
#             trace_estimates += torch.sum(z*y, dim=1)
#         return trace_estimates / m

#     def select(self, k_select, candidate_pool=None):
#         if candidate_pool is None:
#             candidate_pool = set(range(self.N))
#         candidate_pool = set(candidate_pool) - set(self.S_indices)
#         for _ in tqdm(range(k_select), desc='select'):
#             candidate_list = list(candidate_pool)
#             trace_est = self.hutchinson_trace_batch(candidate_list)
#             best_idx = candidate_list[trace_est.argmin().item()]
#             self.S_indices.append(best_idx)
#             candidate_pool.remove(best_idx)
#             print(f"Selected {best_idx}, estimated tr(F^-1)={trace_est.min().item():.2f}")
#         return self.S_indices


if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy TokenOD on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer,
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca
    )
    n, d = embeddings.shape


    probs = calculate_probs(model, embeddings, batch=1024)
    Aopt = AOptSelectorPCA_MemSafe(probs, embeddings, sketch=True, k=64, device=args.device, cached=True)

    selected = Aopt.select(k_select=args.num_select)
    print("selected indices:", selected)

    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)


# python Aopt_Hutch.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_Hutch_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda