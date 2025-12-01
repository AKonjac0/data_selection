# # Frequent Directions (simple variant)
# def frequent_directions(P, r, device=None):
#     # P: (N, C) tensor (CPU or GPU); r: target sketch rows
#     # P.to(device)
#     N, C = P.shape
#     B = torch.zeros((r, C), device=device)  # sketch rows
#     next_row = 0
#     for i in tqdm(range(N), desc='FD'):
#         a = P[i].to(device)
#         # insert into next zero row
#         if next_row < r:
#             B[next_row].copy_(a)
#             next_row += 1
#             continue
#         # no zero row: compress
#         # SVD of B (r x C) -> U (r x r), S (r,), Vt (r x C)
#         # compute on device
#         U, S, Vt = torch.svd(B)  # U: r x r, S: r, Vt: C x r as V; torch.svd returns V (C x r)
#         # shrink by smallest singular value squared
#         delta = S[-1].pow(2)
#         S_shr = torch.sqrt(torch.clamp(S.pow(2) - delta, min=0.0))
#         # rebuild B = diag(S_shr) @ Vt.T (=> r x C)
#         B = (S_shr.unsqueeze(1) * Vt.t()).clone()
#         # now there is at least one zero row (last rows may be zero)
#         next_row = (S_shr > 0).sum().item()
#         # insert current vector into next zero row (or overwrite last if none)
#         if next_row < r:
#             B[next_row].copy_(a)
#             next_row += 1
#         else:
#             # all positive (rare if delta is tiny) -> overwrite last row
#             B[-1].copy_(a)
#             next_row = r
#     # final SVD to produce basis Q (C x r)
#     U, S, Vt = torch.svd(B)
#     Q = Vt.t()  # (C x r)
#     torch.save(Q, "saves/FD_Q_512.pt")
#     print("FD_Q_512.pt saved")
#     return Q  # basis columns are Q

# Main A-optimal greedy using FD
# def a_optimal(model, embeddings, batch=64, k=1000, r=512, eps=1e-6, device=None, dtype=torch.float32):
#     """
#     P: (N, C) probability vectors (torch tensor)
#     k: number to select
#     r: FD sketch dimension (user-provided)
#     eps: diag regularization for numerical stability
#     returns: list of selected indices (length k)
#     """
    
#     N, d = embeddings.shape
    
#     print(N, d)
    
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # 1) compute pi_all to CPU (flowing in batches)
#     P = []
#     model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
#     with torch.no_grad():
#         for i in tqdm(range(0, N, batch), desc='pi'):
#             emb_b = embeddings[i : i + batch].to(device=model_device, dtype=dtype)
#             logits = model.lm_head(emb_b)  # (B, C)
#             logits = logits.to(device=device, dtype=dtype)
#             pi_b = torch.softmax(logits, dim=-1)
#             P.append(pi_b.cpu())
#             del emb_b, logits, pi_b
#             if device == "cuda":
#                 torch.cuda.empty_cache()
#     P = torch.cat(P, dim=0)
    
#     N, C = P.shape

#     print(N, C)

#     # 1) FD -> basis Q (C x r)
#     Q = frequent_directions(P, r, device=device)  # (C x r)
#     Q = Q.T
#     print(Q.shape)
#     Y = []
#     # 2) low-dim projections Y = P @ Q  (N x r)
#     for i in tqdm(range(0, N, batch), desc='comput Y'):
#         start = i
#         end = min(N, i + batch)
#         Y_b = P[start:end].to(device) @ Q  # (N, r)
#         Y.append(Y_b)
#     Y = torch.cat(Y, dim=0)

#     print(Y.shape)
#     # 3) precompute low-dim diagonal projections D_i^{(r)} = Q^T diag(pi_i) Q
#     #    compute as: A = (pi_i[:,None] * Q) -> D = Q.T @ A  (r x r)
#     # We'll store D_i as (r x r) dense tensors; for memory concerns, could compute on the fly.
#     D_list = torch.empty((N, r, r), device=device)
#     # vectorized loop (may be memory heavy if N large); but simple
#     for i in range(N):
#         qi = Q * P[i].to(device).unsqueeze(1)   # (C, r) each row q_c scaled by pi_i[c]
#         D_list[i] = Q.t() @ qi       # (r, r)

#     # 4) greedy selection in low-dim
#     selected = []
#     mask = torch.ones(N, dtype=torch.bool, device=device)
#     # maintain current low-dim F_S = D_S - U_S U_S^T
#     D_S = torch.zeros((r, r), device=device)
#     U_S = torch.empty((r, 0), device=device)  # r x m

#     for t in tqdm(range(k), desc='a-optimal'):
#         best_idx = None
#         best_val = float('inf')
#         # iterate all candidates (could be optimized)
#         cand_idx = torch.nonzero(mask).squeeze(1)
#         for idx in cand_idx:
#             i = int(idx.item())
#             y_i = Y[i]  # (r,)
#             D_i = D_list[i]  # (r, r)
#             # build F = D_S + D_i - [U_S, y_i] @ [U_S, y_i].T
#             if U_S.shape[1] == 0:
#                 U_concat = y_i.unsqueeze(1)  # r x 1
#             else:
#                 U_concat = torch.cat([U_S, y_i.unsqueeze(1)], dim=1)  # r x (m+1)
#             D_total = D_S + D_i
#             F = D_total - U_concat @ U_concat.t()
#             # regularize for numerical stability
#             F = F + eps * torch.eye(r, device=device)
#             # trace of inverse (r small -> direct inverse)
#             try:
#                 invF = torch.inverse(F)
#             except RuntimeError:
#                 # fallback: add more reg and invert
#                 F = F + 1e-3 * torch.eye(r, device=device)
#                 invF = torch.inverse(F)
#             val = float(torch.trace(invF).cpu().item())
#             if val < best_val:
#                 best_val = val
#                 best_idx = i
#         # add best
#         if best_idx is None:
#             break
#         selected.append(best_idx)
#         mask[best_idx] = False
#         # update D_S and U_S
#         D_S = D_S + D_list[best_idx]
#         y_sel = Y[best_idx].unsqueeze(1)
#         if U_S.shape[1] == 0:
#             U_S = y_sel
#         else:
#             U_S = torch.cat([U_S, y_sel], dim=1)

#     return selected

# ---------- Main A-optimal greedy with FD and batch evaluation ----------
# def a_optimal(model, embeddings, k=1000, r=64, eps=1e-6, dtype=torch.float32, device=None, batch=64):
#     """
#     P: (N, C) probability vectors (torch tensor on desired device)
#     k: number to select
#     r: FD sketch dimension (user-specified)
#     eps: small diagonal regularizer for stability
#     returns: list of selected indices (length up to k)
#     """
    
#     N, d = embeddings.shape
    
#     print(N, d)
    
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # 1) compute pi_all to CPU (flowing in batches)
#     P = []
#     model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
#     with torch.no_grad():
#         for i in tqdm(range(0, N, batch), desc='pi'):
#             emb_b = embeddings[i : i + batch].to(device=model_device, dtype=dtype)
#             logits = model.lm_head(emb_b)  # (B, C)
#             logits = logits.to(device=device, dtype=dtype)
#             pi_b = torch.softmax(logits, dim=-1)
#             P.append(pi_b.cpu())
#             del emb_b, logits, pi_b
#             if device == "cuda":
#                 torch.cuda.empty_cache()
#     P = torch.cat(P, dim=0)
    
#     N, C = P.shape

#     print(N, C)


#     # 1) FD -> basis Q (C x r)
#     Q = frequent_directions(P, r, device)         # (C, r)
#     Q = Q.T
#     print(Q.shape)
#     # 2) low-dim projections Y = P @ Q  (N x r)
#     # Y = P @ Q                              # (N, r)

#     Y = []
#     for i in tqdm(range(0, N, batch), desc='compute Y'):
#         start = i
#         end = min(N, i + batch)
#         Y_b = P[start:end].to(device) @ Q  # (N, r)
#         Y.append(Y_b)
#     Y = torch.cat(Y, dim=0)

#     # 3) precompute S_rows[c] = q_c outer q_c  (C x r x r)
#     #    so that D_i = sum_c pi_i[c] * S_rows[c]
#     #    i.e., D_batch = tensordot(P_batch, S_rows, dims=([1],[0]))
#     S_rows = (Q.unsqueeze(1) * Q.unsqueeze(2)).contiguous()  # (C, r, r)

#     # 4) greedy loop with batch evaluation
#     selected = []
#     mask = torch.ones(N, dtype=torch.bool, device=device)
#     # current low-dim F = D_S - U_S U_S^T (start zeros)
#     F_current = torch.zeros((r, r), device=device)
#     U_cols = []  # keep selected y vectors as list (for possible reconstruction)

#     eye_r = torch.eye(r, device=device)

#     for t in range(k):
#         # candidate batch (all unselected)
#         cand_idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
#         if cand_idx.numel() == 0:
#             break
#         P_cand = P[cand_idx]            # (B, C)
#         Y_cand = Y[cand_idx]            # (B, r)
#         B = P_cand.shape[0]

#         # compute D_batch: (B, r, r)
#         # tensordot over C dimension
#         D_batch = torch.tensordot(P_cand, S_rows, dims=([1], [0]))  # (B, r, r)

#         # compute Y_outer_batch = y_i y_i^T for each candidate: (B, r, r)
#         Y_outer = torch.einsum("bi,bj->bij", Y_cand, Y_cand)       # (B, r, r)

#         # compute candidate Fs: F_current + D_batch - Y_outer
#         F_exp = F_current.unsqueeze(0)                             # (1, r, r)
#         F_cand = F_exp + D_batch - Y_outer                         # (B, r, r)

#         # regularize for numerical stability
#         F_cand = F_cand + eps * eye_r.unsqueeze(0)

#         # invert in batch and compute traces
#         # torch.linalg.inv supports batch inversion when input is (..., r, r)
#         try:
#             invs = torch.linalg.inv(F_cand)                        # (B, r, r)
#             traces = invs.diagonal(offset=0, dim1=-2, dim2=-1).sum(-1)  # (B,)
#         except RuntimeError:
#             # fallback: add larger reg
#             F_cand = F_cand + 1e-3 * eye_r.unsqueeze(0)
#             invs = torch.linalg.inv(F_cand)
#             traces = invs.diagonal(offset=0, dim1=-2, dim2=-1).sum(-1)

#         # pick best candidate (min trace)
#         best_pos = int(torch.argmin(traces).item())
#         best_global_idx = int(cand_idx[best_pos].item())

#         # update selected set and F_current
#         selected.append(best_global_idx)
#         mask[best_global_idx] = False

#         # update F_current = F_current + D_best - y_best y_best^T
#         F_current = F_current + D_batch[best_pos] - Y_outer[best_pos]
#         # keep U_cols for possible use (not needed for F update)
#         U_cols.append(Y[best_global_idx].unsqueeze(1))

#     return selected