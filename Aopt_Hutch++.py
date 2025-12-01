import torch
from torch import nn
import torch.nn.functional as F
from utils.utils import *

from typing import Callable, Optional, Tuple, List


# # helper: compute M^{-1} @ V for given D_vec (C,), U_mat (C, s) and RHS Z (C, m)
# def woodbury_matmul_inverse_times_RHS(D_vec: torch.Tensor, U_mat: torch.Tensor, RHS: torch.Tensor, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
#     """
#     Compute (D - U U^T)^{-1} @ RHS, where:
#       - D_vec: (C,) diagonal entries > 0
#       - U_mat: (C, s)
#       - RHS: (C, m)
#     Returns: Y (C, m)
#     Uses Woodbury: M^{-1} = D^{-1} + D^{-1} U (I - U^T D^{-1} U)^{-1} U^T D^{-1}
#     """
#     C_loc = D_vec.shape[0]
#     s = U_mat.shape[1]
#     # d_inv: (C,)
#     d_inv = 1.0 / D_vec  # assume no zeros
#     # t = D^{-1} RHS  -> (C, m)
#     t = d_inv.unsqueeze(1) * RHS  # broadcast

#     if s == 0:
#         return t  # M = D, inverse is diag(d_inv), so y = t

#     # compute W = U^T (D^{-1} RHS)  -> (s, m)
#     W = U_mat.T @ t  # (s, m)

#     # compute small K = I - U^T D^{-1} U  -> (s, s)
#     # first compute U_scaled = (D^{-1}[:,None] * U)
#     U_scaled = d_inv.unsqueeze(1) * U_mat  # (C, s)
#     K = torch.eye(s, dtype=dtype, device=device) - (U_mat.T @ U_scaled)  # (s, s)

#     # ensure K is well-conditioned: try Cholesky, else add ridge
#     try:
#         # solve K X = W for X
#         X = torch.linalg.solve(K, W)  # (s, m)
#     except RuntimeError:
#         # add small ridge
#         K_ridge = K + ridge_safe * torch.eye(s, dtype=dtype, device=device)
#         X = torch.linalg.solve(K_ridge, W)

#     # compute U X -> (C, m)
#     UX = U_mat @ X
#     # final y = t + D^{-1} * (U X)
#     y = t + d_inv.unsqueeze(1) * UX
#     return y


# def a_optimal(
#     embeddings: torch.Tensor,
#     model,
#     k: int,
#     *,
#     device: Optional[torch.device] = None,
#     dtype: torch.dtype = torch.float32,
#     emb_batch: int = 64,
#     cand_batch: int = 256,
#     hutch_m: int = 32,
#     epsilon: float = 1e-6,
#     ridge_safe: float = 1e-6,
#     verbose: bool = True,
# ) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
#     """
#     A-optimal greedy selection (basic version, pure GPU).
#     Inputs:
#       - embeddings: (N, d) tensor of embeddings.
#       - model: object exposing `lm_head(emb_batch)` returning logits (B, C).
#                The function assumes logits -> softmax over last dim gives pi.
#                (If your lm_head requires extra dims adjust wrapper accordingly.)
#       - k: number to select.
#     Keyword args:
#       - device: torch.device (default: embeddings.device or 'cuda').
#       - dtype: dtype for computations (torch.float32 or torch.float16).
#       - emb_batch: batch size used to compute logits->pi.
#       - cand_batch: number of candidate samples scored at once.
#       - hutch_m: number of Hutchinson probes.
#       - epsilon: small diag init for D to ensure invertible.
#       - ridge_safe: extra ridge when K is ill-conditioned.
#     Returns:
#       - S_list: list of selected indices (length k)
#       - D: final diagonal vector (C,)
#       - U: final U matrix (C, k)
#     Notes:
#       - This keeps all pi (N, C) on GPU. Ensure enough GPU memory.
#       - Uses Rademacher probes (±1).
#     """
#     assert embeddings.ndim == 2, "embeddings must be (N, d)"
#     if device is None:
#         device = embeddings.device if embeddings.is_cuda else torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     embeddings = embeddings.to(device=device, dtype=dtype)

#     N, d = embeddings.shape

#     # 1) Flow: compute pi for all samples in batches (store on GPU)
#     model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
#     pi_list = []
#     with torch.no_grad():
#         for i in tqdm(range(0, N, emb_batch), desc='compute pi'):
#             ebatch = embeddings[i:i+emb_batch].to(device=model_device, dtype=dtype)
#             # assume model.lm_head accepts (B, d) and returns logits (B, C)
#             logits = model.lm_head(ebatch)  # shape (B, C)
#             # ensure logits on our working device
#             logits = logits.to(device=device, dtype=dtype)
#             pi_batch = torch.softmax(logits, dim=-1)  # (B, C)
#             pi_list.append(pi_batch.cpu())
#     pi_all = torch.cat(pi_list, dim=0)  # (N, C) on device
#     assert pi_all.shape[0] == N

#     N, C = pi_all.shape
#     if verbose:
#         print(f"[a_optimal] computed pi_all on device={device}, shape={pi_all.shape}, dtype={pi_all.dtype}")

#     # 2) initialize D (C,), U (C x s)
#     D = torch.full((C,), float(epsilon), dtype=dtype, device=device)  # diagonal vector
#     U = torch.empty((C, 0), dtype=dtype, device=device)  # no columns initially
#     S: List[int] = []

#     # 3) pre-generate Hutchinson probes (Rademacher ±1)
#     # Shape Z: (C, m)
#     m = hutch_m
#     Z = torch.randint(0, 2, (C, m), device=device, dtype=dtype) * 2.0 - 1.0  # values in {-1, +1}
#     # If dtype is float16, Z will be float16 on device.

    

#     # main greedy loop
#     remaining_idx = set(range(N))
#     for it in tqdm(range(k), desc='select'):
#         if verbose:
#             print(f"[a_optimal] selecting {it+1}/{k}; current s={U.shape[1]} candidates remaining={len(remaining_idx)}")
#         best_idx = None
#         best_val = float("inf")

#         # evaluate candidates in blocks
#         rem_list = list(remaining_idx)
#         for bstart in tqdm(range(0, len(rem_list), cand_batch), desc="hutch", leave=False):
#             bidx = rem_list[bstart:bstart+cand_batch]
#             pi_block = pi_all[bidx, :].to(device)  # (B, C)
#             B = pi_block.shape[0]

#             # For each candidate in block, compute Hutchinson estimate of trace.
#             # We'll iterate per candidate but compute m probes together for speed.
#             for local_j in range(B):
#                 j_global = bidx[local_j]
#                 pi_j = pi_block[local_j]  # (C,)

#                 # build D' and U' (temporary)
#                 Dp = D + pi_j  # (C,)
#                 Up = torch.cat([U, pi_j.unsqueeze(1)], dim=1)  # (C, s+1)

#                 # compute M'_j^{-1} @ Z  (C, m)
#                 try:
#                     Y = woodbury_matmul_inverse_times_RHS(Dp, Up, Z, device, dtype)  # (C, m)
#                 except RuntimeError as e:
#                     # fallback: add extra ridge to Dp and retry
#                     Dp_safe = Dp + 1e-6
#                     Y = woodbury_matmul_inverse_times_RHS(Dp_safe, Up, Z, device, dtype)

#                 # per-probe inner products z_t^T y_t  -> (m,)
#                 inner = (Z * Y).sum(dim=0)  # (m,)
#                 trace_est = float(inner.mean().item())

#                 if trace_est < best_val:
#                     best_val = trace_est
#                     best_idx = j_global

#             # end block candidates

#         if best_idx is None:
#             raise RuntimeError("No candidate found (maybe N==0 or other issue).")

#         # add best_idx to S
#         S.append(best_idx)
#         remaining_idx.remove(best_idx)

#         # update D, U using selected pi
#         pi_sel = pi_all[best_idx].to(device)  # (C,)
#         D = D + pi_sel
#         U = torch.cat([U, pi_sel.unsqueeze(1)], dim=1)

#         if verbose:
#             print(f"[a_optimal] selected idx {best_idx}, est trace {best_val:.6e}, new s={U.shape[1]}")

#     # done
#     return S, D, U

# --------------------


# def a_optimal(
#     embeddings: torch.Tensor,
#     model,
#     k: int,
#     *,
#     device: Optional[torch.device] = None,
#     dtype: torch.dtype = torch.float32,
#     emb_batch: int = 512,
#     cand_batch: int = 896,
#     hutch_m: int = 8,
#     epsilon: float = 1e-6,
#     ridge_safe: float = 1e-6,
#     verbose: bool = True,
# ) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
#     """
#     A-optimal greedy selection (vectorized candidate blocks, pi_all stored on CPU).
#     Inputs:
#       - embeddings: (N, d) tensor (assumed on CPU or whichever; will be moved as needed)
#       - model: has method `lm_head(emb_batch)` that returns logits (B, C)
#       - k: number to select
#     Returns:
#       - S_list: list of selected indices
#       - D: final diagonal vector (C,) on GPU
#       - U: final U matrix (C, k) on GPU
#     Notes:
#       - All pi (N, C) are stored on CPU to save GPU persistent memory.
#       - Candidate evaluation is vectorized per block (cand_batch).
#       - Ensure model.lm_head call is compatible; adjust wrapper if needed.
#     """

#     assert embeddings.ndim == 2, "embeddings must be (N, d)"
#     N, d = embeddings.shape

#     # choose device for heavy compute
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # 1) Flow: compute pi for all samples in batches, store on CPU
#     pi_chunks = []
#     model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
#     # compute in fp32/half depending on dtype of computation; logits->softmax on model_device
#     with torch.no_grad():
#         for i in tqdm(range(0, N, emb_batch), desc='compute pi'):
#             emb_b = embeddings[i:i+emb_batch].to(device=model_device, dtype=dtype)
#             logits = model.lm_head(emb_b)  # (B, C) - model specific
#             # move logits to computation device if different
#             logits = logits.to(device=device, dtype=dtype)
#             pi_b = torch.softmax(logits, dim=-1)  # on device
#             # move to CPU immediately to save GPU memory
#             pi_chunks.append(pi_b.cpu())
#             # free GPU copy promptly
#             del emb_b, logits, pi_b
#             torch.cuda.empty_cache() if device == "cuda" else None

#     pi_all = torch.cat(pi_chunks, dim=0)  # (N, C) on CPU
#     assert pi_all.shape[0] == N
#     if verbose:
#         print(f"[a_optimal] computed pi_all stored on CPU with shape {pi_all.shape}")

#     # set up GPU copies for D, U, probes
#     # we need C (num classes)
#     C = pi_all.shape[1]

#     # initialize D and U on GPU
#     D = torch.full((C,), float(epsilon), dtype=dtype, device=device)  # diagonal vector
#     U = torch.empty((C, 0), dtype=dtype, device=device)  # initially no columns
#     S: List[int] = []

#     # Hutchinson probes Z (C, m) on GPU
#     m = hutch_m
#     Z = (torch.randint(0, 2, (C, m), device=device, dtype=dtype) * 2.0 - 1.0)

#     # helper: evaluate a block of candidates vectorized
#     def eval_candidate_block(pi_block_cpu: torch.Tensor, D_gpu: torch.Tensor, U_gpu: torch.Tensor) -> torch.Tensor:
#         """
#         Inputs:
#           - pi_block_cpu: (B, C) on CPU
#           - D_gpu: (C,) on GPU
#           - U_gpu: (C, s) on GPU
#         Returns:
#           - trace_estimates: (B,) float tensor on CPU (trace estimates for each candidate)
#         """
#         # move block to GPU (dtype)
#         pi_block = pi_block_cpu.to(device=device, dtype=dtype)  # (B, C)
#         B = pi_block.shape[0]
#         s = U_gpu.shape[1]

#         # D' = D + pi_j for each j -> shape (B, C)
#         D_b = D_gpu.unsqueeze(0) + pi_block  # (B, C)
#         d_inv = 1.0 / D_b  # (B, C)

#         # t_j = d_inv_j * Z  -> shape (B, C, m)
#         # to avoid huge intermediate, we compute as (B, C, m)
#         Z_expand = Z.unsqueeze(0)  # (1, C, m)
#         t = d_inv.unsqueeze(2) * Z_expand  # (B, C, m)

#         if s == 0:
#             # simpler formula: M = D' => M^{-1} = diag(d_inv)
#             # y_jt = d_inv_j * z_t  -> t
#             # inner products z^T y = sum_c z * (d_inv * z) = sum_c d_inv * z^2 = sum_c d_inv (since z^2=1 for Rademacher)
#             # so trace_est = mean_t sum_c d_inv = sum_c d_inv (since mean over t doesn't change)
#             trace_est = d_inv.sum(dim=1)  # (B,)
#             return trace_est.cpu()

#         # ----- compute small K_j for each candidate (B, s+1, s+1) -----
#         # Precompute components:
#         # A_j = U^T (d_inv_j * U) -> (B, s, s)
#         # We can compute with einsum: A = einsum('cs,bc,ct->bst', U, d_inv, U)
#         A = torch.einsum('cs,bc,ct->bst', U_gpu, d_inv, U_gpu)  # (B, s, s)

#         # b_j = U^T (d_inv_j * p_j) -> (B, s)
#         b = torch.einsum('cs,bc->bs', U_gpu, d_inv * pi_block)  # (B, s)

#         # c_j = p_j^T (d_inv_j * p_j) -> (B,)
#         c = (pi_block * d_inv * pi_block).sum(dim=1)  # (B,)

#         # build K_j = [[I - A, -b], [-b^T, 1 - c]]  -> (B, s+1, s+1)
#         I_s = torch.eye(s, dtype=dtype, device=device).unsqueeze(0).expand(B, s, s)  # (B,s,s)
#         top_left = I_s - A  # (B,s,s)
#         top_right = -b.unsqueeze(2)  # (B,s,1)
#         bottom_left = -b.unsqueeze(1)  # (B,1,s)
#         bottom_right = (1.0 - c).unsqueeze(1).unsqueeze(2)  # (B,1,1)

#         # concatenate to K
#         K_top = torch.cat([top_left, top_right], dim=2)  # (B, s, s+1)
#         K_bottom = torch.cat([bottom_left, bottom_right], dim=2)  # (B, 1, s+1)
#         K = torch.cat([K_top, K_bottom], dim=1)  # (B, s+1, s+1)

#         # ensure K numerically stable: add small ridge to diagonal if necessary
#         # We'll attempt a batched cholesky/solve; if fails for some batches, add ridge
#         K = K + ridge_safe * torch.eye(s+1, dtype=dtype, device=device).unsqueeze(0)  # broadcast add

#         # ----- compute RHS W_j = U'^T (d_inv_j * Z)  -> (B, s+1, m) -----
#         # W1 = U^T @ t_j  -> (B, s, m)
#         W1 = torch.einsum('cs, bcm -> bsm', U_gpu, t)  # (B, s, m)
#         # W2 = p_j^T @ t_j  -> (B, m)  (since p_j is (B,C), t is (B,C,m))
#         W2 = (pi_block.unsqueeze(2) * t).sum(dim=1)  # (B, m)
#         W2 = W2.unsqueeze(1)  # (B,1,m)
#         W = torch.cat([W1, W2], dim=1)  # (B, s+1, m)

#         # ----- solve K_j X_j = W_j  batched -----
#         # torch.linalg.solve supports batched solve: K: (B, n, n), W: (B, n, m) -> X: (B, n, m)
#         try:
#             X = torch.linalg.solve(K, W)  # (B, s+1, m)
#         except RuntimeError:
#             # if solve fails, add a bit larger ridge and retry
#             K_r = K + (10.0 * ridge_safe) * torch.eye(s+1, dtype=dtype, device=device).unsqueeze(0)
#             X = torch.linalg.solve(K_r, W)

#         # ----- compute U' @ X  -> UX shape (B, C, m) -----
#         # split X into X1 (B,s,m) and X2 (B,1,m)
#         X1 = X[:, :s, :]  # (B, s, m)
#         X2 = X[:, s:, :]  # (B, 1, m)

#         # U @ X1 -> (C, s) @ (B, s, m) -> (B, C, m) via einsum
#         UX_part = torch.einsum('cs, bsm -> bcm', U_gpu, X1)  # (B, C, m)
#         # p_j.unsqueeze(2) * X2 -> (B, C, 1) * (B, 1, m) -> (B, C, m)
#         UX_last = pi_block.unsqueeze(2) * X2  # (B, C, m)
#         UX = UX_part + UX_last  # (B, C, m)

#         # final y = t + d_inv.unsqueeze(2) * UX  -> (B, C, m)
#         y = t + d_inv.unsqueeze(2) * UX

#         # inner products z^T y for each candidate and each probe: sum over C
#         # Z_expand shape (1, C, m) broadcast to (B, C, m)
#         inner = (Z_expand * y).sum(dim=1)  # (B, m)
#         trace_est = inner.mean(dim=1)  # (B,)
#         return trace_est.cpu()

#     # main greedy loop
#     remaining = set(range(N))
#     for it in tqdm(range(k), desc="select"):
#         if verbose:
#             print(f"[a_optimal] iter {it+1}/{k}, s={U.shape[1]}, remaining={len(remaining)}")

#         best_idx = None
#         best_val = float("inf")

#         rem_list = list(remaining)
#         # evaluate in blocks
#         for bstart in tqdm(range(0, len(rem_list), cand_batch), leave=False):
#             bidx = rem_list[bstart:bstart+cand_batch]
#             pi_block_cpu = pi_all[bidx, :]  # (B, C) on CPU

#             # vectorized eval of the whole block
#             trace_block = eval_candidate_block(pi_block_cpu, D, U)  # (B,) on CPU

#             # find block best
#             min_val, min_pos = torch.min(trace_block, dim=0)
#             min_val_f = float(min_val.item())
#             min_global_idx = bidx[int(min_pos.item())]

#             if min_val_f < best_val:
#                 best_val = min_val_f
#                 best_idx = min_global_idx

#             if verbose:
#                 print(f"  block [{bstart}:{bstart+len(bidx)}] best {min_val_f:.6e} @ local {int(min_pos.item())}")

#         if best_idx is None:
#             raise RuntimeError("No candidate found to select (unexpected).")

#         # update with selected candidate (move its pi to GPU and update D,U)
#         pi_sel = pi_all[best_idx].to(device=device, dtype=dtype)  # (C,)
#         D = D + pi_sel
#         U = torch.cat([U, pi_sel.unsqueeze(1)], dim=1)
#         S.append(best_idx)
#         remaining.remove(best_idx)

#         if verbose:
#             print(f"[a_optimal] selected idx {best_idx} with est trace {best_val:.6e}; new s={U.shape[1]}")

#     return S, D, U


# --------------------------

def a_optimal(
    embeddings: torch.Tensor,
    model,
    k: int,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    emb_batch: int = 512,
    cand_batch: int = 512,
    hutch_m: int = 8,
    hutchpp: bool = True,
    hutch_p: Optional[int] = None,
    epsilon: float = 1e-6,
    ridge_safe: float = 1e-6,
    verbose: bool = True,
) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
    """
    A-optimal greedy selection with optional Hutch++.
    - embeddings: (N, d) cpu or device tensor
    - model: provides lm_head(emb_batch) -> logits (B, C)
    - k: number to select
    - hutchpp: whether to use Hutch++
    - hutch_p: low-rank dimension p for Hutch++; if None default = min(10, hutch_m//2)
    Returns:
      - S_list, D (C,), U (C, k) on GPU
    Notes:
      - pi_all stored on CPU to save GPU persistent memory.
      - Candidate evaluation is vectorized per block (cand_batch).
    """
    assert embeddings.ndim == 2, "embeddings must be (N, d)"
    N, d = embeddings.shape
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) compute pi_all to CPU (flowing in batches)
    pi_chunks = []
    model_device = next(model.parameters()).device if hasattr(model, "parameters") else device
    with torch.no_grad():
        for i in tqdm(range(0, N, emb_batch), desc='pi'):
            emb_b = embeddings[i:i+emb_batch].to(device=model_device, dtype=dtype)
            logits = model.lm_head(emb_b)  # (B, C)
            logits = logits.to(device=device, dtype=dtype)
            pi_b = torch.softmax(logits, dim=-1)
            pi_chunks.append(pi_b.cpu())
            del emb_b, logits, pi_b
            if device == "cuda":
                torch.cuda.empty_cache()
    pi_all = torch.cat(pi_chunks, dim=0)
    assert pi_all.shape[0] == N
    if verbose:
        print(f"[a_optimal] computed pi_all on CPU with shape {pi_all.shape}")

    # GPU state: D, U
    C = pi_all.shape[1]
    D = torch.full((C,), float(epsilon), dtype=dtype, device=device)
    U = torch.empty((C, 0), dtype=dtype, device=device)
    S: List[int] = []

    # Hutch probes preparation
    m = hutch_m
    if hutchpp:
        if hutch_p is None:
            p = min(10, max(0, m // 2))
        else:
            p = int(hutch_p)
            p = max(0, min(p, m))
        r2 = m - p
        if p == 0:
            # fall back to plain Hutchinson
            hutchpp = False
            if verbose:
                print("[a_optimal] hutch_p==0 -> falling back to plain Hutchinson")
            Z = (torch.randint(0, 2, (C, m), device=device, dtype=dtype) * 2.0 - 1.0)
            Omega = None
            Psi = None
        else:
            # Omega: C x p ; Psi: C x r2
            Omega = (torch.randn((C, p), device=device, dtype=dtype))  # Gaussian is fine
            # Or Rademacher could be used for Omega too; Gaussian works for subspace capture
            Psi = (torch.randint(0, 2, (C, r2), device=device, dtype=dtype) * 2.0 - 1.0) if r2 > 0 else None
            if verbose:
                print(f"[a_optimal] using Hutch++ with m={m}, p={p}, r2={r2}")
            Z = None
    else:
        # plain Hutchinson
        Z = (torch.randint(0, 2, (C, m), device=device, dtype=dtype) * 2.0 - 1.0)
        Omega = None
        Psi = None
        p = 0
        r2 = m

    # Helper: batched woodbury mat-vec for many RHS (RHS has shape (B, C, mR))
    # This is a vectorized analogue of the earlier single-candidate code.
    def batch_woodbury_apply(D_b: torch.Tensor, U_gpu: torch.Tensor, RHS: torch.Tensor):
        """
        Inputs:
          - D_b: (B, C) per-candidate diagonal vectors (on GPU)
          - U_gpu: (C, s) current U on GPU
          - RHS: (B, C, mR) RHS for each candidate
        Returns:
          - Y: (B, C, mR) where Y_j = (D_b_j - U'U'^T)^{-1} @ RHS_j
        Notes:
          - Expects B small enough to fit in GPU batch memory.
        """
        B, C_loc, mR = RHS.shape
        s = U_gpu.shape[1]
        # t = d_inv * RHS  => (B,C,mR)
        d_inv = 1.0 / D_b  # (B, C)
        t = d_inv.unsqueeze(2) * RHS  # (B, C, mR)

        if s == 0:
            return t  # M = D, inverse diag(d_inv)

        # W1 = U^T @ t  -> (B, s, mR)
        W1 = torch.einsum('cs, bcm -> bsm', U_gpu, t)  # (B, s, mR)

        # compute A = U^T (d_inv * U) -> (B, s, s)
        A = torch.einsum('cs, bc, ct -> bst', U_gpu, d_inv, U_gpu)  # (B, s, s)

        # build K = [[I - A, -b], [-b^T, 1 - c]] is done outside normally; here RHS already encodes p_j part
        # But we need extra row/col only when U' has appended p_j. In our eval function we will construct the full K and W.

        # For this generic routine we assume RHS already corresponds to full current Up (including candidate last col).
        # So this routine is used only after building correct K and W outside. To keep boundaries simple we won't call this generic helper here.
        raise NotImplementedError("batch_woodbury_apply is kept for clarity but not used directly in this implementation.")

    # The main block-evaluator (vectorized). Handles both Hutch and Hutch++ cases.
    def eval_candidate_block(pi_block_cpu: torch.Tensor, D_gpu: torch.Tensor, U_gpu: torch.Tensor) -> torch.Tensor:
        """
        Evaluate a CPU block pi_block_cpu (B, C) and return trace estimates (B,) on CPU.
        Supports both plain Hutch and Hutch++ (uses global Omega/Psi/Z).
        """
        pi_block = pi_block_cpu.to(device=device, dtype=dtype)  # (B, C)
        B = pi_block.shape[0]
        s = U_gpu.shape[1]

        # D' for each candidate: (B, C)
        D_b = D_gpu.unsqueeze(0) + pi_block  # (B, C)
        d_inv = 1.0 / D_b  # (B, C)

        # common tensors used in building K:
        # A = U^T (d_inv * U) -> (B, s, s)
        if s > 0:
            A = torch.einsum('cs, bc, ct -> bst', U_gpu, d_inv, U_gpu)  # (B, s, s)
            b = torch.einsum('cs, bc -> bs', U_gpu, d_inv * pi_block)  # (B, s)
            c = (pi_block * d_inv * pi_block).sum(dim=1)  # (B,)
        else:
            A = None
            b = None
            c = (pi_block * d_inv * pi_block).sum(dim=1)  # (B,)

        # build K_j for each candidate: (B, n, n) where n = s+1
        if s == 0:
            # K_j is scalar: [1 - c_j]  (B,1,1)
            K = (1.0 - c).unsqueeze(1).unsqueeze(2) + ridge_safe * torch.ones((B, 1, 1), device=device, dtype=dtype)
        else:
            I_s = torch.eye(s, dtype=dtype, device=device).unsqueeze(0).expand(B, s, s)
            top_left = I_s - A  # (B, s, s)
            top_right = -b.unsqueeze(2)  # (B, s, 1)
            bottom_left = -b.unsqueeze(1)  # (B, 1, s)
            bottom_right = (1.0 - c).unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
            K_top = torch.cat([top_left, top_right], dim=2)  # (B, s, s+1)
            K_bottom = torch.cat([bottom_left, bottom_right], dim=2)  # (B, 1, s+1)
            K = torch.cat([K_top, K_bottom], dim=1)  # (B, s+1, s+1)
            K = K + ridge_safe * torch.eye(s+1, dtype=dtype, device=device).unsqueeze(0)

        # Helper: given RHS_j shaped (B, n, mR), solve K X = RHS (batched)
        def solve_K_for_W(W):
            # W: (B, n, mR)
            try:
                X = torch.linalg.solve(K, W)  # (B, n, mR)
            except RuntimeError:
                K_r = K + (10.0 * ridge_safe) * torch.eye(K.shape[-1], dtype=dtype, device=device).unsqueeze(0)
                X = torch.linalg.solve(K_r, W)
            return X

        if not hutchpp:
            # --- plain Hutchinson: Z shape (C, m) ---
            Z_expand = Z.unsqueeze(0)  # (1, C, m)
            # t = d_inv * Z_expand -> (B, C, m)
            t = d_inv.unsqueeze(2) * Z_expand
            # W: U'^T @ t  -> (B, n, m)
            if s == 0:
                # W is (B, 1, m): p_j^T * t
                W = (pi_block.unsqueeze(2) * t).sum(dim=1).unsqueeze(1)  # (B, 1, m)
            else:
                W1 = torch.einsum('cs,bcm->bsm', U_gpu, t)  # (B, s, m)
                W2 = (pi_block.unsqueeze(2) * t).sum(dim=1).unsqueeze(1)  # (B,1,m)
                W = torch.cat([W1, W2], dim=1)  # (B, s+1, m)

            X = solve_K_for_W(W)  # (B, n, m)
            # split X into X1 (B,s,m) and X2 (B,1,m)
            if s == 0:
                X1 = None
                X2 = X  # (B,1,m)
            else:
                X1 = X[:, :s, :]  # (B,s,m)
                X2 = X[:, s:, :]  # (B,1,m)

            # UX_part = U @ X1 -> (B, C, m)
            if s == 0:
                UX_part = torch.zeros((B, C, Z.shape[1]), dtype=dtype, device=device)
            else:
                UX_part = torch.einsum('cs,bsm->bcm', U_gpu, X1)  # (B, C, m)
            UX_last = pi_block.unsqueeze(2) * X2  # (B, C, m)
            UX = UX_part + UX_last  # (B, C, m)
            y = t + d_inv.unsqueeze(2) * UX  # (B, C, m)
            inner = (Z_expand * y).sum(dim=1)  # (B, m)
            trace_est = inner.mean(dim=1)  # (B,)
            return trace_est.cpu()

        else:
            # --- Hutch++ branch ---
            # 1) Low-rank stage: compute Y = A @ Omega  where Omega: (C, p)
            Omega_expand = Omega.unsqueeze(0)  # (1, C, p)
            t_omega = d_inv.unsqueeze(2) * Omega_expand  # (B, C, p)
            # W_omega = U'^T @ t_omega  -> (B, n, p)
            if s == 0:
                W_omega = (pi_block.unsqueeze(2) * t_omega).sum(dim=1).unsqueeze(1)  # (B,1,p)
            else:
                W1_omega = torch.einsum('cs, bcp -> bsp', U_gpu, t_omega)  # (B, s, p)
                W2_omega = (pi_block.unsqueeze(2) * t_omega).sum(dim=1).unsqueeze(1)  # (B,1,p)
                W_omega = torch.cat([W1_omega, W2_omega], dim=1)  # (B, n, p)

            X_omega = solve_K_for_W(W_omega)  # (B, n, p)
            if s == 0:
                X1_omega = None
                X2_omega = X_omega  # (B,1,p)
            else:
                X1_omega = X_omega[:, :s, :]  # (B, s, p)
                X2_omega = X_omega[:, s:, :]  # (B,1,p)

            UX1 = torch.einsum('cs, bsp -> bcp', U_gpu, X1_omega) if s > 0 else torch.zeros((B, C, p), dtype=dtype, device=device)
            UX2 = pi_block.unsqueeze(2) * X2_omega  # (B, C, p)
            Y = t_omega + d_inv.unsqueeze(2) * (UX1 + UX2)  # (B, C, p)

            # QR per candidate to get Q (B, C, p); use reduced QR
            # torch.linalg.qr supports batched QR for shape (B, C, p)
            # but QR expects matrices of shape (..., M, N) with M>=N; here M=C, N=p
            Q, _ = torch.linalg.qr(Y, mode='reduced')  # Q: (B, C, p)

            # 2) compute AQ = A @ Q  (use same solve approach)
            Q_expand = Q  # (B, C, p) - already per-candidate RHS
            # We need to build W_Q like for Q: compute t_Q = d_inv * Q -> (B, C, p)
            t_Q = d_inv.unsqueeze(2) * Q_expand  # (B, C, p)
            if s == 0:
                W_Q = (pi_block.unsqueeze(2) * t_Q).sum(dim=1).unsqueeze(1)  # (B,1,p)
            else:
                W1_Q = torch.einsum('cs, bcp -> bsp', U_gpu, t_Q)  # (B, s, p)
                W2_Q = (pi_block.unsqueeze(2) * t_Q).sum(dim=1).unsqueeze(1)  # (B,1,p)
                W_Q = torch.cat([W1_Q, W2_Q], dim=1)  # (B, n, p)
            X_Q = solve_K_for_W(W_Q)  # (B, n, p)
            if s == 0:
                X1_Q = None
                X2_Q = X_Q
            else:
                X1_Q = X_Q[:, :s, :]
                X2_Q = X_Q[:, s:, :]
            UX1_Q = torch.einsum('cs, bsp -> bcp', U_gpu, X1_Q) if s > 0 else torch.zeros((B, C, p), dtype=dtype, device=device)
            UX2_Q = pi_block.unsqueeze(2) * X2_Q  # (B, C, p)
            AQ = t_Q + d_inv.unsqueeze(2) * (UX1_Q + UX2_Q)  # (B, C, p)

            # tr1 = trace(Q^T AQ) = sum over k (Q[:, :, k] * AQ[:, :, k]) summed
            tr1 = (Q * AQ).sum(dim=(1, 2))  # (B,)

            # 3) residual Hutch on Psi: compute Psi_proj = Psi - Q (Q^T Psi)
            if r2 == 0:
                trace_res = torch.zeros((B,), dtype=dtype, device=device)
            else:
                # compute QtPsi = Q^T @ Psi -> (B, p, r2)
                QtPsi = torch.einsum('bcp, cm -> bpm', Q, Psi)  # (B, p, r2)
                # Q @ QtPsi -> (B, C, r2)
                QQtPsi = torch.einsum('bcp, bpm -> bcm', Q, QtPsi)  # (B, C, r2)
                Psi_expand = Psi.unsqueeze(0).expand(B, -1, -1)  # (B, C, r2)
                Psi_proj = Psi_expand - QQtPsi  # (B, C, r2)

                # compute t_proj = d_inv * Psi_proj -> (B, C, r2)
                t_proj = d_inv.unsqueeze(2) * Psi_proj  # (B, C, r2)

                # W_proj = U'^T @ t_proj -> (B, n, r2)
                if s == 0:
                    W_proj = (pi_block.unsqueeze(2) * t_proj).sum(dim=1).unsqueeze(1)  # (B,1,r2)
                else:
                    W1_proj = torch.einsum('cs, bcm -> bsm', U_gpu, t_proj)  # (B, s, r2)
                    W2_proj = (pi_block.unsqueeze(2) * t_proj).sum(dim=1).unsqueeze(1)  # (B,1,r2)
                    W_proj = torch.cat([W1_proj, W2_proj], dim=1)  # (B, n, r2)

                X_proj = solve_K_for_W(W_proj)  # (B, n, r2)
                if s == 0:
                    X1_proj = None
                    X2_proj = X_proj
                else:
                    X1_proj = X_proj[:, :s, :]
                    X2_proj = X_proj[:, s:, :]

                UX1_proj = torch.einsum('cs, bsm -> bcm', U_gpu, X1_proj) if s > 0 else torch.zeros((B, C, r2), dtype=dtype, device=device)
                UX2_proj = pi_block.unsqueeze(2) * X2_proj  # (B, C, r2)
                Y_proj = t_proj + d_inv.unsqueeze(2) * (UX1_proj + UX2_proj)  # (B, C, r2)

                inner_proj = (Psi_proj * Y_proj).sum(dim=1)  # (B, r2)
                trace_res = inner_proj.mean(dim=1)  # (B,)

            trace_est = tr1 + trace_res  # (B,)
            return trace_est.cpu()

    # main greedy loop
    remaining = set(range(N))
    for it in tqdm(range(k), desc='a optimal'):
        if verbose:
            print(f"[a_optimal] iter {it+1}/{k}, s={U.shape[1]}, remaining={len(remaining)}")
        best_idx = None
        best_val = float("inf")

        rem_list = list(remaining)
        for bstart in tqdm(range(0, len(rem_list), cand_batch), desc='Batch'):
            bidx = rem_list[bstart:bstart+cand_batch]
            pi_block_cpu = pi_all[bidx, :]  # (B, C) on CPU

            trace_block = eval_candidate_block(pi_block_cpu, D, U)  # (B,) on CPU

            # find min in block
            min_val, min_pos = torch.min(trace_block, dim=0)
            min_val_f = float(min_val.item())
            min_global_idx = bidx[int(min_pos.item())]
            if min_val_f < best_val:
                best_val = min_val_f
                best_idx = min_global_idx

            if verbose:
                print(f"  block [{bstart}:{bstart+len(bidx)}] best {min_val_f:.6e} @ local {int(min_pos.item())}")

        if best_idx is None:
            raise RuntimeError("No candidate found to select (unexpected).")

        # update D, U with selected
        pi_sel = pi_all[best_idx].to(device=device, dtype=dtype)
        D = D + pi_sel
        U = torch.cat([U, pi_sel.unsqueeze(1)], dim=1)
        S.append(best_idx)
        remaining.remove(best_idx)

        if verbose:
            print(f"[a_optimal] selected idx {best_idx} with est trace {best_val:.6e}; new s={U.shape[1]}")

    return S, D, U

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

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    
    selected, D, U = a_optimal(embeddings, model, k=args.num_select, device=args.device, verbose=False, hutchpp=True)
    
    print("selected indices:", selected)
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected)

# python Aopt.py --input data/tuluv2/tuluv2_data_en_326k.json --output results/tuluv2_Aopt_10k.json --save_embeddings saves/embeddings_tuluv2.pt --model model/qwen2.5-3B-Instruct --num_select 10000 --device cuda

# python Aopt_Hutch++.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_Aopt_Hutch++_1k.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 10 --device cuda


