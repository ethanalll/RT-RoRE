"""Non-abelian SO(4) Rotary Relational Embedding (RoRE) and graph-relation preprocessing."""

import math

import torch
from torch import nn

MAX_F2P_NBRS = 5

# Base pairwise relational graph types (mutually exclusive, 0..8)
REL_SAME_CELL = 0
REL_SAME_ROW = 1
REL_F2P_1HOP = 2
REL_P2F_1HOP = 3
REL_F2P_F2P_2HOP = 4
REL_F2P_P2F_2HOP = 5
REL_P2F_F2P_2HOP = 6
REL_P2F_P2F_2HOP = 7
REL_DISTANT = 8
NUM_BASE_REL = 9

# Combined with same_col_table bit: rel_id = rel_graph + NUM_BASE_REL * same_col_table
NUM_REL_TYPES = NUM_BASE_REL * 2

# Sentinel column index assigned to pooled [ROW] tokens (distinct from any real col_name_idx >= 0)
ROW_TOKEN_COL_IDX = -2


@torch.no_grad()
def compute_rel_ids_and_valid(
    node_idxs: torch.Tensor,
    f2p_nbr_idxs: torch.Tensor,
    table_name_idxs: torch.Tensor,
    col_name_idxs: torch.Tensor,
    is_padding: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (rel_ids, valid_pair) for an arbitrary sequence of cell or pooled-row tokens."""
    batch_size, seq_len = node_idxs.shape
    device = node_idxs.device

    valid = ~is_padding
    pad = valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)
    valid_pair = pad | eye

    same_node = (node_idxs[:, :, None] == node_idxs[:, None, :]) & pad
    same_col_table = (
        (col_name_idxs[:, :, None] == col_name_idxs[:, None, :])
        & (table_name_idxs[:, :, None] == table_name_idxs[:, None, :])
        & pad
    )
    f2p_adj = (
        (node_idxs[:, None, :, None] == f2p_nbr_idxs[:, :, None, :])
        & (f2p_nbr_idxs[:, :, None, :] >= 0)
        & pad[:, :, :, None]
        & (~same_node[:, :, :, None])
    ).any(dim=-1)
    p2f_adj = f2p_adj.transpose(1, 2)

    mm_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    af = f2p_adj.to(mm_dtype)
    ap = af.transpose(1, 2)
    f2p_f2p = torch.bmm(af, af) > 0
    p2f_p2f = f2p_f2p.transpose(1, 2)
    f2p_p2f = torch.bmm(af, ap) > 0
    p2f_f2p = torch.bmm(ap, af) > 0
    del af, ap

    rel_graph = torch.full(
        (batch_size, seq_len, seq_len), REL_DISTANT, device=device, dtype=torch.uint8
    )
    rel_graph.masked_fill_(p2f_p2f, REL_P2F_P2F_2HOP)
    rel_graph.masked_fill_(p2f_f2p, REL_P2F_F2P_2HOP)
    rel_graph.masked_fill_(f2p_p2f, REL_F2P_P2F_2HOP)
    rel_graph.masked_fill_(f2p_f2p, REL_F2P_F2P_2HOP)
    rel_graph.masked_fill_(p2f_adj, REL_P2F_1HOP)
    rel_graph.masked_fill_(f2p_adj, REL_F2P_1HOP)
    rel_graph.masked_fill_(same_node, REL_SAME_ROW)
    rel_graph.masked_fill_(eye, REL_SAME_CELL)
    del f2p_f2p, p2f_p2f, f2p_p2f, p2f_f2p

    same_col_flag = (same_col_table | eye).to(torch.uint8)
    rel_ids = rel_graph + NUM_BASE_REL * same_col_flag
    return rel_ids, valid_pair


class LateRowPooler(nn.Module):
    """Attention-weighted late row pooler preserving target-column cells for zero-shot ICL.

    After early cell-level blocks disentangle task-relevant columns, this layer pools each
    row's non-target-column cells into 1 `[ROW]` token (preserving its exact `node_idx`,
    FK links, and SO(4) rotation), while keeping all target-column cells unpooled.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Linear(d_model, 1, bias=False)

    def pool(
        self,
        x: torch.Tensor,
        *,
        node_idxs: torch.Tensor,
        f2p_nbr_idxs: torch.Tensor,
        table_name_idxs: torch.Tensor,
        col_name_idxs: torch.Tensor,
        is_padding: torch.Tensor,
        masks: torch.Tensor,
        is_targets: torch.Tensor | None,
        rore_mats: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compress (B, S, D) cells into (B, S_pool, D) row + target-column tokens.

        Returns:
            x_pool: (B, S_pool, D)
            node_pool: (B, S_pool)
            f2p_pool: (B, S_pool, MAX_F2P_NBRS)
            table_pool: (B, S_pool)
            col_pool: (B, S_pool)
            pad_pool: (B, S_pool) bool
            rore_pool: (B, S_pool, K, 4, 4) or None
            keep_src_idx: (B, S_pool) long — original token index for unpooled target-col slots
            keep_mask: (B, S_pool) bool — True on unpooled target-col slots (for unpool scatter)
        """
        batch_size, seq_len, d_model = x.shape
        num_slots = f2p_nbr_idxs.size(-1)
        device = x.device
        dtype = x.dtype

        valid = ~is_padding
        # Identify all target-column cells (focal masked cell + same-table/same-col peers)
        if is_targets is not None and (is_targets & valid).any():
            focal = is_targets & valid
            has_focal = focal.any(dim=1)
            tok_pos = torch.arange(seq_len, device=device)
            first_focal = torch.where(focal, tok_pos[None, :], seq_len).min(dim=1).values
            safe_focal = first_focal.clamp_max(seq_len - 1)
            b_idx = torch.arange(batch_size, device=device)
            focal_col = col_name_idxs[b_idx, safe_focal]
            focal_table = table_name_idxs[b_idx, safe_focal]
            is_target_col = (
                valid
                & has_focal[:, None]
                & (col_name_idxs == focal_col[:, None])
                & (table_name_idxs == focal_table[:, None])
            ) | (masks & valid)
        else:
            is_target_col = masks & valid

        poolable = valid & (~is_target_col) & (~masks)

        # Attention gate scores per cell (float32 for softmax stability)
        gate_logits = self.gate(x).squeeze(-1).float()  # (B, S)

        # Build compact per-sequence pooled tokens cleanly and deterministically
        # (canonical order by node_idx for permutation invariance).
        row_x_list = []
        row_meta_list = []
        keep_x_list = []
        keep_meta_list = []
        keep_idx_list = []
        max_len = 1

        for b in range(batch_size):
            p_mask = poolable[b]
            k_mask = is_target_col[b]

            # 1. Pool non-target-column cells grouped by unique node_idx (sorted -> perm-invariant)
            if p_mask.any():
                p_nids = node_idxs[b, p_mask]
                uniq_nids, inv = torch.unique(p_nids, sorted=True, return_inverse=True)
                num_rows = uniq_nids.numel()
                p_x = x[b, p_mask]  # (Np, D)
                p_logits = gate_logits[b, p_mask]  # (Np,)

                # Numerically stable segment softmax per row
                max_per_row = torch.full(
                    (num_rows,), float("-inf"), device=device, dtype=torch.float32
                )
                max_per_row.scatter_reduce_(0, inv, p_logits, reduce="amax", include_self=True)
                exp_w = torch.exp(p_logits - max_per_row[inv])
                sum_per_row = torch.zeros((num_rows,), device=device, dtype=torch.float32)
                sum_per_row.scatter_add_(0, inv, exp_w)
                alpha = (exp_w / sum_per_row[inv].clamp_min(1e-12)).to(dtype=dtype)

                pooled_x = torch.zeros((num_rows, d_model), device=device, dtype=dtype)
                pooled_x.scatter_add_(0, inv[:, None].expand(-1, d_model), p_x * alpha[:, None])

                # Canonical representative token index for each unique row (metadata & R(r) are identical across row)
                p_orig_idx = torch.nonzero(p_mask, as_tuple=False).squeeze(-1)
                rep_idx = torch.zeros((num_rows,), device=device, dtype=torch.long)
                rep_idx.scatter_reduce_(0, inv, p_orig_idx, reduce="amin", include_self=False)

                row_x_list.append(pooled_x)
                row_meta_list.append((uniq_nids, rep_idx))
            else:
                empty_i = torch.empty((0,), device=device, dtype=torch.long)
                row_x_list.append(torch.empty((0, d_model), device=device, dtype=dtype))
                row_meta_list.append((torch.empty((0,), device=device, dtype=node_idxs.dtype), empty_i))

            # 2. Keep target-column cells unpooled (sorted by node_idx for permutation invariance)
            k_orig_idx = torch.nonzero(k_mask, as_tuple=False).squeeze(-1)
            if k_orig_idx.numel() > 0:
                order = torch.argsort(node_idxs[b, k_orig_idx], stable=True)
                k_orig_idx = k_orig_idx[order]
            keep_x_list.append(x[b, k_orig_idx])
            keep_meta_list.append(k_orig_idx)
            keep_idx_list.append(k_orig_idx)

            cur_len = row_x_list[-1].size(0) + k_orig_idx.numel()
            if cur_len > max_len:
                max_len = cur_len

        s_pool = max_len
        x_pool = torch.zeros((batch_size, s_pool, d_model), device=device, dtype=dtype)
        node_pool = torch.full((batch_size, s_pool), -1, device=device, dtype=node_idxs.dtype)
        f2p_pool = torch.full(
            (batch_size, s_pool, num_slots), -1, device=device, dtype=f2p_nbr_idxs.dtype
        )
        table_pool = torch.zeros((batch_size, s_pool), device=device, dtype=table_name_idxs.dtype)
        col_pool = torch.full(
            (batch_size, s_pool), ROW_TOKEN_COL_IDX, device=device, dtype=col_name_idxs.dtype
        )
        pad_pool = torch.ones((batch_size, s_pool), device=device, dtype=torch.bool)
        keep_src_idx = torch.zeros((batch_size, s_pool), device=device, dtype=torch.long)
        keep_mask = torch.zeros((batch_size, s_pool), device=device, dtype=torch.bool)

        if rore_mats is not None:
            k_blocks = rore_mats.size(2)
            rore_pool = (
                torch.eye(4, device=device, dtype=rore_mats.dtype)
                .view(1, 1, 1, 4, 4)
                .expand(batch_size, s_pool, k_blocks, 4, 4)
                .clone()
            )
        else:
            rore_pool = None

        for b in range(batch_size):
            r_x = row_x_list[b]
            r_nids, r_rep = row_meta_list[b]
            nr = r_x.size(0)
            if nr > 0:
                x_pool[b, :nr] = r_x
                node_pool[b, :nr] = r_nids
                f2p_pool[b, :nr] = f2p_nbr_idxs[b, r_rep]
                table_pool[b, :nr] = table_name_idxs[b, r_rep]
                col_pool[b, :nr] = ROW_TOKEN_COL_IDX
                pad_pool[b, :nr] = False
                if rore_pool is not None:
                    rore_pool[b, :nr] = rore_mats[b, r_rep]

            k_x = keep_x_list[b]
            k_idx = keep_idx_list[b]
            nk = k_x.size(0)
            if nk > 0:
                x_pool[b, nr : nr + nk] = k_x
                node_pool[b, nr : nr + nk] = node_idxs[b, k_idx]
                f2p_pool[b, nr : nr + nk] = f2p_nbr_idxs[b, k_idx]
                table_pool[b, nr : nr + nk] = table_name_idxs[b, k_idx]
                col_pool[b, nr : nr + nk] = col_name_idxs[b, k_idx]
                pad_pool[b, nr : nr + nk] = False
                keep_src_idx[b, nr : nr + nk] = k_idx
                keep_mask[b, nr : nr + nk] = True
                if rore_pool is not None:
                    rore_pool[b, nr : nr + nk] = rore_mats[b, k_idx]

        # DDP safety: keep gate weight in autograd graph even if a batch has 0 poolable rows
        x_pool = x_pool + self.gate.weight.sum().to(dtype=dtype) * 0.0
        return (
            x_pool,
            node_pool,
            f2p_pool,
            table_pool,
            col_pool,
            pad_pool,
            rore_pool,
            keep_src_idx,
            keep_mask,
        )

    @staticmethod
    def unpool(
        x_cells: torch.Tensor,
        x_pool: torch.Tensor,
        keep_src_idx: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter deep-block unpooled target-column tokens back into (B, S, D)."""
        out = x_cells.clone()
        batch_size = x_cells.size(0)
        for b in range(batch_size):
            km = keep_mask[b]
            if km.any():
                out[b, keep_src_idx[b, km]] = x_pool[b, km]
        return out


def skew_symmetric_4x4(params: torch.Tensor) -> torch.Tensor:
    """Map (..., 6) unconstrained parameters to (..., 4, 4) skew-symmetric matrices in so(4)."""
    a = params.new_zeros((*params.shape[:-1], 4, 4))
    a[..., 0, 1] = params[..., 0]
    a[..., 0, 2] = params[..., 1]
    a[..., 0, 3] = params[..., 2]
    a[..., 1, 2] = params[..., 3]
    a[..., 1, 3] = params[..., 4]
    a[..., 2, 3] = params[..., 5]
    return a - a.transpose(-1, -2)


@torch.no_grad()
def extract_relational_structure(
    node_idxs: torch.Tensor,
    f2p_nbr_idxs: torch.Tensor,
    table_name_idxs: torch.Tensor,
    col_name_idxs: torch.Tensor,
    is_padding: torch.Tensor,
    is_targets: torch.Tensor | None = None,
    *,
    max_bfs_hops: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build canonical BFS spanning tree and 1/2-hop pairwise relation IDs from batch metadata.

    All outputs depend strictly on graph/table metadata (never cell values) and are
    invariant to arbitrary permutations of the token sequence.

    Returns:
        bfs_parent: (B, S) long — parent token index in the BFS tree (self for root/pad).
        bfs_edge_type: (B, S) long — 0=identity, 1..K=f2p(slot), (K+1)..2K=p2f(slot).
        bfs_depth: (B, S) long — shortest-path depth from focal row (-1 for pad/unreachable).
        rel_ids: (B, S, S) uint8 — pairwise relation index in [0, NUM_REL_TYPES).
        valid_pair: (B, S, S) bool — True for non-pad pairs plus diagonal self-attention.
    """
    batch_size, seq_len = node_idxs.shape
    num_slots = f2p_nbr_idxs.size(-1)
    device = node_idxs.device

    valid = ~is_padding
    pad = valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)
    valid_pair = pad | eye

    same_node = (node_idxs[:, :, None] == node_idxs[:, None, :]) & pad
    same_col_table = (
        (col_name_idxs[:, :, None] == col_name_idxs[:, None, :])
        & (table_name_idxs[:, :, None] == table_name_idxs[:, None, :])
        & pad
    )

    # 1-hop directed FK adjacency: f2p_slots[b, i, j, s] is True iff row i's FK slot s -> row j
    f2p_slots = (
        (node_idxs[:, None, :, None] == f2p_nbr_idxs[:, :, None, :])
        & (f2p_nbr_idxs[:, :, None, :] >= 0)
        & pad[:, :, :, None]
        & (~same_node[:, :, :, None])
    )
    # Deterministic lowest-slot selection on both CPU and CUDA
    slot_weights = torch.arange(num_slots, 0, -1, device=device, dtype=torch.int8)
    f2p_score, f2p_slot_idx = (f2p_slots.to(torch.int8) * slot_weights).max(dim=-1)
    f2p_adj = f2p_score > 0
    zero_u8 = torch.zeros_like(f2p_adj, dtype=torch.uint8)
    f2p_edge_code = torch.where(f2p_adj, f2p_slot_idx.to(torch.uint8) + 1, zero_u8)
    del f2p_slots, f2p_score, f2p_slot_idx

    p2f_adj = f2p_adj.transpose(1, 2)
    p2f_edge_code = torch.where(
        p2f_adj,
        f2p_edge_code.transpose(1, 2) + num_slots,
        zero_u8,
    )

    # 2-hop directed reachability via 3 batched matmuls (p2f->p2f is transpose of f2p->f2p)
    mm_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    af = f2p_adj.to(mm_dtype)
    ap = af.transpose(1, 2)
    f2p_f2p = torch.bmm(af, af) > 0
    p2f_p2f = f2p_f2p.transpose(1, 2)
    f2p_p2f = torch.bmm(af, ap) > 0
    p2f_f2p = torch.bmm(ap, af) > 0
    del af, ap

    # Assign pairwise graph relation IDs (highest-specificity relation wins)
    rel_graph = torch.full(
        (batch_size, seq_len, seq_len), REL_DISTANT, device=device, dtype=torch.uint8
    )
    rel_graph.masked_fill_(p2f_p2f, REL_P2F_P2F_2HOP)
    rel_graph.masked_fill_(p2f_f2p, REL_P2F_F2P_2HOP)
    rel_graph.masked_fill_(f2p_p2f, REL_F2P_P2F_2HOP)
    rel_graph.masked_fill_(f2p_f2p, REL_F2P_F2P_2HOP)
    rel_graph.masked_fill_(p2f_adj, REL_P2F_1HOP)
    rel_graph.masked_fill_(f2p_adj, REL_F2P_1HOP)
    rel_graph.masked_fill_(same_node, REL_SAME_ROW)
    rel_graph.masked_fill_(eye, REL_SAME_CELL)
    del f2p_f2p, p2f_p2f, f2p_p2f, p2f_f2p

    same_col_flag = (same_col_table | eye).to(torch.uint8)
    rel_ids = rel_graph + NUM_BASE_REL * same_col_flag

    # Canonical per-node rank (strictly invariant to token sequence permutation)
    sorted_nids, _ = node_idxs.sort(dim=1)
    rank_dtype = torch.int16 if seq_len < 32767 else torch.int32
    node_rank = torch.searchsorted(sorted_nids, node_idxs).to(rank_dtype)
    inf_rank = torch.tensor(seq_len, device=device, dtype=rank_dtype)

    # Root row = focal target row (or smallest valid node_idx if is_targets is absent)
    if is_targets is not None:
        target_valid = is_targets & valid
        has_target = target_valid.any(dim=1)
        target_rank = torch.where(target_valid, node_rank, inf_rank).min(dim=1).values
    else:
        has_target = torch.zeros(batch_size, device=device, dtype=torch.bool)
        target_rank = torch.full((batch_size,), seq_len, device=device, dtype=rank_dtype)

    fallback_rank = torch.where(valid, node_rank, inf_rank).min(dim=1).values
    root_rank = torch.where(has_target, target_rank, fallback_rank)
    visited = valid & (node_rank == root_rank[:, None])

    tok_idx = torch.arange(seq_len, device=device)
    batch_idx = torch.arange(batch_size, device=device)[:, None]
    bfs_parent = tok_idx.unsqueeze(0).expand(batch_size, seq_len).clone()
    bfs_edge_type = torch.zeros((batch_size, seq_len), device=device, dtype=torch.long)
    bfs_depth = torch.where(
        visited,
        torch.zeros((batch_size, seq_len), device=device, dtype=torch.long),
        torch.full((batch_size, seq_len), -1, device=device, dtype=torch.long),
    )

    for depth in range(1, max_bfs_hops + 1):
        unvisited = valid & (~visited)
        cand_f2p = visited[:, :, None] & unvisited[:, None, :] & f2p_adj
        cand_p2f = visited[:, :, None] & unvisited[:, None, :] & p2f_adj

        best_f2p_rank, best_f2p_src = torch.where(
            cand_f2p, node_rank[:, :, None], inf_rank
        ).min(dim=1)
        best_p2f_rank, best_p2f_src = torch.where(
            cand_p2f, node_rank[:, :, None], inf_rank
        ).min(dim=1)

        got_f2p = best_f2p_rank < inf_rank
        got_p2f = (~got_f2p) & (best_p2f_rank < inf_rank)
        newly_visited = got_f2p | got_p2f

        chosen_src = torch.where(got_f2p, best_f2p_src, best_p2f_src)
        f2p_code = f2p_edge_code[batch_idx, best_f2p_src, tok_idx].long()
        p2f_code = p2f_edge_code[batch_idx, best_p2f_src, tok_idx].long()
        chosen_edge = torch.where(got_f2p, f2p_code, p2f_code)

        bfs_parent = torch.where(newly_visited, chosen_src, bfs_parent)
        bfs_edge_type = torch.where(newly_visited, chosen_edge, bfs_edge_type)
        bfs_depth = torch.where(newly_visited, depth, bfs_depth)
        visited = visited | newly_visited

    return bfs_parent, bfs_edge_type, bfs_depth, rel_ids, valid_pair


class RotaryRelationalEmbedding(nn.Module):
    """Non-abelian SO(4) block-rotary embedding over directed FK BFS paths.

    Partitions each attention head's d_head into K = d_head // 4 independent SO(4) blocks.
    Each FK traversal step uses a non-commuting rotation matrix:
        O_{f2p, s} = exp(skew(a_f + a_slot[s])) in SO(4)
        O_{p2f, s} = exp(skew(a_p + a_slot[s])) in SO(4)

    Along the BFS spanning tree from the focal row r_0, node v with path s_1...s_L gets:
        R(v) = O_{s_1} @ O_{s_2} @ ... @ O_{s_L}

    Rotating queries and keys by R(u), R(v) gives:
        (R(u) q_u)^T (R(v) k_v) = q_u^T (R(u)^T R(v)) k_v
    which preserves exact non-commutative step order (e.g. f->p->f != f->f->p) and cancels
    any shared tree prefix at the lowest common ancestor for arbitrary node pairs (u, v).
    """

    def __init__(
        self,
        d_head: int,
        max_bfs_hops: int = 8,
        max_f2p_nbrs: int = MAX_F2P_NBRS,
    ):
        super().__init__()
        if d_head < 4:
            raise ValueError(f"SO(4) RoRE requires d_head >= 4, got {d_head}")
        self.d_head = d_head
        self.num_blocks = d_head // 4
        self.rot_dim = self.num_blocks * 4
        self.max_bfs_hops = max_bfs_hops
        self.num_jumps = max(1, math.ceil(math.log2(max_bfs_hops)))
        self.max_f2p_nbrs = max_f2p_nbrs

        # Multi-frequency geometric scales across the K SO(4) blocks
        if self.num_blocks == 1:
            scales = torch.tensor([0.7], dtype=torch.float32)
        else:
            scales = torch.logspace(
                math.log10(1.0), math.log10(0.08), self.num_blocks, dtype=torch.float32
            )

        # Initialize f2p and p2f generators in intersecting 2D planes so [A_f, A_p] != 0
        # 6 upper-triangular coordinates: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)
        f_dir = torch.tensor([1.0, 0.25, 0.0, 0.0, 0.0, 0.618], dtype=torch.float32)
        p_dir = torch.tensor([0.0, 0.0, -0.732, 1.0, 0.31, 0.0], dtype=torch.float32)
        f_dir = f_dir / f_dir.norm()
        p_dir = p_dir / p_dir.norm()

        self.a_f = nn.Parameter(scales[:, None] * f_dir[None, :])
        self.a_p = nn.Parameter(scales[:, None] * p_dir[None, :])
        self.a_slot = nn.Parameter(torch.zeros(max_f2p_nbrs, self.num_blocks, 6))

    def edge_generators(self) -> torch.Tensor:
        """Compute (1 + 2 * max_f2p_nbrs, K, 4, 4) SO(4) rotation table in float32."""
        a_f = self.a_f.float()
        a_p = self.a_p.float()
        a_slot = self.a_slot.float()

        eye = torch.eye(4, device=a_f.device, dtype=torch.float32).expand(
            1, self.num_blocks, 4, 4
        )
        o_f = torch.linalg.matrix_exp(skew_symmetric_4x4(a_f[None, :, :] + a_slot))
        o_p = torch.linalg.matrix_exp(skew_symmetric_4x4(a_p[None, :, :] + a_slot))
        return torch.cat((eye, o_f, o_p), dim=0)

    def forward(
        self,
        bfs_parent: torch.Tensor,
        bfs_edge_type: torch.Tensor,
        *,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compose path rotations R(v) = O_{s_1} ... O_{s_L} via O(log D) pointer jumping.

        Args:
            bfs_parent: (B, S) long parent indices in the BFS tree.
            bfs_edge_type: (B, S) long edge codes in [0, 2 * max_f2p_nbrs].
            out_dtype: target dtype for Q/K rotation (e.g. bfloat16 on CUDA, float32 on CPU).

        Returns:
            R: (B, S, K, 4, 4) orthogonal rotation matrices in out_dtype.
        """
        batch_size = bfs_parent.size(0)
        batch_idx = torch.arange(batch_size, device=bfs_parent.device)[:, None]

        # Compose in float32 to preserve exact orthogonality across hops
        o_table = self.edge_generators()
        cur_r = o_table[bfs_edge_type]  # (B, S, K, 4, 4)
        cur_parent = bfs_parent

        for _ in range(self.num_jumps):
            parent_r = cur_r[batch_idx, cur_parent]
            cur_r = torch.matmul(parent_r, cur_r)
            cur_parent = cur_parent[batch_idx, cur_parent]

        # Keep all generator parameters in the autograd graph for DDP even when
        # a batch omits some FK slots or traversal directions.
        cur_r = cur_r + o_table.sum() * 0.0
        return cur_r.to(dtype=out_dtype)


def apply_so4_rore(x: torch.Tensor, rore_mats: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal SO(4) rotations (B, S, K, 4, 4) to Q or K (B, H, S, D)."""
    batch_size, num_heads, seq_len, d_head = x.shape
    num_blocks = rore_mats.size(2)
    rot_dim = num_blocks * 4

    x_rot_in = x[..., :rot_dim].reshape(batch_size, num_heads, seq_len, num_blocks, 4, 1)
    x_rot = torch.matmul(rore_mats[:, None], x_rot_in).reshape(
        batch_size, num_heads, seq_len, rot_dim
    )
    if rot_dim == d_head:
        return x_rot
    return torch.cat((x_rot, x[..., rot_dim:]), dim=-1)
