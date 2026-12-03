"""Relational Transformer with Non-Abelian SO(4) Rotary Relational Embedding (RT-RoRE)."""

import torch
import torch.nn.functional as F
from einops import rearrange
from einops._torch_specific import allow_ops_in_compiled_graph
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .rore import (
    MAX_F2P_NBRS,
    NUM_REL_TYPES,
    LateRowPooler,
    RotaryRelationalEmbedding,
    apply_so4_rore,
    compute_rel_ids_and_valid,
    extract_relational_structure,
)

allow_ops_in_compiled_graph()
flex_attention = torch.compile(flex_attention)


def _make_rel_score_mod(rel_bias: torch.Tensor, rel_ids: torch.Tensor):
    """Single score_mod factory so flex_attention compiles one shared kernel across blocks."""

    def score_mod(score, b, h, q_idx, kv_idx):
        rel = rel_ids[b, q_idx, kv_idx].to(torch.int32)
        return score + rel_bias[h, rel]

    return score_mod


def _make_padding_block_mask(is_padding: torch.Tensor, batch_size: int, seq_len: int, device):
    """Build a flex_attention BlockMask that blocks padding while keeping diagonal self-links."""
    if torch.device(device).type == "cpu":
        return None

    def _mod(b, h, q_idx, kv_idx):
        return ((~is_padding[b, q_idx]) & (~is_padding[b, kv_idx])) | (q_idx == kv_idx)

    return create_block_mask(
        mask_mod=_mod,
        B=batch_size,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
        _compile=True,
    )


class UnifiedRoREAttention(nn.Module):
    """Unified relational attention combining optional SO(4) RoRE and pairwise relation biases."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        use_rel_bias: bool = True,
        num_rel_types: int = NUM_REL_TYPES,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.use_rel_bias = use_rel_bias
        self.q_norm = nn.RMSNorm(d_model // num_heads)
        self.k_norm = nn.RMSNorm(d_model // num_heads)

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.rel_bias = (
            nn.Parameter(torch.zeros(num_heads, num_rel_types)) if use_rel_bias else None
        )

    def forward(
        self,
        x: torch.Tensor,
        rore_mats: torch.Tensor | None,
        rel_ids: torch.Tensor | None,
        valid_pair: torch.Tensor,
        block_mask,
    ) -> torch.Tensor:
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        # Normalize before SO(4) rotation to preserve exact orthogonality (R_u^T R_v)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rore_mats is not None:
            q = apply_so4_rore(q, rore_mats)
            k = apply_so4_rore(k, rore_mats)

        if self.rel_bias is not None:
            rel_bias = self.rel_bias.to(dtype=q.dtype)
            if block_mask is None:
                attn_bias = rel_bias[:, rel_ids.long()].permute(1, 0, 2, 3)
                attn_bias = attn_bias.masked_fill(~valid_pair[:, None, :, :], float("-inf"))
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            else:
                score_mod = _make_rel_score_mod(rel_bias, rel_ids)
                out = flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask)
        else:
            if block_mask is None:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid_pair[:, None, :, :])
            else:
                out = flex_attention(q, k, v, block_mask=block_mask)

        out = rearrange(out, "b h s d -> b s (h d)")
        out = self.wo(out)
        if self.rel_bias is not None:
            # Keep every relation bias entry in the autograd graph for DDP safety
            out = out + self.rel_bias.sum().to(dtype=out.dtype) * 0.0
        return out


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RelationalBlock(nn.Module):
    """Single unified RoRE attention layer + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        *,
        use_rel_bias: bool = True,
        num_rel_types: int = NUM_REL_TYPES,
    ):
        super().__init__()
        self.norm_attn = nn.RMSNorm(d_model)
        self.attn = UnifiedRoREAttention(
            d_model, num_heads, use_rel_bias=use_rel_bias, num_rel_types=num_rel_types
        )
        self.norm_ffn = nn.RMSNorm(d_model)
        self.ffn = FFN(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        rore_mats: torch.Tensor | None,
        rel_ids: torch.Tensor | None,
        valid_pair: torch.Tensor,
        block_mask,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x), rore_mats, rel_ids, valid_pair, block_mask)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class RelationalTransformer(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        d_text: int,
        num_heads: int,
        d_ff: int,
        *,
        use_rore: bool = True,
        use_rel_bias: bool = True,
        row_pool: bool = False,
        pool_after: int = 2,
        max_bfs_hops: int = 8,
        max_f2p_nbrs: int = MAX_F2P_NBRS,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        if row_pool and not (1 <= pool_after < num_blocks):
            raise ValueError(
                f"When row_pool=True, pool_after ({pool_after}) must satisfy 1 <= pool_after < num_blocks ({num_blocks})"
            )

        self.enc_dict = nn.ModuleDict(
            {
                "number": nn.Linear(1, d_model, bias=True),
                "text": nn.Linear(d_text, d_model, bias=True),
                "datetime": nn.Linear(1, d_model, bias=True),
                "col_name": nn.Linear(d_text, d_model, bias=True),
                "boolean": nn.Linear(1, d_model, bias=True),
            }
        )
        self.dec_dict = nn.ModuleDict(
            {
                "number": nn.Linear(d_model, 1, bias=True),
                "text": nn.Linear(d_model, d_text, bias=True),
                "datetime": nn.Linear(d_model, 1, bias=True),
                "boolean": nn.Linear(d_model, 1, bias=True),
            }
        )
        self.norm_dict = nn.ModuleDict(
            {
                "number": nn.RMSNorm(d_model),
                "text": nn.RMSNorm(d_model),
                "datetime": nn.RMSNorm(d_model),
                "col_name": nn.RMSNorm(d_model),
                "boolean": nn.RMSNorm(d_model),
            }
        )
        self.mask_embs = nn.ParameterDict(
            {
                t: nn.Parameter(torch.randn(d_model))
                for t in ["number", "text", "datetime", "boolean"]
            }
        )
        self.use_rore = use_rore
        self.use_rel_bias = use_rel_bias
        self.row_pool = row_pool
        self.pool_after = pool_after
        self.max_bfs_hops = max_bfs_hops

        self.rore = (
            RotaryRelationalEmbedding(
                d_head=d_model // num_heads,
                max_bfs_hops=max_bfs_hops,
                max_f2p_nbrs=max_f2p_nbrs,
            )
            if use_rore
            else None
        )
        self.row_pooler = LateRowPooler(d_model) if row_pool else None
        self.blocks = nn.ModuleList(
            [
                RelationalBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    use_rel_bias=use_rel_bias,
                    num_rel_types=NUM_REL_TYPES,
                )
                for _ in range(num_blocks)
            ]
        )
        self.norm_out = nn.RMSNorm(d_model)
        self.d_model = d_model

    def forward(self, batch: dict[str, torch.Tensor]):
        node_idxs = batch["node_idxs"]
        f2p_nbr_idxs = batch["f2p_nbr_idxs"]
        col_name_idxs = batch["col_name_idxs"]
        table_name_idxs = batch["table_name_idxs"]
        is_padding = batch["is_padding"]
        is_targets = batch.get("is_targets")
        batch_size, seq_len = node_idxs.shape
        device = node_idxs.device

        bfs_parent, bfs_edge_type, _bfs_depth, rel_ids, valid_pair = (
            extract_relational_structure(
                node_idxs=node_idxs,
                f2p_nbr_idxs=f2p_nbr_idxs,
                table_name_idxs=table_name_idxs,
                col_name_idxs=col_name_idxs,
                is_padding=is_padding,
                is_targets=is_targets,
                max_bfs_hops=self.max_bfs_hops,
            )
        )
        block_mask = _make_padding_block_mask(is_padding, batch_size, seq_len, device)

        x = 0
        x = x + (
            self.norm_dict["col_name"](
                self.enc_dict["col_name"](batch["col_name_values"])
            )
            * (~is_padding)[..., None]
        )

        for i, t in enumerate(["number", "text", "datetime", "boolean"]):
            x = x + (
                self.norm_dict[t](self.enc_dict[t](batch[t + "_values"]))
                * ((batch["sem_types"] == i) & ~batch["masks"] & ~is_padding)[..., None]
            )
            x = x + (
                self.mask_embs[t]
                * ((batch["sem_types"] == i) & batch["masks"] & ~is_padding)[..., None]
            )

        rore_mats = (
            self.rore(bfs_parent, bfs_edge_type, out_dtype=x.dtype)
            if self.rore is not None
            else None
        )
        rel_ids_in = rel_ids if self.use_rel_bias else None

        if self.row_pooler is None:
            for block in self.blocks:
                x = block(x, rore_mats, rel_ids_in, valid_pair, block_mask)
        else:
            # Stage 1: Early cell-level blocks for zero-shot column disentanglement
            for block in self.blocks[: self.pool_after]:
                x = block(x, rore_mats, rel_ids_in, valid_pair, block_mask)

            x_cells = x * (~is_padding)[..., None]
            (
                x_pool,
                node_pool,
                f2p_pool,
                table_pool,
                col_pool,
                pad_pool,
                rore_pool,
                keep_src_idx,
                keep_mask,
            ) = self.row_pooler.pool(
                x_cells,
                node_idxs=node_idxs,
                f2p_nbr_idxs=f2p_nbr_idxs,
                table_name_idxs=table_name_idxs,
                col_name_idxs=col_name_idxs,
                is_padding=is_padding,
                masks=batch["masks"].bool(),
                is_targets=is_targets,
                rore_mats=rore_mats,
            )

            rel_ids_pool, valid_pair_pool = compute_rel_ids_and_valid(
                node_idxs=node_pool,
                f2p_nbr_idxs=f2p_pool,
                table_name_idxs=table_pool,
                col_name_idxs=col_pool,
                is_padding=pad_pool,
            )
            block_mask_pool = _make_padding_block_mask(
                pad_pool, batch_size, x_pool.size(1), device
            )
            rel_ids_pool_in = rel_ids_pool if self.use_rel_bias else None

            # Stage 2: Deep row-level blocks over compressed [ROW] + target-column tokens
            for block in self.blocks[self.pool_after :]:
                x_pool = block(
                    x_pool, rore_pool, rel_ids_pool_in, valid_pair_pool, block_mask_pool
                )

            x = self.row_pooler.unpool(x_cells, x_pool, keep_src_idx, keep_mask)

        x = self.norm_out(x) * (~is_padding)[..., None]

        loss_per_seq = x.new_zeros(x.size(0))
        yhat_out = {"number": None, "text": None, "datetime": None, "boolean": None}

        sem_types = batch["sem_types"]  # (B, S) ints 0..3
        masks = batch["masks"].bool()  # (B, S) where to train

        for i, t in enumerate(["number", "text", "datetime", "boolean"]):
            yhat = self.dec_dict[t](x)  # (B, S, D_t)
            y = batch[f"{t}_values"]  # (B, S, D_y)
            sem_type_mask = (sem_types == i) & masks  # (B, S) mask for this type

            if not sem_type_mask.any():
                if t in yhat_out:
                    # still touch the param to avoid unused param error
                    loss_per_seq = loss_per_seq + (yhat.sum() * 0.0)
                    yhat_out[t] = yhat
                continue

            if t in ("number", "datetime"):
                loss_t = F.huber_loss(yhat, y, reduction="none").mean(-1)
            elif t == "boolean":
                loss_t = F.binary_cross_entropy_with_logits(
                    yhat, (y > 0).float(), reduction="none"
                ).mean(-1)
            elif t == "text":
                raise ValueError("masking text not supported")

            loss_per_seq = loss_per_seq + (loss_t * sem_type_mask).sum(dim=1)

            if t in yhat_out:
                yhat_out[t] = yhat

        # Native samplers pad the last batch with empty contexts.
        masks_per_seq = masks.sum(dim=1)
        nonempty = masks_per_seq > 0
        loss_out = (
            loss_per_seq / masks_per_seq.clamp_min(1).float()
        ).sum() / nonempty.sum().clamp_min(1)

        return loss_out, yhat_out
