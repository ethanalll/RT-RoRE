"""Unit tests for SO(4) Rotary Relational Embedding (RoRE) and RT-RoRE model."""

import subprocess
import sys
import unittest

import torch

from rt.experiment import DIMS, EXPECTED_PARAMS, build_model
from rt.model import RelationalTransformer
from rt.rore import (
    NUM_BASE_REL,
    REL_DISTANT,
    REL_F2P_1HOP,
    REL_F2P_F2P_2HOP,
    REL_F2P_P2F_2HOP,
    REL_P2F_1HOP,
    REL_P2F_F2P_2HOP,
    REL_P2F_P2F_2HOP,
    REL_SAME_CELL,
    REL_SAME_ROW,
    RotaryRelationalEmbedding,
    apply_so4_rore,
    extract_relational_structure,
)


def _make_batch(
    node_idxs,
    f2p_nbr_idxs,
    table_name_idxs,
    col_name_idxs,
    *,
    is_padding=None,
    is_targets=None,
    sem_types=None,
    seed=0,
    d_text=384,
):
    gen = torch.Generator().manual_seed(seed)
    node_idxs = torch.tensor(node_idxs, dtype=torch.int32)
    f2p_nbr_idxs = torch.tensor(f2p_nbr_idxs, dtype=torch.int32)
    table_name_idxs = torch.tensor(table_name_idxs, dtype=torch.int32)
    col_name_idxs = torch.tensor(col_name_idxs, dtype=torch.int32)
    bsz, seq = node_idxs.shape
    if is_padding is None:
        is_padding = node_idxs < 0
    else:
        is_padding = torch.tensor(is_padding, dtype=torch.bool)
    if is_targets is None:
        is_targets = torch.zeros((bsz, seq), dtype=torch.bool)
        is_targets[:, 0] = True
    else:
        is_targets = torch.tensor(is_targets, dtype=torch.bool)
    if sem_types is None:
        sem_types = torch.zeros((bsz, seq), dtype=torch.int32)
    else:
        sem_types = torch.tensor(sem_types, dtype=torch.int32)
    return {
        "node_idxs": node_idxs,
        "f2p_nbr_idxs": f2p_nbr_idxs,
        "table_name_idxs": table_name_idxs,
        "col_name_idxs": col_name_idxs,
        "is_padding": is_padding,
        "is_targets": is_targets,
        "masks": is_targets.clone(),
        "sem_types": sem_types,
        "col_name_values": torch.randn((bsz, seq, d_text), generator=gen),
        "number_values": torch.randn((bsz, seq, 1), generator=gen),
        "datetime_values": torch.randn((bsz, seq, 1), generator=gen),
        "boolean_values": (torch.randn((bsz, seq, 1), generator=gen) > 0).float(),
        "text_values": torch.randn((bsz, seq, d_text), generator=gen),
    }


def _pad5(*nbrs):
    return list(nbrs) + [-1] * (5 - len(nbrs))


class RoREMathTest(unittest.TestCase):
    def test_parameter_budget_matches_plurel_rt(self):
        model = build_model(torch.device("cpu"))
        total = sum(p.numel() for p in model.parameters())
        self.assertEqual(total, EXPECTED_PARAMS)
        # Within 0.01% of PluRel RT's 19,189,635 parameters
        self.assertLess(abs(total - 19_189_635) / 19_189_635, 1e-4)

    def test_so4_orthogonality_and_determinant(self):
        rore = RotaryRelationalEmbedding(d_head=32, max_bfs_hops=8)
        gens = rore.edge_generators()  # (11, 8, 4, 4)
        eye = torch.eye(4).expand_as(gens)
        torch.testing.assert_close(gens.transpose(-1, -2) @ gens, eye, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            torch.linalg.det(gens), torch.ones(gens.shape[:-2]), atol=1e-5, rtol=1e-5
        )

    def test_non_commutativity_and_path_order_distinction(self):
        # Construct a tree rooted at node 0 with explicit paths:
        #   0 --f--> 1 --p--> 2 --f--> 3   (path f->p->f)
        #   0 --f--> 1 --f--> 4 --p--> 5   (path f->f->p)
        #   0 --p--> 6 --f--> 7            (path p->f)
        # Recall: u --f--> v means u.f2p contains v; u --p--> v means v.f2p contains u.
        node_idxs = [[0, 1, 2, 3, 4, 5, 6, 7]]
        f2p = [
            [
                _pad5(1),     # 0 -> 1 (f)
                _pad5(4),     # 1 -> 4 (f)
                _pad5(1, 3),  # 2 -> 1 (gives 1->2 p), 2 -> 3 (f)
                _pad5(),      # 3
                _pad5(),      # 4
                _pad5(4),     # 5 -> 4 (gives 4->5 p)
                _pad5(0, 7),  # 6 -> 0 (gives 0->6 p), 6 -> 7 (f)
                _pad5(),      # 7
            ]
        ]
        batch = _make_batch(node_idxs, f2p, [[0] * 8], [[0] * 8])
        parent, edge_type, depth, _rel_ids, _valid = extract_relational_structure(
            batch["node_idxs"],
            batch["f2p_nbr_idxs"],
            batch["table_name_idxs"],
            batch["col_name_idxs"],
            batch["is_padding"],
            batch["is_targets"],
        )
        self.assertEqual(depth[0].tolist(), [0, 1, 2, 3, 2, 3, 1, 2])

        rore = RotaryRelationalEmbedding(d_head=32, max_bfs_hops=8)
        r = rore(parent, edge_type, out_dtype=torch.float32)[0]  # (8, 8, 4, 4)

        eye = torch.eye(4).expand(8, 4, 4)
        # Every node rotation is strictly in SO(4)
        torch.testing.assert_close(r.transpose(-1, -2) @ r, eye.unsqueeze(0).expand_as(r), atol=1e-5, rtol=1e-5)
        # Root is identity
        torch.testing.assert_close(r[0], eye, atol=1e-6, rtol=1e-6)
        # Sibling path f->p (node 2) must NOT collapse to identity!
        self.assertGreater((r[2] - eye).norm().item(), 0.5)
        # f->p (node 2) != p->f (node 7)
        self.assertGreater((r[2] - r[7]).norm().item(), 0.5)
        # f->p->f (node 3) != f->f->p (node 5)
        self.assertGreater((r[3] - r[5]).norm().item(), 0.5)

    def test_lca_relative_invariance_for_non_root_pairs(self):
        # Two branches with completely different prefixes from root 0:
        #   Branch A: 0 --f--> 1 --f--> 2 --p--> 3   (pair 1->3 has relative path f->p)
        #   Branch B: 0 --p--> 4 --p--> 5 --f--> 6 --p--> 7 (pair 5->7 has relative path f->p)
        node_idxs = [[0, 1, 2, 3, 4, 5, 6, 7]]
        f2p = [
            [
                _pad5(1),  # 0 -> 1 (f)
                _pad5(2),  # 1 -> 2 (f)
                _pad5(),   # 2
                _pad5(2),  # 3 -> 2 (2->3 p)
                _pad5(0),  # 4 -> 0 (0->4 p)
                _pad5(4, 6),  # 5 -> 4 (4->5 p), 5 -> 6 (f)
                _pad5(),   # 6
                _pad5(6),  # 7 -> 6 (6->7 p)
            ]
        ]
        batch = _make_batch(node_idxs, f2p, [[0] * 8], [[0] * 8])
        parent, edge_type, _depth, _rel_ids, _valid = extract_relational_structure(
            batch["node_idxs"],
            batch["f2p_nbr_idxs"],
            batch["table_name_idxs"],
            batch["col_name_idxs"],
            batch["is_padding"],
            batch["is_targets"],
        )
        rore = RotaryRelationalEmbedding(d_head=32, max_bfs_hops=8)
        r = rore(parent, edge_type, out_dtype=torch.float32)[0]

        # Relative transform R(u)^T @ R(v) must match identically for (1, 3) and (5, 7)
        rel_a = r[1].transpose(-1, -2) @ r[3]
        rel_b = r[5].transpose(-1, -2) @ r[7]
        torch.testing.assert_close(rel_a, rel_b, atol=1e-5, rtol=1e-5)

        # Verify actual Q/K inner product invariance via apply_so4_rore
        torch.manual_seed(7)
        q_vec = torch.randn(1, 2, 1, 32)
        k_vec = torch.randn(1, 2, 1, 32)
        q_all = q_vec.expand(1, 2, 8, 32).contiguous()
        k_all = k_vec.expand(1, 2, 8, 32).contiguous()
        q_rot = apply_so4_rore(q_all, r.unsqueeze(0))
        k_rot = apply_so4_rore(k_all, r.unsqueeze(0))
        dot_a = (q_rot[0, :, 1] * k_rot[0, :, 3]).sum(dim=-1)
        dot_b = (q_rot[0, :, 5] * k_rot[0, :, 7]).sum(dim=-1)
        torch.testing.assert_close(dot_a, dot_b, atol=1e-5, rtol=1e-5)

    def test_pairwise_relation_ids_1hop_2hop_and_same_col(self):
        # Schema:
        #   Row 10 (table 1): cols 10, 11  -> f2p to Row 20 (table 2)
        #   Row 11 (table 1): col  10      -> f2p to Row 20 (table 2) [sibling of Row 10, same col!]
        #   Row 20 (table 2): col  20      -> f2p to Row 30 (table 3)
        #   Row 30 (table 3): col  30      -> (2-hop f2p->f2p from Row 10)
        #   Row 21 (table 2): col  20      -> (2-hop p2f->f2p from Row 20 via Row 12)
        #   Row 12 (table 1): col  12      -> f2p to Row 20 and Row 21
        #   Row 40 (table 4): col  40      -> f2p to Row 10 (gives 2-hop p2f->p2f from Row 20 -> 10 -> 40)
        node_idxs = [[10, 10, 11, 20, 30, 12, 21, 40]]
        table_idxs = [[1, 1, 1, 2, 3, 1, 2, 4]]
        col_idxs = [[10, 11, 10, 20, 30, 12, 20, 40]]
        f2p = [
            [
                _pad5(20),      # tok 0: row 10 col 10
                _pad5(20),      # tok 1: row 10 col 11
                _pad5(20),      # tok 2: row 11 col 10
                _pad5(30),      # tok 3: row 20 col 20
                _pad5(),        # tok 4: row 30 col 30
                _pad5(20, 21),  # tok 5: row 12 col 12
                _pad5(),        # tok 6: row 21 col 20
                _pad5(10),      # tok 7: row 40 col 40
            ]
        ]
        batch = _make_batch(node_idxs, f2p, table_idxs, col_idxs)
        parent, edge_type, _depth, rel_ids, _valid = extract_relational_structure(
            batch["node_idxs"],
            batch["f2p_nbr_idxs"],
            batch["table_name_idxs"],
            batch["col_name_idxs"],
            batch["is_padding"],
            batch["is_targets"],
        )
        r = rel_ids[0]
        # Same cell (0,0) -> REL_SAME_CELL + NUM_BASE_REL
        self.assertEqual(r[0, 0].item(), REL_SAME_CELL + NUM_BASE_REL)
        # Same row, diff col (0,1) -> REL_SAME_ROW
        self.assertEqual(r[0, 1].item(), REL_SAME_ROW)
        # 1-hop f2p (row 10 -> row 20: tok 0 -> tok 3)
        self.assertEqual(r[0, 3].item(), REL_F2P_1HOP)
        # 1-hop p2f (row 20 -> row 10: tok 3 -> tok 0)
        self.assertEqual(r[3, 0].item(), REL_P2F_1HOP)
        # 2-hop f2p->f2p (row 10 -> 20 -> 30: tok 0 -> tok 4)
        self.assertEqual(r[0, 4].item(), REL_F2P_F2P_2HOP)
        # 2-hop p2f->p2f (row 20 -> 10 -> 40: tok 3 -> tok 7)
        self.assertEqual(r[3, 7].item(), REL_P2F_P2F_2HOP)
        # 2-hop f2p->p2f AND same_col_table (row 10 col 10 <-> row 11 col 10: tok 0 -> tok 2)
        self.assertEqual(r[0, 2].item(), REL_F2P_P2F_2HOP + NUM_BASE_REL)
        # 2-hop f2p->p2f diff col (row 10 col 11 <-> row 11 col 10: tok 1 -> tok 2)
        self.assertEqual(r[1, 2].item(), REL_F2P_P2F_2HOP)
        # 2-hop p2f->f2p AND same_col_table (row 20 col 20 -> row 12 -> row 21 col 20: tok 3 -> tok 6)
        self.assertEqual(r[3, 6].item(), REL_P2F_F2P_2HOP + NUM_BASE_REL)
        # Distant (row 40 -> row 30: 3 hops f->f->f: tok 7 -> tok 4)
        self.assertEqual(r[7, 4].item(), REL_DISTANT)

        # Same-row tokens (tok 0 and tok 1) must get identical SO(4) rotation
        rore = RotaryRelationalEmbedding(d_head=32)
        mats = rore(parent, edge_type, out_dtype=torch.float32)[0]
        torch.testing.assert_close(mats[0], mats[1], atol=0, rtol=0)


class RTRoREModelTest(unittest.TestCase):
    def test_token_permutation_invariance(self):
        torch.manual_seed(42)
        model = RelationalTransformer(
            num_blocks=2, d_model=32, d_text=384, num_heads=4, d_ff=64
        ).eval()
        # Non-trivial graph with padding at tail
        node_idxs = [[100, 100, 200, 300, 400, 500, -1, -1]]
        table_idxs = [[1, 1, 2, 3, 1, 2, 0, 0]]
        col_idxs = [[10, 11, 20, 30, 10, 20, 0, 0]]
        f2p = [
            [
                _pad5(200),
                _pad5(200),
                _pad5(300),
                _pad5(),
                _pad5(200, 500),
                _pad5(),
                _pad5(),
                _pad5(),
            ]
        ]
        batch = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=123)

        perm = torch.tensor([6, 4, 0, 7, 2, 5, 1, 3])
        perm_batch = {k: v[:, perm] for k, v in batch.items()}

        with torch.no_grad():
            loss_orig, out_orig = model(batch)
            loss_perm, out_perm = model(perm_batch)

        torch.testing.assert_close(loss_orig, loss_perm, atol=1e-5, rtol=1e-5)
        valid_orig = ~batch["is_padding"][0]
        # Unpermute out_perm and compare on all valid tokens
        inv_perm = torch.argsort(perm)
        torch.testing.assert_close(
            out_orig["number"][0, valid_orig],
            out_perm["number"][0, inv_perm][valid_orig],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_padding_isolation_and_ddp_gradient_coverage(self):
        torch.manual_seed(0)
        model = RelationalTransformer(
            num_blocks=2, d_model=16, d_text=384, num_heads=2, d_ff=32
        )
        # Seq 0 has 1-hop edge + padding; Seq 1 has only root node + heavy padding
        node_idxs = [
            [1, 1, 2, -1, -1, -1],
            [5, 5, -1, -1, -1, -1],
        ]
        table_idxs = [[1, 1, 2, 0, 0, 0], [1, 1, 0, 0, 0, 0]]
        col_idxs = [[1, 2, 3, 0, 0, 0], [1, 2, 0, 0, 0, 0]]
        f2p = [
            [_pad5(2), _pad5(2), _pad5(), _pad5(), _pad5(), _pad5()],
            [_pad5(), _pad5(), _pad5(), _pad5(), _pad5(), _pad5()],
        ]
        batch_a = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=5)
        batch_b = {k: v.clone() for k, v in batch_a.items()}
        # Corrupt values on padding slots; real outputs must not change by a single bit
        pad_mask = batch_b["is_padding"]
        batch_b["number_values"][pad_mask] = 9999.0
        batch_b["col_name_values"][pad_mask] = -123.0

        with torch.no_grad():
            loss_a_ng, out_a_ng = model(batch_a)
            loss_b_ng, out_b_ng = model(batch_b)
        torch.testing.assert_close(loss_a_ng, loss_b_ng, atol=0, rtol=0)
        torch.testing.assert_close(
            out_a_ng["number"][~pad_mask],
            out_b_ng["number"][~pad_mask],
            atol=0,
            rtol=0,
        )

        # Backward: every single parameter must get a finite, non-None gradient (DDP invariant)
        loss_a, _out_a = model(batch_a)
        loss_a.backward()
        self.assertTrue(torch.isfinite(loss_a).all())
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing grad for {name}")
            self.assertTrue(
                torch.isfinite(param.grad).all(), msg=f"Non-finite grad for {name}"
            )

    def test_non_multiple_of_4_d_head_and_bfloat16_dtype(self):
        # d_head = 6 (1 SO(4) block + 2 unrotated dims) in bfloat16
        torch.manual_seed(1)
        model = RelationalTransformer(
            num_blocks=1, d_model=12, d_text=384, num_heads=2, d_ff=24
        ).to(dtype=torch.bfloat16)
        batch = _make_batch(
            [[0, 1, 2, -1]],
            [[_pad5(1), _pad5(2), _pad5(), _pad5()]],
            [[0, 1, 2, 0]],
            [[0, 1, 2, 0]],
            seed=9,
        )
        batch = {
            k: v.to(dtype=torch.bfloat16) if v.is_floating_point() else v
            for k, v in batch.items()
        }
        loss, out = model(batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(out["number"].dtype, torch.bfloat16)

    def test_all_ablation_flag_combinations_forward_backward_ddp(self):
        # Test all 2x2x2 combinations of (use_rore, use_rel_bias, row_pool)
        node_idxs = [
            [10, 10, 10, 11, 11, 20, 20, 30, -1, -1],
            [50, 50, 60, 60, -1, -1, -1, -1, -1, -1],
        ]
        table_idxs = [
            [1, 1, 1, 1, 1, 2, 2, 3, 0, 0],
            [1, 1, 2, 2, 0, 0, 0, 0, 0, 0],
        ]
        col_idxs = [
            [1, 2, 3, 1, 2, 4, 5, 6, 0, 0],
            [1, 2, 4, 5, 0, 0, 0, 0, 0, 0],
        ]
        f2p = [
            [
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(30),
                _pad5(30),
                _pad5(),
                _pad5(),
                _pad5(),
            ],
            [
                _pad5(60),
                _pad5(60),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
            ],
        ]
        batch = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=17)

        for use_rore in (False, True):
            for use_rel_bias in (False, True):
                for row_pool in (False, True):
                    with self.subTest(
                        use_rore=use_rore, use_rel_bias=use_rel_bias, row_pool=row_pool
                    ):
                        torch.manual_seed(0)
                        model = RelationalTransformer(
                            num_blocks=3,
                            d_model=16,
                            d_text=384,
                            num_heads=2,
                            d_ff=32,
                            use_rore=use_rore,
                            use_rel_bias=use_rel_bias,
                            row_pool=row_pool,
                            pool_after=1,
                        )
                        loss, out = model(batch)
                        self.assertEqual(out["number"].shape, (2, 10, 1))
                        self.assertTrue(torch.isfinite(loss).all())
                        loss.backward()
                        for name, param in model.named_parameters():
                            self.assertIsNotNone(param.grad, msg=f"Missing grad for {name}")
                            self.assertTrue(
                                torch.isfinite(param.grad).all(),
                                msg=f"Non-finite grad for {name}",
                            )

    def test_row_pooling_permutation_invariance_and_padding_isolation(self):
        torch.manual_seed(11)
        model = RelationalTransformer(
            num_blocks=3,
            d_model=32,
            d_text=384,
            num_heads=4,
            d_ff=64,
            use_rore=True,
            use_rel_bias=True,
            row_pool=True,
            pool_after=1,
        ).eval()
        # 4 rows across 3 tables, 10 total cells (8 valid + 2 pad); row 10 & row 11 share target col 10
        node_idxs = [[10, 10, 10, 11, 11, 20, 20, 30, -1, -1]]
        table_idxs = [[1, 1, 1, 1, 1, 2, 2, 3, 0, 0]]
        col_idxs = [[10, 11, 12, 10, 11, 20, 21, 30, 0, 0]]
        f2p = [
            [
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(30),
                _pad5(30),
                _pad5(),
                _pad5(),
                _pad5(),
            ]
        ]
        batch = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=31)
        perm = torch.tensor([8, 4, 0, 9, 6, 1, 7, 3, 2, 5])
        perm_batch = {k: v[:, perm] for k, v in batch.items()}

        corrupted = {k: v.clone() for k, v in batch.items()}
        pad_mask = corrupted["is_padding"]
        corrupted["number_values"][pad_mask] = 7777.0
        corrupted["col_name_values"][pad_mask] = -55.0

        with torch.no_grad():
            loss_orig, out_orig = model(batch)
            loss_perm, out_perm = model(perm_batch)
            loss_corr, out_corr = model(corrupted)

        # Bit-exact padding isolation
        torch.testing.assert_close(loss_orig, loss_corr, atol=0, rtol=0)
        torch.testing.assert_close(
            out_orig["number"][~pad_mask], out_corr["number"][~pad_mask], atol=0, rtol=0
        )
        # Exact token permutation invariance on the focal target prediction & loss
        torch.testing.assert_close(loss_orig, loss_perm, atol=1e-5, rtol=1e-5)
        inv_perm = torch.argsort(perm)
        torch.testing.assert_close(
            out_orig["number"][batch["is_targets"]],
            out_perm["number"][0, inv_perm][batch["is_targets"][0]],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_cli_architecture_switches(self):
        for flags, expected_substr in (
            (["--rore", "1", "--rel-bias", "1", "--row-pool", "0"], "rore=1 rel_bias=1 row_pool=0"),
            (["--rore", "0", "--rel-bias", "1", "--row-pool", "0"], "rore=0 rel_bias=1 row_pool=0"),
            (["--rore", "1", "--rel-bias", "0", "--row-pool", "0"], "rore=1 rel_bias=0 row_pool=0"),
            (
                ["--rore", "1", "--rel-bias", "1", "--row-pool", "1", "--pool-after", "2"],
                "rore=1 rel_bias=1 row_pool=1 pool_after=2",
            ),
        ):
            out = subprocess.check_output(
                [sys.executable, "-m", "rt.experiment", "check-model", "--device", "cpu", *flags],
                text=True,
            )
            self.assertIn(expected_substr, out)

        # Invalid pool_after when row_pool=1 must fail CLI validation
        for bad_pool_after in ("0", "18"):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rt.experiment",
                    "check-model",
                    "--device",
                    "cpu",
                    "--row-pool",
                    "1",
                    "--pool-after",
                    bad_pool_after,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
