# -*- coding: utf-8 -*-
"""评估指标单元测试。"""

import pytest
from src.evaluator import recall_at_k, mrr, ndcg_at_k


class TestRecallAtK:
    def test_perfect_recall(self):
        assert recall_at_k(["a", "b", "c"], ["a", "b", "c"], k=5) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "b", "c", "d", "e"], ["a", "c", "x"], k=3) == 2 / 3

    def test_no_hits(self):
        assert recall_at_k(["x", "y", "z"], ["a", "b"], k=3) == 0.0

    def test_empty_relevant(self):
        assert recall_at_k(["a", "b"], [], k=5) == 0.0

    def test_truncation(self):
        # 只截取前 k 个结果
        assert recall_at_k(["x", "a", "b"], ["a", "b"], k=1) == 0.0
        assert recall_at_k(["a", "x", "b"], ["a", "b"], k=1) == 0.5


class TestMRR:
    def test_first_position(self):
        assert mrr(["a", "b", "c"], ["a"]) == 1.0

    def test_second_position(self):
        assert mrr(["x", "a", "b"], ["a"]) == 0.5

    def test_no_hit(self):
        assert mrr(["x", "y", "z"], ["a"]) == 0.0

    def test_empty_relevant(self):
        assert mrr(["a", "b"], []) == 0.0

    def test_multiple_relevant(self):
        # 取第一个匹配
        assert mrr(["x", "a", "b"], ["a", "b"]) == 0.5


class TestNDCG:
    def test_perfect_ranking(self):
        rel_map = {"a": 3, "b": 2, "c": 1}
        assert ndcg_at_k(["a", "b", "c"], rel_map, k=3) == pytest.approx(1.0, abs=0.01)

    def test_worse_ranking(self):
        rel_map = {"a": 3, "b": 2, "c": 1}
        # 把最相关的放最后
        ndcg_bad = ndcg_at_k(["c", "b", "a"], rel_map, k=3)
        assert ndcg_bad < 0.9

    def test_no_relevant(self):
        assert ndcg_at_k(["x", "y"], {}, k=5) == 0.0

    def test_truncation(self):
        rel_map = {"a": 3, "b": 2}
        ndcg_top1 = ndcg_at_k(["a", "b"], rel_map, k=1)
        assert ndcg_top1 > 0.0
