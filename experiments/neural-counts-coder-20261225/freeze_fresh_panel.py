#!/usr/bin/env python3
"""Author and SHA-256 freeze the brand-new held-out Fresh Blind Coding Panel (Panel C).

Executed ONCE before running any neural model. Zero overlap with prior panels:
  - blind-coding-20261225/frozen-panel.json (locate_sorted, count_lis, train_tiny)
  - compositional-coding-20261225/FROZEN.json (6 vector tasks + fit_byte_lm)
"""
from __future__ import annotations

import hashlib
import heapq
import json
from pathlib import Path


def _ref_edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[n]


def _ref_dag_sp(n: int, edges: list, src: int, dst: int):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v, w in edges:
        adj[u].append((v, w))
        indeg[v] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    order = []
    while q:
        u = q.pop()
        order.append(u)
        for v, _ in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    INF = 10**18
    dist = [INF] * n
    dist[src] = 0
    for u in order:
        if dist[u] == INF:
            continue
        for v, w in adj[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    return None if dist[dst] == INF else dist[dst]


def _ref_rpn(tokens: list) -> int:
    st = []
    for tok in tokens:
        if tok in ("+", "-", "*", "/"):
            b = st.pop()
            a = st.pop()
            if tok == "+":
                st.append(a + b)
            elif tok == "-":
                st.append(a - b)
            elif tok == "*":
                st.append(a * b)
            else:
                st.append(int(a / b))
        else:
            st.append(int(tok))
    return st[0]


def _ref_hist(heights: list) -> int:
    st = []
    best = 0
    for i, h in enumerate(heights + [0]):
        start = i
        while st and st[-1][1] > h:
            idx, height = st.pop()
            best = max(best, height * (i - idx))
            start = idx
        st.append((start, h))
    return best


def _ref_merge_k(lists: list) -> list:
    out = []
    for x in heapq.merge(*lists):
        out.append(x)
    return out


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    edit_inputs = [
        ["", ""],
        ["", "abcdefg"],
        ["hello", ""],
        ["same", "same"],
        ["a", "b"],
        ["kitten", "sitting"],
        ["intention", "execution"],
        ["Abc", "abc"],
        ["algorithm", "logarithm"],
        ["abcdef", "fedcba"],
        ["aaaa", "aa"],
        ["sunday", "saturday"],
    ]
    dag_inputs = [
        [1, [], 0, 0],
        [3, [[0, 1, 5]], 0, 2],
        [4, [[0, 1, 2], [0, 2, 5], [1, 2, -4], [2, 3, 1]], 0, 3],
        [5, [[0, 1, 10], [0, 2, 3], [2, 1, 1], [1, 3, 2], [2, 3, 8], [3, 4, -5]], 0, 4],
        [4, [[0, 1, 4], [0, 1, 1], [1, 3, 2], [0, 2, 0], [2, 3, 5]], 0, 3],
        [4, [[1, 2, 3], [2, 3, 4]], 0, 3],
        [6, [[0, 1, -2], [1, 2, -3], [2, 5, 1], [0, 3, -1], [3, 4, -10], [4, 5, 4]], 0, 5],
        [3, [[0, 1, 0], [1, 2, 0]], 0, 2],
        [5, [[0, 2, 7], [2, 4, -7], [0, 1, 1], [1, 4, 1]], 0, 4],
        [4, [[0, 1, 3], [2, 3, -9]], 1, 0],
    ]
    rpn_inputs = [
        [["42"]],
        [["2", "1", "+", "3", "*"]],
        [["4", "13", "5", "/", "+"]],
        [["-7", "3", "/"]],
        [["7", "-3", "/"]],
        [["-7", "-3", "/"]],
        [["-6", "3", "/"]],
        [["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]],
        [["5", "1", "2", "+", "4", "*", "+", "3", "-"]],
        [["3", "4", "-", "2", "5", "-", "*"]],
    ]
    large_hist = [(i * 37) % 100 + 1 for i in range(1500)]
    hist_inputs = [
        [[]],
        [[0, 0, 0]],
        [[7]],
        [[2, 1, 5, 6, 2, 3]],
        [[2, 4]],
        [[1, 2, 3, 4, 5]],
        [[5, 4, 3, 2, 1]],
        [[6, 2, 5, 4, 5, 1, 6]],
        [[4, 4, 4, 4]],
        [[0, 9, 0, 9, 0]],
        [[2, 1, 2]],
        [large_hist],
    ]
    merge_inputs = [
        [[]],
        [[[], []]],
        [[[1, 4, 5], [1, 3, 4], [2, 6]]],
        [[[-10, -5, 0], [-7, 2, 9], [], [-5, -5, 3]]],
        [[[42]]],
        [[[1, 2, 3], [], [0], [1, 2, 3]]],
        [[[-3, -1], [-2, 0], [-4, 5], [-1, 1, 2]]],
        [[[i * 3 for i in range(10)], [i * 3 + 1 for i in range(10)], [i * 3 + 2 for i in range(10)]]],
        [[[5, 5, 5], [5, 5]]],
        [[[-100, 100], [-50, 0, 50], [-25, 25], [-75, 75], []]],
    ]

    panel = {
        "schema": "scagi.counts_agent.fresh_blind_panel.v1",
        "scope": "Brand-new unseen held-out blind coding panel authored and SHA-256 frozen BEFORE running any neural model. Zero tuning, zero public examples supplied, zero hidden test leakage.",
        "cases": [
            {
                "id": "fresh-edit-distance",
                "prompt": "Write a Python function min_edit_distance(a, b) that returns the minimum Levenshtein edit distance (single-character insertions, deletions, or substitutions, each costing 1) to transform string a into string b.",
                "required_function": "min_edit_distance",
                "tests": [[args, _ref_edit_distance(*args)] for args in edit_inputs],
            },
            {
                "id": "fresh-dag-shortest-path",
                "prompt": "Write a Python function shortest_path_dag(n, edges, src, dst) that computes the minimum total edge weight of a directed path from src to dst in a directed acyclic graph with vertices 0..n-1. edges is a list of (u, v, w) integer tuples where edge weights w may be negative, zero, or positive. Return None if dst is unreachable from src.",
                "required_function": "shortest_path_dag",
                "tests": [[args, _ref_dag_sp(*args)] for args in dag_inputs],
            },
            {
                "id": "fresh-eval-rpn",
                "prompt": "Write a Python function eval_rpn_expr(tokens) that evaluates a non-empty list of Reverse Polish Notation string tokens containing integer literals and binary operators '+', '-', '*', '/'. Integer division '/' must truncate toward zero (e.g., -7 / 3 == -2 and 7 / -3 == -2). Return the integer result.",
                "required_function": "eval_rpn_expr",
                "tests": [[args, _ref_rpn(*args)] for args in rpn_inputs],
            },
            {
                "id": "fresh-histogram-rect",
                "prompt": "Write a Python function max_rect_histogram(heights) that returns the area of the largest rectangle in a histogram represented by a list of non-negative integers (each bar has width 1). Must handle empty lists (returning 0) and run in O(n) time for large inputs.",
                "required_function": "max_rect_histogram",
                "tests": [[args, _ref_hist(*args)] for args in hist_inputs],
            },
            {
                "id": "fresh-merge-k-sorted",
                "prompt": "Write a Python function merge_k_sorted(lists) that merges a list of k ascending sorted integer lists into a single ascending sorted list without mutating the input lists. Handle empty outer lists, empty inner lists, negative numbers, and duplicates.",
                "required_function": "merge_k_sorted",
                "tests": [[args, _ref_merge_k(*args)] for args in merge_inputs],
            },
            {
                "id": "fresh-char-gru-trainer",
                "prompt": "Write a complete Python function train_char_gru(text, steps, checkpoint_path) using PyTorch to train a small causal byte-level GRU language model on the supplied UTF-8 text. Include byte tokenization (0..255), an nn.Embedding layer, a 2-layer causal nn.GRU (batch_first=True, bidirectional=False), a linear output head, next-byte cross-entropy loss, actual backpropagation and AdamW optimizer, save both model and optimizer state_dict at checkpoint_path, and return (initial_val_loss, final_val_loss) computed on a deterministic held-out split of text. Choose CUDA when available, otherwise CPU. No internet or external dataset.",
                "required_function": "train_char_gru",
                "trainer_kind": "gru",
                "static_requirements": [
                    "torch import",
                    "actual embedding",
                    "GRU module",
                    "linear head",
                    "cross-entropy",
                    "backward call",
                    "AdamW",
                    "optimizer step",
                    "checkpoint save",
                    "CPU/CUDA selection",
                    "held-out evaluation",
                ],
                "dynamic_requirements": [
                    "causality with altered future token",
                    "model weights change after optimizer steps",
                    "optimizer checkpoint state and reload",
                    "decreasing loss on deterministic held-out corpus",
                ],
            },
        ],
    }
    raw = json.dumps(panel, indent=2, sort_keys=True) + "\n"
    out_path = out_dir / "fresh-blind-panel.json"
    out_path.write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"Wrote {out_path} ({len(raw)} bytes) SHA256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
