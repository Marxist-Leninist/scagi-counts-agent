#!/usr/bin/env python3
"""Author and SHA-256 freeze brand-new held-out Hard Blind Coding Panel (Panel D).

Executed ONCE BEFORE running any v1.2 model. Strictly ZERO overlap with:
  - Panel A (locate_sorted, count_lis, train_tiny)
  - Panel B (6 vector tasks + fit_byte_lm)
  - Panel C (min_edit_distance, shortest_path_dag, eval_rpn_expr, max_rect_histogram, merge_k_sorted, train_char_gru)
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import heapq
import json
from pathlib import Path


def _ref_lps(s: str) -> int:
    n = len(s)
    if n == 0:
        return 0
    dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            if s[i] == s[j]:
                dp[i][j] = dp[i + 1][j - 1] + 2
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j - 1])
    return dp[0][n - 1]


def _ref_coin_change(coins: list, amount: int) -> int:
    INF = amount + 1
    dp = [INF] * (amount + 1)
    dp[0] = 0
    for c in coins:
        if c <= 0:
            continue
        for a in range(c, amount + 1):
            if dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return -1 if dp[amount] > amount else dp[amount]


def _ref_lex_topo(n: int, edges: list) -> list:
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    h = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(h)
    out = []
    while h:
        u = heapq.heappop(h)
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(h, v)
    return out if len(out) == n else []


def _ref_sliding_max(nums: list, k: int) -> list:
    if not nums or k <= 0 or k > len(nums):
        return []
    dq = collections.deque()
    out = []
    for i, x in enumerate(nums):
        while dq and nums[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out


def _ref_weighted_intervals(intervals: list) -> int:
    if not intervals:
        return 0
    arr = sorted(intervals, key=lambda x: (x[1], x[0]))
    ends = [x[1] for x in arr]
    n = len(arr)
    dp = [0] * (n + 1)
    for i in range(1, n + 1):
        s, e, w = arr[i - 1]
        p = bisect.bisect_right(ends, s, 0, i - 1)
        dp[i] = max(dp[i - 1], dp[p] + w)
    return dp[n]


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    lps_inputs = [
        [""],
        ["a"],
        ["aa"],
        ["ab"],
        ["bbbab"],
        ["cbbd"],
        ["character"],
        ["racecar"],
        ["abacdfgdcaba"],
        ["xyzzyxabcdcba"],
    ]
    coin_inputs = [
        [[1, 2, 5], 11],
        [[2], 3],
        [[1], 0],
        [[1, 3, 4], 6],
        [[2, 5, 10, 1], 27],
        [[186, 419, 83, 408], 6249],
        [[3, 7, 405, 436], 8839],
        [[5, 10], 12],
        [[1, 5, 10, 25], 63],
        [[7, 11], 0],
    ]
    topo_inputs = [
        [0, []],
        [1, []],
        [4, [[1, 0], [2, 0], [3, 1], [3, 2]]],
        [4, [[0, 1], [1, 2], [2, 0]]],
        [5, [[4, 0], [4, 1], [3, 1], [2, 3], [5 - 1, 2]]],
        [6, [[5, 2], [5, 0], [4, 0], [4, 1], [2, 3], [3, 1]]],
        [4, []],
        [3, [[0, 1], [0, 1], [1, 2]]],
        [5, [[0, 2], [1, 2], [2, 3], [3, 4], [4, 2]]],
        [6, [[2, 0], [3, 0], [4, 1], [5, 1], [0, 1]]],
    ]
    smax_inputs = [
        [[], 3],
        [[1, 3, -1, -3, 5, 3, 6, 7], 3],
        [[1], 1],
        [[9, 8, 7, 6, 5], 2],
        [[1, 2, 3, 4, 5], 5],
        [[-7, -8, 7, 5, 7, 1, 6, 0], 4],
        [[4, 4, 4, 4], 2],
        [[1, 2, 3], 5],
        [[10, -10, 10, -10, 10], 2],
        [[i % 7 - 3 for i in range(40)], 6],
    ]
    wint_inputs = [
        [[]],
        [[[1, 3, 50], [2, 4, 10], [3, 5, 40], [3, 6, 70]]],
        [[[1, 2, 5], [2, 3, 5], [3, 4, 5]]],
        [[[1, 10, 100], [2, 3, 20], [4, 5, 20], [6, 7, 20]]],
        [[[1, 4, 3], [2, 6, 5], [4, 7, 2], [6, 8, 6], [5, 9, 4], [7, 10, 8]]],
        [[[0, 5, 10], [0, 5, 25], [0, 5, 15]]],
        [[[5, 8, 11], [1, 3, 5], [6, 7, 4], [3, 5, 6], [7, 9, 2]]],
        [[[1, 2, 100]]],
        [[[1, 3, 20], [2, 5, 20], [3, 10, 100], [4, 6, 70], [6, 9, 60]]],
        [[[i, i + 2, (i * 7 + 3) % 19 + 1] for i in range(15)]],
    ]

    panel = {
        "schema": "scagi.counts_agent.hard_blind_panel_d.v1",
        "scope": "Brand-new hard held-out blind coding panel (Panel D) authored and SHA-256 frozen BEFORE running any v1.2 model. Zero overlap with Panels A/B/C, zero public examples, zero hidden test leakage.",
        "cases": [
            {
                "id": "hard-lps",
                "prompt": "Write a Python function longest_palindromic_subseq(s) that returns the length of the longest palindromic subsequence (not necessarily contiguous) of string s. Must return 0 for empty strings and run in O(n^2) dynamic programming time.",
                "required_function": "longest_palindromic_subseq",
                "tests": [[args, _ref_lps(*args)] for args in lps_inputs],
            },
            {
                "id": "hard-coin-change",
                "prompt": "Write a Python function min_coin_change(coins, amount) that returns the fewest number of coins from positive integer list coins needed to sum exactly to non-negative integer amount (unlimited supply of each coin). Return 0 if amount == 0, and return -1 if amount cannot be made.",
                "required_function": "min_coin_change",
                "tests": [[args, _ref_coin_change(*args)] for args in coin_inputs],
            },
            {
                "id": "hard-lex-topo",
                "prompt": "Write a Python function lex_topological_sort(n, edges) that returns the lexicographically smallest topological ordering of a directed graph with vertices 0..n-1 and directed edges list of (u, v) pairs (meaning u must appear before v). Return [] if the graph contains a cycle. Must handle n == 0 (returning []) and parallel duplicate edges.",
                "required_function": "lex_topological_sort",
                "tests": [[args, _ref_lex_topo(*args)] for args in topo_inputs],
            },
            {
                "id": "hard-sliding-max",
                "prompt": "Write a Python function sliding_window_max(nums, k) that returns a list of the maximum value in every contiguous sliding window of length k over integer list nums, in O(n) time using a monotonic deque. Return [] if nums is empty, k <= 0, or k > len(nums).",
                "required_function": "sliding_window_max",
                "tests": [[args, _ref_sliding_max(*args)] for args in smax_inputs],
            },
            {
                "id": "hard-weighted-intervals",
                "prompt": "Write a Python function max_weighted_intervals(intervals) where intervals is a list of (start, end, weight) integer triples with start < end and weight >= 0. Two intervals [s1, e1] and [s2, e2] are non-overlapping if e1 <= s2 or e2 <= s1 (touching endpoints are allowed). Return the maximum total weight of a non-overlapping subset in O(n log n) time (return 0 for empty list).",
                "required_function": "max_weighted_intervals",
                "tests": [[args, _ref_weighted_intervals(*args)] for args in wint_inputs],
            },
            {
                "id": "hard-resconv-lm-trainer",
                "prompt": "Write a complete Python function train_residual_conv_lm(text, steps, checkpoint_path) using PyTorch to train a small causal byte-level 1D Residual ConvNet language model on the supplied UTF-8 text. Include byte tokenization (0..255), an nn.Embedding layer, at least 2 strictly causal left-padded nn.Conv1d residual blocks (so position t depends ONLY on positions <= t with zero future-byte leakage), a linear output head, next-byte cross-entropy loss, actual backpropagation and AdamW optimizer, save a portable state_dict dictionary (model_state_dict and optimizer_state_dict) at checkpoint_path loadable with weights_only=True, and return (initial_val_loss, final_val_loss) as a 2-tuple of Python floats computed on a held-out validation slice of text.",
                "required_function": "train_residual_conv_lm",
                "trainer_kind": "resconv_lm",
                "structural_requirements": 11,
            },
        ],
    }

    out_path = out_dir / "panel-d-hard-blind.json"
    raw = json.dumps(panel, indent=2, sort_keys=True) + "\n"
    out_path.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"FROZEN_PANEL_D {out_path} bytes={len(raw)} sha256={sha}")
    print(f"  pure_cases=5 total_pure_tests={sum(len(c['tests']) for c in panel['cases'] if 'tests' in c)} trainer_cases=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
