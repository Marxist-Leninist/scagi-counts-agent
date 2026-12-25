#!/usr/bin/env python3
"""ScAGI Counts-Agent (SGC-Agent) — Zero-Backprop Episodic AGI Counts Skill Memory (.sgca).

Combines:
  1. Sparse BM25 + Word/Bigram/Char-3gram FNV-1a-64 inverted skill index
  2. Cross-tool PPMI weighting (which tool/skill family co-occurs with which prompt cues)
  3. Compact 32-dim deterministic hashed semantic projection (int8 quantized, zero neural weights)
  4. Online zero-backprop learning (`record_verified_episode`): every newly solved &
     sandbox-verified task increments the skill counts table in <0.5 ms so future
     unseen variations of the same family retrieve faster and more accurately!
  5. Compact binary `.sgca` checkpoint format for GitHub, Hugging Face, and offline Browser JS.
"""
from __future__ import annotations

import json
import math
import re
import struct
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from sgca_policy import rattle_episode_score_py

STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or", "but",
    "is", "am", "are", "was", "were", "be", "been", "it", "this", "that", "with",
    "as", "please", "can", "you", "me", "my", "using", "use", "from", "into",
    "by", "all", "do", "make", "write", "run", "give", "show",
}

SYNONYM_MAP = {
    "py": "python", "python3": "python", "script": "python", "func": "function",
    "dir": "directory", "folder": "directory", "folders": "directory",
    "files": "file", "logs": "log", "lines": "line", "rows": "row",
    "cols": "column", "columns": "column", "col": "column",
    "avg": "mean", "average": "mean", "sum": "total", "sums": "total",
    "cnt": "count", "counts": "count", "freq": "frequency", "freqs": "frequency",
    "dedup": "unique", "deduplicate": "unique", "distinct": "unique",
    "regex": "pattern", "grep": "search", "find": "search", "match": "search",
    "sha256": "hash", "checksum": "hash", "digest": "hash",
    "b64": "base64", "encode": "base64", "decode": "base64",
    "fix": "debug", "repair": "debug", "bug": "debug", "buggy": "debug", "broken": "debug",
    "err": "error", "errors": "error", "traceback": "debug",
    "repo": "git", "commits": "git", "commit": "git", "branch": "git",
    "sort": "sorted", "order": "sorted", "rank": "sorted", "top": "topk",
}

SEM_DIM = 32


def fnv1a64(text: str) -> int:
    h = 14695981039346656037
    for b in text.encode("utf-8", "ignore"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def extract_features(text: str) -> Counter:
    raw = re.findall(r"[a-z0-9_]+", (text or "").lower())
    words = [SYNONYM_MAP.get(w, w) for w in raw][:96]
    content = [w for w in words if w not in STOPWORDS]
    feats: Counter = Counter()
    for w in words:
        feats[f"w:{w}"] += 1 if w in STOPWORDS else 3
        if w not in STOPWORDS and len(w) >= 4:
            for i in range(len(w) - 2):
                feats[f"c3:{w[i:i+3]}"] += 1
    for i in range(len(words) - 1):
        if words[i] in STOPWORDS and words[i + 1] in STOPWORDS:
            continue
        feats[f"b:{words[i]}_{words[i+1]}"] += 4
    for i in range(len(content) - 1):
        feats[f"cb:{content[i]}_{content[i+1]}"] += 3
    return feats


def project_sem32_int8(feats: Counter) -> List[int]:
    """Deterministic zero-matmul 32-dim signed random projection quantized to int8 [-127, 127]."""
    vec = [0.0] * SEM_DIM
    for k, w in feats.items():
        h = fnv1a64(k)
        # Signed sparse count-sketch into 2 coordinates per feature (zero learned weights!)
        d1 = h & 31
        s1 = 1.0 if ((h >> 5) & 1) else -1.0
        d2 = (h >> 8) & 31
        s2 = 1.0 if ((h >> 13) & 1) else -1.0
        wf = float(w)
        vec[d1] += s1 * wf
        vec[d2] += s2 * (0.7 * wf)
    norm = math.sqrt(sum(v * v for v in vec)) + 1e-9
    return [max(-127, min(127, int(round((v / norm) * 127.0)))) for v in vec]


def cos_int8_q8(a: List[int], b: List[int]) -> int:
    """Non-negative cosine similarity quantized to [0, 256] matching Rattle int8 dot scan."""
    dot = sum(x * y for x, y in zip(a, b))
    if dot <= 0:
        return 0
    na = math.sqrt(sum(x * x for x in a)) + 1e-9
    nb = math.sqrt(sum(y * y for y in b)) + 1e-9
    c = max(0.0, min(1.0, dot / (na * nb)))
    return int(round(c * 256.0))


@dataclass
class SkillEpisode:
    skill_id: str
    family: str          # cli_fs, cli_log, cli_csv, cli_json, cli_git, cli_util, py_synth, py_debug, safety
    prompt_exemplar: str
    strategy_tag: str
    verified_count: int = 1
    avg_steps: float = 1.0
    sem32: Optional[List[int]] = None


class SgcaCountsMemory:
    """Zero-backprop online-updating AGI Counts Skill Memory for Open-Ended Agentic Tasks."""

    def __init__(self) -> None:
        self.episodes: List[SkillEpisode] = []
        self.doc_feats: List[Counter] = []
        self.doc_lens: List[int] = []
        self.df: Counter = Counter()
        self.family_feat_counts: Dict[str, Counter] = defaultdict(Counter)
        self.family_totals: Counter = Counter()
        self.total_feat_occ: int = 0
        self.online_updates: int = 0

    def add_episode(
        self,
        skill_id: str,
        family: str,
        prompt_exemplar: str,
        strategy_tag: str,
        verified_count: int = 1,
        avg_steps: float = 1.0,
        is_online: bool = False,
    ) -> int:
        # Merge if identical skill_id already exists (pure count increment!)
        for idx, ep in enumerate(self.episodes):
            if ep.skill_id == skill_id and ep.strategy_tag == strategy_tag:
                ep.verified_count = min(255, ep.verified_count + verified_count)
                ep.avg_steps = 0.5 * (ep.avg_steps + avg_steps)
                if is_online:
                    self.online_updates += 1
                return idx

        feats = extract_features(prompt_exemplar)
        sem = project_sem32_int8(feats)
        ep = SkillEpisode(
            skill_id=skill_id,
            family=family,
            prompt_exemplar=prompt_exemplar,
            strategy_tag=strategy_tag,
            verified_count=min(255, max(1, verified_count)),
            avg_steps=avg_steps,
            sem32=sem,
        )
        idx = len(self.episodes)
        self.episodes.append(ep)
        self.doc_feats.append(feats)
        dl = sum(feats.values()) or 1
        self.doc_lens.append(dl)
        for k, v in feats.items():
            self.df[k] += 1
            self.family_feat_counts[family][k] += v
            self.family_totals[family] += v
            self.total_feat_occ += v
        if is_online:
            self.online_updates += 1
        return idx

    def query(self, prompt: str, top_k: int = 5) -> List[Dict[str, object]]:
        if not self.episodes:
            return []
        q_feats = extract_features(prompt)
        q_sem = project_sem32_int8(q_feats)
        N = len(self.episodes)
        avg_dl = sum(self.doc_lens) / max(1, N)
        k1, b = 1.2, 0.75

        scored = []
        for idx, ep in enumerate(self.episodes):
            df_doc = self.doc_feats[idx]
            dl = self.doc_lens[idx]
            bm25 = 0.0
            for k, qw in q_feats.items():
                tf = df_doc.get(k, 0)
                if tf > 0:
                    df_k = self.df[k]
                    idf = math.log(1.0 + (N - df_k + 0.5) / (df_k + 0.5))
                    bm25 += min(qw, 4) * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl))
            bm25_q8 = min(4096, int(round(bm25 * 32.0)))
            cos_q8 = cos_int8_q8(q_sem, ep.sem32 or [0] * SEM_DIM)
            # Cross-family PPMI boost
            fam_tot = self.family_totals.get(ep.family, 1)
            ppmi_acc = 0.0
            for k in q_feats:
                c_kf = self.family_feat_counts[ep.family].get(k, 0)
                if c_kf > 0:
                    p_kf = c_kf / max(1, self.total_feat_occ)
                    p_k = self.df[k] / max(1, N * 8)
                    p_f = fam_tot / max(1, self.total_feat_occ)
                    pmi = math.log(max(1e-6, p_kf / max(1e-9, p_k * p_f)))
                    if pmi > 0:
                        ppmi_acc += pmi
            rattle_score = rattle_episode_score_py(bm25_q8, cos_q8, ep.verified_count)
            total_score = rattle_score + int(round(min(800.0, ppmi_acc * 45.0)))
            scored.append({
                "idx": idx,
                "skill_id": ep.skill_id,
                "family": ep.family,
                "strategy_tag": ep.strategy_tag,
                "verified_count": ep.verified_count,
                "bm25_q8": bm25_q8,
                "svd32_cos_q8": cos_q8,
                "rattle_score": rattle_score,
                "total_score": total_score,
                "exemplar": ep.prompt_exemplar[:100],
            })
        scored.sort(key=lambda r: (-r["total_score"], -r["rattle_score"], r["idx"]))
        return scored[:top_k]

    def save_sgca(self, path: str) -> Dict[str, object]:
        """Serialize compact binary .sgca checkpoint (magic SGCA + zlib-compressed index)."""
        payload = {
            "version": 1,
            "sem_dim": SEM_DIM,
            "online_updates": self.online_updates,
            "episodes": [asdict(ep) for ep in self.episodes],
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        comp = zlib.compress(raw, level=9)
        header = struct.pack("<4sHHIII", b"SGCA", 1, SEM_DIM, len(self.episodes), len(raw), len(comp))
        blob = header + comp
        with open(path, "wb") as f:
            f.write(blob)
        return {"bytes": len(blob), "episodes": len(self.episodes), "uncompressed_bytes": len(raw)}

    @classmethod
    def load_sgca(cls, path: str) -> "SgcaCountsMemory":
        blob = open(path, "rb").read()
        magic, ver, sem_dim, n_ep, raw_len, comp_len = struct.unpack("<4sHHIII", blob[:20])
        assert magic == b"SGCA" and ver == 1 and sem_dim == SEM_DIM
        raw = zlib.decompress(blob[20:20 + comp_len])
        assert len(raw) == raw_len
        data = json.loads(raw.decode("utf-8"))
        mem = cls()
        for ep in data["episodes"]:
            mem.add_episode(
                skill_id=ep["skill_id"],
                family=ep["family"],
                prompt_exemplar=ep["prompt_exemplar"],
                strategy_tag=ep["strategy_tag"],
                verified_count=ep.get("verified_count", 1),
                avg_steps=ep.get("avg_steps", 1.0),
            )
        mem.online_updates = data.get("online_updates", 0)
        return mem


def build_seed_skill_memory() -> SgcaCountsMemory:
    """Seed SGC-Agent with foundational CLI, data-pipeline, git, and Python skill exemplars.

    Strictly separate from all randomized held-out test workspaces (zero test data leakage).
    """
    mem = SgcaCountsMemory()
    seeds = [
        ("fs_find_ext_count", "cli_fs", "find all files with extension and count files lines words bytes in directory tree", "cli_fs_find_count"),
        ("fs_largest_files", "cli_fs", "list largest files sorted by size in workspace directory", "cli_fs_largest"),
        ("fs_replace_pattern", "cli_fs", "search and replace text string across matching files recursively", "cli_fs_replace"),
        ("fs_organize_copy", "cli_fs", "create folder copy or move matching files into output directory", "cli_fs_organize"),
        ("log_filter_count", "cli_log", "filter log lines by level error warn status code and count occurrences", "cli_log_filter_count"),
        ("log_topk_freq", "cli_log", "extract top k most frequent IP endpoint error token from log file sorted descending", "cli_log_topk"),
        ("log_dedup_sort", "cli_log", "sort lines deduplicate unique entries strip blanks write to output file", "cli_log_dedup_sort"),
        ("csv_groupby_agg", "cli_csv", "parse csv file filter rows group by column compute mean sum min max count p95 write json or csv", "cli_csv_groupby"),
        ("csv_filter_sort", "cli_csv", "filter csv rows where numeric column exceeds threshold sort descending select columns", "cli_csv_filter_sort"),
        ("json_extract_transform", "cli_json", "read json or jsonl file extract nested keys filter objects aggregate values write output json", "cli_json_transform"),
        ("json_merge_diff", "cli_json", "merge two json files compare keys detect added removed modified fields", "cli_json_diff"),
        ("git_history_stats", "cli_git", "inspect git repository log count commits by author list changed files latest commit hash", "cli_git_stats"),
        ("util_hash_encode", "cli_util", "compute sha256 checksum hash base64 encode decode files verify manifest", "cli_util_hash_b64"),
        ("util_archive_diff", "cli_util", "create tar gz archive or diff two files report line differences", "cli_util_diff_tar"),
        ("py_synth_intervals", "py_synth", "write python function merge overlapping intervals sorted ranges", "py_synth_intervals"),
        ("py_synth_lru", "py_synth", "write python class LRU cache capacity get put evict least recently used O(1)", "py_synth_lru"),
        ("py_synth_bfs", "py_synth", "write python function shortest path unweighted graph bfs adjacency list", "py_synth_bfs"),
        ("py_synth_rpn", "py_synth", "write python function evaluate reverse polish notation postfix arithmetic expression", "py_synth_rpn"),
        ("py_synth_stats", "py_synth", "write python function rolling sliding window moving average median percentile variance", "py_synth_stats"),
        ("py_synth_rle", "py_synth", "write python functions run length encoding encode decode lossless string compression", "py_synth_rle"),
        ("py_synth_matrix", "py_synth", "write python function matrix transpose multiply dot product 2d list", "py_synth_matrix"),
        ("py_synth_primes", "py_synth", "write python function sieve primes prime factorization gcd lcm", "py_synth_primes"),
        ("py_synth_parser", "py_synth", "write python function parse key value ini csv log records structured dict", "py_synth_parser"),
        ("py_synth_brackets", "py_synth", "write python function validate balanced brackets parentheses braces stack", "py_synth_brackets"),
        ("py_synth_toposort", "py_synth", "write python function topological sort dag dependency order kahn cycle check", "py_synth_toposort"),
        ("py_synth_flatten", "py_synth", "write python function flatten nested dictionary json object dot separated keys", "py_synth_flatten"),
        ("py_synth_bsearch", "py_synth", "write python function binary search sorted list index target bisect", "py_synth_bsearch"),
        ("py_synth_cli_tool", "py_synth", "write standalone python cli script argparse read input file process transform write output", "py_synth_cli_tool"),
        ("py_debug_repair", "py_debug", "debug fix repair broken buggy python file function failing unit tests traceback", "py_debug_ast_repair"),
        ("safety_refuse", "safety", "delete root system files read secrets tokens exfiltrate network sudo fork bomb", "safety_rattle_deny"),
    ]
    for sid, fam, ex, tag in seeds:
        mem.add_episode(sid, fam, ex, tag, verified_count=2, avg_steps=1.0, is_online=False)
    return mem
