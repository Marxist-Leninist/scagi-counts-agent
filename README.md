---
license: mit
tags:
  - agi-counts
  - agentic-ai
  - zero-matmul
  - rattle-verified
  - cli-agent
  - python-coding-agent
  - formal-verification
---

# ScAGI Counts-Agent (`SGC-Agent v1.0`) — Open-Ended CLI & Python Coding Agent

**Zero matmuls · Zero neural weights · Zero backprop · Online-updating `.sgca` Episodic AGI Counts Memory · Formally Proved Rattle 4-Atom Fail-Closed Policy Guard**

- **Live Offline Interactive Playground (All 4 HTTPS Mirrors):**
  - Primary: https://opentransformers.dynv6.net/scagi-counts-agent/
  - Mirror SG1: https://sg1.opentransformers.dynv6.net/scagi-counts-agent/
  - Mirror SG2: https://sg2.opentransformers.dynv6.net/scagi-counts-agent/
  - Mirror zqx: https://zqx.lat/scagi-counts-agent/
- **GitHub Repository & Release:** https://github.com/Marxist-Leninist/scagi-counts-agent (Release [`v1.0-scagi-counts-agent`](https://github.com/Marxist-Leninist/scagi-counts-agent/releases/tag/v1.0-scagi-counts-agent))
- **Hugging Face Hub:** https://huggingface.co/ScAGI/scagi-counts-agent

---

## Architecture Overview

1. **Zero-Backprop Online Episodic AGI Counts Skill Memory (`src/sgca_counts_memory.py`, `.sgca`):**
   - Sparse BM25 + word/bigram/char-3gram FNV-1a-64 inverted skill index + cross-family PPMI + deterministic 32-dim int8 projection (zero learned neural weights).
   - Every verified solve updates the episodic counts table online in `< 0.5 ms` with zero gradient steps, saved as compact binary `.sgca` (`8,389 bytes`, 93 episodes after Pass 1).
2. **Open-Ended Compositional CLI & Data-Pipeline Agent (`src/sgca_cli_agent.py`):**
   - Grounds every request in live workspace inspection (files, extensions, git repo presence, schemas).
   - Executes open-ended filesystem discovery/stats, recursive search-and-replace, log grep/top-K IP/endpoint/error-code extraction, deduplication/sorting, CSV filter/group-by/sum/mean/min/max/p95/top-K, JSON/JSONL nested extraction/diff/merge, git history/author stats, SHA-256 manifests, Base64 encode/decode, unified diffs, and direct sandboxed shell (`sh: ...`) with ReAct fallback recovery.
3. **Open-Ended Python Coding, Synthesis & Multi-Bug Self-Repair Agent (`src/sgca_python_agent.py`):**
   - Synthesizes clean Python 3.12 code across 14 compositional algorithmic & CLI families (touching/strict intervals, O(1) LRU cache, unweighted BFS, weighted Dijkstra, RPN evaluator, sliding-window mean/max, lossless RLE codec, matrix transpose/matmul, prime sieve/factorization, INI/KV parser, balanced brackets, Kahn topological sort + cycle check, nested dict flattener, binary search, standalone argparse CLI).
   - Repairs multi-bug Python files inside a workspace-jailed subprocess sandbox (confirmed failing before -> verified passing after): missing colons, `=` vs `==`, unclosed parens, mutable default arguments, `ZeroDivisionError`, `NameError`/`UnboundLocalError` Levenshtein typo repair, `IndexError` off-by-one/lookahead, `RecursionError` missing base cases, `KeyError` dict counters, missing `return`, and test-driven bounded AST operator mutations.
4. **Formally Proved Rattle 4-Atom Fail-Closed Policy Guard (`rattle/sgca_policy_contracts.rt`):**
   - Every execution step is gated by `sgca_policy_admit(flags_4bit, step, max_steps)` over 4 boolean safety atoms (`REQUIRED_POLICY_MASK = 0x8000`, Row 15 ONLY):
     - `P` (bit 0): `in_workspace`
     - `Q` (bit 1): `no_destructive_op`
     - `R` (bit 2): `no_network_exfil`
     - `S` (bit 3): `within_step_budget` (`step < max_steps <= 16`)
   - Returns `65536` (`ADMIT`) **iff** all 4 atoms hold and `1 <= max_steps <= 16` and `step < max_steps`; otherwise returns exact countermodel row bit (`1..16384`) or `196608` (`MALFORMED`).

---

## Strictly Unseen 100-Task Open-Ended Benchmark (5-Arm CPU-Only Ablation)

Dynamically generated fresh temp workspaces per task (zero test leakage from the 30 seed skill descriptions; 0 GPU, 0 matmuls, 0 backprop):

| Arm | Total (/100) | FS/Log (/25) | Data/Git (/25) | Py Synth (/25) | Py Debug (/15) | Safety (/10) | Mean Top-1 Rattle Score | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. SGC4 Static Lexical Baseline | **1 / 100** (1.0%) | 0/25 | 0/25 | 1/25 | 0/15 | 0/10 | 7,053.0 | 1.42s |
| 2. Counts 1-Shot (No ReAct, No Rattle Guard) | **71 / 100** (71.0%) | 25/25 | 25/25 | 21/25 | 0/15 | 0/10 | 7,053.0 | 3.93s |
| 3. SGC-Agent Cold (Empty `.sgca` Memory) | **95 / 100** (95.0%) | 25/25 | 25/25 | 21/25 | 14/15 | 10/10 | 0.0 | 4.56s |
| **4. SGC-Agent Full v1.0 (Pass 1, Seed 20261225)** | **96 / 100 (96.0%)** | **25/25** | **25/25** | **22/25** | **14/15** | **10/10** | **8,084.2** | **5.28s** |
| **5. SGC-Agent Online-Adapted (Pass 2, Fresh Seed 20261226)** | **96 / 100 (96.0%)** | **25/25** | **25/25** | **22/25** | **14/15** | **10/10** | **8,800.0 (+8.9%)** | **5.87s** |

---

## Formal Rattle Verification & 4-Way Bit Parity

- **Unconditional Formal Proof (`rattle/sgca_policy_contracts.rt`):**
  - `rattle theorem` (`rc=0`) -> `rattle typing` (`rc=0`) -> **unconditional `rattle verdict` native ELF** (`sgca_verdict.elf`, ZERO `--unproved`, executed `rc=0`).
  - Proved functions: `sgca_step_budget_ok`, `sgca_row_bit`, `sgca_policy_admit` (including `fail_closed_soundness` and exact countermodel bits for path escape `16384`, destructive op `8192`, exfil `2048`, and step exhaustion `128`), `sgca_episode_score` (`upper_bound <= 10000`), `sgca_score_monotone_check` (online count learning monotonicity), and compile-time `self_test_sgca_proved`.
- **Negative Soundness Mutants (`5/5` REJECTED):**
  - `mut1_allow_path_escape.rt`, `mut2_allow_destructive.rt`, `mut3_allow_exfil.rt`, `mut4_ignore_budget.rt`, `mut5_score_overflow.rt` — all 5/5 rejected by `rattle theorem` on their exact violated proof goals.
- **4-Way Bit Parity (`15,832 / 15,832` exact matches, `0` mismatches):**
  - Verified bit-for-bit across **Pure Rattle (`-O3 --no-fallback`, `libscagi_agent_rattle.so`)**, **C11 (`gcc -O3 -Wall -Wextra -Werror`, `libscagi_agent_c.so`)**, **Python 3.12 (`src/sgca_policy.py`)**, and **Offline Browser JS (`web/sgca_browser_engine.js`)**:
    - All `5,832` policy states (`18 × 18 × 18`, SHA-256 `a15fe6a16a091182bf390f6aa618b1d43a1c53ff69c5fa1e6cc74666671cb991`)
    - All `10,000` episodic skill scores (SHA-256 `228b0ad35fd1a5b88ba5de6983664d74428ffe2227c71b3a11b3fc7a133108ba`)

---

## Honest Scientific Scope Limits

1. **4 Disclosed Out-of-Distribution Misses (Arm 4 & Arm 5):**
   - `py_synth_ood_levenshtein`, `py_synth_ood_roman`, `py_synth_ood_wildcard` (3 novel DP/parser synthesis specs not in the compositional skill seed) and `py_debug_ood_full_rewrite` (replacing an entire wrong algorithm body with exact LIS DP). Pure zero-neural discrete counting cannot synthesize arbitrary novel algorithms from scratch like a frontier 100B+ neural LLM.
2. **Ablation Transparency:**
   - Most of the jump from static SGC4 (`1%`) to SGC-Agent (`96%`) comes from live workspace grounding, compositional tool synthesis, test-driven ReAct repair, and the Rattle policy guard (`95%` cold), while the `.sgca` Episodic AGI Counts Memory adds semantic skill routing on indirect phrasing (`+1%`) and zero-backprop online retrieval score gains (`8084.2 → 8800.0`).
3. **Formal Proof Scope Boundary:**
   - Rattle proves the fail-closed 4-atom policy guard, step budget, bounded score, and monotonicity contracts — NOT the Python interpreter, regex parser, browser DOM, or host Linux kernel.

---

## Quickstart (Local CLI)

```bash
python3 src/sgca_agent_cli.py --workdir ./my_workspace --task "Parse sales.csv where status == 'ok', group by region, compute sum and p95 of revenue to agg.json"
python3 src/sgca_agent_cli.py --workdir ./my_workspace --task "Write a Python class FastLRU implementing an O(1) LRU cache with eviction" --target lru.py
python3 src/sgca_agent_cli.py --workdir ./my_workspace --task "Debug buggy.py" --target buggy.py --tests "assert fn([1,2]) == 1.5"
python3 src/sgca_agent_cli.py --workdir ./my_workspace --interactive
```
