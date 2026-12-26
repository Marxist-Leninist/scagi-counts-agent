# ScAGI Counts-Agent v1.2 — Execution-Verified Blind Coding, Live GPU Trainer Contracts & 1-Bit vs 4-Bit Quantization Study

**Branch:** `experiments/counts-coder-v12-execution-verified-20261226`  
**Date:** 2026-12-26  
**Cost:** `$0.00` incremental cloud spend (all runs executed on already-cached checkpoints across `vast:59491631` GTX 1660 SUPER & `vast:58892275` CPU cores).

---

## 1. Executive Summary

Following the prior `experiments/neural-counts-coder-20261225` (`90466d4da8`) baseline—which left **`Qwen3-0.6B`** at `191/263` pure tests with `0/12` live GPU trainers and **`Qwen3-30B-A3B Q4_K_M`** failing **`fit_byte_lm`** (`10/11` static, `0/4` GPU) due to an omitted `return (initial_val_loss, final_val_loss)`—**ScAGI Counts-Agent v1.2** introduces:

1. **8-Atom Pure Rattle + AnTT Formal Coding Contracts (`rattle/coder_v12/`)** — `ZERO --unproved`, `0` axioms, `8` foreign-caller-safe `extern "C"` exports compiled to a native Verdict ELF (`63,360 B`) and `-O3 --no-fallback` shared library (`133,360 B`), verified with **`52/52` 3-way bit parity** (`Python == Rattle -O3 == C11 -Werror`) and **`10/10` negative soundness mutants rejected** (including explicit non-`None` return enforcement Atom 6, non-trivial self-test Atom 7, and strict dynamic GPU + causal-leakage judge Atom 8).
2. **Execution-Verified Coder + Structured Online Counts v2 Error→Diff Repair Memory (`src/sgca_coder_v12.py`)** — zero task templates, zero task-name dispatch, zero hidden-test leakage:
   - `s1`-style two-phase budget-forced thinking (`HFLocalThinkingBackend`) + anti-loop 1-bit sampling (`top_k=20`, `repeat_penalty=1.08`, `presence_penalty=0.5`) for HTTP/llama.cpp backends.
   - Best-of-`K` CodeT execution consensus for pure blind tasks, jailed deterministic verification on public examples, and a **generic prompt-derived PyTorch trainer contract harness** (verifying non-`None` finite 2-tuple return, loss improvement, `weights_only=True` checkpoint reload, and strict prefix-perturbation causal zero-leakage).
   - **Counts v2 Error→Diff Repair Memory** — discrete online episodic memory recording verified minimal unified diffs keyed by normalized runtime/traceback signatures (zero backpropagation).
3. **Brand-New Frozen Hard Blind Panel D (`panel-d-hard-blind.json`)** — authored and SHA-256 frozen (`992fe3307e8e34c7a1ec003128b5803cb39f9cb0bc552264507f51ca0f3dcc3b`) **before** any model run: 5 unseen algorithmic tasks (`longest_palindromic_subseq`, `min_coin_change`, `lex_topological_sort`, `sliding_window_max`, `max_weighted_intervals` = `50` hidden tests) plus 1 unseen GPU trainer architecture (`train_residual_conv_lm`, 1D causal residual ConvNet LM).
4. **Controlled Head-to-Head Across 3 Models (Including 1-Bit `Qwen4-35B-A3B-UD-IQ1_S` vs 4-Bit `Qwen3-30B-A3B Q4_K_M`)** across all **4 frozen blind panels (`313` hidden algorithmic tests + `4` live physical `cuda:0` GPU neural trainers = `44` static + `16` dynamic GPU checks)** and **`10/10` adversarial Python safety controls blocked fail-closed** in every arm.

---

## 2. Main Results (4 Frozen Panels · 313 Pure Tests · 4 Live `cuda:0` GPU Trainers)

| Arm / Model | Quant / Precision | Panels A+B+C Pure (`263`) | Hard Blind Panel D (`50`) | **All 4 Panels Pure (`313`)** | Trainer Static AST (`44`) | **Live Physical `cuda:0` GPU (`16`)** | Strict Rattle GPU Judge (`4/4`) | Live Counts v2 Repairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prior `90466d4da8` `Qwen3-0.6B` | FP16 (no think) | `191/263` (`6/13`) | — | — | `11/33` | `0/12` | `0/3` | `0` |
| **Arm 1: `Qwen3-0.6B` + v1.2 Budget-Forced Thinking (1-shot)** | FP16 (`s1` think) | **`220/263`** (`+29`) | `25/50` (`2/5`) | `245/313` (`10/18`) | `27/44` | `0/16` | `0/4` | `0` (1-shot) |
| **Arm Q4-1: `Qwen4-35B-A3B-UD-IQ1_S` (1-shot)** | **1-bit `UD-IQ1_S`** (`think=off`) | **`252/263`** (`11/13`) | `38/50` (`3/5`) | **`290/313`** (`92.7%`, `14/18`) | `22/44` | `0/16` | `0/4` | `0` (1-shot) |
| **Arm Q4-2: `Qwen4-35B-A3B-UD-IQ1_S` + ScAGI v1.2** | **1-bit `UD-IQ1_S`** (`think=off`, anti-loop + Bo2-CodeT + Counts-v2) | `247/263` (`10/13`, Panel A **`17/17`**) | **`42/50`** (`4/5`, `+4`) | `289/313` (`92.3%`, `14/18`) | **`33/44`** (`+11`, `3/4` `11/11`) | `0/16` | `0/4` | **`2`** (`sliding_max`, `intervals`) |
| Prior `90466d4da8` `Qwen3-30B-A3B` | **4-bit `Q4_K_M`** | `263/263` (`13/13`) | — | — | `32/33` (`fit_byte_lm 10/11`) | `8/12` (`fit_byte_lm 0/4`) | `2/3` (prior judge) | `0` |
| **Arm 3: `Qwen3-30B-A3B` + ScAGI Counts-Agent v1.2** | **4-bit `Q4_K_M`** (`Bo2-CodeT + 8-atom Rattle + Counts-v2`) | **`263/263`** (`13/13`) | **`50/50`** (`5/5` = **100%**) | **`313/313`** (`18/18` = **100.0%**) | **`44/44`** (`4/4` = **100%**) | **`10/16`** (**`fit_byte_lm 4/4`!**) | **`1/4` strict** (`fit_byte_lm` fixed `0/4 -> 4/4`!) | **`1`** (`num % 2 == -1 -> 1`) |

### Per-Trainer Live Physical `cuda:0` GPU Breakdown (GTX 1660 SUPER)

| Trainer Task (`Panel`) | Arity | Prior `90466d4da8` (`Q3-30B`) | **Arm 3 (`Q3-30B Q4_K_M` + v1.2)** | **Arm Q4-1 (`Q4-35B 1-bit` 1-shot)** | **Arm Q4-2 (`Q4-35B 1-bit` + v1.2)** |
|---|---:|---|---|---|---|
| `train_tiny` (`Panel A`, Transformer) | 3 | `11/11` st · `4/4` (no prefix-leak check) | `11/11` st · `3/4` GPU (`loss 5.6587 -> 3.8009`, `120` ckpt tensors, **strict oracle caught `prefix_diff=0.3577` causal leak!**) | `0/11` (greedy 1-bit loop >1536 tok) | `11/11` st · `0/4` GPU (`qkv.permute(2,0,1,3,4)` shape bug) |
| **`fit_byte_lm` (`Panel B`, ByteLM)** | **4** | `10/11` st · **`0/4` GPU** (omitted `return`) | **`11/11` st · `4/4` GPU · Rattle `judge=1`** (`loss 5.6805 -> 2.7748`, `109` ckpt tensors `weights_only=True`, **`prefix_diff=0.0`**!) | `0/11` (greedy 1-bit loop >1536 tok) | `0/11` (failed contract/AST across 4 attempts) |
| `train_char_gru` (`Panel C`, 2L GRU) | 3 | `11/11` st · `4/4` | `11/11` st · `3/4` GPU (`44` ckpt tensors, `prefix_diff=0.0`, `loss 2.4180 -> 2.4180` no drop) | `11/11` st · `0/4` GPU (runtime crash in `_make_batches`) | `11/11` st · `0/4` GPU (`TypeError: len(val_ids.shape[1])`) |
| `train_residual_conv_lm` (`Panel D`, ResConv1d) | 3 | — | `11/11` st · `0/4` GPU (runtime error on 40-step GPU verify) | `11/11` st · `0/4` GPU (runtime crash in `compute_val_loss`) | `11/11` st · `0/4` GPU (attempt-3 runtime crash in `compute_val_loss`) |

---

## 3. Concrete Scientific & Quantization Findings

### A. 1-Bit `Qwen4-35B-A3B-UD-IQ1_S` (`~1.6 bpw`) vs 4-Bit `Qwen3-30B-A3B Q4_K_M`
- **Where 1-bit `UD-IQ1_S` shines:** Even with thinking disabled (`enable_thinking=False`), `Qwen4-35B-A3B-UD-IQ1_S` scored **`290/313` (`92.7%`)** 1-shot (`192/192` Panel B, `48/54` Panel C, `38/50` hard Panel D)—massively outperforming FP16 `Qwen3-0.6B` (`245/313`). Pairing it with **ScAGI v1.2** flipped 4 hard tasks upward:
  - `count_lis`: `3/8 -> 8/8` (`+5`, Bo2-CodeT)
  - `max_rect_histogram`: `6/12 -> 9/12` (`+3`)
  - `sliding_window_max`: `2/10 -> 10/10` (`+8`, live Counts v2 repair `cnt+=1`, fixing 1-bit flip `if dq[0] > i - k:`)
  - `max_weighted_intervals`: `6/10 -> 10/10` (`+4`, live Counts v2 repair `cnt+=1`)
- **Concrete 1-bit `UD-IQ1_S` failure modes diagnosed directly from synthesized artifacts:**
  1. **Comment-vs-Code Bit Flips:** On `sliding_window_max`, the 1-bit model wrote `# Drop the front index if it falls outside the current window` then emitted `if dq[0] > i - k:` (flipped `<=` to `>`). On `min_edit_distance`, it wrote `# curr_row[0] is always i` then emitted `curr_row = [prev_row[0]]` (`0`).
  2. **Duplicate Function Shadowing:** On `merge_k_sorted` under sampling, it wrote a 100%-correct `merge_k_sorted`, then shadowed it later in the same module with a second infinite-looping `def merge_k_sorted` (`heapq.heappush(heap, (inner_list[1], idx))`).
  3. **Greedy Decoding Loops on Long Trainers:** Greedy `temp=0.0` caused `train_tiny` and `fit_byte_lm` to exceed `1,536–1,714` tokens without stopping; adding Unsloth-style anti-loop penalties (`temp=0.35`, `top_k=20`, `repeat_penalty=1.08`, `presence_penalty=0.5`) restored clean `finish=stop` at `1,136` tokens (`train_tiny` `0/11 -> 11/11` static).
  4. **PyTorch Runtime Fragility at 1-Bit:** Even after passing `11/11` static AST checks (`33/44` total), all 1-bit trainers failed live `cuda:0` GPU execution (`0/16`) due to tiny single-token type/shape slips (`len(val_ids.shape[1])`, `qkv.permute(2, 0, 1, 3, 4)`).
- **Practical takeaway:** Extreme 1-bit `UD-IQ1_S` is remarkably strong for concise algorithms and chat (`92.7%`), but for autonomous multi-function PyTorch trainer synthesis, either **4-bit quantization (`Q4_K_M` / `UD-Q4_K_XL`)** or enabling Qwen4 thinking mode is necessary to avoid single-token tensor/operator flips.

### B. Strict Prefix-Perturbation Causal Oracle Caught Silent Leakage
Upgrading the dynamic GPU judge to perturb tokens `[T//2:]` and assert both `prefix_diff < 1e-4` and `suffix_diff > 1e-5` exposed a genuine causal mask leak (`prefix_diff = 0.3577`) in `Qwen3-30B-A3B`'s `train_tiny` despite passing `11/11` static AST checks, while confirming exact **`prefix_diff = 0.0`** on `fit_byte_lm` (`4/4`, Rattle `judge=1`) and `train_char_gru`.

### C. Live Online Counts v2 Error→Diff Repair Episodes
Zero-backprop episodic repair fired live in both `Arm 3` (`Qwen3-30B-A3B`: fixing `num % 2 == -1` → `num % 2 == 1` on `negative-odd-squares`) and `Arm Q4-2` (`Qwen4-35B-A3B-UD-IQ1_S`: `2` verified repairs flipping `sliding_window_max` `2/10 -> 10/10` and `max_weighted_intervals` `6/10 -> 10/10`).

### D. Grading Harness Bug Audit (Transparency Note)
During post-run auditing of `shortest_path_dag` (`fresh-blind-panel.json`), we discovered that `eval_pure_hidden_tests` had interpolated `json.dumps(tests)` directly into Python source, causing JSON `null` (for unreachable DAG `None`) to raise `NameError: name 'null' is not defined` across all arms. We fixed `run_eval_v12.py` to deserialize via `json.loads(...)`, verified that `fresh-blind-panel.json` is the only panel containing `null`/`true`/`false`, and deterministically re-graded the already-saved `shortest_path_dag.py` files (`Arm 1 0.6B: 0/10`, `Arm Q4-1: 10/10`, `Arm Q4-2: 10/10`, `Arm 3 30B: 10/10`; marked `regraded_none_fix: true` in receipts).

---

## 4. Formal Rattle + AnTT Proof Boundary (`rattle/coder_v12/`)

- **Proof Receipt:** `experiments/counts-coder-v12-20261226/receipts/sgca_coder_v12_rattle_receipt.json`
- **Artifacts:** `sgca_coder_v12_rattle.rt`, `SgcaCoderV12.antt`, `Lib.antt`, `sgca_coder_v12_c.c`, `prove_coder_v12.py`
- **Verified Verdict:** `ZERO --unproved`, **`0` axioms**, **`8` `extern "C"` exports**, Verdict ELF (`63,360 B`, SHA-256 `b23e5f19...`), `-O3 --no-fallback` cdylib (`133,360 B`, SHA-256 `3900c8db...`), **`52/52` 3-way bit parity** (`Python == Rattle -O3 == C11 -Werror`), **`10/10` negative soundness mutants rejected**.
- **Explicit TCB / Non-Proved Scope:** Rattle formally proves the 8-atom admission gate, budget monotonicity, non-`None` signature/return bit, non-trivial self-test bit, CodeT consensus ranker, Counts v2 repair priority, and strict dynamic GPU judge kernel. Python AST parsing, CPython/OS subprocess isolation, PyTorch CUDA kernels, and neural LLM correctness remain explicitly outside the proved kernel.
