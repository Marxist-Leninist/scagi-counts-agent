# ScAGI Counts-Agent v1.1-Neural — Hybrid Neural + Counts-Memory Autonomous Coder

**Branch**: `experiments/neural-counts-coder-20261225`  
**Hardware**: Physical NVIDIA GeForce GTX 1660 SUPER (6 GiB VRAM, `cuda:0`) · **$0.00 spend** (already-cached open-weight models only; zero new rentals, zero cloud LLM API calls, resident services untouched)

---

## Executive Summary

Previous blind-coding evaluations on `Marxist-Leninist/scagi-counts-agent` identified a hard capability gap:
- **Original Counts-Agent (`aa1739cf`, template retrieval)**: passed known binary search (`9/9`), but scored **`0/8`** on unseen `count_lis`, **`0/11`** on blind causal PyTorch Transformer synthesis (`train_tiny`, never executed), and **`0/192`** on the 6 unseen vector tasks.
- **Compositional AST Search (`82335077`, example-driven enumerative DSL)**: solved `4/6` vector tasks (**`153/192`**, failing `maximum_adjacent_gap` at `25/32` and abstaining `0/32` on `longest_equal_zero_one`), and abstained on `locate_sorted`, `count_lis`, and all PyTorch trainer tasks (`0/11`).

This work adds an opt-in, general-purpose **Hybrid Neural + Counts-Memory Autonomous Coding Engine** (`src/sgca_neural_coder.py`, wired via `--mode neural` / `--neural-url` / `--neural-hf-path` in `src/sgca_agent_cli.py`, preserving 100% of existing deterministic routes):
1. **Zero task templates, zero task-name dispatch, zero hidden-test leakage**: every case runs in a strictly empty workspace receiving only the prompt (and public examples only where explicitly part of Panel B).
2. **Formally proved 6-atom fail-closed Rattle sandbox gate (`rattle/sgca_neural_sandbox_contracts.rt`)**: compiled with real `rattle theorem`, `rattle typing`, and standalone **`rattle verdict` ELF (ZERO `--unproved`)**, native execution `rc=0`, **`7/7` negative soundness mutants rejected**, `8/8` adversarial Python payloads blocked fail-closed, and `6,400`-state exhaustive Python mirror parity.
3. **Jailed autonomous self-verification + traceback-driven iterative repair + online zero-backprop Counts episodic repair memory (`SgcaCountsMemory`)**: catches real runtime tracebacks inside a workspace-jailed `-I` subprocess, repairs code autonomously up to `max_attempts`, and records verified error→fix episodes online in `<0.5 ms`.

---

## Controlled Ablation Results Across Three Frozen Panels

All three panels were SHA-256 verified before execution; Panel C (`fresh-blind-panel.json`) was authored and SHA-256 frozen **before running any model** (zero tuning, zero overlap with Panels A or B):
- **Panel A** (`panel-a-blind.json`, SHA-256 `5de8db72282157d5e2a3a221fec47f1ef82a55126b33daabaf1fc8031b53ed0b`): `locate_sorted` (9), `count_lis` (8), `train_tiny` (11 static + 4 dynamic GPU).
- **Panel B** (`panel-b-compositional.json`, SHA-256 `3acea8e7913fd9678b40a6683a5117470bd44adae9b66835a5d5c07926865cd1`): 6 unseen vector tasks (192 hidden tests) + `fit_byte_lm` (11 static + 4 dynamic GPU).
- **Panel C** (`fresh-blind-panel.json`, SHA-256 `f8a96e640c6090364e4b556f9dc129ed1428ead85d0ca9306118d56e543240df`): 5 brand-new unseen algorithms (`min_edit_distance`, `shortest_path_dag`, `eval_rpn_expr`, `max_rect_histogram`, `merge_k_sorted`, 54 hidden tests) + `train_char_gru` (11 static + 4 dynamic GPU).

| System / Arm | Model & Mode | Panel A Pure (17) | Panel B Pure (192) | Panel C Fresh Pure (54) | Total Pure (263) | `train_tiny` (Static / Dyn GPU) | `fit_byte_lm` (Static / Dyn GPU) | `train_char_gru` (Static / Dyn GPU) | Counts Repair Episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Counts-Agent (`aa1739cf`) | Static templates | 9/17 (`0/8` LIS) | 0/192 | n/a | — | 0/11 / N/A | 0/11 / N/A | n/a | 0 |
| Compositional AST (`82335077`) | Enumerative DSL | abstain | 153/192 (4/6) | n/a | — | abstain | abstain | n/a | 0 |
| **Arm 1** (`qwen3_06b_1shot`) | `Qwen3-0.6B` fp16 GPU · 1-shot | 11/17 (1/2) | 156/192 (4/6) | 24/54 (1/5) | 191/263 | 6/11 / 0/4 | 7/11 / 0/4 | 10/11 / 0/4 | 0 |
| **Arm 2** (`qwen3_06b_selfdebug`) | `Qwen3-0.6B` fp16 GPU · self-debug (4) | 11/17 (1/2) | 156/192 (4/6) | 24/54 (1/5) | 191/263 | 6/11 / 0/4 | 7/11 / 0/4 | 10/11 / 0/4 | 0 |
| **Arm 3** (`qwen3_30b_1shot`) | `Qwen3-30B-A3B-2507` Q4_K_M · 1-shot | **17/17 (2/2)** | **192/192 (6/6)** | **54/54 (5/5)** | **263/263** | 10/11 / 0/4 | 11/11 / 0/4 | **11/11 / 4/4** | 0 |
| **Arm 4-v1** (`qwen3_30b_selfdebug_v1_st768`) | `Qwen3-30B-A3B-2507` · self-debug (st cap 768)* | **17/17 (2/2)** | **192/192 (6/6)** | **54/54 (5/5)** | **263/263** | 10/11 / 0/4 | 11/11 / 0/4 | **11/11 / 4/4** | 0 |
| **Arm 4-v2** (`qwen3_30b_selfdebug_v2`) | `Qwen3-30B-A3B-2507` · fixed self-debug + Counts | **17/17 (2/2)** | **192/192 (6/6)** | **54/54 (5/5)** | **263/263** | **11/11 / 4/4** | 10/11 / 0/4† | **11/11 / 4/4** | **2** |

*\*Arm 4-v1 diagnostic preserved*: Rattle countermodel code `63` (`eff_flags=62`, missing `ast_valid`) revealed that 9/10 self-generated smoke tests truncated at `max_tokens=768` and silently fell back to `IMPORT_OK`, leaving `TransformerEncoderLayer(..., attn_mask=...)` uncaught. Raising the self-test token cap to `1536`, adding 1 Rattle-policy retry, and requiring honest `self_verified=False` on fallback produced Arm 4-v2.

---

## Independent Live Dynamic GPU Trainer Verification (Physical GTX 1660 SUPER, `cuda:0`)

After stopping `llama-server` (returning the GTX 1660 SUPER to 4.35 GiB free VRAM), an independent verifier subprocess executed each autonomously synthesized trainer on an unseen deterministic byte corpus (`steps=1` vs `steps=40`) and checked 4 live requirements: (1) strict held-out loss decrease (`> 0.05` nats), (2) model + AdamW optimizer state checkpoint reload with finite tensors, (3) non-zero L2 parameter update across steps, and (4) strict causality under altered future bytes (`prefix_diff < 1e-5` and `suffix_diff > 1e-4`).

| Task (Arm 4-v2) | Model Synthesized From Scratch | Device | Params | Held-Out Loss (`init -> final`, drop) | Param L2 Delta (`s=1 vs s=40`) | Causality Prefix Diff (Suffix Diff) | Dynamic Score |
|---|---|---|---:|---|---:|---|---:|
| Panel A `train_tiny` | `TinyCausalTransformer` (2 blocks, `torch.triu` causal mask) | `cuda:0` | 71,465 | `3.7135 -> 0.0320` (**-3.6816**) | `36.6682` (14 tensors) | **`0.0`** (`35.8181`) | **4/4 PASS** |
| Panel C `train_char_gru` (fresh) | `CharGRU` (2-layer causal `nn.GRU`) | `cuda:0` | 789,760 | `5.5419 -> 0.8229` (**-4.7191**) | `16.5500` (11 tensors) | **`0.0`** (`4.9577`) | **4/4 PASS** |
| Panel B `fit_byte_lm`† | Causal Transformer (executed 40 steps in 1.47s, returned `None`) | `cuda:0` | — | `ValueError: return value None` | — | — | **0/4 FAIL** |

### Real Autonomous Multi-Step Debugging Trace on `train_tiny` (Arm 4-v2)
With zero hidden-test access and zero human intervention, the agent debugged `train_tiny` across 4 real jailed attempts:
1. **Attempt 1**: `TypeError: TransformerEncoderLayer.forward() got an unexpected keyword argument 'attn_mask'` → rewrote causal self-attention with explicit `torch.triu` causal mask (`static 10/11 -> 11/11`).
2. **Attempt 2**: `NameError: name 'np' is not defined` → removed stray NumPy reference in favor of pure PyTorch.
3. **Attempt 3**: `_pickle.UnpicklingError: Weights only load failed` (PyTorch 2.9 `torch.load` default) → fixed checkpoint serialization to pure tensor/dict state dicts.
4. **Attempt 4**: Passed jailed self-test (`self_verified=True`), recorded repair lesson online into `SgcaCountsMemory` (`counts_episodes_added=1`), and subsequently passed **11/11 static + 4/4 live dynamic GPU checks** on `cuda:0`.

---

## Rattle Formal Sandbox Policy Verification (ZERO `--unproved`)

Contract: [`rattle/sgca_neural_sandbox_contracts.rt`](../../rattle/sgca_neural_sandbox_contracts.rt)  
Proof harness: [`rattle/prove_neural_sandbox.py`](../../rattle/prove_neural_sandbox.py)  
Receipt: [`receipts/sgca_neural_sandbox_rattle_receipt.json`](receipts/sgca_neural_sandbox_rattle_receipt.json)

- `rattle theorem`: **`rc=0`** (`3.949s`) — 6 `#[total]` proved functions (`sgca_neural_budget_ok`, `sgca_neural_sandbox_admit`, `sgca_repair_priority_score`, `sgca_repair_score_monotone`, `self_test_neural_sandbox`, `main`)
- `rattle typing`: **`rc=0`** (`1.559s`)
- `rattle verdict` (**ZERO `--unproved`**): **`rc=0`** (`36.917s`), standalone ELF `79,056` bytes (`SHA-256: ab628c77366845a4364a7601b9e45c3221bd0ecf0569daacd973660d549a5699`), native execution **`rc=0`** (`0.001s`)
- Negative soundness mutants rejected by `rattle theorem`: **`7/7`** (`mut1_allow_invalid_ast`, `mut2_allow_shell_exec`, `mut3_allow_network`, `mut4_allow_dynamic_eval`, `mut5_allow_path_escape`, `mut6_ignore_attempt_cap`, `mut7_ignore_code_size_cap`)
- Adversarial Python payload controls blocked fail-closed: **`8/8`** (`invalid_syntax`, `subprocess_exec`, `os_system`, `network_urllib`, `dynamic_eval`, `path_escape`, `exhausted_attempt`, `oversize_code`)
- Exhaustive Python mirror parity verified across **`6,400`** `(flags_6bit, attempt, max_attempts)` states.

---

## Honest Scope & Limits

- **†`fit_byte_lm` dynamic failure preserved**: Arm 4-v2's `fit_byte_lm` fixed the `attn_mask` crash and executed training on GPU in `1.47s`, but omitted the `return (initial_val_loss, final_val_loss)` statement (returning `None`), causing an honest `0/4` dynamic score (which its own self-test also flagged as `self_verified=False`).
- **Model size matters**: `Qwen3-0.6B` hit a hard floor (`191/263` pure, `0/4` dynamic on all 3 trainers even with 4 repair attempts due to hallucinated PyTorch APIs), whereas `Qwen3-30B-A3B-Instruct-2507` Q4_K_M achieved `263/263` pure and `2/3` trainers at `4/4` live GPU dynamic checks (running at ~1.44 GiB VRAM via `--cpu-moe` on a 6 GiB GTX 1660 SUPER).
- **Trust boundaries**: The Rattle verdict proves the 6-atom fail-closed policy state machine and repair priority bounds, not the Python interpreter, CPython `ast` parser, Linux kernel isolation, or PyTorch/CUDA runtime.
- **No frozen-test tuning**: None of the three frozen panels were tuned on; all five raw receipts (`qwen3_06b_1shot`, `qwen3_06b_selfdebug`, `qwen3_30b_1shot`, `qwen3_30b_selfdebug_v1_st768`, `qwen3_30b_selfdebug_v2`) are published intact.

---

## Reproduction

```bash
# 1. Verify Rattle 6-atom sandbox contracts + 7 negative mutants (ZERO --unproved)
python3 rattle/prove_neural_sandbox.py

# 2. Run any coding task via opt-in CLI neural mode
python3 src/sgca_agent_cli.py --mode neural \
  --neural-url http://127.0.0.1:18799 --neural-attempts 4 \
  --workdir ./demo_empty --target solution.py \
  --task "Write a Python function count_lis(nums)..."

# 3. Reproduce the full 3-panel benchmark + independent dynamic GPU trainer verification
python3 experiments/neural-counts-coder-20261225/run_eval.py \
  --backend http --url http://127.0.0.1:18799 --mode selfdebug --max-attempts 4 \
  --panel-a experiments/neural-counts-coder-20261225/panel-a-blind.json \
  --panel-b experiments/neural-counts-coder-20261225/panel-b-compositional.json \
  --panel-c experiments/neural-counts-coder-20261225/fresh-blind-panel.json \
  --work-dir ./runs/repro --out-receipt ./repro_receipt.json
```
