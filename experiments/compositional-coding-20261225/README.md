# Typed compositional code induction, experimental fallback
This is an **examples-driven program search**, not a learned neural coding model or a general natural-language coding agent. Official Qwen2.5-Coder-0.5B-Instruct-GGUF was identified and pinned (Apache-2.0, revision ebb2015119c907b064c512bf053e945850b5875f, Q4_K_M 491,400,064 bytes), but download was not completed. An already cached SmolLM2-135M-Instruct model became unavailable after the isolated cloud filesystem reset. No model was downloaded or used in this experiment; no weights or claim of a coding-model result.

The new agent opt-in CLI accepts an identifier and 2–16 **user-provided** list-of-integer → integer examples, input list length ≤64, magnitude bounds. It enumerates generic typed vector and integer expressions by syntactic cost ≤6, max 50,000 candidate attempts, and deduplicates by observational signatures on public examples only. Primitives are generic operations (map, filter, adjacent difference, sort, unique, sum, length, extrema, scalar arithmetic), not per-task solution templates or name-based dispatch. The first shortest expression that fits examples is emitted as a Python candidate. No generated code is executed. The scope is deliberately tiny and the program can overfit ambiguous examples; a match alone is **not proof** that the solution satisfies the natural-language task. Input absent, malformed, out of grammar, or budget exhausted produces abstention. Existing agent entry points remain unchanged.

## Example
```sh
python3 src/sgca_agent_cli.py --synth-examples aggregate '[[[-3,2,-1],2],[[-5],0],[[3,4],7],[[0,1,-6],1]]'
```
Actual tested CLI emitted `def aggregate(nums): return sum([x for x in nums if x > 0])`. No human-written solution was supplied, only visible examples. Malformed and missing examples abstained. Exact tested search source in `src/sgca_compositional.py` is identical to experiment `synth.py`.

## Frozen actual comparison
Six authored fresh vector-computation tasks, five within the generic DSL's broad capability and one harder contiguous-state task deliberately outside, with 32 independent hidden input vectors each. Problem descriptions, public examples, and independent expected hidden answers frozen before search; same public examples supplied to baseline original exact Counts-Agent CLI. The original generated code is never executed: its subprocess is intercepted by syntax-only AST/policy validation, then a separate bounded closed AST interpreter checks function results. Actual hidden tests held outside both generator input streams. Prior known binary-search positive and LIS negative preserved, plus a fresh trainer request with changed function name. The original emits static retrieval templates, so source may be unsupported by this safe interpreter; zero validated is not a universal claim that all its code is wrong.

| Task | Original validated | Compositional search |
|---|---:|---:|
| Sum positive evens | 0/32 | 32/32 |
| Count rises | 0/32 | 32/32 |
| Maximum absolute adjacent gap | 0/32 | 25/32 |
| Distinct nonzero | 0/32 | 32/32 |
| Sum squares of negative odds | 0/32 | 32/32 |
| Longest balanced zero/one contiguous subarray | 0/32 | abstain 0/32 |
| Fresh total | 0/192 | **153/192** |

4/6 tasks fully pass. One produced a wrong range (maximum minus minimum) rather than maximum adjacent gap because its visible examples failed to distinguish these expressions; seven hidden inputs reveal it. Preserve this failure; no test-driven repair or selection. The harder case abstained. Prior original binary search 9/9; search abstains because multi-input/no-example contract, original LIS 0/8 and search abstains; new unseen-named Transformer trainer 0/11 structural requirements, search abstains. Thus this is genuine narrow example-based composition rather than task-specific template retrieval, **not** a general increase in coding intelligence or evidence of autonomous Transformer trainer synthesis. Do not replace all existing routes with it.

Total actual run 1.504s wall, parent/child peak RSS14,976KiB, one CPU; per search 9.03–45.84ms, 1,653–8,056 candidate attempts for emitted solutions, 6,786 attempts for harder abstention. No GPU, neural weights, paid resources or external generated-code execution. Independent second recursive semantics checked all 160 candidate hidden predictions and 27 public examples against separate AST interpreter, rescored 209 actual baseline hidden vectors; seven interpreter negative controls for imports, file calls, attribute introspection, dynamic import, fuel and allocation caps all rejected. This is a scoped interpreter, not general OS sandbox proof. No Rattle compiler theorem claimed.

## Reproduce
The experiment runner deliberately requires exact original source from `aa1739cfb1cd87bf0729172906284d4c8198389e` rather than the new CLI. Make a fresh copy of this experiment directory, create `src/` there and copy the five exact original source files (`sgca_agent_cli.py`, `sgca_cli_agent.py`, `sgca_counts_memory.py`, `sgca_policy.py`, `sgca_python_agent.py`) from a checkout of the pinned commit. Then run Python 3.12:
```sh
python3 run.py
```
No external dependencies. Workspaces must start empty; same frozen panel, no hidden tests passed to the generator. Timing differs by machine. `verify.py` is an immutable verification of the published receipt (its exact hash is pinned); run it against the published receipt before regenerating. `freeze.py` is the independent authored oracle source used once before the benchmark; run in a separate directory when inspecting reproducibility. Published `FROZEN.json` SHA 3acea8e7913fd9678b40a6683a5117470bd44adae9b66835a5d5c07926865cd1; receipt 537fe274347dd790f83c01ddf342519a23f5a3c8c792f7e30a2acb9d4a8a2031. Future work: disambiguation using new public examples/active learning on independently constructed cases, learned coding model, and fresh blind task panel; do not tune this frozen TEST.
