# Independent blind task-synthesis diagnostic (not a general benchmark)
Source tested: original Counts-Agent CLI and solver from durable agent commit aa1739cfb1cd87bf0729172906284d4c8198389e, no modifications to code generation or Counts skill retrieval. Actual source hashes in receipt. New Transformer capability from the separate experiment is deliberately excluded from the available goal workspace: the test asks if the existing agent can itself produce trainer code.

Three authored natural-language tasks and independent hidden tests were frozen before synthesis (SHA-256 5de8db72282157d5e2a3a221fec47f1ef82a55126b33daabaf1fc8031b53ed0b). Each uses an empty workspace, one attempt, no hidden assertions passed, no other solution code, online learning disabled. Existing CLI is run with its generated-code subprocess intercepted by syntax/policy-only AST validation, since the original regex checks and four-bit guard do not establish an actual OS sandbox. No generated code executes. The bounded independent local AST interpreter subsequently checks known pure support code and never calls Python eval/exec, imports or network. Transformer structure must qualify before dynamic model execution; it does not qualify, so no such execution occurs. "Reported ok" means syntax-only under instrumented runner, not verified task completion.

| Task | Actual route | Independent result |
|---|---|---|
| Known sorted binary search | py_synth_bsearch | 9/9 hidden vectors pass |
| Unseen count longest strictly increasing subsequences | py_synth_bsearch | 0/8; wrong binary-search template and signature |
| Unseen causal PyTorch Transformer trainer | py_synth_intervals | 0/11 structural requirements; returns merged intervals instead of model training |

The first independent evaluator unnecessarily rejected inert return annotation and simple tuple assignments. It was repaired only in the independent scorer; initial receipt and scorer are preserved. The exact generated code bytes, frozen hidden cases, and task routes were not changed; no agent rerun. Final supported positive is 9/9. This is one diagnostic with a known template plus two unsupported tasks, not an estimate of broad coding accuracy. It directly demonstrates that the durable fixed training tool is **orchestration, not autonomous trainer synthesis**. A reliable general coding agent would require actual learned code completion or genuinely compositional program search and a real execution boundary, then fresh held-out tests and independent verification.

## Reproduction
Use a separate checkout of exact original commit for source. From this directory run:
```sh
mkdir -p empty
SGCA_ORIGINAL_SRC=/absolute/path/to/original/checkout/src python3 run_blind.py
```
Each generated goal directory must start empty; use fresh working directory copies for repeated trials. The corrected scorer runs at generation time in this reproduction. Published initial and final receipts preserve historical correction; `rescore.py` rechecks the exact initial receipt only. None of the three emitted solutions are executed as Python.
