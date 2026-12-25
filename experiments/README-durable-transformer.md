# Durable Transformer training capability (experimental)
This is the durable Counts-Agent worker orchestrating a **human/assistant-authored, fixed training capability**, not synthesis of a trainer from an arbitrary natural-language request and not general AGI. The existing `--durable` mode and all legacy routes are intact. `--durable-train` is a separate allowlisted goal type using the same SQLite owner controls and commit numeric guard. No generated code, external tool, shell, credentials, network or user-selected dataset paths are accepted by the worker.

## Reproduce measured CPU qualification
Use Python 3.12, PyTorch 2.7.1+cpu and NumPy 2.3.5. Install in a separate virtual environment (the run used an equivalent isolated dependency directory):
```sh
python3 -m venv .venv-training
. .venv-training/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
pip install numpy==2.3.5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/test_training_agent.py
```
A reproducible actual goal:
```sh
python3 src/sgca_agent_cli.py --durable-train --db ./training.sqlite submit train-demo '{"task":"train_transformer","dataset":"synthetic-language-v1","architecture":"tiny-causal-byte-transformer-v1","device":"auto","seed":62,"target_steps":96,"chunk_steps":8}' --claims 24 --deadline-s 600
python3 src/sgca_agent_cli.py --durable-train --db ./training.sqlite run --ticks 100 --seconds 180
python3 src/sgca_agent_cli.py --durable-train --db ./training.sqlite status train-demo
python3 src/sgca_agent_cli.py --durable-train --db ./training.sqlite events train-demo
```
The worker automatically chooses CPU if GPU is not owner-admitted or fails admission under auto policy, with a recorded reason. The strict `cuda` option instead fails without GPU admission. It does not rent a GPU. A selected device remains pinned; an owner can pause a CUDA goal and use `fallback --epoch N` to continue from the committed portable checkpoint on CPU. Cross-device continuation is staged, not physically tested and not expected to be bit-identical. 
```sh
python3 src/sgca_agent_cli.py --durable-train --db ./training.sqlite pause train-demo --epoch 1
python3 src/sgca_agent_cli.py --durable-train --db ./training.sqlite steer train-demo --epoch 2 --target-steps 96 --chunk-steps 4
python3 src/sgca_agent_cli.py --durable-train --db ./training.sqlite resume train-demo --epoch 3
```
These controls work on nonterminal goals. `cancel` invalidates any in-flight result. Epoch, token, phase, deadline, checkpoint checksum and lease conditions are checked inside the atomic SQLite transaction. A paused/steered goal retains committed steps and consumes previous claim budget. No stale result can publish a subsequent checkpoint; an in-flight pure gradient calculation may finish before rejection. Restart the same command and DB; a timeout lease can be reclaimed, or the owner can explicitly pause/resume at the last committed checkpoint. SQLite WAL/FULL transaction writes the checkpoint bytes, SHA-256, progress, state and receipt together. Use SQLite's consistent backup mechanism when the worker is active, not a raw partial WAL copy. No untrusted checkpoint deserialization; local owned DB bytes are hash checked and loaded with PyTorch weights_only=True; the OS/user trust boundary remains outside this contract.

## GPU qualification path (not yet executed)
Only an owner with a verified existing exclusive GPU allocation can use the explicit worker flag. Pin an appropriate installed PyTorch 2.7.1 CUDA build and NumPy 2.3.5 compatible with the actual driver/compute capability. Confirm no competing processes and independently bound wall time and provider cost before launching; this software neither acquires hardware nor guarantees a whole-machine reservation. Select one physical device through CUDA_VISIBLE_DEVICES. Submit an identically configured new goal with `"device":"cuda"` if explicit GPU evidence is required (auto can choose CPU). 
```sh
# OWNER: select your already reserved physical device, verify it is idle before running
CUDA_VISIBLE_DEVICES=0 python3 src/sgca_agent_cli.py --durable-train --db ./gpu-training.sqlite --allow-gpu run --ticks 100 --seconds 180
```
Submit the new `gpu-training.sqlite` goal first, using the same command above with a fresh DB and strict CUDA. The GPU preflight requires one visible CUDA device, >=2 GiB free VRAM, 64 MiB disk free, caps this process's PyTorch allocator reservations to <=512 MiB, checks allocated <=256 MiB and reserved <=512 MiB during stages, ≤16 steps/chunk, ≤256 total steps, ≤64 claims and ≤3600s goal deadline. A cooperative stage timer is 45s; external process timeout/monitoring is needed for a stuck driver or individual kernel. Allocator caps do not bound CUDA context/driver/other processes. **No GPU footprint, runtime, acceptance or equivalence has been measured.** First qualification should run 8 steps with checkpoint/reload/evaluation, then the locked 96-step experiment and independent heldout parity. Pin actual hardware/driver/PyTorch/CUDA in the receipt.

## Actual measured result
The fixed architecture is a standard tiny causal byte Transformer: 26,368 neural parameters, two residual attention+FFN blocks, four attention heads, 32-wide state/32-byte sequence, AdamW, absolute-step seeded batches, 8 samples, 96 optimizer steps. Authored synthetic grammar of 512 complete unique English-like documents, hash-disjoint 417 train/49 dev/46 test; each heldout doc's next-byte positions scored once with windows of at most32 context (tail window resets context). No downloaded data or special prompt memorization, but the grammar is deliberately simple and shared. This is not a natural-language/generalization benchmark.
- 15 autonomous claims, no human intervention during continuous worker. CPU wall8.676s first run. Final checkpoint349,207 bytes. 
- Dev BPB 7.05962 → 1.03466. TEST BPB 7.04521 → 1.17542, top-1 1.509% → 76.269% (1,458 targets). Independent head-by-head explicit reference forward compared to native batched forward, observed maximum difference 0.0; this is same PyTorch arithmetic, not formal/hardware independent proof.
- Real crash exit91 after computing steps33–40 but before committing; durable progress stayed32, then owner pause/resume reclaimed at same checkpoint, autonomous 96 final. Continuous/resumed final model and optimizer exact digest, full serialized checkpoint exact SHA, all heldout metrics exact. 16 vs15 claims.
- Actual concurrent process single commit, stale owner epoch/steering from96→24, cancellation, expired lease, strict GPU denial, checksum corruption, duplicate/invalid typed admission, causal future control, and deadline checked. Harness49.80s; peak child RSS299,964KiB. See `training-receipt.json`.
- Final weights and optimizer only in local DB, not released. Public source and aggregate receipt reproduce them. No claim of autonomous trainer invention, natural language intelligence, compiled Rattle proof of training, GPU qualification, or complete sandbox proof.
