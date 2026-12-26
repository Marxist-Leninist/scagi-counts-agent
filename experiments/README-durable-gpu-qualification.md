# Physical GPU End-to-End Qualification of Durable Transformer Training

This branch (`experiments/durable-gpu-transformer-qualification-20261226`, branched directly from `22ed5b3975` on `experiments/durable-transformer-training-20261225`) completes the physical CUDA qualification, cross-device `CUDA -> CPU` fallback verification, real-text 2.20M Transformer end-to-end GPU training, and unconditional Pure Rattle formal proofs that were previously staged but unexecuted on CPU-only hardware.

All GPU runs were executed physically on an owner-leased `NVIDIA GeForce GTX 1650` (4 GB VRAM, SM 7.5 Turing, PyTorch `2.14.1+cu132`, CUDA `13.2`).

## 1. Regression & Physical CUDA Qualification (`12/12` CPU + `10/10` CUDA)

- **Unmodified CPU regression** (`experiments/test_training_agent.py`): **12/12 groups passed** (`51.11 s`), confirming full backward compatibility with the `tiny-causal-byte-transformer-v1` + `synthetic-language-v1` baseline and all negative controls.
- **Physical GTX 1650 CUDA qualification** (`experiments/test_gpu_training_agent.py`, receipt: `experiments/gpu-qualification-receipt.json`): **10/10 groups passed** (`108.83 s`):
  1. **Continuous owner-admitted CUDA (`device="auto"`, `--allow-gpu`)**: `actual_device = "cuda"`, `dev_bpb = 1.0347`, `test_bpb = 1.1754`, `test_top1 = 76.27%`, `max_ref_logit_error = 0.0`, peak VRAM `65.91 MiB` allocated (under `256 MiB` cap).
  2. **Strict CUDA parity (`device="cuda"`, `--allow-gpu`)**: bit-exact match (`model_sha` & `model_optimizer_digest`) vs `auto` CUDA.
  3. **Real mid-CUDA crash (`os._exit(91)`) + autonomous CUDA resume**: crashed a separate worker after computing step `32 -> 40` on GPU before SQLite WAL commit; verified step-32 checkpoint SHA preserved, reclaimed via owner pause/resume, and finished step `32 -> 96` on GTX 1650 with **bit-for-bit identical** `model_sha` (`491b19e64dc8d35d...`), `model_optimizer_digest` (`ccbfb91d69373d61...`), and held-out metrics vs continuous CUDA.
  4. **Physical `CUDA -> CPU` portable checkpoint fallback (`fallback --epoch 2`)**: trained 48 steps on GTX 1650 CUDA, paused, executed `fallback` (recording GTX 1650 in `plan.device_history`), resumed **without `--allow-gpu`**, and finished steps `48 -> 96` on CPU: `dev_bpb = 1.03466497` (`abs_delta = 1.93e-8` vs pure CUDA), `test_bpb = 1.17541785` (`abs_delta = 4.02e-8` vs pure CUDA), `qualified = True` (honestly noting cross-hardware continuation is not bit-identical to pure CUDA).
  5. **Live CUDA controls & isolation**: mid-chunk `pause` rejects stale CUDA completions; stale epochs rejected; `steer` (`target=48, chunk=4`) + `resume` completes cleanly on CUDA; in-flight `cancel` fenced; expired lease reclaimed by a second CUDA worker; two-process CUDA worker race yields exactly 1 commit; single-GPU mutual exclusion blocks a second CUDA goal while the first holds an active CUDA lease; strict `cuda` denied without `--allow-gpu`; corrupted checkpoint rejected on both `fallback` and `tick`; CUDA causal future-token mask check `prefix_max_diff = 0.0` on both 26K and 2.20M architectures.

## 2. Real-World 2.20M Causal Byte Transformer End-to-End on WikiText-2

To move beyond the 26K synthetic grammar control while preserving the closed-allowlist, zero-network security boundary, `src/sgca_transformer_task.py` adds a second fixed allowlisted profile (`gpu-causal-byte-transformer-2m-v1` + `wikitext2-docs-v1`) backed by a bundled SHA-256-verified CC-BY-SA-3.0 WikiText-2 document corpus (`data/wikitext2_docs_v1.json.gz`, `779,429` bytes gzipped; `102` train docs / `1.88 MiB`, `10` disjoint dev docs / `152.6 KiB`, `7` disjoint test docs / `156.0 KiB`; zero cross-split document overlap).

- **Architecture**: 6 layers, `D=192`, `H=6` heads (`head_dim=32`), `FF=512` GELU, `V=256` UTF-8 bytes, `T=128`, `B=32` (`4,096` bytes/step), **`2,201,088` parameters** (FP32 AdamW, deterministic step-indexed warmup + inverse-sqrt LR schedule with zero stateful scheduler drift across crashes/steering).
- **Matched GPU vs 1-thread CPU wall-clock speed** (`experiments/gpu-2m-training-receipt.json`):
  - **GTX 1650 CUDA**: `56.39 ms/step` (`72,641.8 tok/s`)
  - **1-thread CPU**: `1,220.14 ms/step` (`3,357.0 tok/s`)
  - **Measured GPU speedup**: **`21.64x` faster wall-clock**
- **End-to-end durable GPU run (`1,024` steps, `4,194,304` bytes seen, `16` WAL commits + injected `os._exit(91)` GPU crash during chunk `512 -> 576` + autonomous CUDA resume)**:
  - Wall-clock: `168.5 s` total durable training + verification; peak VRAM `437.76 MiB` allocated / `480.0 MiB` reserved (under `1,024 MiB` / `2,048 MiB` process caps).

### Frozen Held-Out WikiText-2 Comparison (155,995 Test Bytes, Identical 128-Byte Causal Windows, Zero Test Leakage)

| Model / Baseline (Train-Only Fitted) | Frozen Dev BPB ↓ | Frozen Test BPB ↓ | Test Top-1 ↑ |
|---|---:|---:|---:|
| Untrained Transformer (Step 0) | 8.1674 | 8.1562 | 0.58% |
| Byte Unigram (Laplace) | 4.6070 | 4.5915 | 19.46% |
| Byte Bigram (add-0.05) | 3.5616 | 3.5696 | 29.62% |
| Byte 4-gram Witten-Bell Backoff | 2.5372 | 2.5333 | 48.76% |
| **Durable GPU Transformer 2.20M (Step 1,024, Post-Crash Resumed)** | **2.3743** | **2.3605** | **52.76%** |

### Held-Out Dev Learning Curve (`gpu-causal-byte-transformer-2m-v1`)

| Step | Bytes Seen | Dev BPB ↓ | Dev Top-1 ↑ | Event |
|---:|---:|---:|---:|---|
| 0 | 0 | 8.1674 | 0.57% | Initial preflight WAL commit |
| 128 | 524,288 | 3.5663 | 29.17% | Durable CUDA chunk 2 |
| 256 | 1,048,576 | 3.2291 | 35.00% | Beats Bigram (`3.5616`) |
| 512 | 2,097,152 | 2.7181 | 45.46% | Pre-crash committed WAL checkpoint |
| *512→576* | *—* | *—* | *—* | *Injected `os._exit(91)` crash before commit -> step-512 SHA intact* |
| 768 | 3,145,728 | 2.4875 | 50.20% | Post-crash GPU resume; beats 4-gram WB (`2.5372`) |
| 1,024 | 4,194,304 | **2.3743** | **52.53%** | Final frozen verify (`test_bpb = 2.3605`, `test_top1 = 52.76%`, `qualified = true`) |

- **Cross-device & export verification**: `CUDA <-> CPU` max forward logit diff on the converged 2.20M model = `8.58e-6` (`argmax_match = true`), causal future-token `prefix_max_diff = 0.0`, live 2.20M CLI `CUDA -> CPU` fallback (`4` CUDA steps -> pause -> `fallback` -> `2` CPU steps without `--allow-gpu`) passed, and the exported portable weights artifact (`sgca_durable_gpu_transformer_2m.pt`, `8,830,468` bytes, `sha256 = e303651d6ceec3fcc160dd345774223439c9e158ecfb50b96e699cc5ae0b0478`, published on Hugging Face at `ScAGI/scagi-counts-agent`) reloads cleanly with strict `torch.load(..., weights_only=True)` and zero custom safe globals.

## 3. Unconditional Pure Rattle Formal Proofs (`ZERO --unproved`)

Source files in `rattle/`: `sgca_durable_gpu_rattle.rt`, `SgcaDurableGpu.antt`, `Lib.antt`, `scagi_durable_gpu_c.c`, `run_durable_gpu_proofs.py` (receipt: `experiments/gpu-rattle-proof-receipt.json`).

- **Pipeline**: `rattle theorem` (`rc=0`) -> `rattle typing` (`rc=0`) -> unconditional native `rattle verdict -O3 --no-fallback` ELF (`63,360` B, `rc=0`, **`unproved_flag_used = false`**, `0` axiom lines) + native cdylib `.so` (`132,208` B) + C11 `-O3 -Werror` reference `.so` (`15,384` B).
- **6 formally proved foreign-caller-safe exports**:
  1. `sgca_durable_artifact_commit_ok` (10-arg transactional WAL commit fencing)
  2. `sgca_gpu_device_admit` (owner-admitted strict CUDA vs auto fallback vs explicit CPU & VRAM floor)
  3. `sgca_gpu_fallback_ok` (paused CUDA + epoch match + valid checkpoint SHA cross-device handover)
  4. `sgca_train_step_transition_ok` (monotonic step progress, exact verify phase transition, checkpoint byte cap, single-GPU mutex)
  5. `sgca_causal_mask_allow` (strict upper-triangular future-token block `key_pos <= query_pos < seq_len`)
  6. `sgca_profile_spec_ok` (closed 2-profile allowlist & claim-budget sufficiency)
- **AnTT geometry lemmas** (`SgcaDurableGpu.antt`): exact parameter count `2,201,088`, FP32+AdamW checkpoint size `< 48 MiB`, `1,024 * 32 * 128 = 4,194,304` byte tokens, VRAM cap ordering, and monotonic progress.
- **3-way bit-exact parity**: `70/70` exact matches (`Python == Pure Rattle -O3 == C11 -Werror`).
- **Negative soundness mutants**: **`8/8` deliberately weakened contracts rejected** (`rc=1`) by `rattle theorem` (skipping epoch, skipping deadline, strict CUDA ignoring owner admission, strict CUDA ignoring VRAM floor, fallback allowing unpaused goal, fallback ignoring corrupt checkpoint, step transition allowing GPU conflict, and causal mask peeking 1 token into the future).

## 4. Honest Scope & Proof Boundaries

- **Trainer scope**: Closed 2-profile allowlist only; no arbitrary user scripts, network downloads, or autonomous GPU rentals.
- **Model scope**: `2.20M` byte-level causal Transformer trained for `4.19M` bytes on `1.88 MiB` of WikiText-2 produces recognizable English syntax and decisively beats unigram, bigram, and 4-gram Witten-Bell baselines on held-out articles, but is a compact qualification checkpoint rather than a general-purpose frontier LLM.
- **Rattle proof boundary**: Rattle formally proves the numeric decision/fencing/masking/budget contracts and AnTT arithmetic bounds; PyTorch CUDA kernels, SQLite C internals, OS process scheduling, and statistical generalization remain outside the proved kernel.
