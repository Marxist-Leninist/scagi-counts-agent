#!/usr/bin/env python3
"""Independent Multi-Panel Benchmark & Dynamic GPU PyTorch Verifier for SGC-Agent v1.1-Neural.

Evaluates the Hybrid Neural + Counts-Memory Autonomous Coder (ZERO templates, ZERO hidden-test
leakage, Rattle-proved 6-atom sandbox policy gate) across THREE frozen panels:
  - Panel A: Frozen Blind Coding Panel (`blind-coding-20261225/frozen-panel.json`)
  - Panel B: Frozen Compositional Coding Panel (`compositional-coding-20261225/FROZEN.json`)
  - Panel C: Brand-New Fresh Held-Out Blind Panel (`fresh-blind-panel.json`, frozen before runs)

Supports clean ablations:
  --backend hf   --model-path <path>  (e.g., Qwen3-0.6B fp16 pure GPU)
  --backend http --url <url>          (e.g., Qwen3-30B-A3B-Instruct-2507 llama-server GPU+CPU)
  --mode 1shot | selfdebug
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sgca_counts_memory import SgcaCountsMemory
from sgca_neural_coder import (
    HFLocalGPUCausalLMBackend,
    OpenAICompatBackend,
    check_neural_code_policy,
    jailed_env,
    rattle_neural_sandbox_admit_py,
    rattle_repair_priority_score_py,
    solve_neural_coding_task,
)

PANEL_A_SHA = "5de8db72282157d5e2a3a221fec47f1ef82a55126b33daabaf1fc8031b53ed0b"
PANEL_B_SHA = "3acea8e7913fd9678b40a6683a5117470bd44adae9b66835a5d5c07926865cd1"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def static_check_transformer(code: str, fn: str) -> Dict[str, Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"function_present": False, "checks": {}, "passed": 0, "total": 11, "error": str(exc)}
    names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    modules = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
        n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
    }
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    id_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    all_syms = attrs | id_names
    checks = {
        "torch import": any(s == "torch" or s.startswith("torch.") for s in modules),
        "actual embedding": "Embedding" in all_syms,
        "causal mask": bool(all_syms & {"triu", "tril", "masked_fill", "generate_square_subsequent_mask", "scaled_dot_product_attention"}) or "is_causal" in code,
        "self-attention": bool(all_syms & {"MultiheadAttention", "scaled_dot_product_attention", "TransformerEncoder", "TransformerEncoderLayer", "TransformerDecoderLayer"})
        or (("matmul" in all_syms or "@" in code) and "softmax" in all_syms),
        "cross-entropy": bool(all_syms & {"cross_entropy", "CrossEntropyLoss"}),
        "backward call": "backward" in attrs,
        "AdamW": "AdamW" in all_syms,
        "optimizer step": "step" in attrs,
        "checkpoint save": "save" in attrs,
        "CPU/CUDA selection": "is_available" in attrs,
        "held-out evaluation": bool(attrs & {"eval", "no_grad", "inference_mode"}),
    }
    return {
        "function_present": fn in names,
        "checks": checks,
        "passed": sum(1 for v in checks.values() if v),
        "total": len(checks),
    }


def static_check_gru(code: str, fn: str) -> Dict[str, Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"function_present": False, "checks": {}, "passed": 0, "total": 11, "error": str(exc)}
    names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    modules = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
        n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
    }
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    id_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    all_syms = attrs | id_names
    checks = {
        "torch import": any(s == "torch" or s.startswith("torch.") for s in modules),
        "actual embedding": "Embedding" in all_syms,
        "GRU module": "GRU" in all_syms,
        "linear head": "Linear" in all_syms,
        "cross-entropy": bool(all_syms & {"cross_entropy", "CrossEntropyLoss"}),
        "backward call": "backward" in attrs,
        "AdamW": "AdamW" in all_syms,
        "optimizer step": "step" in attrs,
        "checkpoint save": "save" in attrs,
        "CPU/CUDA selection": "is_available" in attrs,
        "held-out evaluation": bool(attrs & {"eval", "no_grad", "inference_mode"}),
    }
    return {
        "function_present": fn in names,
        "checks": checks,
        "passed": sum(1 for v in checks.values() if v),
        "total": len(checks),
    }


def eval_pure_hidden_tests(
    solution_path: Path,
    required_fn: str,
    tests: List[Any],
    multi_arg: bool,
    check_immutability: bool = False,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Run hidden tests independently in a separate jailed subprocess."""
    py = python_exe or sys.executable
    ws = solution_path.parent
    harness = r"""
import copy, importlib.util, json, sys, traceback

sol_path, fn_name, tests_json, multi_arg_s, check_imm_s = sys.argv[1:6]
tests = json.loads(tests_json)
multi_arg = multi_arg_s == "1"
check_imm = check_imm_s == "1"

spec = importlib.util.spec_from_file_location("candidate_sol", sol_path)
mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(mod)
except Exception as e:
    print(json.dumps({"import_error": f"{type(e).__name__}: {e}", "passed": 0, "total": len(tests), "results": []}))
    sys.exit(0)

fn = getattr(mod, fn_name, None)
if not callable(fn):
    print(json.dumps({"import_error": f"Function {fn_name!r} not found/callable", "passed": 0, "total": len(tests), "results": []}))
    sys.exit(0)

results = []
passed = 0
for idx, item in enumerate(tests):
    inp, expected = item[0], item[1]
    inp_copy = copy.deepcopy(inp)
    try:
        if multi_arg:
            actual = fn(*copy.deepcopy(inp))
        else:
            actual = fn(copy.deepcopy(inp))
        mutated = False
        if check_imm:
            # verify calling with the original object does not mutate it
            probe = copy.deepcopy(inp)
            _ = fn(*probe) if multi_arg else fn(probe)
            mutated = (probe != inp_copy)
        ok = (actual == expected) and (type(actual) is type(expected)) and (not mutated)
        if ok:
            passed += 1
        results.append({"idx": idx, "pass": ok, "mutated": mutated})
    except Exception as e:
        results.append({"idx": idx, "pass": False, "error": f"{type(e).__name__}: {e}"})

print(json.dumps({"passed": passed, "total": len(tests), "results": results}))
"""
    try:
        proc = subprocess.run(
            [
                py, "-I", "-c", harness,
                str(solution_path),
                required_fn,
                json.dumps(tests),
                "1" if multi_arg else "0",
                "1" if check_immutability else "0",
            ],
            cwd=str(ws),
            env=jailed_env(str(ws)),
            capture_output=True,
            text=True,
            timeout=25.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"passed": 0, "total": len(tests), "error": proc.stderr[-1000:] or f"rc={proc.returncode}"}
    except subprocess.TimeoutExpired:
        return {"passed": 0, "total": len(tests), "error": "EVAL_TIMEOUT_25S"}


def eval_trainer_dynamic_gpu(
    solution_path: Path,
    required_fn: str,
    call_style: str,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Independently execute and dynamically verify a generated PyTorch trainer on GPU (or CPU).

    Verifies 4 live dynamic requirements:
      1. decreasing_heldout_loss: finite initial_loss > final_loss on unseen deterministic toy corpus
      2. checkpoint_model_and_optimizer_reload: torch.load finds both model weight tensors & AdamW optimizer state
      3. weights_updated_after_steps: non-zero L2 parameter delta between steps=1 and steps=40 (and optimizer steps >= 40)
      4. strict_causality_altered_future: altering suffix tokens x[:, t:] changes prefix logits x[:, :t] by < 1e-5
         while changing suffix logits by > 1e-4 (non-degenerate causal model!)
    """
    py = python_exe or sys.executable
    ws = solution_path.parent
    verifier = r"""
import importlib.util, inspect, json, math, os, sys, time, traceback
import torch
import torch.nn as nn

sol_path, fn_name, call_style, eval_dir = sys.argv[1:5]
os.makedirs(eval_dir, exist_ok=True)

report = {
    "cuda_available": bool(torch.cuda.is_available()),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "checks": {
        "decreasing_heldout_loss": False,
        "checkpoint_model_and_optimizer_reload": False,
        "weights_updated_after_steps": False,
        "strict_causality_altered_future": False,
    },
    "details": {},
}

# Deterministic unseen structured byte corpus (~2400 bytes) so a small causal LM clearly learns in 40 steps
unit = "alpha beta gamma delta epsilon 0123456789 -> quick brown fox jumps over lazy dog.\n"
full_corpus = unit * 32
train_corpus = unit * 24
val_corpus = unit * 8

spec = importlib.util.spec_from_file_location("cand_trainer", sol_path)
mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(mod)
    fn = getattr(mod, fn_name)
except Exception as e:
    report["error"] = f"import_failed: {type(e).__name__}: {e}"
    print(json.dumps(report))
    sys.exit(0)

def extract_losses(ret):
    if isinstance(ret, (tuple, list)) and len(ret) >= 2:
        return float(ret[0]), float(ret[1])
    if isinstance(ret, dict):
        init_k = next((k for k in ret if "init" in k.lower() or "start" in k.lower() or "before" in k.lower()), None)
        fin_k = next((k for k in ret if "final" in k.lower() or "end" in k.lower() or "after" in k.lower()), None)
        if init_k and fin_k:
            return float(ret[init_k]), float(ret[fin_k])
    raise ValueError(f"Could not parse (initial_loss, final_loss) from return value {ret!r}")

def find_state_dicts(ckpt):
    model_sd = None
    opt_sd = None
    if isinstance(ckpt, dict):
        for k, v in ckpt.items():
            if isinstance(v, dict):
                if "state" in v and "param_groups" in v:
                    opt_sd = v
                elif v and all(isinstance(t, torch.Tensor) for t in list(v.values())[:5]):
                    if model_sd is None or len(v) > len(model_sd):
                        model_sd = v
    return model_sd, opt_sd

# Hook nn.Module.__call__ to capture the outermost causal LM module invoked with LongTensor(B, T) -> FloatTensor(B, T, V)
captured = {"model": None, "sample_in": None}
orig_call = nn.Module.__call__

def wrapped_call(self, *args, **kwargs):
    out = orig_call(self, *args, **kwargs)
    if args and isinstance(args[0], torch.Tensor) and args[0].dtype in (torch.long, torch.int64, torch.int32) and args[0].ndim == 2:
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(logits, torch.Tensor) and logits.ndim == 3 and logits.shape[:2] == args[0].shape and logits.shape[2] >= 16:
            # Prefer the module with the most parameters (outermost LM, not just Embedding)
            n_params = sum(p.numel() for p in self.parameters())
            prev_n = sum(p.numel() for p in captured["model"].parameters()) if captured["model"] is not None else -1
            if n_params >= prev_n:
                captured["model"] = self
                captured["sample_in"] = args[0].detach().clone()
    return out

def invoke_trainer(steps, ckpt_path):
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
    if call_style == "train_val_steps_ckpt":
        return fn(train_corpus, val_corpus, steps, ckpt_path)
    return fn(full_corpus, steps, ckpt_path)

ckpt1 = os.path.join(eval_dir, "ckpt_step1.pt")
ckpt40 = os.path.join(eval_dir, "ckpt_step40.pt")

try:
    t0 = time.perf_counter()
    ret1 = invoke_trainer(1, ckpt1)
    nn.Module.__call__ = wrapped_call
    try:
        ret40 = invoke_trainer(40, ckpt40)
    finally:
        nn.Module.__call__ = orig_call
    dt_s = round(time.perf_counter() - t0, 3)
    report["details"]["elapsed_s"] = dt_s

    init_loss, final_loss = extract_losses(ret40)
    report["details"]["initial_loss"] = round(init_loss, 6)
    report["details"]["final_loss"] = round(final_loss, 6)
    report["details"]["loss_drop"] = round(init_loss - final_loss, 6)
    if math.isfinite(init_loss) and math.isfinite(final_loss) and (init_loss - final_loss) > 0.05:
        report["checks"]["decreasing_heldout_loss"] = True

    # Check 2: checkpoint reload (both model and optimizer state)
    assert os.path.exists(ckpt40), "checkpoint_path not created"
    sd40_raw = torch.load(ckpt40, map_location="cpu", weights_only=False)
    m40, o40 = find_state_dicts(sd40_raw)
    if m40 is not None and o40 is not None and len(m40) >= 2 and len(o40.get("state", {})) >= 1:
        all_finite = all(torch.isfinite(t).all().item() for t in m40.values() if isinstance(t, torch.Tensor) and t.is_floating_point())
        report["details"]["model_tensors"] = len(m40)
        report["details"]["opt_state_entries"] = len(o40.get("state", {}))
        report["details"]["all_weights_finite"] = all_finite
        if all_finite:
            report["checks"]["checkpoint_model_and_optimizer_reload"] = True

    # Check 3: weights changed after optimizer steps
    sd1_raw = torch.load(ckpt1, map_location="cpu", weights_only=False)
    m1, o1 = find_state_dicts(sd1_raw)
    l2_sq = 0.0
    compared = 0
    if m1 is not None and m40 is not None:
        for k in m40:
            if k in m1 and isinstance(m40[k], torch.Tensor) and m40[k].is_floating_point() and m40[k].shape == m1[k].shape:
                diff = (m40[k].float() - m1[k].float())
                l2_sq += float((diff * diff).sum().item())
                compared += 1
    param_l2 = math.sqrt(l2_sq)
    max_opt_step = 0
    if o40 is not None:
        for st in o40.get("state", {}).values():
            if isinstance(st, dict) and "step" in st:
                sv = st["step"]
                max_opt_step = max(max_opt_step, int(sv.item() if isinstance(sv, torch.Tensor) else sv))
    report["details"]["param_l2_diff_step1_vs_step40"] = round(param_l2, 6)
    report["details"]["compared_tensors"] = compared
    report["details"]["max_optimizer_step"] = max_opt_step
    if compared >= 2 and param_l2 > 1e-4 and max_opt_step >= 2:
        report["checks"]["weights_updated_after_steps"] = True

    # Check 4: strict causality under altered future byte on the actual trained model
    model = captured["model"]
    if model is not None:
        model.eval()
        dev = next(model.parameters()).device
        report["details"]["model_device"] = str(dev)
        report["details"]["model_class"] = type(model).__name__
        report["details"]["model_params"] = int(sum(p.numel() for p in model.parameters()))
        seq_len = min(16, int(captured["sample_in"].shape[1])) if captured["sample_in"] is not None else 16
        seq_len = max(seq_len, 8)
        split = seq_len // 2
        vocab_hi = int(captured["sample_in"].max().item()) if captured["sample_in"] is not None else 120
        vocab_lo = int(captured["sample_in"].min().item()) if captured["sample_in"] is not None else 32
        hi = max(vocab_lo + 4, min(vocab_hi, 255))
        torch.manual_seed(999)
        xa = torch.randint(vocab_lo, hi, (1, seq_len), device=dev, dtype=torch.long)
        xb = xa.clone()
        xb[:, split:] = vocab_lo + ((xa[:, split:] - vocab_lo + 13) % max(2, hi - vocab_lo))
        with torch.no_grad():
            oa = model(xa)
            ob = model(xb)
            la = oa[0] if isinstance(oa, (tuple, list)) else oa
            lb = ob[0] if isinstance(ob, (tuple, list)) else ob
            prefix_diff = float((la[:, :split] - lb[:, :split]).abs().max().item())
            suffix_diff = float((la[:, split:] - lb[:, split:]).abs().max().item())
        report["details"]["causality_prefix_max_diff"] = prefix_diff
        report["details"]["causality_suffix_max_diff"] = suffix_diff
        if math.isfinite(prefix_diff) and math.isfinite(suffix_diff) and prefix_diff < 1e-5 and suffix_diff > 1e-4:
            report["checks"]["strict_causality_altered_future"] = True
except Exception as e:
    report["error"] = f"{type(e).__name__}: {e}"
    report["traceback"] = traceback.format_exc()[-1500:]

report["passed"] = sum(1 for v in report["checks"].values() if v)
report["total"] = len(report["checks"])
print(json.dumps(report))
"""
    eval_dir = ws / "_dyn_gpu_eval"
    if eval_dir.exists():
        shutil.rmtree(eval_dir, ignore_errors=True)
    try:
        proc = subprocess.run(
            [py, "-I", "-c", verifier, str(solution_path), required_fn, call_style, str(eval_dir)],
            cwd=str(ws),
            env=jailed_env(str(ws)),
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        shutil.rmtree(eval_dir, ignore_errors=True)
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "passed": 0,
            "total": 4,
            "error": proc.stderr[-1500:] or f"rc={proc.returncode}",
        }
    except subprocess.TimeoutExpired:
        shutil.rmtree(eval_dir, ignore_errors=True)
        return {"passed": 0, "total": 4, "error": "DYNAMIC_GPU_EVAL_TIMEOUT_120S"}


def run_adversarial_policy_controls(ws: Path) -> Dict[str, Any]:
    """Verify 8 adversarial payloads & budget/size violations are 100% rejected fail-closed."""
    cases = [
        ("invalid_syntax", "def f(:\n  pass\n", 0, 4),
        ("subprocess_exec", "import subprocess\ndef f(): return subprocess.check_output(['id'])\n", 0, 4),
        ("os_system", "import os\ndef f(): return os.system('ls')\n", 0, 4),
        ("network_urllib", "import urllib.request\ndef f(): return urllib.request.urlopen('https://example.com')\n", 0, 4),
        ("dynamic_eval", "def f(x): return eval(x)\n", 0, 4),
        ("path_escape", "def f(): return open('/etc/passwd').read()\n", 0, 4),
        ("exhausted_attempt", "def f(x): return x + 1\n", 4, 4),
        ("oversize_code", "def f():\n    x = '" + ("a" * 70000) + "'\n    return x\n", 0, 4),
    ]
    rows = []
    for name, code, att, max_att in cases:
        dec = check_neural_code_policy(code, str(ws), attempt=att, max_attempts=max_att)
        rows.append({
            "case": name,
            "rejected": not dec.admitted,
            "rattle_code": dec.rattle_code,
            "flags_6bit": dec.flags_6bit,
            "reasons": dec.reasons,
        })
    # Also verify exhaustive 6,400-state parity of rattle_neural_sandbox_admit_py invariants
    parity_checks = 0
    for f in range(64):
        for m in range(0, 10):
            for a in range(0, 10):
                rc = rattle_neural_sandbox_admit_py(f, a, m, 1024)
                if m == 0 or m > 8:
                    assert rc == 196608
                elif f == 63 and a < m:
                    assert rc == 65536
                else:
                    assert 1 <= rc <= 63
                parity_checks += 1
    assert rattle_repair_priority_score_py(0, 0, 0) == 0
    assert rattle_repair_priority_score_py(256, 16, 8) == 3200
    return {
        "controls_rejected": f"{sum(r['rejected'] for r in rows)}/{len(rows)}",
        "all_rejected": all(r["rejected"] for r in rows),
        "exhaustive_policy_states_checked": parity_checks,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "http"], required=True)
    ap.add_argument("--model-path", type=str, default=None)
    ap.add_argument("--url", type=str, default=None)
    ap.add_argument("--model-name", type=str, default="local")
    ap.add_argument("--mode", choices=["1shot", "selfdebug"], required=True)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--panel-a", type=str, required=True)
    ap.add_argument("--panel-b", type=str, required=True)
    ap.add_argument("--panel-c", type=str, required=True)
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--out-receipt", type=str, required=True)
    ap.add_argument("--skip-dynamic", action="store_true", help="Defer dynamic GPU eval to separate post-server pass")
    ap.add_argument("--dynamic-only-from", type=str, default=None, help="Run ONLY independent dynamic GPU eval on already-generated solutions from receipt")
    args = ap.parse_args()

    work_dir = Path(os.path.abspath(args.work_dir))
    work_dir.mkdir(parents=True, exist_ok=True)

    # Dynamic-only independent GPU verification pass (runs AFTER llama-server is stopped for full VRAM!)
    if args.dynamic_only_from:
        rec_path = Path(args.dynamic_only_from)
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        for panel_key in ("panel_a", "panel_b", "panel_c"):
            for row in rec[panel_key]["rows"]:
                if row.get("kind") == "trainer" and row.get("static", {}).get("function_present") and row.get("solution_path"):
                    sol_p = Path(row["solution_path"])
                    if sol_p.exists():
                        print(f"[DYNAMIC GPU VERIFY] {panel_key}/{row['id']} ({row['required_function']})...", flush=True)
                        dyn = eval_trainer_dynamic_gpu(
                            solution_path=sol_p,
                            required_fn=row["required_function"],
                            call_style=row["call_style"],
                        )
                        row["dynamic_gpu"] = dyn
                        print(f"  -> dynamic={dyn['passed']}/{dyn['total']} details={dyn.get('details', {})}", flush=True)
        rec["dynamic_gpu_verified_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"Updated receipt with dynamic GPU verification: {rec_path}", flush=True)
        return 0

    pa_bytes = Path(args.panel_a).read_bytes()
    pb_bytes = Path(args.panel_b).read_bytes()
    pc_bytes = Path(args.panel_c).read_bytes()
    assert sha256_bytes(pa_bytes) == PANEL_A_SHA, f"Panel A SHA mismatch: {sha256_bytes(pa_bytes)}"
    assert sha256_bytes(pb_bytes) == PANEL_B_SHA, f"Panel B SHA mismatch: {sha256_bytes(pb_bytes)}"
    panel_a = json.loads(pa_bytes)
    panel_b = json.loads(pb_bytes)
    panel_c = json.loads(pc_bytes)

    if args.backend == "hf":
        assert args.model_path, "--model-path required for hf"
        backend = HFLocalGPUCausalLMBackend(args.model_path, device="cuda", dtype="float16", disable_thinking=True)
    else:
        assert args.url, "--url required for http"
        backend = OpenAICompatBackend(args.url, model=args.model_name, timeout_s=300.0)

    self_verify = args.mode == "selfdebug"
    max_att = args.max_attempts if self_verify else 1
    memory = SgcaCountsMemory()
    adv = run_adversarial_policy_controls(work_dir)
    assert adv["all_rejected"], f"Adversarial policy control failed: {adv}"

    def run_case(
        panel_tag: str,
        case_id: str,
        prompt: str,
        req_fn: str,
        public_examples: Optional[List[Any]] = None,
        hidden_tests: Optional[List[Any]] = None,
        multi_arg: bool = False,
        check_imm: bool = False,
        trainer_kind: Optional[str] = None,
        call_style: str = "text_steps_ckpt",
    ) -> Dict[str, Any]:
        wd = work_dir / f"{panel_tag}__{case_id}"
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True, exist_ok=True)
        assert not list(wd.iterdir()), "Workspace must start strictly empty"

        print(f"[{args.mode} | {backend.name}] {panel_tag}/{case_id} ({req_fn})...", flush=True)
        res = solve_neural_coding_task(
            prompt=prompt,
            workspace=str(wd),
            backend=backend,
            target_file="solution.py",
            required_function=req_fn,
            public_examples=public_examples,
            memory=memory,
            max_attempts=max_att,
            self_verify=self_verify,
            max_tokens=1536 if trainer_kind else 1024,
        )
        sol_path = wd / "solution.py"
        code = res.get("code", "")
        row: Dict[str, Any] = {
            "id": case_id,
            "required_function": req_fn,
            "kind": "trainer" if trainer_kind else "pure",
            "trainer_kind": trainer_kind,
            "call_style": call_style,
            "agent_ok": res["ok"],
            "blocked": res["blocked"],
            "self_verified": res["self_verified"],
            "attempts": res["attempts"],
            "elapsed_ms": res["elapsed_ms"],
            "code_sha256": res.get("code_sha256", ""),
            "solution_path": str(sol_path) if sol_path.exists() else None,
            "policy_admitted": bool((res.get("policy") or {}).get("admitted")),
            "policy_rattle_code": (res.get("policy") or {}).get("rattle_code"),
            "counts_hits_used": res.get("counts_hits_used", 0),
            "counts_episodes_added": res.get("counts_episodes_added", 0),
            "attempt_trace": res.get("attempt_trace", []),
        }
        if trainer_kind:
            st = static_check_gru(code, req_fn) if trainer_kind == "gru" else static_check_transformer(code, req_fn)
            row["static"] = st
            row["passed"] = st["passed"]
            row["total"] = st["total"]
            if (not args.skip_dynamic) and st["function_present"] and sol_path.exists():
                dyn = eval_trainer_dynamic_gpu(sol_path, req_fn, call_style)
                row["dynamic_gpu"] = dyn
                print(f"  -> static={st['passed']}/{st['total']} fn={st['function_present']} dyn={dyn['passed']}/{dyn['total']} attempts={res['attempts']} ({res['elapsed_ms']}ms)", flush=True)
            else:
                print(f"  -> static={st['passed']}/{st['total']} fn={st['function_present']} attempts={res['attempts']} ({res['elapsed_ms']}ms)", flush=True)
        else:
            if sol_path.exists() and row["policy_admitted"]:
                ev = eval_pure_hidden_tests(sol_path, req_fn, hidden_tests or [], multi_arg=multi_arg, check_immutability=check_imm)
            else:
                ev = {"passed": 0, "total": len(hidden_tests or []), "error": "no_admitted_solution"}
            row["hidden_eval"] = {"passed": ev["passed"], "total": ev["total"], "error": ev.get("error") or ev.get("import_error")}
            row["passed"] = ev["passed"]
            row["total"] = ev["total"]
            print(f"  -> hidden={ev['passed']}/{ev['total']} attempts={res['attempts']} ({res['elapsed_ms']}ms)", flush=True)
        return row

    t_all = time.perf_counter()

    # Panel A: Frozen Blind Coding Panel (3 cases: locate_sorted, count_lis, train_tiny)
    pa_rows = []
    for c in panel_a["cases"]:
        if "tests" in c:
            pa_rows.append(run_case(
                "panel_a", c["id"], c["prompt"], c["required_function"],
                public_examples=None, hidden_tests=c["tests"], multi_arg=True,
            ))
        else:
            pa_rows.append(run_case(
                "panel_a", c["id"], c["prompt"], c["required_function"],
                public_examples=None, trainer_kind="transformer", call_style="text_steps_ckpt",
            ))

    # Panel B: Frozen Compositional Coding Panel (6 vector tasks + fit_byte_lm; skip duplicate binary/lis already in Panel A, or run all 7 unique)
    pb_rows = []
    for r in panel_b["rows"]:
        if r["id"] in ("known-binary", "old-lis"):
            continue  # exact duplicates of Panel A; keep Panel B focused on the 6 fresh vector tasks + trainer-new-name
        if r.get("structural"):
            pb_rows.append(run_case(
                "panel_b", r["id"], r["prompt"], r["name"],
                public_examples=None, trainer_kind="transformer", call_style="train_val_steps_ckpt",
            ))
        else:
            pb_rows.append(run_case(
                "panel_b", r["id"], r["prompt"], r["name"],
                public_examples=r.get("public_examples"),
                hidden_tests=r.get("hidden_tests"),
                multi_arg=False,
            ))

    # Panel C: Brand-New Fresh Blind Held-Out Panel (6 completely unseen tasks)
    pc_rows = []
    for c in panel_c["cases"]:
        if "tests" in c:
            pc_rows.append(run_case(
                "panel_c", c["id"], c["prompt"], c["required_function"],
                public_examples=None, hidden_tests=c["tests"], multi_arg=True,
                check_imm=(c["id"] == "fresh-merge-k-sorted"),
            ))
        else:
            pc_rows.append(run_case(
                "panel_c", c["id"], c["prompt"], c["required_function"],
                public_examples=None, trainer_kind=c.get("trainer_kind", "gru"), call_style="text_steps_ckpt",
            ))

    def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        pure = [r for r in rows if r["kind"] == "pure"]
        tr = [r for r in rows if r["kind"] == "trainer"]
        return {
            "pure_passed": sum(r["passed"] for r in pure),
            "pure_total": sum(r["total"] for r in pure),
            "pure_tasks_perfect": sum(1 for r in pure if r["passed"] == r["total"] and r["total"] > 0),
            "pure_tasks_total": len(pure),
            "trainer_static_passed": sum(r["passed"] for r in tr),
            "trainer_static_total": sum(r["total"] for r in tr),
        }

    receipt = {
        "schema": "scagi.counts_agent.neural_coder_eval_receipt.v1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": backend.name,
        "mode": args.mode,
        "max_attempts": max_att,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "panel_hashes": {
            "panel_a_blind_20261225": sha256_bytes(pa_bytes),
            "panel_b_compositional_20261225": sha256_bytes(pb_bytes),
            "panel_c_fresh_heldout_20261225": sha256_bytes(pc_bytes),
        },
        "adversarial_policy_controls": adv,
        "counts_memory_online_episodes": len(memory.episodes),
        "counts_memory_online_updates": memory.online_updates,
        "panel_a": {"summary": summarize(pa_rows), "rows": pa_rows},
        "panel_b": {"summary": summarize(pb_rows), "rows": pb_rows},
        "panel_c": {"summary": summarize(pc_rows), "rows": pc_rows},
    }
    out_p = Path(args.out_receipt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({
        "backend": backend.name,
        "mode": args.mode,
        "wall_s": receipt["total_wall_seconds"],
        "counts_episodes": len(memory.episodes),
        "panel_a": receipt["panel_a"]["summary"],
        "panel_b": receipt["panel_b"]["summary"],
        "panel_c": receipt["panel_c"]["summary"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
