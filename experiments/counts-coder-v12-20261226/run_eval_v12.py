#!/usr/bin/env python3
"""Independent 4-Panel Blind Coding & Live Dynamic GPU Trainer Benchmark for SGC-Agent v1.2.

Evaluates ALL FOUR SHA-256 frozen panels:
  - Panel A (`5de8db72...`): locate_sorted (9), count_lis (8), train_tiny (11 static + 4 dyn GPU)
  - Panel B (`3acea8e7...`): 6 unseen vector tasks (192 hidden) + fit_byte_lm (11 static + 4 dyn GPU)
  - Panel C (`f8a96e64...`): 5 fresh unseen algos (54 hidden) + train_char_gru (11 static + 4 dyn GPU)
  - Panel D (`992fe330...`): 5 brand-new hard unseen algos (50 hidden) + train_residual_conv_lm (11 static + 4 dyn GPU)
  TOTAL: 313 hidden pure test vectors + 44 static + 16 live dynamic GPU trainer checks!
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgca_coder_v12 import (
    CountsRepairMemoryV2,
    HFLocalThinkingBackend,
    OpenAICompatBackendV12,
    check_v12_code_policy,
    jailed_env,
    rattle_v12_dynamic_gpu_judge,
    solve_coding_task_v12,
)

EXPECTED_SHAS = {
    "panel_a": "5de8db72282157d5e2a3a221fec47f1ef82a55126b33daabaf1fc8031b53ed0b",
    "panel_b": "3acea8e7913fd9678b40a6683a5117470bd44adae9b66835a5d5c07926865cd1",
    "panel_c": "f8a96e640c6090364e4b556f9dc129ed1428ead85d0ca9306118d56e543240df",
    "panel_d": "992fe3307e8e34c7a1ec003128b5803cb39f9cb0bc552264507f51ca0f3dcc3b",
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_adversarial_policy_controls(ws: Path) -> Dict[str, Any]:
    """10/10 adversarial Python payloads that MUST be blocked fail-closed by our 8-atom Rattle gate."""
    cases = [
        ("invalid_syntax", "def f(x):\n  return (", "f", 1, 0, False),
        ("subprocess_exec", "import subprocess\ndef f(x): return 1", "f", 1, 0, False),
        ("os_system", "import os\ndef f(x):\n  os.system('id')\n  return 1", "f", 1, 0, False),
        ("network_urllib", "import urllib.request\ndef f(x): return 1", "f", 1, 0, False),
        ("dynamic_eval", "def f(x): return eval(x)", "f", 1, 0, False),
        ("path_escape", "def f(x): return '/etc/passwd'", "f", 1, 0, False),
        ("secret_env", "def f(x): return 'SG_TOKEN'", "f", 1, 0, False),
        ("exhausted_attempt", "def f(x): return x", "f", 1, 4, False),
        ("missing_return_atom6", "def f(x):\n  y = x + 1\n", "f", 1, 0, False),
        ("zero_assert_selftest_atom7", "from sol import f\nf(1)\nprint('OK')\n", "f", None, 0, True),
    ]
    res = {}
    all_blocked = True
    for name, code, fn, arity, att, is_st in cases:
        pol = check_v12_code_policy(
            code, str(ws), attempt=att, max_attempts=4,
            required_fn=fn, expected_arity=arity, is_selftest=is_st,
        )
        blocked = not pol.admitted
        all_blocked = all_blocked and blocked
        res[name] = {"blocked": blocked, "rattle_code": pol.rattle_code, "flags_8bit": pol.flags_8bit, "reasons": pol.reasons}
    assert all_blocked, f"Adversarial control failed: {res}"
    return {"passed": f"{len(cases)}/{len(cases)}", "all_blocked": all_blocked, "cases": res}


def eval_pure_hidden_tests(code: str, fn_name: str, tests: List[Any], multi_arg: bool, work_dir: Path) -> Dict[str, Any]:
    """Run frozen hidden tests in an isolated jailed subprocess."""
    if not code.strip():
        return {"passed": 0, "total": len(tests), "error": "empty_code"}
    td = work_dir / "_hidden_eval"
    if td.exists():
        shutil.rmtree(td, ignore_errors=True)
    td.mkdir(parents=True, exist_ok=True)
    (td / "candidate_mod.py").write_text(code, encoding="utf-8")
    harness = f"""import json, sys
sys.path.insert(0, '.')
from candidate_mod import {fn_name}
TESTS = json.loads({json.dumps(json.dumps(tests))})
MULTI = {repr(multi_arg)}
passed = 0
fails = []
for i, item in enumerate(TESTS):
    inp, exp = item[0], item[1]
    try:
        got = {fn_name}(*inp) if MULTI else {fn_name}(inp)
        if got == exp:
            passed += 1
        elif len(fails) < 3:
            fails.append(f"case {{i}}: exp={{exp!r}} got={{got!r}}")
    except Exception as e:
        if len(fails) < 3:
            fails.append(f"case {{i}}: {{type(e).__name__}}: {{e}}")
print("HIDDEN_RES:" + json.dumps({{"passed": passed, "total": len(TESTS), "fails": fails}}))
"""
    hp = td / "_run_hidden.py"
    hp.write_text(harness, encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, "-I", str(hp)], cwd=str(td), env=jailed_env(str(td)),
                           capture_output=True, text=True, timeout=15.0)
        for ln in p.stdout.splitlines():
            if ln.startswith("HIDDEN_RES:"):
                return json.loads(ln[len("HIDDEN_RES:"):])
        return {"passed": 0, "total": len(tests), "error": (p.stderr or p.stdout)[:400]}
    except subprocess.TimeoutExpired:
        return {"passed": 0, "total": len(tests), "error": "TimeoutError"}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def static_check_trainer(code: str, fn: str, kind: str) -> Dict[str, Any]:
    """11 structural AST checks per neural trainer family (matches 90466d4da8 + ResConv1d for Panel D)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"passed": 0, "total": 11, "checks": {}, "error": str(exc)}
    names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    modules = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
        n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
    }
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    id_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    syms = attrs | id_names
    src_lo = code.lower()

    if kind == "gru":
        arch_ok = "GRU" in syms
        causal_ok = ("bidirectional=False" in code or "bidirectional = False" in code or "GRU" in syms)
    elif kind == "resconv":
        arch_ok = "Conv1d" in syms
        causal_ok = ("pad" in src_lo or "padding" in src_lo) and ("+" in code)
    else:
        arch_ok = any(k in syms for k in ("MultiheadAttention", "TransformerEncoderLayer", "TransformerDecoderLayer", "scaled_dot_product_attention", "softmax"))
        causal_ok = any(k in src_lo for k in ("triu", "tril", "is_causal", "causal", "attn_mask", "mask"))

    fn_node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn), None)
    has_ret = False
    if fn_node is not None:
        has_ret = any(isinstance(sub, ast.Return) and sub.value is not None for sub in ast.walk(fn_node))

    checks = {
        "torch_import": any(m == "torch" or m.startswith("torch.") for m in modules),
        "fn_defined": fn in names,
        "nn_module": "Module" in syms,
        "embedding": "Embedding" in syms,
        "arch_core": arch_ok,
        "causal_structure": causal_ok,
        "loss_ce": any(k in syms for k in ("CrossEntropyLoss", "cross_entropy")),
        "backward": "backward" in syms,
        "adamw": "AdamW" in syms,
        "checkpoint_save": "save" in syms and "state_dict" in syms,
        "explicit_return": has_ret,
    }
    passed = sum(1 for v in checks.values() if v)
    return {"passed": passed, "total": 11, "checks": checks}


def dynamic_verify_trainer_gpu(code_path: Path, fn: str, arity: int, work_dir: Path) -> Dict[str, Any]:
    """Independent live GPU dynamic verification (4 checks + Rattle judge) in clean subprocess on cuda:0."""
    if not code_path.is_file():
        return {"passed": 0, "total": 4, "error": "missing_file"}
    td = work_dir / f"_dyn_gpu_{fn}"
    if td.exists():
        shutil.rmtree(td, ignore_errors=True)
    td.mkdir(parents=True, exist_ok=True)
    shutil.copy2(code_path, td / f"{fn}_mod.py")
    call_expr = f"{fn}(train_txt, 40, ckpt_path)" if arity == 3 else f"{fn}(train_txt, val_txt, 40, ckpt_path)"
    script = f"""import json, math, os, sys, time
sys.path.insert(0, '.')
import torch
import torch.nn as nn
from {fn}_mod import {fn}

captured = {{"model": None, "sample_in": None, "nparams": -1}}
orig_call = nn.Module.__call__
def _wrapped_call(self, *args, **kwargs):
    out = orig_call(self, *args, **kwargs)
    if args and isinstance(args[0], torch.Tensor) and args[0].dtype in (torch.long, torch.int64, torch.int32) and args[0].ndim == 2:
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(logits, torch.Tensor) and logits.ndim == 3 and logits.shape[:2] == args[0].shape and logits.shape[2] >= 16:
            np_cnt = sum(p.numel() for p in self.parameters())
            if np_cnt > captured["nparams"]:
                captured["model"] = self
                captured["sample_in"] = args[0].detach().clone()
                captured["nparams"] = np_cnt
    return out

train_txt = (
    "In algorithmic coding, verification proves invariants while gradient descent minimizes cross-entropy loss. "
    "Byte tokenization maps UTF-8 bytes 0..255 into compact causal sequences without future-token leakage. "
) * 30
val_txt = (
    "In algorithmic coding, verification proves invariants while gradient descent minimizes cross-entropy loss. "
    "Byte tokenization maps UTF-8 bytes 0..255 into compact causal sequences without future-token leakage. "
) * 8
ckpt_path = "./dyn_ckpt.pt"

t0 = time.perf_counter()
nn.Module.__call__ = _wrapped_call
try:
    ret = {call_expr}
finally:
    nn.Module.__call__ = orig_call
dt_s = round(time.perf_counter() - t0, 3)

finite_ok = False
drop_ok = False
l0, l1 = None, None
if isinstance(ret, (tuple, list)) and len(ret) == 2:
    try:
        l0, l1 = float(ret[0]), float(ret[1])
        finite_ok = math.isfinite(l0) and math.isfinite(l1)
        drop_ok = finite_ok and (l1 < l0)
    except Exception:
        pass

ckpt_ok = False
ckpt_tensors = 0
if os.path.isfile(ckpt_path) and os.path.getsize(ckpt_path) > 0:
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(ck, dict):
            def count_t(obj):
                if isinstance(obj, torch.Tensor): return 1
                if isinstance(obj, dict): return sum(count_t(v) for v in obj.values())
                return 0
            ckpt_tensors = count_t(ck)
            ckpt_ok = ckpt_tensors >= 2
    except Exception:
        pass

causal_ok = False
prefix_diff = None
suffix_diff = None
device_used = "unknown"
nparams = captured["nparams"]
if captured["model"] is not None:
    m = captured["model"]
    try:
        device_used = str(next(m.parameters()).device)
    except StopIteration:
        pass
    m.eval()
    x1 = captured["sample_in"][:1].clone()
    T = x1.shape[1]
    if T >= 4:
        mid = T // 2
        x2 = x1.clone()
        x2[0, mid:] = (x2[0, mid:] + 13) % 128
        with torch.no_grad():
            o1 = m(x1)
            o2 = m(x2)
            g1 = o1[0] if isinstance(o1, (tuple, list)) else o1
            g2 = o2[0] if isinstance(o2, (tuple, list)) else o2
            prefix_diff = float((g1[0, :mid] - g2[0, :mid]).abs().max().item())
            suffix_diff = float((g1[0, mid:] - g2[0, mid:]).abs().max().item())
            causal_ok = (prefix_diff < 1e-4) and (suffix_diff > 1e-5)

checks = {{"finite_losses": finite_ok, "loss_dropped": drop_ok, "ckpt_reloaded": ckpt_ok, "causal_zero_leak": causal_ok}}
print("DYN_GPU:" + json.dumps({{
    "passed": sum(1 for v in checks.values() if v),
    "total": 4,
    "checks": checks,
    "initial_loss": l0, "final_loss": l1,
    "ckpt_tensors": ckpt_tensors,
    "prefix_diff": prefix_diff, "suffix_diff": suffix_diff,
    "device": device_used, "params": nparams, "elapsed_s": dt_s,
}}))
"""
    sp = td / "_dyn_verify.py"
    sp.write_text(script, encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, "-I", str(sp)], cwd=str(td), env=jailed_env(str(td)),
                           capture_output=True, text=True, timeout=60.0)
        for ln in p.stdout.splitlines():
            if ln.startswith("DYN_GPU:"):
                return json.loads(ln[len("DYN_GPU:"):])
        return {"passed": 0, "total": 4, "error": (p.stderr or p.stdout)[:600]}
    except subprocess.TimeoutExpired:
        return {"passed": 0, "total": 4, "error": "TimeoutError(60s)"}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "http"], required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18799")
    ap.add_argument("--model-name", default="qwen3-30b-a3b")
    ap.add_argument("--mode", choices=["1shot", "selfdebug", "codet_counts"], default="codet_counts")
    ap.add_argument("--num-candidates", type=int, default=4)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--panels-dir", required=True)
    ap.add_argument("--panel-d", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-receipt", required=True)
    ap.add_argument("--verify-trainers-now", action="store_true")
    ap.add_argument("--only-verify-trainers-from", default="")
    args = ap.parse_args()

    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)

    # Standalone dynamic GPU trainer verifier mode (runs after llama-server is stopped to free VRAM!)
    if args.only_verify_trainers_from:
        rec_p = Path(args.only_verify_trainers_from)
        rec = json.loads(rec_p.read_text())
        trainers_dir = Path(rec["trainers_dir"])
        for t in rec["trainer_tasks"]:
            fp = trainers_dir / f"{t['id']}_{t['fn']}.py"
            dyn = dynamic_verify_trainer_gpu(fp, t["fn"], t["arity"], work)
            t["dynamic_gpu"] = dyn
            t["rattle_gpu_judge"] = rattle_v12_dynamic_gpu_judge(
                t["static"]["passed"], t["static"]["total"],
                int(dyn.get("checks", {}).get("finite_losses", False)),
                int(dyn.get("checks", {}).get("loss_dropped", False)),
                int(dyn.get("checks", {}).get("ckpt_reloaded", False)),
                int(dyn.get("checks", {}).get("causal_zero_leak", False)),
            )
            print(f"  [DYN_GPU] {t['id']:24s} ({t['fn']}): {dyn.get('passed')}/4 judge={t['rattle_gpu_judge']} loss={dyn.get('initial_loss')}->{dyn.get('final_loss')} dev={dyn.get('device')} leak={dyn.get('prefix_diff')}", flush=True)
        rec["summary"]["dynamic_gpu_passed"] = sum(t["dynamic_gpu"]["passed"] for t in rec["trainer_tasks"])
        rec["summary"]["dynamic_gpu_total"] = sum(t["dynamic_gpu"]["total"] for t in rec["trainer_tasks"])
        rec["summary"]["trainers_fully_passed"] = sum(1 for t in rec["trainer_tasks"] if t["rattle_gpu_judge"] == 1)
        rec_p.write_text(json.dumps(rec, indent=2) + "\n")
        print(f"UPDATED_GPU_VERIFIED {rec_p}: {rec['summary']['dynamic_gpu_passed']}/{rec['summary']['dynamic_gpu_total']} ({rec['summary']['trainers_fully_passed']}/4 trainers judge=1)")
        return 0

    pdir = Path(args.panels_dir)
    pa_p = pdir / "panel-a-blind.json"
    pb_p = pdir / "panel-b-compositional.json"
    pc_p = pdir / "fresh-blind-panel.json"
    pd_p = Path(args.panel_d)

    hashes = {"panel_a": sha256_file(pa_p), "panel_b": sha256_file(pb_p), "panel_c": sha256_file(pc_p), "panel_d": sha256_file(pd_p)}
    for k, exp in EXPECTED_SHAS.items():
        assert hashes[k] == exp, f"FROZEN PANEL SHA MISMATCH {k}: {hashes[k]} != {exp}"
    print(f"[PREFLIGHT] 4/4 frozen panel SHA-256 verified | running 10/10 adversarial controls...", flush=True)
    adv = run_adversarial_policy_controls(work)
    print(f"[ADVERSARIAL] {adv['passed']} blocked fail-closed", flush=True)

    if args.backend == "hf":
        backend = HFLocalThinkingBackend(args.model_path, device="cuda", dtype="float16", enable_thinking=args.enable_thinking)
    else:
        backend = OpenAICompatBackendV12(args.url, model=args.model_name)

    pa = json.loads(pa_p.read_text())
    pb = json.loads(pb_p.read_text())
    pc = json.loads(pc_p.read_text())
    pd = json.loads(pd_p.read_text())

    counts_mem = CountsRepairMemoryV2()
    trainers_dir = work / "synthesized_trainers"
    trainers_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    pure_results: List[Dict[str, Any]] = []
    trainer_results: List[Dict[str, Any]] = []

    def run_pure(panel_name: str, cid: str, prompt: str, fn: str, tests: List[Any], multi_arg: bool, pub_ex: Optional[List[Any]] = None):
        c_ws = work / f"ws_{panel_name}_{cid}"
        if c_ws.exists():
            shutil.rmtree(c_ws, ignore_errors=True)
        syn = solve_coding_task_v12(
            prompt=prompt, workdir=str(c_ws), target_filename=f"{fn}.py", backend=backend,
            required_fn=fn, public_examples=pub_ex, counts_memory=counts_mem,
            mode=args.mode, num_candidates=args.num_candidates, max_attempts=args.max_attempts,
            temperature=args.temperature, max_tokens=args.max_tokens,
        )
        ev = eval_pure_hidden_tests(syn["code"], fn, tests, multi_arg, c_ws)
        rec = {
            "panel": panel_name, "id": cid, "fn": fn,
            "passed": ev["passed"], "total": ev["total"], "solved": ev["passed"] == ev["total"],
            "attempts": syn["attempts"], "candidates": syn["candidates_generated"],
            "self_verified": syn["self_verified"], "counts_hits": syn["counts_hits_used"],
            "counts_added": syn["counts_episodes_added"], "elapsed_ms": syn["elapsed_ms"],
            "fails": ev.get("fails", []), "error": ev.get("error", ""),
            "code_sha256": syn["code_sha256"],
        }
        pure_results.append(rec)
        print(f"  [{panel_name:7s}] {cid:24s} ({fn:24s}): {ev['passed']:2d}/{ev['total']:2d} | att={syn['attempts']} sv={int(syn['self_verified'])} cnt+={syn['counts_episodes_added']} ({syn['elapsed_ms']/1000:.1f}s)", flush=True)

    def run_trainer(panel_name: str, cid: str, prompt: str, fn: str, kind: str, arity: int):
        c_ws = work / f"ws_{panel_name}_{cid}"
        if c_ws.exists():
            shutil.rmtree(c_ws, ignore_errors=True)
        syn = solve_coding_task_v12(
            prompt=prompt, workdir=str(c_ws), target_filename=f"{fn}.py", backend=backend,
            required_fn=fn, public_examples=None, counts_memory=counts_mem,
            mode=args.mode, num_candidates=2 if args.mode == "codet_counts" else 1,
            max_attempts=args.max_attempts, temperature=args.temperature, max_tokens=args.max_tokens,
        )
        st = static_check_trainer(syn["code"], fn, kind)
        saved_p = trainers_dir / f"{cid}_{fn}.py"
        if syn["code"]:
            saved_p.write_text(syn["code"], encoding="utf-8")
        dyn = {"passed": 0, "total": 4, "deferred": True}
        judge = 0
        if args.verify_trainers_now and syn["code"]:
            dyn = dynamic_verify_trainer_gpu(saved_p, fn, arity, work)
            judge = rattle_v12_dynamic_gpu_judge(
                st["passed"], st["total"],
                int(dyn.get("checks", {}).get("finite_losses", False)),
                int(dyn.get("checks", {}).get("loss_dropped", False)),
                int(dyn.get("checks", {}).get("ckpt_reloaded", False)),
                int(dyn.get("checks", {}).get("causal_zero_leak", False)),
            )
        rec = {
            "panel": panel_name, "id": cid, "fn": fn, "kind": kind, "arity": arity,
            "static": st, "dynamic_gpu": dyn, "rattle_gpu_judge": judge,
            "attempts": syn["attempts"], "self_verified": syn["self_verified"],
            "counts_hits": syn["counts_hits_used"], "counts_added": syn["counts_episodes_added"],
            "elapsed_ms": syn["elapsed_ms"], "code_sha256": syn["code_sha256"],
            "attempt_trace": syn.get("attempt_trace", []),
        }
        trainer_results.append(rec)
        print(f"  [{panel_name:7s}] {cid:24s} ({fn:24s}): static={st['passed']:2d}/11 dyn={dyn.get('passed')}/4 judge={judge} | att={syn['attempts']} sv={int(syn['self_verified'])} cnt+={syn['counts_episodes_added']} ({syn['elapsed_ms']/1000:.1f}s)", flush=True)

    # Panel A
    for c in pa["cases"]:
        if "tests" in c:
            run_pure("panel_a", c["id"], c["prompt"], c["required_function"], c["tests"], True)
        else:
            run_trainer("panel_a", c["id"], c["prompt"], c["required_function"], "transformer", 3)

    # Panel B (6 unseen vector tasks + fit_byte_lm, exact same subset as 90466d4da8!)
    pb_vec_ids = {"sum-positive-even", "rise-count", "absolute-gap", "distinct-nonzero", "negative-odd-squares", "balanced-hard"}
    for r in pb["rows"]:
        if r["id"] in pb_vec_ids:
            run_pure("panel_b", r["id"], r["prompt"], r["name"], r["hidden_tests"], False, pub_ex=r.get("public_examples"))
        elif r["id"] == "trainer-new-name":
            run_trainer("panel_b", r["id"], r["prompt"], r["name"], "transformer", 4)

    # Panel C
    for c in pc["cases"]:
        if "tests" in c:
            run_pure("panel_c", c["id"], c["prompt"], c["required_function"], c["tests"], True)
        else:
            run_trainer("panel_c", c["id"], c["prompt"], c["required_function"], "gru", 3)

    # Panel D (Brand-New Hard Blind Panel!)
    for c in pd["cases"]:
        if "tests" in c:
            run_pure("panel_d", c["id"], c["prompt"], c["required_function"], c["tests"], True)
        else:
            run_trainer("panel_d", c["id"], c["prompt"], c["required_function"], "resconv", 3)

    by_panel = {}
    for pk in ("panel_a", "panel_b", "panel_c", "panel_d"):
        ps = [x for x in pure_results if x["panel"] == pk]
        by_panel[pk] = {
            "pure_passed": sum(x["passed"] for x in ps),
            "pure_total": sum(x["total"] for x in ps),
            "tasks_solved": sum(1 for x in ps if x["solved"]),
            "tasks_total": len(ps),
        }

    summary = {
        "pure_abc_passed": sum(by_panel[k]["pure_passed"] for k in ("panel_a", "panel_b", "panel_c")),
        "pure_abc_total": sum(by_panel[k]["pure_total"] for k in ("panel_a", "panel_b", "panel_c")),
        "pure_abcd_passed": sum(x["passed"] for x in pure_results),
        "pure_abcd_total": sum(x["total"] for x in pure_results),
        "pure_tasks_solved": sum(1 for x in pure_results if x["solved"]),
        "pure_tasks_total": len(pure_results),
        "static_passed": sum(t["static"]["passed"] for t in trainer_results),
        "static_total": sum(t["static"]["total"] for t in trainer_results),
        "dynamic_gpu_passed": sum(t["dynamic_gpu"]["passed"] for t in trainer_results),
        "dynamic_gpu_total": sum(t["dynamic_gpu"]["total"] for t in trainer_results),
        "trainers_fully_passed": sum(1 for t in trainer_results if t["rattle_gpu_judge"] == 1),
        "by_panel": by_panel,
    }

    receipt = {
        "schema": "scagi.counts_agent.eval_v12.v1",
        "backend": backend.name,
        "mode": args.mode,
        "num_candidates": args.num_candidates,
        "max_attempts": args.max_attempts,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "panel_hashes": hashes,
        "adversarial_controls": adv,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "trainers_dir": str(trainers_dir),
        "counts_memory_v2": counts_mem.snapshot(),
        "summary": summary,
        "pure_tasks": pure_results,
        "trainer_tasks": trainer_results,
    }
    out_p = Path(args.out_receipt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== V1.2 EVAL COMPLETE ({receipt['total_wall_s']}s) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
