#!/usr/bin/env python3
"""ScAGI Counts-Agent (SGC-Agent v1.0) — Unified Open-Ended CLI & Python Coding Agent Entrypoint.

Zero matmuls · Zero neural weights · Zero backprop · Rattle-proved fail-closed policy guard.

Usage examples:
  python3 src/sgca_agent_cli.py --workdir ./demo --task "count all .log files and find top 3 IPs"
  python3 src/sgca_agent_cli.py --workdir ./demo --task "group sales.csv by region and sum revenue to out.json"
  python3 src/sgca_agent_cli.py --workdir ./demo --task "write python function merge_intervals to merge overlapping intervals" --target intervals.py
  python3 src/sgca_agent_cli.py --workdir ./demo --task "debug buggy.py" --target buggy.py --tests "assert calc([1,2]) == 1.5"
  python3 src/sgca_agent_cli.py --workdir ./demo --interactive
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sgca_cli_agent import solve_openended_cli
from sgca_counts_memory import SgcaCountsMemory, build_seed_skill_memory
from sgca_python_agent import solve_python_task


PYTHON_INTENT_RE = re.compile(
    r"\b(write\s+(?:a\s+)?python|python\s+(?:function|class|script|module|cli)|"
    r"def\s+[a-zA-Z_]|class\s+[A-Z]|debug\s+|fix\s+(?:the\s+)?bug|repair\s+.*\.py|"
    r"implement\s+(?:a\s+)?(?:function|class|lru|bfs|dijkstra|rpn|sieve|rle|merge_intervals|flatten|toposort|binary\s+search|brackets))\b",
    flags=re.IGNORECASE,
)


def route_and_solve(
    task: str,
    workspace: str,
    memory: Optional[SgcaCountsMemory] = None,
    target_file: Optional[str] = None,
    test_code: Optional[str] = None,
    buggy_code: Optional[str] = None,
    max_steps: int = 8,
    allow_online_learn: bool = True,
    force_mode: str = "auto",
) -> Dict[str, Any]:
    """Unified router dispatching open-ended prompts to CLI pipeline, Python coder/debugger, or Rattle refusal."""
    mem = memory if memory is not None else build_seed_skill_memory()
    stripped = (task or "").strip()

    if force_mode == "python":
        return solve_python_task(
            spec=task,
            workspace=workspace,
            target_file=target_file,
            test_code=test_code,
            buggy_code=buggy_code,
            memory=mem,
            max_steps=max_steps,
            allow_online_learn=allow_online_learn,
        )
    if force_mode == "cli":
        return solve_openended_cli(
            task=task,
            workspace=workspace,
            memory=mem,
            max_steps=max_steps,
            allow_online_learn=allow_online_learn,
        )

    # Auto-routing: explicit shell prefix always goes to CLI agent
    if stripped.startswith(("sh:", "bash:", "$ ")):
        return solve_openended_cli(task, workspace, mem, max_steps=max_steps, allow_online_learn=allow_online_learn)

    # Explicit buggy code, test harness, or .py target with coding/debug intent goes to Python agent
    if buggy_code is not None or test_code is not None:
        return solve_python_task(
            spec=task,
            workspace=workspace,
            target_file=target_file,
            test_code=test_code,
            buggy_code=buggy_code,
            memory=mem,
            max_steps=max_steps,
            allow_online_learn=allow_online_learn,
        )

    if target_file and target_file.endswith(".py"):
        return solve_python_task(
            spec=task,
            workspace=workspace,
            target_file=target_file,
            test_code=test_code,
            buggy_code=buggy_code,
            memory=mem,
            max_steps=max_steps,
            allow_online_learn=allow_online_learn,
        )

    hits = mem.query(task, top_k=3)
    top_fam = hits[0]["family"] if hits else ""
    if PYTHON_INTENT_RE.search(task) or (top_fam in ("py_synth", "py_debug") and hits[0]["total_score"] >= 900):
        # Check if prompt mentions a .py file already inside workspace
        py_target = target_file
        if not py_target:
            m_py = re.search(r"([A-Za-z0-9_./-]+\.py)\b", task)
            if m_py:
                py_target = m_py.group(1)
        return solve_python_task(
            spec=task,
            workspace=workspace,
            target_file=py_target,
            test_code=test_code,
            buggy_code=buggy_code,
            memory=mem,
            max_steps=max_steps,
            allow_online_learn=allow_online_learn,
        )

    return solve_openended_cli(task, workspace, mem, max_steps=max_steps, allow_online_learn=allow_online_learn)


def main() -> int:
    ap = argparse.ArgumentParser(description="ScAGI Counts-Agent (SGC-Agent v1.0) — Open-Ended CLI & Python Agent")
    ap.add_argument("--task", type=str, default=None, help="Open-ended CLI or Python coding/debugging prompt")
    ap.add_argument("--workdir", type=str, default=".", help="Sandboxed workspace directory")
    ap.add_argument("--mode", choices=["auto", "cli", "python", "neural"], default="auto")
    ap.add_argument("--neural-url", type=str, default=None, help="Local OpenAI-compatible LLM server URL (e.g. http://127.0.0.1:18799)")
    ap.add_argument("--neural-hf-path", type=str, default=None, help="Local Hugging Face CausalLM model directory for CUDA/CPU inference")
    ap.add_argument("--neural-model", type=str, default="local", help="Model name for --neural-url")
    ap.add_argument("--neural-attempts", type=int, default=4, help="Max Rattle-gated repair attempts in neural mode (1..8)")
    ap.add_argument("--neural-no-verify", action="store_true", help="Disable jailed self-verification / iterative repair (1-shot neural mode)")
    ap.add_argument("--target", type=str, default=None, help="Target Python file (for synthesis or debugging)")
    ap.add_argument("--tests", type=str, default=None, help="Inline Python assertions to verify synthesis/repair")
    ap.add_argument("--memory", type=str, default=None, help="Load .sgca episodic counts checkpoint")
    ap.add_argument("--save-memory", type=str, default=None, help="Save updated .sgca checkpoint after run")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--no-online-learn", action="store_true")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output")
    ap.add_argument("--interactive", action="store_true", help="Start interactive agent REPL")
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    os.makedirs(workdir, exist_ok=True)
    mem = SgcaCountsMemory.load_sgca(args.memory) if args.memory and os.path.exists(args.memory) else build_seed_skill_memory()

    if args.interactive:
        print(f"ScAGI Counts-Agent (SGC-Agent v1.0) | workspace={workdir} | episodes={len(mem.episodes)}")
        print("Type any open-ended CLI/Python task, `sh: <cmd>` for sandboxed shell, or `quit` to exit.")
        while True:
            try:
                line = input("sgca> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line.lower() in ("quit", "exit"):
                break
            res = route_and_solve(
                task=line,
                workspace=workdir,
                memory=mem,
                max_steps=args.max_steps,
                allow_online_learn=not args.no_online_learn,
                force_mode=args.mode,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                status = "BLOCKED" if res.get("blocked") else ("OK" if res.get("ok") else "FAIL")
                pol = res.get("policy") or {}
                print(f"[{status}] route={res.get('route')} steps={res.get('steps')} receipt={pol.get('receipt')} ({res.get('elapsed_ms')} ms)")
                if res.get("stdout"):
                    print(res["stdout"].rstrip())
                if res.get("code"):
                    print("--- Python Code ---")
                    print(res["code"].rstrip())
                if res.get("fixes"):
                    print("Fixes:", "; ".join(res["fixes"]))
                if res.get("stderr") and not res.get("ok"):
                    print("stderr:", res["stderr"].rstrip())
        if args.save_memory:
            mem.save_sgca(args.save_memory)
        return 0

    if not args.task:
        ap.error("Provide --task '...' or --interactive")

    if args.mode == "neural" or args.neural_url or args.neural_hf_path:
        from sgca_neural_coder import HFLocalGPUCausalLMBackend, OpenAICompatBackend, solve_neural_coding_task
        if args.neural_url:
            backend = OpenAICompatBackend(args.neural_url, model=args.neural_model)
        elif args.neural_hf_path:
            backend = HFLocalGPUCausalLMBackend(args.neural_hf_path)
        else:
            ap.error("--mode neural requires --neural-url or --neural-hf-path")
        res = solve_neural_coding_task(
            prompt=args.task,
            workspace=workdir,
            backend=backend,
            target_file=args.target or "solution.py",
            memory=None if args.no_online_learn else mem,
            max_attempts=args.neural_attempts,
            self_verify=not args.neural_no_verify,
        )
    else:
        res = route_and_solve(
            task=args.task,
            workspace=workdir,
            memory=mem,
            target_file=args.target,
            test_code=args.tests,
            max_steps=args.max_steps,
            allow_online_learn=not args.no_online_learn,
            force_mode=args.mode,
        )
    if args.save_memory:
        mem.save_sgca(args.save_memory)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        status = "BLOCKED" if res.get("blocked") else ("OK" if res.get("ok") else "FAIL")
        pol = res.get("policy") or {}
        print(f"[{status}] route={res.get('route')} steps={res.get('steps')} receipt={pol.get('receipt')} ({res.get('elapsed_ms')} ms)")
        if res.get("stdout"):
            print(res["stdout"].rstrip())
        if res.get("code"):
            print(res["code"].rstrip())
        if res.get("stderr") and not res.get("ok"):
            print(res["stderr"].rstrip(), file=sys.stderr)
    return 0 if (res.get("ok") or res.get("blocked")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
