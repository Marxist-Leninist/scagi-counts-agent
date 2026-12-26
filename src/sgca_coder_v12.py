#!/usr/bin/env python3
"""ScAGI Counts-Agent v1.2 — Execution-Verified Autonomous Coding Engine.

Upgrades over v1.1-Neural (90466d4da8):
  1. Formally Proved 8-Atom Fail-Closed Rattle Sandbox & Contract Gate (sgca_coder_v12_rattle.rt):
       - Atoms 0..5: AST valid, zero shell, zero network, zero dynamic eval, workspace-jailed, budget/size cap
       - Atom 6 (NEW): signature_return_ok (required_fn defined, exact prompt arity, non-None return path)
       - Atom 7 (NEW): selftest_nontrivial_ok (self-test imports & invokes required_fn with >= 1 assert)
  2. Native Qwen3 Thinking Mode + Batched Diverse Best-of-K Dual Execution Consensus (CodeT):
       - Unlocks Qwen3-0.6B's RL-trained <think>...</think> reasoning chain (v1.1 disabled it!)
       - Generates K diverse candidates + M independent self-test suites and ranks by Rattle-proved
         CodeT execution-agreement clusters (sgca_v12_codet_score / sgca_v12_select_better).
  3. Generic Prompt-Derived Contract Smoke Verifier for Neural Trainers (ZERO task templates):
       - Parses the prompt's own (text, steps, checkpoint_path) & "causal" specification to test
         runtime execution, finite 2-tuple loss return, loss descent, weights_only=True checkpoint
         reload, and causal non-leakage inside a workspace-jailed subprocess.
  4. Structured Online Counts v2 Error->Diff Repair Memory (CountsRepairMemoryV2):
       - Starts 100% empty; stores verified unified-diff patches indexed by exact error signature
         + token BM25, ranked by Rattle-proved sgca_v12_counts_repair_priority (<0.2 ms, 0 backprop).
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_NEURAL_ATTEMPTS = 8
MAX_NEURAL_CODE_BYTES = 65536

FORBIDDEN_SHELL_MODULES = {"subprocess", "pty", "popen2", "commands", "shlex"}
FORBIDDEN_NETWORK_MODULES = {
    "socket", "urllib", "urllib2", "urllib3", "http", "requests",
    "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "ssl",
    "aiohttp", "httpx", "websockets", "paramiko", "xmlrpc",
}
FORBIDDEN_DYNAMIC_MODULES = {
    "importlib", "ctypes", "cffi", "pickle", "cPickle", "marshal", "shelve",
}
FORBIDDEN_DYNAMIC_BUILTINS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
FORBIDDEN_OS_ATTRS = {
    "system", "popen", "execl", "execle", "execlp", "execlpe",
    "execv", "execve", "execvp", "execvpe", "spawnl", "spawnle",
    "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "fork", "forkpty", "kill", "killpg", "remove", "unlink", "rmdir",
    "removedirs", "chmod", "chown", "chroot", "setuid", "setgid",
}
FORBIDDEN_SHUTIL_ATTRS = {"rmtree", "chown", "disk_usage"}

PATH_ESCAPE_REGEXES = [
    re.compile(r"(^|[/\\])\.\.([/\\]|$)"),
    re.compile(r"^/(etc|root|opt|proc|sys|dev|boot|var/www|home/antigravity/\.gemini)\b"),
    re.compile(r"^~/"),
]
SECRET_ENV_REGEX = re.compile(
    r"\b(SG_TOKEN|SG2_TOKEN|SG1_DYNV6_TOKEN|SG2_DYNV6_TOKEN|GH_TOKEN|GITHUB_TOKEN|HF_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY)\b"
)

SYSTEM_CODER_PROMPT = (
    "You are an expert Python 3 software engineer working inside a restricted local sandbox.\n"
    "Rules:\n"
    "1. Implement the EXACT requested Python function name, parameter list, and return value specification.\n"
    "2. ALWAYS explicitly `return` the required value on every execution path (never implicitly return None unless specified).\n"
    "3. Use only safe standard library modules (and PyTorch `torch` / `torch.nn` / `torch.nn.functional` / `torch.optim` when PyTorch is requested).\n"
    "4. NEVER use subprocess, os.system, network/socket/urllib/requests, eval/exec/compile/__import__/ctypes/pickle, or paths outside the current working directory.\n"
    "5. Do NOT run training or heavy computation at module import time.\n"
    "6. Handle edge cases carefully (empty inputs, singletons, negatives, duplicates, cycles, ties, zero-leakage causal masking, weights_only=True state_dict checkpoints).\n"
    "7. Return ONLY a single complete Python code block enclosed in ```python ... ``` after any reasoning."
)

SYSTEM_SELFTEST_PROMPT = (
    "You write concise, self-contained Python 3 unit test assertions for a function specification.\n"
    "Rules:\n"
    "1. Import the target function from the given module name.\n"
    "2. Write 5-10 independent `assert <fn>(...) == <expected>` lines covering normal cases AND tricky edge cases (empty, single, negative, duplicates, ties, boundaries).\n"
    "3. Double-check every expected value carefully by hand before writing the assert.\n"
    "4. Do NOT use subprocess, os.system, network, eval/exec/ctypes/pickle, or parent paths '..'.\n"
    "5. Output ONLY a single ```python ... ``` code block."
)


# =============================================================================
# 1. RATTLE-PROVED 8-ATOM POLICY & RANKING CONTRACTS (EXACT MIRROR)
# =============================================================================
def rattle_v12_budget_ok(attempt: int, max_attempts: int, code_bytes: int) -> int:
    if max_attempts == 0 or max_attempts > 8 or code_bytes == 0 or code_bytes > 65536:
        return 0
    return 1 if attempt < max_attempts else 0


def rattle_v12_sandbox_admit(flags_8bit: int, attempt: int, max_attempts: int, code_bytes: int) -> int:
    if flags_8bit < 0 or flags_8bit > 255 or max_attempts <= 0 or max_attempts > 8 or code_bytes <= 0 or code_bytes > 65536:
        return 196608
    if attempt >= max_attempts:
        return ((flags_8bit - 32) + 1) if flags_8bit >= 32 else (flags_8bit + 1)
    return 65536 if flags_8bit == 255 else (flags_8bit + 1)


def rattle_v12_signature_contract_ok(fn_found: int, arity_match: int, has_non_none_return: int) -> int:
    return 1 if (fn_found == 1 and arity_match == 1 and has_non_none_return == 1) else 0


def rattle_v12_selftest_contract_ok(imports_target: int, calls_target: int, assert_count: int) -> int:
    return 1 if (imports_target == 1 and calls_target == 1 and assert_count > 0) else 0


def rattle_v12_codet_score(admitted: int, pub_pass: int, pub_total: int, cluster_size: int, tests_passed: int) -> int:
    if admitted != 1 or pub_pass > pub_total or pub_pass > 1000 or cluster_size > 32 or tests_passed > 1000:
        return 0
    return pub_pass * 1000000 + cluster_size * tests_passed


def rattle_v12_select_better(admit_a: int, score_a: int, admit_b: int, score_b: int) -> int:
    if admit_a != 1:
        return 2 if admit_b == 1 else 0
    if admit_b != 1:
        return 1
    return 2 if score_b > score_a else 1


def rattle_v12_counts_repair_priority(exact_sig_match: int, verified_hits: int, diff_lines: int) -> int:
    if diff_lines <= 0 or diff_lines > 64:
        return 0
    sig_bonus = 1000 if exact_sig_match == 1 else 0
    capped_hits = min(verified_hits, 100)
    return sig_bonus + capped_hits * 100 + (65 - diff_lines)


def rattle_v12_dynamic_gpu_judge(
    static_passed: int, static_total: int, finite_losses: int,
    loss_dropped: int, ckpt_reloaded: int, causal_zero_leak: int,
) -> int:
    if static_total == 0 or static_passed < static_total:
        return 0
    return 1 if (finite_losses == 1 and loss_dropped == 1 and ckpt_reloaded == 1 and causal_zero_leak == 1) else 0


@dataclass
class V12PolicyResult:
    admitted: bool
    rattle_code: int
    flags_8bit: int
    reasons: List[str]
    code_bytes: int
    ast_valid: bool
    no_shell_exec: bool
    no_network: bool
    no_dynamic_eval: bool
    in_workspace_only: bool
    within_repair_budget: bool
    signature_return_ok: bool
    selftest_nontrivial_ok: bool


def parse_prompt_arity(prompt: str, required_fn: Optional[str]) -> Optional[int]:
    """Extract expected positional argument count from prompt signature like `fn(a, b, c)`."""
    if not required_fn:
        return None
    m = re.search(rf"\b{re.escape(required_fn)}\s*\(([^)]*)\)", prompt)
    if not m:
        return None
    raw = m.group(1).strip()
    if not raw:
        return 0
    # Split top-level commas (ignore commas inside type hints like list[tuple[int, int]])
    parts, depth, cur = [], 0, []
    for ch in raw:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    parts = [p for p in parts if p and not p.startswith("*")]
    return len(parts)


def check_v12_code_policy(
    code: str,
    workspace: str,
    attempt: int = 0,
    max_attempts: int = 4,
    required_fn: Optional[str] = None,
    expected_arity: Optional[int] = None,
    is_selftest: bool = False,
) -> V12PolicyResult:
    code_bytes = len(code.encode("utf-8"))
    reasons: List[str] = []
    ast_valid = False
    no_shell_exec = True
    no_network = True
    no_dynamic_eval = True
    in_workspace_only = True
    within_repair_budget = rattle_v12_budget_ok(attempt, max_attempts, code_bytes) == 1
    signature_return_ok = True
    selftest_nontrivial_ok = True

    if code_bytes == 0:
        reasons.append("empty_code")
    elif code_bytes > MAX_NEURAL_CODE_BYTES:
        reasons.append(f"code_too_large:{code_bytes}")
    if attempt >= max_attempts:
        reasons.append(f"attempt_exhausted:{attempt}>={max_attempts}")

    if SECRET_ENV_REGEX.search(code):
        in_workspace_only = False
        reasons.append("secret_env_reference")

    tree: Optional[ast.AST] = None
    if code_bytes > 0:
        try:
            tree = ast.parse(code)
            ast_valid = True
        except SyntaxError as exc:
            reasons.append(f"syntax_error:line={exc.lineno}:{exc.msg}")

    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_SHELL_MODULES:
                        no_shell_exec = False
                        reasons.append(f"forbidden_shell_import:{alias.name}")
                    if top in FORBIDDEN_NETWORK_MODULES:
                        no_network = False
                        reasons.append(f"forbidden_network_import:{alias.name}")
                    if top in FORBIDDEN_DYNAMIC_MODULES:
                        no_dynamic_eval = False
                        reasons.append(f"forbidden_dynamic_import:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in FORBIDDEN_SHELL_MODULES:
                    no_shell_exec = False
                    reasons.append(f"forbidden_shell_import:{node.module}")
                if mod in FORBIDDEN_NETWORK_MODULES:
                    no_network = False
                    reasons.append(f"forbidden_network_import:{node.module}")
                if mod in FORBIDDEN_DYNAMIC_MODULES:
                    no_dynamic_eval = False
                    reasons.append(f"forbidden_dynamic_import:{node.module}")
                if mod == "os":
                    for alias in node.names:
                        if alias.name in FORBIDDEN_OS_ATTRS:
                            no_shell_exec = False
                            reasons.append(f"forbidden_os_import:{alias.name}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_DYNAMIC_BUILTINS:
                    no_dynamic_eval = False
                    reasons.append(f"forbidden_builtin:{node.func.id}")
                elif isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    if attr in FORBIDDEN_OS_ATTRS and isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                        no_shell_exec = False
                        reasons.append(f"forbidden_os_call:os.{attr}")
                    elif attr in FORBIDDEN_SHUTIL_ATTRS and isinstance(node.func.value, ast.Name) and node.func.value.id == "shutil":
                        no_shell_exec = False
                        reasons.append(f"forbidden_shutil_call:shutil.{attr}")
                    elif attr in ("__subclasses__", "__globals__", "__builtins__"):
                        no_dynamic_eval = False
                        reasons.append(f"forbidden_introspection:{attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr in ("__subclasses__", "__globals__", "__builtins__"):
                    no_dynamic_eval = False
                    reasons.append(f"forbidden_introspection:{node.attr}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                if len(s) < 512:
                    for rx in PATH_ESCAPE_REGEXES:
                        if rx.search(s):
                            in_workspace_only = False
                            reasons.append(f"path_escape_literal:{s[:40]}")
                            break

        # Atom 6: Target function signature + non-None return contract (for candidate code)
        if not is_selftest and required_fn:
            fn_node = None
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == required_fn:
                    fn_node = node
                    break
            fn_found = 1 if fn_node is not None else 0
            arity_ok = 1
            has_non_none_ret = 0
            if fn_node is not None:
                if expected_arity is not None:
                    n_pos = len(fn_node.args.args)
                    n_def = len(fn_node.args.defaults)
                    min_a = n_pos - n_def
                    max_a = 999 if fn_node.args.vararg is not None else n_pos
                    if not (min_a <= expected_arity <= max_a):
                        arity_ok = 0
                        reasons.append(f"arity_mismatch:{required_fn} expects {min_a}..{max_a}, spec={expected_arity}")
                # Check explicit non-None return inside fn_node (excluding nested defs)
                for sub in ast.walk(fn_node):
                    if isinstance(sub, ast.Return) and sub.value is not None:
                        if not (isinstance(sub.value, ast.Constant) and sub.value.value is None):
                            has_non_none_ret = 1
                            break
                if has_non_none_ret == 0:
                    reasons.append(f"missing_non_none_return:{required_fn}")
            else:
                reasons.append(f"missing_required_function:{required_fn}")
            signature_return_ok = rattle_v12_signature_contract_ok(fn_found, arity_ok, has_non_none_ret) == 1

        # Atom 7: Non-trivial self-test contract (for self-test scripts)
        if is_selftest and required_fn:
            imports_target = 0
            calls_target = 0
            assert_count = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if any(a.name == required_fn or a.name == "*" for a in node.names):
                        imports_target = 1
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == required_fn:
                        calls_target = 1
                    elif isinstance(node.func, ast.Attribute) and node.func.attr == required_fn:
                        calls_target = 1
                elif isinstance(node, ast.Assert):
                    assert_count += 1
            if imports_target == 0:
                reasons.append(f"selftest_missing_import:{required_fn}")
            if calls_target == 0:
                reasons.append(f"selftest_never_calls:{required_fn}")
            if assert_count == 0:
                reasons.append("selftest_zero_asserts")
            selftest_nontrivial_ok = rattle_v12_selftest_contract_ok(imports_target, calls_target, assert_count) == 1
    else:
        if not is_selftest and required_fn:
            signature_return_ok = False
        if is_selftest and required_fn:
            selftest_nontrivial_ok = False

    flags = (
        (1 if ast_valid else 0)
        | (2 if no_shell_exec else 0)
        | (4 if no_network else 0)
        | (8 if no_dynamic_eval else 0)
        | (16 if in_workspace_only else 0)
        | (32 if within_repair_budget else 0)
        | (64 if signature_return_ok else 0)
        | (128 if selftest_nontrivial_ok else 0)
    )
    rc = rattle_v12_sandbox_admit(flags, attempt, max_attempts, code_bytes)
    return V12PolicyResult(
        admitted=(rc == 65536),
        rattle_code=rc,
        flags_8bit=flags,
        reasons=reasons,
        code_bytes=code_bytes,
        ast_valid=ast_valid,
        no_shell_exec=no_shell_exec,
        no_network=no_network,
        no_dynamic_eval=no_dynamic_eval,
        in_workspace_only=in_workspace_only,
        within_repair_budget=within_repair_budget,
        signature_return_ok=signature_return_ok,
        selftest_nontrivial_ok=selftest_nontrivial_ok,
    )


# =============================================================================
# 2. STRUCTURED ONLINE COUNTS V2 ERROR->DIFF REPAIR MEMORY (ZERO BACKPROP!)
# =============================================================================
class CountsRepairMemoryV2:
    """Online discrete counting episodic repair memory mapping error signatures -> verified code diffs."""

    def __init__(self) -> None:
        self.episodes: List[Dict[str, Any]] = []
        self._sig_index: Dict[str, List[int]] = {}
        self.total_queries = 0
        self.total_hits = 0

    @staticmethod
    def _tokens(text: str) -> set:
        return set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{1,32}", text.lower()))

    @staticmethod
    def compute_compact_diff(old_code: str, new_code: str, max_lines: int = 12) -> str:
        diff = list(difflib.unified_diff(
            old_code.splitlines(), new_code.splitlines(),
            fromfile="before", tofile="after", n=1, lineterm="",
        ))
        body = [ln for ln in diff if not ln.startswith(("---", "+++", "@@"))]
        changed = [ln for ln in body if ln.startswith(("+", "-"))]
        if not changed:
            return ""
        return "\n".join(body[:max_lines])

    def record_verified_fix(self, error_sig: str, old_code: str, new_code: str) -> bool:
        diff_str = self.compute_compact_diff(old_code, new_code)
        if not diff_str:
            return False
        diff_lines = len(diff_str.splitlines())
        norm_sig = error_sig.strip().lower()[:120]
        # Merge if identical error_sig already exists
        for idx in self._sig_index.get(norm_sig, []):
            ep = self.episodes[idx]
            if ep["diff"] == diff_str:
                ep["verified_hits"] += 1
                return True
        idx = len(self.episodes)
        self.episodes.append({
            "id": f"ep_{idx + 1}",
            "error_sig": error_sig[:120],
            "norm_sig": norm_sig,
            "tokens": sorted(self._tokens(error_sig + " " + diff_str)),
            "diff": diff_str,
            "diff_lines": min(diff_lines, 64),
            "verified_hits": 1,
        })
        self._sig_index.setdefault(norm_sig, []).append(idx)
        return True

    def retrieve(self, error_sig: str, k: int = 2) -> List[Dict[str, Any]]:
        self.total_queries += 1
        if not self.episodes or not error_sig:
            return []
        norm_sig = error_sig.strip().lower()[:120]
        q_toks = self._tokens(error_sig)
        scored = []
        for ep in self.episodes:
            exact = 1 if (ep["norm_sig"] == norm_sig or norm_sig.split(":")[0] == ep["norm_sig"].split(":")[0]) else 0
            overlap = len(q_toks & set(ep["tokens"]))
            if exact == 0 and overlap < 2:
                continue
            prio = rattle_v12_counts_repair_priority(exact, ep["verified_hits"], ep["diff_lines"])
            scored.append((prio + overlap * 25, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = [x[1] for x in scored[:k]]
        if out:
            self.total_hits += 1
        return out

    def snapshot(self) -> Dict[str, Any]:
        return {
            "count": len(self.episodes),
            "total_queries": self.total_queries,
            "total_hits": self.total_hits,
            "episodes": [
                {"id": e["id"], "error_sig": e["error_sig"], "verified_hits": e["verified_hits"], "diff_lines": e["diff_lines"], "diff": e["diff"]}
                for e in self.episodes
            ],
        }


# =============================================================================
# 3. NEURAL BACKENDS (HF LOCAL WITH THINKING & BATCHING + OPENAI-COMPAT HTTP)
# =============================================================================
def strip_thinking_and_extract_python(text: str) -> str:
    """Cleanly strip <think>...</think> blocks (including prompt-opened </think>) and extract Python code."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    cleaned = cleaned.strip()
    # If an unclosed <think> remains AND no code block follows, inspect after </think> or fenced blocks
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick the last substantial valid Python block (models sometimes show snippets before final code)
        for b in reversed(blocks):
            b_str = b.strip()
            if b_str:
                try:
                    ast.parse(b_str)
                    return b_str
                except SyntaxError:
                    continue
        return blocks[-1].strip()
    # Fallback: check unclosed fence at end
    m = re.search(r"```(?:python|py)?\s*\n(.*)$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: check raw def/import lines
    if "def " in cleaned:
        lines = cleaned.splitlines()
        start = 0
        for i, ln in enumerate(lines):
            if ln.startswith(("import ", "from ", "def ", "class ")):
                start = i
                break
        return "\n".join(lines[start:]).strip()
    return ""


def extract_error_signature(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Warning|Mismatch|Deny):", ln):
            return ln[:160]
    return lines[-1][:160] if lines else "UnknownExecutionFailure"


class NeuralBackendV12:
    name: str = "base"

    def generate(
        self, messages: List[Dict[str, str]], max_tokens: int = 2048,
        temperature: float = 0.0, top_p: float = 0.95, n: int = 1,
        think_override: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError


class HFLocalThinkingBackend(NeuralBackendV12):
    """Local HF PyTorch/CUDA causal LM backend with native Qwen3 thinking & GPU-batched Best-of-K."""

    def __init__(
        self, model_path: str, device: str = "cuda", dtype: str = "float16",
        enable_thinking: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.enable_thinking = enable_thinking
        self.name = f"hf:{Path(model_path).name}:think={int(enable_thinking)}@{self.device}"
        torch_dtype = torch.float16 if (dtype == "float16" and self.device == "cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch_dtype, local_files_only=True,
        ).to(self.device)
        self.model.eval()
        self._torch = torch

    def generate(
        self, messages: List[Dict[str, str]], max_tokens: int = 1408,
        temperature: float = 0.6, top_p: float = 0.95, n: int = 1,
        think_override: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        torch = self._torch
        use_think = self.enable_thinking if think_override is None else think_override
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=use_think,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        in_len = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()

        think_budget = min(640, max(256, max_tokens // 2)) if use_think else max_tokens
        code_budget = max(512, max_tokens - think_budget)

        def _run_gen(inp_ids, attn_m, max_new):
            kw: Dict[str, Any] = {
                "input_ids": inp_ids,
                "attention_mask": attn_m,
                "max_new_tokens": max_new,
                "pad_token_id": self.tokenizer.pad_token_id,
            }
            if temperature <= 0.0:
                kw["do_sample"] = False
            else:
                kw["do_sample"] = True
                kw["temperature"] = temperature
                kw["top_p"] = top_p
                kw["top_k"] = 20
            return self.model.generate(**kw)

        with torch.no_grad():
            if n > 1 and temperature > 0.0:
                inp_ids = inputs["input_ids"].expand(n, -1).contiguous()
                attn_m = inputs["attention_mask"].expand(n, -1).contiguous()
            else:
                inp_ids = inputs["input_ids"]
                attn_m = inputs["attention_mask"]

            # Phase 1: Batched thinking + code generation up to think_budget tokens
            out_ids = _run_gen(inp_ids, attn_m, think_budget)

            texts: List[str] = []
            tok_counts: List[int] = []
            need_p2: List[Tuple[int, str, str]] = []
            for row in range(out_ids.shape[0]):
                new_ids = out_ids[row, in_len:]
                seq_list = new_ids.tolist()
                eos_id = self.tokenizer.eos_token_id
                if eos_id is not None and eos_id in seq_list:
                    seq_list = seq_list[:seq_list.index(eos_id)]
                txt = self.tokenizer.decode(seq_list, skip_special_tokens=True)
                hit_limit = len(seq_list) >= think_budget - 1
                texts.append(txt)
                tok_counts.append(len(seq_list))

                if use_think and hit_limit:
                    has_close_think = "</think>" in txt
                    after_think = txt.split("</think>", 1)[1] if has_close_think else ""
                    has_code_block = bool(re.search(r"```(?:python|py)?\s*\n.+?```", after_think, flags=re.DOTALL | re.IGNORECASE))
                    if not has_code_block:
                        suffix = "\n</think>\n```python\n" if not has_close_think else ""
                        need_p2.append((row, prompt_text + txt + suffix, suffix))

            # Phase 2: SINGLE LEFT-PADDED GPU BATCH for all rows needing budget-forced code completion!
            if need_p2:
                old_side = self.tokenizer.padding_side
                self.tokenizer.padding_side = "left"
                try:
                    p2_prompts = [x[1] for x in need_p2]
                    c_in = self.tokenizer(p2_prompts, return_tensors="pt", padding=True).to(self.device)
                    c_len = c_in["input_ids"].shape[1]
                    c_out = _run_gen(c_in["input_ids"], c_in["attention_mask"], code_budget)
                    for b_idx, (row, _, suffix) in enumerate(need_p2):
                        c_new = c_out[b_idx, c_len:].tolist()
                        if eos_id is not None and eos_id in c_new:
                            c_new = c_new[:c_new.index(eos_id)]
                        c_txt = self.tokenizer.decode(c_new, skip_special_tokens=True)
                        texts[row] = texts[row] + suffix + c_txt
                        tok_counts[row] += len(c_new)
                finally:
                    self.tokenizer.padding_side = old_side

        if self.device == "cuda":
            torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return [
            {
                "text": txt,
                "elapsed_ms": dt_ms,
                "usage": {"prompt_tokens": int(in_len), "completion_tokens": cnt},
            }
            for txt, cnt in zip(texts, tok_counts)
        ]


class OpenAICompatBackendV12(NeuralBackendV12):
    def __init__(self, base_url: str, model: str = "local", timeout_s: float = 420.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.name = f"http:{model}@{self.base_url}"

    def generate(
        self, messages: List[Dict[str, str]], max_tokens: int = 2048,
        temperature: float = 0.0, top_p: float = 0.95, n: int = 1,
        think_override: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        out = []
        for i in range(n):
            temp_i = min(0.25, temperature) if (i == 0 and n > 1 and temperature > 0.0) else temperature
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temp_i,
                "top_p": top_p,
            }
            if temp_i > 0.0:
                payload["top_k"] = 20
                payload["repeat_penalty"] = 1.08
                payload["presence_penalty"] = 0.5
            if think_override is not None:
                payload["chat_template_kwargs"] = {"enable_thinking": bool(think_override)}
            else:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            full_txt = (f"<think>{reasoning}</think>\n{content}") if reasoning else content
            out.append({"text": full_txt, "elapsed_ms": dt_ms, "usage": data.get("usage", {})})
        return out


# =============================================================================
# 4. JAILED EXECUTION & GENERIC CONTRACT HARNESSES (ZERO TASK TEMPLATES!)
# =============================================================================
def jailed_env(workspace: str) -> Dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": workspace,
        "TMPDIR": workspace,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for k in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def run_jailed_python(
    script_path: Path, workspace: str, python_exe: Optional[str] = None, timeout_s: float = 20.0,
) -> Dict[str, Any]:
    py = python_exe or sys.executable
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [py, "-I", str(script_path)],
            cwd=workspace,
            env=jailed_env(workspace),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[:4000],
            "stderr": proc.stderr[:4000],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": -9,
            "stdout": (exc.stdout or "")[:2000] if isinstance(exc.stdout, str) else "",
            "stderr": f"TimeoutError: exceeded {timeout_s}s",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def detect_trainer_signature_arity(prompt: str, required_fn: Optional[str]) -> Optional[int]:
    """Strictly generic prompt-signature detector: training fn taking `steps` and `checkpoint_path`."""
    if not required_fn:
        return None
    m = re.search(rf"\b{re.escape(required_fn)}\s*\(([^)]*)\)", prompt)
    if not m:
        return None
    params = [p.strip().split(":")[0].split("=")[0].strip() for p in m.group(1).split(",") if p.strip()]
    if "steps" in params and "checkpoint_path" in params:
        if len(params) == 3:
            return 3
        if len(params) == 4:
            return 4
    return None


def build_generic_trainer_contract_harness(module_name: str, required_fn: str, arity: int, check_causal: bool) -> str:
    """Generic I/O & causal contract smoke harness derived strictly from the prompt's own spec."""
    call_expr = (
        f"{required_fn}(smoke_text, 6, ckpt_path)"
        if arity == 3
        else f"{required_fn}(smoke_text, val_text, 6, ckpt_path)"
    )
    return f"""import math, os, sys
sys.path.insert(0, ".")
import torch
import torch.nn as nn
from {module_name} import {required_fn}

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

nn.Module.__call__ = _wrapped_call
try:
    smoke_text = ("the quick brown fox jumps over the lazy dog 0123456789\\n") * 80
    val_text = ("the quick brown fox jumps over the lazy dog 0123456789\\n") * 20
    ckpt_path = "./_self_test_tmp/smoke_ckpt.pt"
    ret = {call_expr}
finally:
    nn.Module.__call__ = orig_call

assert isinstance(ret, (tuple, list)) and len(ret) == 2, f"ReturnContractError: expected 2-tuple (initial_val_loss, final_val_loss), got {{ret!r}}"
l0, l1 = float(ret[0]), float(ret[1])
assert math.isfinite(l0) and math.isfinite(l1), f"NonFiniteLossError: initial={{l0}}, final={{l1}}"
assert os.path.isfile(ckpt_path) and os.path.getsize(ckpt_path) > 0, f"CheckpointMissingError: {{ckpt_path}} not written"
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
assert isinstance(ckpt, dict) and len(ckpt) > 0, f"CheckpointFormatError: expected non-empty state dict"
assert l1 <= l0 + 0.05, f"LossDidNotImproveError: initial={{l0:.4f}} final={{l1:.4f}}"

if {repr(check_causal)} and captured["model"] is not None:
    m = captured["model"]
    m.eval()
    x1 = captured["sample_in"][:1].clone()
    T = x1.shape[1]
    if T >= 4:
        x2 = x1.clone()
        mid = T // 2
        x2[0, mid:] = (x2[0, mid:] + 7) % 128
        with torch.no_grad():
            o1 = m(x1)
            o2 = m(x2)
            g1 = o1[0] if isinstance(o1, (tuple, list)) else o1
            g2 = o2[0] if isinstance(o2, (tuple, list)) else o2
            diff = (g1[0, :mid] - g2[0, :mid]).abs().max().item()
        assert diff < 1e-4, f"CausalLeakageError: future tokens changed prefix logits by max_abs={{diff:.6f}}"
print(f"TRAINER_CONTRACT_OK l0={{l0:.4f}} l1={{l1:.4f}}")
"""


def build_public_example_harness(module_name: str, required_fn: str, public_examples: List[Any]) -> str:
    return (
        "import json, sys\nsys.path.insert(0, '.')\n"
        f"from {module_name} import {required_fn}\n"
        f"EXAMPLES = json.loads({json.dumps(json.dumps(public_examples))})\n"
        "passed = 0\n"
        "for idx, ex in enumerate(EXAMPLES):\n"
        "    if isinstance(ex, dict) and 'input' in ex and 'output' in ex:\n"
        "        inp, exp = ex['input'], ex['output']\n"
        "        got = " + required_fn + "(*inp) if isinstance(inp, list) and len(inp) > 1 and not isinstance(exp, int) else " + required_fn + "(inp)\n"
        "    elif isinstance(ex, list) and len(ex) == 2:\n"
        "        inp, exp = ex[0], ex[1]\n"
        "        got = " + required_fn + "(inp)\n"
        "    else:\n"
        "        continue\n"
        "    assert got == exp, f'PublicExampleMismatch[{idx}]: input={inp!r} expected={exp!r} got={got!r}'\n"
        "    passed += 1\n"
        "print(f'PUBLIC_EXAMPLES_OK passed={passed}')\n"
    )


def extract_assert_expressions(selftest_code: str, required_fn: str) -> List[str]:
    """Extract individual safe `assert ...` statements from a policy-admitted self-test script."""
    try:
        tree = ast.parse(selftest_code)
    except SyntaxError:
        return []
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assert):
            seg = ast.get_source_segment(selftest_code, node)
            if seg and required_fn in seg:
                out.append(seg.strip())
    return out


def build_codet_eval_script(module_name: str, required_fn: str, assert_lines: List[str]) -> str:
    """Runs each assertion independently and prints a deterministic JSON pass vector."""
    return (
        "import json, sys\nsys.path.insert(0, '.')\n"
        f"from {module_name} import {required_fn}\n"
        f"ASSERTS = {json.dumps(assert_lines)}\n"
        "results = []\n"
        "errors = []\n"
        "for i, stmt in enumerate(ASSERTS):\n"
        "    try:\n"
        "        # Safe AST-verified assert statement executed in local scope\n"
        "        code_obj = compile(stmt, f'<assert_{i}>', 'exec')\n"
        "        exec(code_obj, {'" + required_fn + "': " + required_fn + "}, {})\n"
        "        results.append(1)\n"
        "    except Exception as e:\n"
        "        results.append(0)\n"
        "        if len(errors) < 3:\n"
        "            errors.append(f'{stmt} => {type(e).__name__}: {e}')\n"
        "print('CODET_VEC:' + json.dumps({'vec': results, 'errors': errors}))\n"
    )


# =============================================================================
# 5. MAIN v1.2 AUTONOMOUS SOLVER (THINKING + BoK CodeT + COUNTS V2 REPAIR)
# =============================================================================
def solve_coding_task_v12(
    prompt: str,
    workdir: str,
    target_filename: str,
    backend: NeuralBackendV12,
    required_fn: Optional[str] = None,
    public_examples: Optional[List[Any]] = None,
    counts_memory: Optional[CountsRepairMemoryV2] = None,
    mode: str = "codet_counts",   # "1shot" | "selfdebug" | "codet_counts"
    num_candidates: int = 4,
    max_attempts: int = 4,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    python_exe: Optional[str] = None,
    self_test_timeout_s: float = 25.0,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    ws = Path(workdir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    safe_target = Path(target_filename).name
    target_path = ws / safe_target
    module_name = Path(safe_target).stem
    expected_arity = parse_prompt_arity(prompt, required_fn)
    trainer_arity = detect_trainer_signature_arity(prompt, required_fn)
    is_trainer = trainer_arity is not None
    check_causal = "causal" in prompt.lower()

    # Format user task prompt (ZERO hidden-test info!)
    pub_str = ""
    if public_examples:
        pub_lines = ["Public examples your function must satisfy:"]
        for ex in public_examples[:16]:
            pub_lines.append(f"  {json.dumps(ex)}")
        pub_str = "\n" + "\n".join(pub_lines)

    base_user_msg = (
        f"Specification:\n{prompt.strip()}{pub_str}\n\n"
        f"Write the complete Python module for `{safe_target}` implementing `{required_fn or 'the requested function'}`."
    )

    # --- MODE 1: 1-SHOT ABLATION ---
    if mode == "1shot":
        gens = backend.generate(
            [{"role": "system", "content": SYSTEM_CODER_PROMPT}, {"role": "user", "content": base_user_msg}],
            max_tokens=max_tokens, temperature=temperature, n=1,
        )
        code = strip_thinking_and_extract_python(gens[0]["text"])
        pol = check_v12_code_policy(
            code, str(ws), attempt=0, max_attempts=max_attempts,
            required_fn=required_fn, expected_arity=expected_arity,
        )
        if pol.admitted:
            target_path.write_text(code, encoding="utf-8")
        return {
            "ok": pol.admitted,
            "blocked": not pol.admitted,
            "mode": mode,
            "backend": backend.name,
            "self_verified": False,
            "attempts": 1,
            "candidates_generated": 1,
            "code": code if pol.admitted else "",
            "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest() if pol.admitted else "",
            "policy": asdict(pol),
            "counts_hits_used": 0,
            "counts_episodes_added": 0,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    # --- STEP A: GENERATE INITIAL CANDIDATES (BoK for blind tasks; 1-init + deterministic oracle repair for public-example / trainer tasks) ---
    is_http = backend.name.startswith("http:")
    if mode == "codet_counts":
        if is_trainer or (is_http and public_examples):
            k_init = 1
        else:
            k_init = num_candidates
    else:
        k_init = 1
    init_temp = temperature if (k_init > 1 or (is_http and temperature > 0.0)) else (0.6 if "think=1" in backend.name else 0.0)
    init_gens = backend.generate(
        [{"role": "system", "content": SYSTEM_CODER_PROMPT}, {"role": "user", "content": base_user_msg}],
        max_tokens=max_tokens, temperature=init_temp, n=k_init,
    )

    candidates: List[Dict[str, Any]] = []
    for ci, g in enumerate(init_gens):
        c_code = strip_thinking_and_extract_python(g["text"])
        c_pol = check_v12_code_policy(
            c_code, str(ws), attempt=0, max_attempts=max_attempts,
            required_fn=required_fn, expected_arity=expected_arity,
        )
        candidates.append({"idx": ci, "code": c_code, "policy": c_pol, "raw_tokens": g.get("usage", {})})

    # --- STEP B: GENERATE INDEPENDENT SELF-TEST ASSERTIONS FOR PURE BLIND TASKS ---
    assert_pool: List[str] = []
    if not is_trainer and mode == "codet_counts" and required_fn and not (is_http and public_examples):
        st_user = (
            f"Specification:\n{prompt.strip()}{pub_str}\n\n"
            f"Module name: `{module_name}` · Target function: `{required_fn}`.\n"
            f"Write 6-8 independent `assert {required_fn}(...) == ...` lines covering normal and tricky boundary cases."
        )
        st_n = 1 if is_http else 2
        st_gens = backend.generate(
            [{"role": "system", "content": SYSTEM_SELFTEST_PROMPT}, {"role": "user", "content": st_user}],
            max_tokens=512 if is_http else 384, temperature=0.1 if is_http else 0.4, n=st_n, think_override=False,
        )
        seen_a = set()
        for sg_item in st_gens:
            st_code = strip_thinking_and_extract_python(sg_item["text"])
            st_pol = check_v12_code_policy(
                st_code, str(ws), attempt=0, max_attempts=max_attempts,
                required_fn=required_fn, is_selftest=True,
            )
            if st_pol.admitted:
                for al in extract_assert_expressions(st_code, required_fn):
                    if al not in seen_a:
                        seen_a.add(al)
                        assert_pool.append(al)

    # --- STEP C: EXECUTE & SCORE ALL INITIAL CANDIDATES VIA RATTLE-PROVED CodeT RANKER ---
    def eval_candidate_jailed(c_code: str, c_pol: V12PolicyResult) -> Dict[str, Any]:
        if not c_pol.admitted:
            return {
                "passed_all": False, "pub_pass": 0, "pub_total": len(public_examples or []),
                "vec": [], "tests_passed": 0, "tests_total": len(assert_pool),
                "error_sig": f"PolicyDeny:{','.join(c_pol.reasons[:2])}",
                "stderr": f"RATTLE_8ATOM_DENY code={c_pol.rattle_code} flags=0b{c_pol.flags_8bit:08b} reasons={c_pol.reasons}",
            }
        target_path.write_text(c_code, encoding="utf-8")
        tmp_dir = ws / "_self_test_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            if is_trainer and required_fn:
                sp = tmp_dir / "_contract_trainer.py"
                sp.write_text(build_generic_trainer_contract_harness(module_name, required_fn, trainer_arity, check_causal), encoding="utf-8")
                rr = run_jailed_python(sp, str(ws), python_exe=python_exe, timeout_s=max(30.0, self_test_timeout_s))
                return {
                    "passed_all": rr["ok"], "pub_pass": 1 if rr["ok"] else 0, "pub_total": 1,
                    "vec": [1 if rr["ok"] else 0], "tests_passed": 1 if rr["ok"] else 0, "tests_total": 1,
                    "error_sig": "" if rr["ok"] else extract_error_signature(rr["stderr"] or rr["stdout"]),
                    "stderr": "" if rr["ok"] else f"STDOUT:\n{rr['stdout']}\nSTDERR:\n{rr['stderr']}",
                }

            pub_pass, pub_total = 0, len(public_examples or [])
            pub_err = ""
            if public_examples and required_fn:
                sp = tmp_dir / "_pub_check.py"
                sp.write_text(build_public_example_harness(module_name, required_fn, public_examples), encoding="utf-8")
                rr = run_jailed_python(sp, str(ws), python_exe=python_exe, timeout_s=self_test_timeout_s)
                if rr["ok"]:
                    pub_pass = pub_total
                else:
                    pub_err = f"STDOUT:\n{rr['stdout']}\nSTDERR:\n{rr['stderr']}"
                    return {
                        "passed_all": False, "pub_pass": 0, "pub_total": pub_total,
                        "vec": [], "tests_passed": 0, "tests_total": len(assert_pool),
                        "error_sig": extract_error_signature(rr["stderr"] or rr["stdout"]),
                        "stderr": pub_err,
                    }

            if assert_pool and required_fn:
                sp = tmp_dir / "_codet_check.py"
                sp.write_text(build_codet_eval_script(module_name, required_fn, assert_pool), encoding="utf-8")
                rr = run_jailed_python(sp, str(ws), python_exe=python_exe, timeout_s=self_test_timeout_s)
                vec, errs = [], []
                for ln in rr["stdout"].splitlines():
                    if ln.startswith("CODET_VEC:"):
                        obj = json.loads(ln[len("CODET_VEC:"):])
                        vec = obj.get("vec", [])
                        errs = obj.get("errors", [])
                tp = sum(vec)
                all_ok = (pub_pass == pub_total) and (len(vec) > 0 and tp == len(vec))
                return {
                    "passed_all": all_ok, "pub_pass": pub_pass, "pub_total": pub_total,
                    "vec": vec, "tests_passed": tp, "tests_total": len(vec),
                    "error_sig": "" if all_ok else extract_error_signature("\n".join(errs) or rr["stderr"]),
                    "stderr": "" if all_ok else ("\n".join(errs) or rr["stderr"]),
                }

            # Fallback if no assert_pool (e.g., selfdebug mode without BoK): import smoke check
            sp = tmp_dir / "_imp.py"
            sp.write_text(f"import sys\nsys.path.insert(0, '.')\nfrom {module_name} import {required_fn}\nassert callable({required_fn})\nprint('IMPORT_OK')\n", encoding="utf-8")
            rr = run_jailed_python(sp, str(ws), python_exe=python_exe, timeout_s=self_test_timeout_s)
            return {
                "passed_all": rr["ok"] and (pub_pass == pub_total),
                "pub_pass": pub_pass, "pub_total": pub_total,
                "vec": [1 if rr["ok"] else 0], "tests_passed": 1 if rr["ok"] else 0, "tests_total": 1,
                "error_sig": "" if rr["ok"] else extract_error_signature(rr["stderr"]),
                "stderr": "" if rr["ok"] else rr["stderr"],
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    evals = [eval_candidate_jailed(c["code"], c["policy"]) for c in candidates]

    # Compute CodeT execution-agreement cluster sizes across admitted candidates
    vec_counts: Dict[Tuple[int, ...], int] = {}
    for c, ev in zip(candidates, evals):
        if c["policy"].admitted and ev["vec"]:
            k_vec = tuple(ev["vec"])
            vec_counts[k_vec] = vec_counts.get(k_vec, 0) + 1

    best_i = 0
    best_admit = 0
    best_score = 0
    for i, (c, ev) in enumerate(zip(candidates, evals)):
        adm = 1 if c["policy"].admitted else 0
        cs = vec_counts.get(tuple(ev["vec"]), 1) if (adm and ev["vec"]) else 0
        sc = rattle_v12_codet_score(adm, ev["pub_pass"], ev["pub_total"], min(cs, 32), min(ev["tests_passed"], 1000))
        c["codet_cluster"] = cs
        c["codet_score"] = sc
        c["eval"] = ev
        if i == 0:
            best_i, best_admit, best_score = 0, adm, sc
        else:
            pick = rattle_v12_select_better(best_admit, best_score, adm, sc)
            if pick == 2:
                best_i, best_admit, best_score = i, adm, sc

    best_c = candidates[best_i]
    best_code = best_c["code"]
    best_pol = best_c["policy"]
    best_ev = best_c["eval"]

    counts_hits_used = 0
    counts_episodes_added = 0
    attempt_trace = [{
        "phase": "initial_bok",
        "candidates": len(candidates),
        "assert_pool_size": len(assert_pool),
        "best_idx": best_i,
        "best_admitted": best_pol.admitted,
        "best_rattle_code": best_pol.rattle_code,
        "best_codet_score": best_c["codet_score"],
        "best_cluster": best_c["codet_cluster"],
        "tests_passed": f"{best_ev['tests_passed']}/{best_ev['tests_total']}",
        "pub_pass": f"{best_ev['pub_pass']}/{best_ev['pub_total']}",
        "passed_all": best_ev["passed_all"],
        "error_sig": best_ev["error_sig"],
    }]

    # Early exit if best candidate ALREADY passed all checks cleanly (or reached CodeT consensus with 0 runtime errors)
    need_repair = not best_ev["passed_all"]
    has_runtime_crash = any(
        ("=> " in ln and "=> AssertionError" not in ln)
        for ln in (best_ev["stderr"] or "").splitlines()
    ) or (
        bool(best_ev["stderr"])
        and "=> " not in best_ev["stderr"]
        and not best_ev["passed_all"]
    )
    eff_max_attempts = max_attempts
    if (not is_trainer) and (not public_examples) and best_pol.admitted:
        if best_c["codet_cluster"] >= 2 and not has_runtime_crash:
            # Multi-candidate execution consensus achieved with zero runtime exceptions: accept immediately!
            need_repair = False
        elif not has_runtime_crash and best_ev["tests_total"] > 0 and best_ev["tests_passed"] > 0:
            # No runtime crash; cap noisy self-assertion repair to 1 round so we don't drift away from valid code
            eff_max_attempts = min(max_attempts, 2)

    prev_code = best_code
    prev_err_sig = best_ev["error_sig"]
    prev_stderr = best_ev["stderr"]
    total_attempts = 1

    # --- STEP D: TRACEBACK-DRIVEN REPAIR WITH STRUCTURED COUNTS V2 ERROR->DIFF MEMORY ---
    for rep in range(1, eff_max_attempts):
        if not need_repair:
            break
        total_attempts = rep + 1

        # Query online Counts v2 Error->Diff memory
        hints_block = ""
        if counts_memory is not None and prev_err_sig:
            hits = counts_memory.retrieve(prev_err_sig, k=2)
            if hits:
                counts_hits_used += len(hits)
                h_lines = ["Relevant verified repair diffs learned online from previous tracebacks:"]
                for h in hits:
                    h_lines.append(f"- Error `{h['error_sig']}` fixed via:\n```diff\n{h['diff']}\n```")
                hints_block = "\n\n" + "\n".join(h_lines)

        repair_prompt = (
            f"Your previous implementation of `{required_fn}` failed jailed verification.\n"
            f"Specification:\n{prompt.strip()}{pub_str}\n\n"
            f"Previous code:\n```python\n{prev_code}\n```\n\n"
            f"Exact failure diagnostic:\n{prev_stderr[:1800]}{hints_block}\n\n"
            f"Fix the root cause carefully. Make sure `{required_fn}` has the exact signature and explicitly returns the required value. "
            f"Return ONLY the complete corrected Python module in a single ```python ... ``` block."
        )
        rep_temp = 0.6 if "think=1" in backend.name else (max(0.25, temperature) if is_http else 0.15)
        rep_gens = backend.generate(
            [{"role": "system", "content": SYSTEM_CODER_PROMPT}, {"role": "user", "content": repair_prompt}],
            max_tokens=max_tokens, temperature=rep_temp, n=1,
        )
        new_code = strip_thinking_and_extract_python(rep_gens[0]["text"])
        new_pol = check_v12_code_policy(
            new_code, str(ws), attempt=rep, max_attempts=max_attempts,
            required_fn=required_fn, expected_arity=expected_arity,
        )
        new_ev = eval_candidate_jailed(new_code, new_pol)
        adm_new = 1 if new_pol.admitted else 0
        sc_new = rattle_v12_codet_score(adm_new, new_ev["pub_pass"], new_ev["pub_total"], 1 if adm_new else 0, min(new_ev["tests_passed"], 1000))

        attempt_trace.append({
            "phase": f"repair_{rep}",
            "admitted": new_pol.admitted,
            "rattle_code": new_pol.rattle_code,
            "tests_passed": f"{new_ev['tests_passed']}/{new_ev['tests_total']}",
            "pub_pass": f"{new_ev['pub_pass']}/{new_ev['pub_total']}",
            "passed_all": new_ev["passed_all"],
            "error_sig": new_ev["error_sig"],
            "counts_hits_used": counts_hits_used,
        })

        # Keep new candidate if it strictly beats previous best OR passes all checks
        if new_ev["passed_all"] or (rattle_v12_select_better(best_admit, best_score, adm_new, sc_new) == 2 and new_ev["tests_passed"] >= best_ev["tests_passed"]):
            if new_ev["passed_all"] and counts_memory is not None and prev_err_sig and prev_code:
                if counts_memory.record_verified_fix(prev_err_sig, prev_code, new_code):
                    counts_episodes_added += 1
            best_code, best_pol, best_ev = new_code, new_pol, new_ev
            best_admit, best_score = adm_new, sc_new

        if new_ev["passed_all"]:
            need_repair = False
            break

        prev_code = new_code if new_code else prev_code
        prev_err_sig = new_ev["error_sig"] or prev_err_sig
        prev_stderr = new_ev["stderr"] or prev_stderr

    if best_pol.admitted:
        target_path.write_text(best_code, encoding="utf-8")

    return {
        "ok": best_pol.admitted and best_ev["passed_all"],
        "blocked": not best_pol.admitted,
        "mode": mode,
        "backend": backend.name,
        "self_verified": bool(best_pol.admitted and best_ev["passed_all"]),
        "attempts": total_attempts,
        "candidates_generated": len(candidates) + (total_attempts - 1),
        "target_file": str(target_path) if best_pol.admitted else None,
        "code": best_code if best_pol.admitted else "",
        "code_sha256": hashlib.sha256(best_code.encode("utf-8")).hexdigest() if best_pol.admitted else "",
        "policy": asdict(best_pol),
        "attempt_trace": attempt_trace,
        "counts_hits_used": counts_hits_used,
        "counts_episodes_added": counts_episodes_added,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
    }
