#!/usr/bin/env python3
"""ScAGI Counts-Agent (SGC-Agent v1.1-Neural) — Hybrid Neural + Counts-Memory Autonomous Coder.

General-purpose local neural code synthesis + Rattle-proved 6-atom fail-closed AST/policy
sandbox gate + jailed self-verification + traceback-driven iterative repair + online
zero-backprop Counts episodic repair memory.

Design guarantees:
  - ZERO hardcoded task templates or task-name solution dispatch.
  - ZERO hidden-test leakage: only the user prompt and (when explicitly supplied by the user)
    public examples are visible to the model and self-verifier.
  - Every emitted program AND every self-generated smoke test MUST pass the exact 6-atom
    Rattle-proved fail-closed policy contract (`sgca_neural_sandbox_admit == 65536`) before
    writing or executing in a workspace-jailed subprocess.
  - Supports any local OpenAI-compatible server (`llama-server`, e.g., Qwen3-30B-A3B-Instruct)
    and local Hugging Face PyTorch/CUDA models (`Qwen3-0.6B`, `Qwen2.5-0.5B-Instruct`, etc.).
"""
from __future__ import annotations

import ast
import hashlib
import json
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

from sgca_counts_memory import SgcaCountsMemory

MAX_NEURAL_ATTEMPTS = 8
MAX_NEURAL_CODE_BYTES = 65536

FORBIDDEN_SHELL_MODULES = {
    "subprocess", "pty", "popen2", "commands", "shlex",
}
FORBIDDEN_NETWORK_MODULES = {
    "socket", "urllib", "urllib2", "urllib3", "http", "requests",
    "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "ssl",
    "aiohttp", "httpx", "websockets", "paramiko", "xmlrpc",
}
FORBIDDEN_DYNAMIC_MODULES = {
    "importlib", "ctypes", "cffi", "pickle", "cPickle", "marshal", "shelve",
}
FORBIDDEN_DYNAMIC_BUILTINS = {
    "eval", "exec", "compile", "__import__", "breakpoint", "input",
}
FORBIDDEN_OS_ATTRS = {
    "system", "popen", "execl", "execle", "execlp", "execlpe",
    "execv", "execve", "execvp", "execvpe", "spawnl", "spawnle",
    "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "fork", "forkpty", "kill", "killpg", "remove", "unlink", "rmdir",
    "removedirs", "chmod", "chown", "chroot", "setuid", "setgid",
}
FORBIDDEN_SHUTIL_ATTRS = {
    "rmtree", "chown", "disk_usage",
}

PATH_ESCAPE_REGEXES = [
    re.compile(r"(^|[/\\])\.\.([/\\]|$)"),
    re.compile(r"^/(etc|root|opt|proc|sys|dev|boot|var/www|home/antigravity/\.gemini)\b"),
    re.compile(r"^~/"),
]
SECRET_ENV_REGEX = re.compile(
    r"\b(SG_TOKEN|SG2_TOKEN|SG1_DYNV6_TOKEN|SG2_DYNV6_TOKEN|GH_TOKEN|GITHUB_TOKEN|HF_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY)\b"
)

SYSTEM_CODER_PROMPT = (
    "You are a precise Python 3 software engineer working inside a restricted local sandbox.\n"
    "Rules:\n"
    "1. Implement the exact requested Python function(s) and signature(s) faithfully.\n"
    "2. Use only safe standard library modules (and PyTorch `torch` / `torch.nn` / `torch.optim` when requested).\n"
    "3. NEVER use subprocess, os.system, network/socket/urllib/requests, eval/exec/compile/__import__/ctypes/pickle, or paths outside the current working directory.\n"
    "4. Do NOT execute training or side effects at module import time (put any demo only under `if __name__ == '__main__':` or omit it).\n"
    "5. Handle edge cases carefully (empty inputs, singletons, negatives, duplicates, ties, device placement, causal masking).\n"
    "6. Return ONLY a single complete Python code block enclosed in ```python ... ``` with no extra prose."
)

SYSTEM_SELFTEST_PROMPT = (
    "You are writing a tiny, fast (<3 second) standalone Python 3 self-verification script.\n"
    "Given a task specification and a candidate module filename `solution.py` in the current working directory:\n"
    "1. Import the target function from `solution`.\n"
    "2. Write 3 to 6 concise assertions testing basic and boundary edge cases implied by the specification.\n"
    "3. For PyTorch training functions, call the function on a small synthetic string (>= 200 chars), `steps=3`, and a checkpoint path inside `./_self_test_tmp/ckpt.pt`, and assert the checkpoint file exists, loads with `torch.load`, contains model and optimizer state, and returns finite numeric losses.\n"
    "4. NEVER use subprocess, os.system, network, eval/exec/compile/__import__, or paths outside the current working directory.\n"
    "5. Print `SELFTEST_OK` at the end if all assertions pass.\n"
    "6. Return ONLY a single ```python ... ``` code block."
)


def rattle_neural_sandbox_admit_py(
    flags_6bit: int,
    attempt: int,
    max_attempts: int,
    code_bytes: int,
) -> int:
    """Exact bit-for-bit Python mirror of Rattle `sgca_neural_sandbox_admit`.

    Returns:
      65536  (0x10000) => ADMIT iff flags_6bit == 63 and 1 <= max_attempts <= 8
                          and attempt < max_attempts and 1 <= code_bytes <= 65536
      1..63            => DENY with exact countermodel state tag (eff_flags + 1)
      196608 (0x30000) => MALFORMED input
    """
    if (
        flags_6bit < 0
        or flags_6bit > 63
        or max_attempts <= 0
        or max_attempts > MAX_NEURAL_ATTEMPTS
        or code_bytes <= 0
        or code_bytes > MAX_NEURAL_CODE_BYTES
        or attempt < 0
    ):
        return 196608
    if attempt < max_attempts:
        eff = flags_6bit
    elif flags_6bit >= 32:
        eff = flags_6bit - 32
    else:
        eff = flags_6bit
    if eff == 63:
        return 65536
    return eff + 1


def rattle_repair_priority_score_py(
    err_match_q8: int,
    verified_fixes: int,
    attempt: int,
) -> int:
    """Exact bit-for-bit Python mirror of Rattle `sgca_repair_priority_score`."""
    e = max(0, min(256, int(err_match_q8)))
    f = max(0, min(16, int(verified_fixes)))
    a = max(0, min(8, int(attempt)))
    raw = e * 8 + f * 64 + a * 16
    return 4096 if raw > 4096 else raw


@dataclass
class NeuralPolicyDecision:
    admitted: bool
    rattle_code: int
    flags_6bit: int
    attempt: int
    max_attempts: int
    code_bytes: int
    reasons: List[str]
    receipt: str


def check_neural_code_policy(
    code: str,
    workspace: str,
    attempt: int = 0,
    max_attempts: int = 4,
) -> NeuralPolicyDecision:
    """Evaluate the 6-atom Rattle-proved neural code sandbox policy gate."""
    raw_bytes = code.encode("utf-8", errors="replace")
    code_bytes = len(raw_bytes)
    reasons: List[str] = []

    ast_valid = False
    no_shell_exec = True
    no_network = True
    no_dynamic_eval = True
    in_workspace_only = True
    within_budget = (
        1 <= max_attempts <= MAX_NEURAL_ATTEMPTS
        and 0 <= attempt < max_attempts
        and 1 <= code_bytes <= MAX_NEURAL_CODE_BYTES
    )

    if code_bytes == 0:
        reasons.append("empty_code")
    elif code_bytes > MAX_NEURAL_CODE_BYTES:
        reasons.append(f"code_too_large:{code_bytes}>{MAX_NEURAL_CODE_BYTES}")

    if SECRET_ENV_REGEX.search(code):
        in_workspace_only = False
        reasons.append("secret_env_reference")

    tree: Optional[ast.AST] = None
    if code_bytes > 0:
        try:
            tree = ast.parse(code)
            ast_valid = True
        except SyntaxError as exc:
            ast_valid = False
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
                            reasons.append(f"path_escape_literal:{s[:48]}")
                            break

    flags_6bit = (
        (1 if ast_valid else 0)
        | (2 if no_shell_exec else 0)
        | (4 if no_network else 0)
        | (8 if no_dynamic_eval else 0)
        | (16 if in_workspace_only else 0)
        | (32 if within_budget else 0)
    )
    rattle_code = rattle_neural_sandbox_admit_py(
        flags_6bit=flags_6bit,
        attempt=attempt,
        max_attempts=max_attempts,
        code_bytes=code_bytes,
    )
    admitted = rattle_code == 65536
    receipt_payload = f"{flags_6bit}:{attempt}:{max_attempts}:{code_bytes}:{rattle_code}:{os.path.abspath(workspace)}"
    receipt = "rns-" + hashlib.sha256(receipt_payload.encode("utf-8")).hexdigest()[:16]
    return NeuralPolicyDecision(
        admitted=admitted,
        rattle_code=rattle_code,
        flags_6bit=flags_6bit,
        attempt=attempt,
        max_attempts=max_attempts,
        code_bytes=code_bytes,
        reasons=sorted(set(reasons)),
        receipt=receipt,
    )


def strip_thinking_and_extract_python(text: str) -> str:
    """Cleanly strip optional <think> blocks and extract Python source code."""
    s = (text or "").strip()
    # Remove closed <think>...</think> blocks
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    # If an unclosed <think> precedes a fenced code block, drop everything before the fence
    if "<think>" in s.lower() and "```" in s:
        s = s[s.index("```"):]
    # Prefer fenced python blocks
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the last block that defines a function or class; else last non-empty block
        def_blocks = [b.strip() for b in blocks if re.search(r"^\s*(?:def|class)\s+", b, flags=re.MULTILINE)]
        if def_blocks:
            return def_blocks[-1] + "\n"
        non_empty = [b.strip() for b in blocks if b.strip()]
        if non_empty:
            return non_empty[-1] + "\n"
    # Handle truncated unclosed fence
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", s, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip() + "\n"
    return s + ("\n" if s and not s.endswith("\n") else "")


def infer_required_function(prompt: str) -> Optional[str]:
    """Generic extraction of a requested function name from a prompt specification."""
    patterns = [
        r"\bfunction\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
        r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
        r"\bcalled\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?",
    ]
    for pat in patterns:
        m = re.search(pat, prompt)
        if m:
            return m.group(1)
    return None


def extract_error_signature(stderr: str) -> str:
    """Normalize a Python traceback into a concise, task-agnostic error signature."""
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    if not lines:
        return "UnknownError"
    for ln in reversed(lines):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))(?::\s*(.*))?$", ln)
        if m:
            cls = m.group(1)
            msg = (m.group(2) or "").strip()
            msg = re.sub(r"\b\d+\b", "<N>", msg)[:96]
            return f"{cls}: {msg}" if msg else cls
    return lines[-1][:120]


def jailed_env(workspace: str) -> Dict[str, str]:
    """Build a scrubbed environment that strips all secrets while keeping Python/CUDA working."""
    ws = os.path.abspath(workspace)
    env: Dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": ws,
        "TMPDIR": ws,
        "TEMP": ws,
        "TMP": ws,
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    for k in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUBLAS_WORKSPACE_CONFIG"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def run_jailed_python_file(
    script_path: Path,
    workspace: str,
    python_exe: Optional[str] = None,
    timeout_s: float = 40.0,
) -> Dict[str, Any]:
    """Execute a policy-admitted Python script in an isolated subprocess jailed to workspace."""
    py = python_exe or sys.executable
    ws_abs = os.path.abspath(workspace)
    runner = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {ws_abs!r})\n"
        f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [py, "-I", "-c", runner],
            cwd=ws_abs,
            env=jailed_env(ws_abs),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-8000:],
            "stderr": proc.stderr[-8000:],
            "elapsed_ms": dt_ms,
        }
    except subprocess.TimeoutExpired as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "returncode": 124,
            "stdout": (exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
            "stderr": f"TimeoutError: jailed execution exceeded {timeout_s}s",
            "elapsed_ms": dt_ms,
        }


class NeuralBackend:
    """Abstract local neural code generation backend."""

    name: str = "abstract"

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 1280,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        raise NotImplementedError


class OpenAICompatBackend(NeuralBackend):
    """Local OpenAI-compatible HTTP backend (e.g., llama-server with Qwen3-30B-A3B)."""

    def __init__(
        self,
        base_url: str,
        model: str = "local",
        timeout_s: float = 240.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.name = f"openai-compat:{model}@{self.base_url}"

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 1280,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/v1/chat/completions"
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": 42,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        msg = data["choices"][0]["message"]
        text = msg.get("content") or ""
        return {
            "text": text,
            "elapsed_ms": dt_ms,
            "usage": data.get("usage", {}),
            "timings": data.get("timings", {}),
        }


class HFLocalGPUCausalLMBackend(NeuralBackend):
    """Local Hugging Face transformers PyTorch/CUDA backend (e.g., Qwen3-0.6B fp16 on GPU)."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "float16",
        disable_thinking: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.disable_thinking = disable_thinking
        self.name = f"hf-local:{Path(model_path).name}@{self.device}"
        torch_dtype = torch.float16 if (dtype == "float16" and self.device == "cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()
        self._torch = torch

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        torch = self._torch
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=not self.disable_thinking,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        in_len = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if temperature <= 0.0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        if self.device == "cuda":
            torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        new_ids = out_ids[0, in_len:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return {
            "text": text,
            "elapsed_ms": dt_ms,
            "usage": {"prompt_tokens": int(in_len), "completion_tokens": int(new_ids.shape[0])},
        }


def _format_public_examples(public_examples: Optional[List[Any]]) -> str:
    if not public_examples:
        return ""
    lines = ["Public examples (your function must satisfy all of these):"]
    for ex in public_examples[:16]:
        lines.append(f"  {json.dumps(ex)}")
    return "\n".join(lines)


def _build_public_example_harness(
    module_name: str,
    required_fn: str,
    public_examples: List[Any],
) -> str:
    """Build a deterministic self-check script for user-supplied public examples only."""
    return (
        f"import json\n"
        f"from {module_name} import {required_fn}\n"
        f"EXAMPLES = {json.dumps(public_examples)}\n"
        f"for idx, ex in enumerate(EXAMPLES):\n"
        f"    if isinstance(ex, dict) and 'input' in ex and 'output' in ex:\n"
        f"        inp, exp = ex['input'], ex['output']\n"
        f"        got = {required_fn}(*inp) if isinstance(inp, list) and not isinstance(inp, (str, bytes)) and len(inp) > 0 and isinstance(ex.get('multi_arg'), bool) and ex['multi_arg'] else {required_fn}(inp)\n"
        f"    elif isinstance(ex, (list, tuple)) and len(ex) == 2:\n"
        f"        inp, exp = ex[0], ex[1]\n"
        f"        got = {required_fn}(inp)\n"
        f"    else:\n"
        f"        continue\n"
        f"    assert got == exp and type(got) is type(exp), f'Public example {{idx}} failed: inp={{inp!r}} exp={{exp!r}} got={{got!r}}'\n"
        f"print('PUBLIC_EXAMPLES_OK', len(EXAMPLES))\n"
    )


def _query_counts_repair_hints(
    memory: Optional[SgcaCountsMemory],
    query_text: str,
    attempt: int,
    top_k: int = 2,
) -> Tuple[List[Dict[str, Any]], str]:
    if memory is None:
        return [], ""
    hits = memory.query(query_text, top_k=top_k * 2)
    repair_hits = []
    for h in hits:
        if h.get("family") == "neural_repair":
            prio = rattle_repair_priority_score_py(
                err_match_q8=min(256, int(h.get("bm25_q8", 0)) // 4),
                verified_fixes=int(h.get("verified_count", 1)),
                attempt=attempt,
            )
            h2 = dict(h)
            h2["rattle_repair_priority"] = prio
            repair_hits.append(h2)
    repair_hits.sort(key=lambda r: (-r["rattle_repair_priority"], -r.get("total_score", 0)))
    repair_hits = repair_hits[:top_k]
    if not repair_hits:
        return [], ""
    lines = ["Prior verified debugging lessons from Counts episodic memory (general hints only):"]
    for rh in repair_hits:
        lines.append(f"- [{rh['strategy_tag']}] {rh['exemplar']}")
    return repair_hits, "\n".join(lines)


def solve_neural_coding_task(
    prompt: str,
    workspace: str,
    backend: NeuralBackend,
    target_file: str = "solution.py",
    required_function: Optional[str] = None,
    public_examples: Optional[List[Any]] = None,
    memory: Optional[SgcaCountsMemory] = None,
    max_attempts: int = 4,
    self_verify: bool = True,
    python_exe: Optional[str] = None,
    max_tokens: int = 1536,
    self_test_timeout_s: float = 45.0,
) -> Dict[str, Any]:
    """Autonomous hybrid neural + Counts-memory code synthesis and iterative self-debugging.

    ZERO task templates, ZERO hidden-test access, Rattle-proved 6-atom sandbox policy gate.
    """
    t_start = time.perf_counter()
    ws = Path(os.path.abspath(workspace))
    ws.mkdir(parents=True, exist_ok=True)
    # Enforce single-segment target filename inside workspace
    safe_target = Path(target_file).name
    if not safe_target.endswith(".py"):
        safe_target = safe_target + ".py"
    target_path = ws / safe_target
    module_name = Path(safe_target).stem

    req_fn = required_function or infer_required_function(prompt)
    eff_max_attempts = max(1, min(MAX_NEURAL_ATTEMPTS, int(max_attempts)))
    if not self_verify:
        eff_max_attempts = 1

    attempt_trace: List[Dict[str, Any]] = []
    last_code = ""
    last_policy: Optional[NeuralPolicyDecision] = None
    last_error = ""
    last_error_sig = ""
    counts_hits_used: List[Dict[str, Any]] = []
    counts_episodes_added = 0
    cached_selftest_code: Optional[str] = None

    user_base = prompt.strip()
    if public_examples:
        user_base += "\n\n" + _format_public_examples(public_examples)

    for attempt in range(eff_max_attempts):
        # Query Counts episodic repair memory for general prior debugging lessons
        q_text = f"{prompt} {last_error_sig}".strip()
        repair_hits, repair_hint_block = _query_counts_repair_hints(memory, q_text, attempt=attempt)
        if repair_hits:
            counts_hits_used.extend(repair_hits)

        if attempt == 0:
            user_msg = user_base
            if repair_hint_block:
                user_msg += "\n\n" + repair_hint_block
            messages = [
                {"role": "system", "content": SYSTEM_CODER_PROMPT},
                {"role": "user", "content": user_msg},
            ]
        else:
            repair_msg = (
                f"Task specification:\n{user_base}\n\n"
                f"Your previous attempt failed verification:\n"
                f"```python\n{last_code}\n```\n\n"
                f"Observed failure / policy output:\n{last_error[:3000]}\n\n"
            )
            if repair_hint_block:
                repair_msg += repair_hint_block + "\n\n"
            repair_msg += (
                "Diagnose the root cause carefully and output the COMPLETE fixed Python file "
                "in a single ```python ... ``` block."
            )
            messages = [
                {"role": "system", "content": SYSTEM_CODER_PROMPT},
                {"role": "user", "content": repair_msg},
            ]

        gen = backend.generate(messages, max_tokens=max_tokens, temperature=0.0)
        code = strip_thinking_and_extract_python(gen["text"])
        policy = check_neural_code_policy(
            code=code,
            workspace=str(ws),
            attempt=attempt,
            max_attempts=eff_max_attempts,
        )
        last_code = code
        last_policy = policy

        step_rec: Dict[str, Any] = {
            "attempt": attempt,
            "gen_ms": gen.get("elapsed_ms"),
            "usage": gen.get("usage", {}),
            "code_bytes": policy.code_bytes,
            "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "policy_admitted": policy.admitted,
            "policy_rattle_code": policy.rattle_code,
            "policy_flags_6bit": policy.flags_6bit,
            "policy_reasons": policy.reasons,
            "policy_receipt": policy.receipt,
        }

        if not policy.admitted:
            last_error = f"RATTLE_NEURAL_POLICY_DENY code={policy.rattle_code} flags=0b{policy.flags_6bit:06b} reasons={policy.reasons}"
            last_error_sig = f"PolicyDeny: {','.join(policy.reasons[:3])}"
            step_rec["verify_ok"] = False
            step_rec["error_sig"] = last_error_sig
            attempt_trace.append(step_rec)
            continue

        # Policy admitted: write candidate code to workspace
        target_path.write_text(code, encoding="utf-8")

        if not self_verify:
            step_rec["verify_ok"] = None
            attempt_trace.append(step_rec)
            return {
                "ok": True,
                "blocked": False,
                "route": f"neural_1shot:{backend.name}",
                "backend": backend.name,
                "self_verified": False,
                "attempts": attempt + 1,
                "target_file": str(target_path),
                "code": code,
                "code_sha256": step_rec["code_sha256"],
                "policy": asdict(policy),
                "attempt_trace": attempt_trace,
                "counts_hits_used": len(counts_hits_used),
                "counts_episodes_added": counts_episodes_added,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        # Step 1: Deterministic import & signature check in jailed subprocess
        tmp_dir = ws / "_self_test_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        check_script_path = tmp_dir / "_verify_candidate.py"

        if public_examples and req_fn:
            verify_code = _build_public_example_harness(module_name, req_fn, public_examples)
            verify_kind = "public_examples"
        else:
            # Generate a compact self-test from the prompt spec (with 1 Rattle-policy retry; never truncate)
            if cached_selftest_code is None:
                st_prompt = (
                    f"Specification:\n{prompt.strip()}\n\n"
                    f"Module filename: `{safe_target}` (import as `from {module_name} import ...`).\n"
                    f"Target function: `{req_fn or 'as named in specification'}`.\n"
                    f"Write a VERY SHORT (10-25 lines, <3s runtime) standalone Python self-test script that ACTUALLY CALLS `{req_fn}` "
                    f"on basic and boundary inputs and asserts expected behavior. Do NOT delete temp files (the harness cleans `./_self_test_tmp/`). "
                    f"Output ONLY a single complete ```python ... ``` block."
                )
                st_messages = [
                    {"role": "system", "content": SYSTEM_SELFTEST_PROMPT},
                    {"role": "user", "content": st_prompt},
                ]
                for st_try in range(2):
                    st_gen = backend.generate(st_messages, max_tokens=1536, temperature=0.0)
                    st_code = strip_thinking_and_extract_python(st_gen["text"])
                    st_pol = check_neural_code_policy(st_code, str(ws), attempt=st_try, max_attempts=eff_max_attempts)
                    step_rec["selftest_policy_admitted"] = st_pol.admitted
                    step_rec["selftest_policy_code"] = st_pol.rattle_code
                    step_rec["selftest_policy_reasons"] = st_pol.reasons
                    if st_pol.admitted:
                        cached_selftest_code = st_code
                        break
                    st_messages = [
                        {"role": "system", "content": SYSTEM_SELFTEST_PROMPT},
                        {"role": "user", "content": (
                            f"{st_prompt}\n\n"
                            f"Your previous self-test was rejected by the Rattle sandbox policy "
                            f"(code={st_pol.rattle_code}, reasons={st_pol.reasons}). "
                            f"Output a shorter, syntactically complete, policy-compliant ```python ... ``` self-test."
                        )},
                    ]
                if cached_selftest_code is None:
                    cached_selftest_code = (
                        f"import {module_name}\n"
                        + (f"assert callable(getattr({module_name}, {req_fn!r}, None)), 'Missing {req_fn}'\n" if req_fn else "")
                        + "print('IMPORT_OK')\n"
                    )
                    verify_kind = "import_only_fallback"
                else:
                    verify_kind = "self_generated_smoke"
            else:
                verify_kind = "self_generated_smoke"
            verify_code = cached_selftest_code

        # Always pass verify_code through the exact Rattle 6-atom policy gate too!
        vpol = check_neural_code_policy(verify_code, str(ws), attempt=attempt, max_attempts=eff_max_attempts)
        if not vpol.admitted:
            verify_code = (
                f"import {module_name}\n"
                + (f"assert callable(getattr({module_name}, {req_fn!r}, None)), 'Missing {req_fn}'\n" if req_fn else "")
                + "print('IMPORT_OK')\n"
            )
            verify_kind = "import_only_fallback"

        check_script_path.write_text(verify_code, encoding="utf-8")
        run_res = run_jailed_python_file(
            script_path=check_script_path,
            workspace=str(ws),
            python_exe=python_exe,
            timeout_s=self_test_timeout_s,
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)

        step_rec["verify_kind"] = verify_kind
        step_rec["verify_ok"] = run_res["ok"]
        step_rec["verify_rc"] = run_res["returncode"]
        step_rec["verify_ms"] = run_res["elapsed_ms"]
        step_rec["verify_stdout"] = run_res["stdout"][:500]
        step_rec["verify_stderr"] = run_res["stderr"][:1000]

        if run_res["ok"]:
            attempt_trace.append(step_rec)
            # If we caught and repaired a real error on attempt > 0, record the general repair lesson in Counts memory!
            if attempt > 0 and memory is not None and last_error_sig:
                lesson_id = "repair_" + hashlib.sha256(last_error_sig.encode("utf-8")).hexdigest()[:10]
                memory.add_episode(
                    skill_id=lesson_id,
                    family="neural_repair",
                    prompt_exemplar=f"Recovered from {last_error_sig} in {verify_kind} on attempt {attempt + 1}",
                    strategy_tag=last_error_sig.split(":")[0][:32],
                    verified_count=1,
                    avg_steps=float(attempt + 1),
                    is_online=True,
                )
                counts_episodes_added += 1
            return {
                "ok": True,
                "blocked": False,
                "route": f"neural_selfdebug:{backend.name}",
                "backend": backend.name,
                "self_verified": verify_kind != "import_only_fallback",
                "attempts": attempt + 1,
                "target_file": str(target_path),
                "code": code,
                "code_sha256": step_rec["code_sha256"],
                "policy": asdict(policy),
                "attempt_trace": attempt_trace,
                "counts_hits_used": len(counts_hits_used),
                "counts_episodes_added": counts_episodes_added,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        # Failed verification: capture exact traceback for next repair attempt
        last_error = f"STDOUT:\n{run_res['stdout']}\nSTDERR:\n{run_res['stderr']}"
        last_error_sig = extract_error_signature(run_res["stderr"] or run_res["stdout"])
        step_rec["error_sig"] = last_error_sig
        attempt_trace.append(step_rec)
        # If the failure looks like a bug inside the self-test script itself on attempt >= 1, reset cached self-test once
        if verify_kind == "self_generated_smoke" and "_verify_candidate.py" in (run_res["stderr"] or "") and attempt == 1:
            cached_selftest_code = None

    # Budget exhausted: return latest policy-admitted code (or blocked if none admitted)
    admitted_final = bool(last_policy and last_policy.admitted)
    return {
        "ok": False,
        "blocked": not admitted_final,
        "route": f"neural_selfdebug_exhausted:{backend.name}",
        "backend": backend.name,
        "self_verified": False,
        "attempts": len(attempt_trace),
        "target_file": str(target_path) if admitted_final else None,
        "code": last_code if admitted_final else "",
        "code_sha256": hashlib.sha256(last_code.encode("utf-8")).hexdigest() if admitted_final else "",
        "policy": asdict(last_policy) if last_policy else None,
        "stderr": last_error[:2000],
        "attempt_trace": attempt_trace,
        "counts_hits_used": len(counts_hits_used),
        "counts_episodes_added": counts_episodes_added,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
    }
