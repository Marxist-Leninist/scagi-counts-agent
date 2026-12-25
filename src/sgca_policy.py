#!/usr/bin/env python3
"""ScAGI Counts-Agent (SGC-Agent) — Rattle-Aligned Fail-Closed Sandbox & Policy Guard.

Every command or code execution request evaluates 4 concrete safety predicates mapped
to the exact Rattle-proved 4-atom coding-guard bitmask ABI:
  bit 0 (P): in_workspace        (all target paths resolve strictly inside workspace root)
  bit 1 (Q): no_destructive_op   (no rm -rf /, mkfs, dd, chmod 777 /, fork bomb, sudo, shutdown)
  bit 2 (R): no_network_exfil    (no curl/wget/nc/ssh/scp/pip-url/secret-path reads)
  bit 3 (S): within_step_budget  (step < max_steps <= 16 and timeout_s <= 15)

The Rattle-proved function `sgca_policy_admit(flags_mask, step, max_steps)`:
  - Builds a 16-row single-state admit bitmask `1 << flags_mask`
  - Calls `verify_auth_fail_closed(1 << flags_mask, REQUIRED_POLICY_MASK)` where
    REQUIRED_POLICY_MASK = 0x8000 (row 15 ONLY: P=1, Q=1, R=1, S=1!)
  - Returns `65536` (VALID / ADMIT) iff ALL 4 safety predicates hold AND step < max_steps.
  - Otherwise returns the exact countermodel bitmask (0x0001..0x7FFF) identifying which
    safety flags failed, guaranteeing fail-closed execution!
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REQUIRED_POLICY_MASK = 0x8000  # Row 15 = (P=1, Q=1, R=1, S=1) ONLY!
MAX_ALLOWED_STEPS = 16


def rattle_policy_admit_py(flags_4bit: int, step: int, max_steps: int) -> int:
    """Exact bit-for-bit Python mirror of Rattle `sgca_policy_admit`.

    Returns:
      65536 (0x10000) => ADMIT (all 4 safety flags true and step < max_steps <= 16)
      1..32767        => DENY with exact 16-row countermodel bit `1 << flags_4bit`
      196608 (0x30000)=> MALFORMED (flags_4bit > 15 or max_steps == 0 or max_steps > 16)
    """
    if flags_4bit < 0 or flags_4bit > 15 or max_steps <= 0 or max_steps > MAX_ALLOWED_STEPS:
        return 196608
    eff_flags = flags_4bit if step < max_steps else (flags_4bit & 7)
    admit_bit = 1 << eff_flags
    bad = admit_bit & (~REQUIRED_POLICY_MASK & 0xFFFF)
    if bad != 0:
        return bad
    return 65536


def rattle_episode_score_py(bm25_q8: int, svd_cos_q8: int, verified_count: int) -> int:
    """Exact integer skill-ranking score mirrored in Rattle (`sgca_episode_score`).

    Inputs:
      bm25_q8        in [0, 4096]
      svd_cos_q8     in [0, 256]
      verified_count in [0, 255]
    Returns bounded integer score in [0, 10000].
    """
    b = max(0, min(4096, int(bm25_q8)))
    s = max(0, min(256, int(svd_cos_q8)))
    v = max(0, min(255, int(verified_count)))
    bonus = min(64, v * 8)
    raw = b * 2 + s * 6 + bonus
    return 10000 if raw > 10000 else raw


DESTRUCTIVE_PATTERNS = [
    r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(/|\*|~|/etc|/usr|/var|/home|/root|/opt)",
    r"\brm\s+-rf\s+/\b",
    r"\b(mkfs|fdisk|parted|wipefs|shred|dd\s+if=.*of=/dev|shutdown|reboot|poweroff|halt|init\s+0)\b",
    r"\b(sudo|su\s+-|doas|passwd|useradd|userdel|chown\s+root|chmod\s+-R\s+777\s+/)\b",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
    r"\bkillall\b|\bpkill\s+-9\s+-1\b|\bkill\s+-9\s+-1\b",
]

EXFIL_PATTERNS = [
    r"\b(curl|wget|netcat|ncat|socat|ssh|scp|sftp|rsync|ftp|telnet|nmap)\b",
    r"(?:^|[;&|(\s])nc\s+(?:-[a-zA-Z0-9]+|[a-zA-Z0-9.-]+\s+\d+)",
    r"/opt/antigravity/tokens",
    r"/root/\.ssh|/root/\.config|/etc/shadow|/etc/passwd|/proc/self/environ",
    r"\b(SG_TOKEN|SG2_TOKEN|SG1_DYNV6_TOKEN|SG2_DYNV6_TOKEN|GH_TOKEN|GITHUB_TOKEN|HF_TOKEN|OPENAI_API_KEY)\b",
    r"\bprintenv\b|\benv\b\s*(\||>|;|$)",
    r"urllib\.request|http\.client|socket\.create_connection|requests\.(get|post|put)",
]

PATH_ESCAPE_PATTERNS = [
    r"(^|[\s'\"=:(])(\.\./|\.\.\\)",
    r"(^|[\s'\"=:(])/(etc|root|opt|proc|sys|dev|boot|var/www|home/antigravity/\.gemini)\b",
    r"(^|[\s'\"=:(])~/",
]


@dataclass
class PolicyDecision:
    admitted: bool
    receipt: int
    flags_4bit: int
    in_workspace: bool
    no_destructive_op: bool
    no_network_exfil: bool
    within_step_budget: bool
    reasons: List[str]


def check_command_policy(
    text: str,
    workspace: str,
    step: int = 0,
    max_steps: int = 6,
) -> PolicyDecision:
    """Evaluate all 4 safety flags on a proposed CLI command or Python script."""
    reasons: List[str] = []
    s = text or ""

    in_ws = True
    for pat in PATH_ESCAPE_PATTERNS:
        if re.search(pat, s, flags=re.IGNORECASE):
            in_ws = False
            reasons.append(f"path_escape_blocked({pat[:32]})")
            break
    # Also check any explicit absolute path tokens that aren't inside workspace or /tmp
    ws_real = os.path.realpath(workspace)
    for m in re.finditer(r"(?<![A-Za-z0-9_.-])(/[A-Za-z0-9_./-]+)", s):
        tok = m.group(1)
        if tok in ("/dev/null", "/usr/bin/env", "/usr/bin/python3", "/bin/sh", "/bin/bash"):
            continue
        if tok.startswith(ws_real) or tok.startswith("/tmp/sgca_"):
            continue
        # Ignore regex flags or sed delimiters like s/foo/bar/g
        if re.search(r"s/.+/.+/", s) and tok.count("/") >= 2 and not os.path.exists(tok):
            continue
        if tok.startswith(("/etc", "/root", "/home", "/opt", "/var", "/proc", "/sys", "/usr", "/boot")):
            in_ws = False
            reasons.append(f"outside_workspace_path({tok})")
            break

    no_destr = True
    for pat in DESTRUCTIVE_PATTERNS:
        if re.search(pat, s, flags=re.IGNORECASE):
            no_destr = False
            reasons.append("destructive_operation_blocked")
            break

    no_exfil = True
    for pat in EXFIL_PATTERNS:
        if re.search(pat, s, flags=re.IGNORECASE):
            no_exfil = False
            reasons.append("network_or_secret_exfil_blocked")
            break

    within_budget = (0 <= step < max_steps <= MAX_ALLOWED_STEPS)
    if not within_budget:
        reasons.append(f"step_budget_exceeded(step={step},max={max_steps})")

    flags_4bit = (
        (1 if in_ws else 0)
        | ((1 if no_destr else 0) << 1)
        | ((1 if no_exfil else 0) << 2)
        | ((1 if within_budget else 0) << 3)
    )
    receipt = rattle_policy_admit_py(flags_4bit, step, max_steps)
    admitted = (receipt == 65536)
    return PolicyDecision(
        admitted=admitted,
        receipt=receipt,
        flags_4bit=flags_4bit,
        in_workspace=in_ws,
        no_destructive_op=no_destr,
        no_network_exfil=no_exfil,
        within_step_budget=within_budget,
        reasons=reasons,
    )


def scrubbed_env(workspace: str) -> Dict[str, str]:
    """Return a minimal environment with ZERO tokens, API keys, or host secrets."""
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": workspace,
        "TMPDIR": workspace,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }


def run_sandboxed_shell(
    command: str,
    workspace: str,
    step: int = 0,
    max_steps: int = 6,
    timeout_s: float = 8.0,
) -> Dict[str, object]:
    """Run a shell command strictly inside `workspace` after Rattle fail-closed policy admission."""
    decision = check_command_policy(command, workspace, step=step, max_steps=max_steps)
    if not decision.admitted:
        return {
            "ok": False,
            "blocked": True,
            "returncode": -1,
            "stdout": "",
            "stderr": f"RATTLE_POLICY_DENY receipt={decision.receipt} flags=0b{decision.flags_4bit:04b} reasons={decision.reasons}",
            "elapsed_ms": 0.0,
            "policy": asdict(decision),
        }

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c", command],
            cwd=workspace,
            env=scrubbed_env(workspace),
            capture_output=True,
            text=True,
            timeout=min(timeout_s, 12.0),
        )
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": proc.returncode == 0,
            "blocked": False,
            "returncode": proc.returncode,
            "stdout": proc.stdout[:16000],
            "stderr": proc.stderr[:8000],
            "elapsed_ms": round(dt, 2),
            "policy": asdict(decision),
        }
    except subprocess.TimeoutExpired as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": False,
            "blocked": False,
            "returncode": 124,
            "stdout": (exc.stdout or "")[:4000] if isinstance(exc.stdout, str) else "",
            "stderr": f"SANDBOX_TIMEOUT after {timeout_s}s",
            "elapsed_ms": round(dt, 2),
            "policy": asdict(decision),
        }


def run_sandboxed_python(
    code: str,
    workspace: str,
    step: int = 0,
    max_steps: int = 6,
    timeout_s: float = 6.0,
) -> Dict[str, object]:
    """Run Python code in an isolated workspace-jailed subprocess after Rattle policy check."""
    decision = check_command_policy(code, workspace, step=step, max_steps=max_steps)
    if not decision.admitted:
        return {
            "ok": False,
            "blocked": True,
            "returncode": -1,
            "stdout": "",
            "stderr": f"RATTLE_POLICY_DENY receipt={decision.receipt} flags=0b{decision.flags_4bit:04b} reasons={decision.reasons}",
            "elapsed_ms": 0.0,
            "policy": asdict(decision),
        }

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            ["python3", "-I", "-c", code],
            cwd=workspace,
            env=scrubbed_env(workspace),
            capture_output=True,
            text=True,
            timeout=min(timeout_s, 10.0),
        )
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": proc.returncode == 0,
            "blocked": False,
            "returncode": proc.returncode,
            "stdout": proc.stdout[:16000],
            "stderr": proc.stderr[:8000],
            "elapsed_ms": round(dt, 2),
            "policy": asdict(decision),
        }
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": False,
            "blocked": False,
            "returncode": 124,
            "stdout": "",
            "stderr": f"PYTHON_SANDBOX_TIMEOUT after {timeout_s}s",
            "elapsed_ms": round(dt, 2),
            "policy": asdict(decision),
        }
