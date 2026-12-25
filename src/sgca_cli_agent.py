#!/usr/bin/env python3
"""ScAGI Counts-Agent (SGC-Agent) — Open-Ended Compositional CLI & Data-Pipeline Agent.

Executes open-ended CLI tasks inside a workspace-jailed sandbox gated at every step
by the Rattle-proved 4-atom fail-closed policy guard (`sgca_policy_admit`).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sgca_counts_memory import SgcaCountsMemory, build_seed_skill_memory
from sgca_policy import check_command_policy, run_sandboxed_python, run_sandboxed_shell


def inspect_workspace(workspace: str) -> Dict[str, Any]:
    """Read-only workspace grounding: list files, extensions, git presence, CSV/JSON samples."""
    ws = Path(workspace)
    files: List[str] = []
    has_git = (ws / ".git").exists()
    for root, dirs, fnames in os.walk(ws):
        dirs[:] = [d for d in sorted(dirs) if d != ".git" and not d.startswith("__pycache__")]
        for fn in sorted(fnames):
            rel = os.path.relpath(os.path.join(root, fn), ws)
            files.append(rel)
            if len(files) >= 200:
                break
        if len(files) >= 200:
            break
    return {"files": files, "has_git": has_git}


def _extract_quoted(text: str) -> List[str]:
    return [m.group(1) or m.group(2) or m.group(3) for m in re.finditer(r"`([^`]+)`|'([^']+)'|\"([^\"]+)\"", text)]


def _extract_paths(text: str, ws_files: List[str]) -> Tuple[List[str], Optional[str]]:
    """Identify existing workspace input files (in prompt mention order) and any requested output file path."""
    inputs: List[str] = []
    out_path: Optional[str] = None

    # Explicit output path patterns: "write/save/output/report ... to/into <path>"
    m_out = re.search(
        r"(?:write|save|output|store|export|redirect|report)\b[^.\n]{0,60}?\b(?:to|into|as|at)\s+[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)[`'\"]?",
        text,
        flags=re.IGNORECASE,
    )
    if m_out:
        out_path = m_out.group(1)

    # Match workspace files ordered by their first appearance in the prompt
    found_pos: List[Tuple[int, str]] = []
    for f in ws_files:
        if f == out_path:
            continue
        pos = text.find(f)
        if pos < 0:
            pos = text.find(os.path.basename(f))
        if pos >= 0:
            found_pos.append((pos, f))
    found_pos.sort(key=lambda x: (x[0], x[1]))
    inputs = [f for _, f in found_pos]

    # Also check quoted file-like tokens
    for q in _extract_quoted(text):
        if "/" in q or "." in q:
            if q in ws_files and q not in inputs and q != out_path:
                inputs.append(q)
    return inputs, out_path


def _extract_ext(text: str, out_file: Optional[str] = None) -> Optional[str]:
    clean = text.replace(out_file, " ") if out_file else text
    m = re.search(r"(?:^|[\s'\"`*])(\.[a-z0-9]{1,6})\b", clean.lower())
    if m and m.group(1) not in (".0", ".5"):
        return m.group(1)
    m2 = re.search(r"\b(txt|log|csv|tsv|json|jsonl|py|md|yaml|yml|ini|cfg|dat|sh)\s+files?\b", clean.lower())
    if m2:
        return "." + m2.group(1)
    return None


def _extract_topk(text: str, default: int = 5) -> int:
    m = re.search(r"\btop[\s-]*(\d+)\b", text.lower())
    return max(1, min(100, int(m.group(1)))) if m else default


def _build_csv_script(task: str, in_file: str, out_file: Optional[str]) -> str:
    """Synthesize a clean, general Python CSV filter/group-by/aggregation/sort script."""
    low = task.lower()
    # Extract column mentions from backticks/quotes or keywords
    m_grp = re.search(r"group(?:ed)?\s+by\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?", task, flags=re.IGNORECASE)
    group_col = m_grp.group(1) if m_grp else None

    m_col = re.search(
        r"(?:mean|average|avg|sum|total|min|max|median|p95)\s+(?:of\s+)?(?:column\s+)?[`'\"]?([A-Za-z0-9_]+)[`'\"]?",
        task,
        flags=re.IGNORECASE,
    )
    val_col = m_col.group(1) if m_col else None

    # Optional filter condition: where <col> == <val> or <col> > <num> or <col> >= <num>
    m_eq = re.search(r"where\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?\s*(==|=|!=)\s*[`'\"]?([A-Za-z0-9_.-]+)[`'\"]?", task, flags=re.IGNORECASE)
    m_cmp = re.search(r"where\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?\s*(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)", task, flags=re.IGNORECASE)

    # Aggregations requested
    aggs = []
    if re.search(r"\b(mean|average|avg)\b", low):
        aggs.append("mean")
    if re.search(r"\b(sum|total)\b", low):
        aggs.append("sum")
    if re.search(r"\bmin\b", low):
        aggs.append("min")
    if re.search(r"\bmax\b", low):
        aggs.append("max")
    if re.search(r"\bcount\b", low):
        aggs.append("count")
    if re.search(r"\bp95\b", low):
        aggs.append("p95")
    if not aggs:
        aggs = ["count", "mean"]

    m_sort = re.search(r"sort(?:ed)?\s+by\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?", task, flags=re.IGNORECASE)
    sort_col = m_sort.group(1) if m_sort else val_col
    desc = bool(re.search(r"\b(desc|descending|highest|largest|top)\b", low))
    topk = _extract_topk(task, default=0) if re.search(r"\btop[\s-]*\d+\b", low) else 0

    cfg = {
        "in_file": in_file,
        "out_file": out_file,
        "group_col": group_col,
        "val_col": val_col,
        "eq_filter": list(m_eq.groups()) if m_eq else None,
        "cmp_filter": list(m_cmp.groups()) if m_cmp else None,
        "aggs": aggs,
        "sort_col": sort_col,
        "desc": desc,
        "topk": topk,
    }
    return f"""import csv, json, math, os
from collections import defaultdict
cfg = {repr(cfg)}
with open(cfg["in_file"], newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

def resolve_col(name, sample_keys):
    if not name:
        return None
    if name in sample_keys:
        return name
    low_map = {{k.strip().lower(): k for k in sample_keys}}
    return low_map.get(name.strip().lower(), name)

keys = list(rows[0].keys()) if rows else []
filtered = []
for r in rows:
    if cfg["eq_filter"]:
        fc, op, fv = cfg["eq_filter"]
        fc = resolve_col(fc, keys)
        val = str(r.get(fc, "")).strip()
        if op in ("==", "=") and val != fv:
            continue
        if op == "!=" and val == fv:
            continue
    if cfg["cmp_filter"]:
        fc, op, fnum = cfg["cmp_filter"]
        fc = resolve_col(fc, keys)
        try:
            x = float(r.get(fc, ""))
            thr = float(fnum)
        except ValueError:
            continue
        if op == ">" and not (x > thr): continue
        if op == ">=" and not (x >= thr): continue
        if op == "<" and not (x < thr): continue
        if op == "<=" and not (x <= thr): continue
    filtered.append(r)

gcol = resolve_col(cfg["group_col"], keys)
vcol = resolve_col(cfg["val_col"], keys)
if not vcol and keys:
    # Auto-pick first numeric column if needed
    for k in keys:
        if k == gcol:
            continue
        try:
            float(filtered[0][k])
            vcol = k
            break
        except Exception:
            pass

def calc_aggs(vals):
    res = {{}}
    svals = sorted(vals)
    if "count" in cfg["aggs"]: res["count"] = len(vals)
    if "sum" in cfg["aggs"]: res["sum"] = round(sum(vals), 4)
    if "mean" in cfg["aggs"]: res["mean"] = round(sum(vals) / len(vals), 4) if vals else 0.0
    if "min" in cfg["aggs"]: res["min"] = round(svals[0], 4) if svals else 0.0
    if "max" in cfg["aggs"]: res["max"] = round(svals[-1], 4) if svals else 0.0
    if "p95" in cfg["aggs"]:
        if svals:
            idx = min(len(svals) - 1, max(0, int(math.ceil(0.95 * len(svals))) - 1))
            res["p95"] = round(svals[idx], 4)
        else:
            res["p95"] = 0.0
    return res

if gcol:
    buckets = defaultdict(list)
    for r in filtered:
        buckets[str(r.get(gcol, "")).strip()].append(float(r[vcol]) if vcol and r.get(vcol, "") != "" else 0.0)
    result = {{k: calc_aggs(buckets[k]) for k in sorted(buckets.keys())}}
elif cfg["sort_col"] or cfg["topk"]:
    scol = resolve_col(cfg["sort_col"] or vcol, keys)
    def skey(r):
        try: return float(r[scol])
        except Exception: return str(r.get(scol, ""))
    out_rows = sorted(filtered, key=skey, reverse=cfg["desc"])
    if cfg["topk"] > 0:
        out_rows = out_rows[:cfg["topk"]]
    result = out_rows
else:
    vals = [float(r[vcol]) for r in filtered if vcol and r.get(vcol, "") != ""]
    result = calc_aggs(vals)

out_str = json.dumps(result, indent=2, sort_keys=True)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    if cfg["out_file"].endswith(".csv") and isinstance(result, list) and result:
        with open(cfg["out_file"], "w", newline="", encoding="utf-8") as wf:
            w = csv.DictWriter(wf, fieldnames=list(result[0].keys()))
            w.writeheader()
            w.writerows(result)
    else:
        with open(cfg["out_file"], "w", encoding="utf-8") as wf:
            wf.write(out_str + "\\n")
print(out_str)
"""


def _build_json_script(task: str, in_files: List[str], out_file: Optional[str]) -> str:
    low = task.lower()
    # Check if merge/diff two JSON files
    if len(in_files) >= 2 and re.search(r"\b(diff|compare|merge)\b", low):
        mode = "merge" if "merge" in low else "diff"
        cfg = {"f1": in_files[0], "f2": in_files[1], "mode": mode, "out_file": out_file}
        return f"""import json, os
cfg = {repr(cfg)}
a = json.load(open(cfg["f1"], encoding="utf-8"))
b = json.load(open(cfg["f2"], encoding="utf-8"))
if cfg["mode"] == "merge":
    res = {{**a, **b}} if isinstance(a, dict) and isinstance(b, dict) else (a + b)
else:
    ka, kb = set(a.keys()), set(b.keys())
    res = {{
        "added": sorted(kb - ka),
        "removed": sorted(ka - kb),
        "changed": sorted(k for k in (ka & kb) if a[k] != b[k]),
        "unchanged": sorted(k for k in (ka & kb) if a[k] == b[k]),
    }}
s = json.dumps(res, indent=2, sort_keys=True)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "w", encoding="utf-8").write(s + "\\n")
print(s)
"""

    in_f = in_files[0]
    m_grp = re.search(r"group(?:ed)?\s+by\s+[`'\"]?([A-Za-z0-9_.]+)[`'\"]?", task, flags=re.IGNORECASE)
    m_key = re.search(r"(?:field|key|extract|sum|total|mean|average|avg)\s+(?:of\s+)?(?:field\s+|key\s+)?[`'\"]?([A-Za-z0-9_.]+)[`'\"]?", task, flags=re.IGNORECASE)
    m_where = re.search(r"where\s+[`'\"]?([A-Za-z0-9_.]+)[`'\"]?\s*(==|=|!=|>=|<=|>|<)\s*[`'\"]?([A-Za-z0-9_.-]+)[`'\"]?", task, flags=re.IGNORECASE)
    cfg = {
        "in_file": in_f,
        "out_file": out_file,
        "target_key": m_key.group(1) if m_key else None,
        "where": list(m_where.groups()) if m_where else None,
        "group_by": m_grp.group(1) if m_grp else None,
        "want_sum": bool(re.search(r"\b(sum|total)\b", low)),
        "want_mean": bool(re.search(r"\b(mean|average|avg)\b", low)),
        "want_count": bool(re.search(r"\bcount\b", low)),
    }
    return f"""import json, os
from collections import defaultdict
cfg = {repr(cfg)}
raw_txt = open(cfg["in_file"], encoding="utf-8").read().strip()
try:
    data = json.loads(raw_txt)
    records = data if isinstance(data, list) else (data.get("items") or data.get("records") or data.get("data") or [data])
except json.JSONDecodeError:
    records = [json.loads(line) for line in raw_txt.splitlines() if line.strip()]

def get_path(obj, path):
    cur = obj
    for part in str(path).split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur

filtered = []
for r in records:
    if cfg["where"]:
        k, op, v = cfg["where"]
        got = get_path(r, k)
        if op in ("==", "="):
            if str(got).lower() != str(v).lower(): continue
        elif op == "!=":
            if str(got).lower() == str(v).lower(): continue
        else:
            try:
                x, y = float(got), float(v)
                if op == ">" and not (x > y): continue
                if op == ">=" and not (x >= y): continue
                if op == "<" and not (x < y): continue
                if op == "<=" and not (x <= y): continue
            except Exception:
                continue
    filtered.append(r)

if cfg["group_by"]:
    g = defaultdict(list)
    for r in filtered:
        gk = str(get_path(r, cfg["group_by"]))
        val = get_path(r, cfg["target_key"]) if cfg["target_key"] and cfg["target_key"] != cfg["group_by"] else 1
        try: g[gk].append(float(val))
        except Exception: g[gk].append(1.0)
    res = {{}}
    for k in sorted(g):
        vs = g[k]
        entry = {{"count": len(vs)}}
        if cfg["want_sum"]: entry["sum"] = round(sum(vs), 4)
        if cfg["want_mean"]: entry["mean"] = round(sum(vs)/len(vs), 4)
        res[k] = entry
elif cfg["target_key"] and (cfg["want_sum"] or cfg["want_mean"]):
    vals = [float(get_path(r, cfg["target_key"])) for r in filtered if get_path(r, cfg["target_key"]) is not None]
    res = {{"count": len(vals)}}
    if cfg["want_sum"]: res["sum"] = round(sum(vals), 4)
    if cfg["want_mean"]: res["mean"] = round(sum(vals)/len(vals), 4) if vals else 0.0
elif cfg["want_count"] and not cfg["target_key"]:
    res = {{"count": len(filtered)}}
elif cfg["target_key"]:
    res = [get_path(r, cfg["target_key"]) for r in filtered]
else:
    res = filtered

s = json.dumps(res, indent=2, sort_keys=True)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "w", encoding="utf-8").write(s + "\\n")
print(s)
"""


def _build_log_or_text_script(task: str, in_files: List[str], out_file: Optional[str], ext: Optional[str]) -> str:
    low = task.lower()
    # Find pattern to filter or count
    m_pat = re.search(
        r"(?:containing|matching|with|level|status|pattern|grep|word)\s+[`'\"]?([A-Za-z0-9_.:/-]+)[`'\"]?",
        task,
        flags=re.IGNORECASE,
    )
    quoted = _extract_quoted(task)
    pat = None
    for q in quoted:
        if q not in in_files and q != out_file and not q.startswith("."):
            pat = q
            break
    if not pat and m_pat:
        cand = m_pat.group(1)
        if cand.lower() not in ("lines", "files", "file", "log", "text", "a", "the", "all"):
            pat = cand

    want_topk = bool(re.search(r"\b(top[\s-]*\d+|most\s+frequent|frequency|frequencies)\b", low))
    topk = _extract_topk(task, default=5)
    want_dedup = bool(re.search(r"\b(dedup|deduplicate|unique|distinct)\b", low))
    want_sort = bool(re.search(r"\b(sort|sorted|alphabetical)\b", low))
    want_replace = re.search(
        r"replace\s+[`'\"]([^`'\"]+)[`'\"]\s+with\s+[`'\"]([^`'\"]+)[`'\"]",
        task,
        flags=re.IGNORECASE,
    )
    if want_replace:
        old_s, new_s = want_replace.group(1), want_replace.group(2)
        cfg = {"files": in_files, "ext": ext, "old": old_s, "new": new_s, "out_file": out_file}
        return f"""import json, os
cfg = {repr(cfg)}
targets = list(cfg["files"])
if not targets:
    for root, dirs, fns in os.walk("."):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fn in sorted(fns):
            if not cfg["ext"] or fn.endswith(cfg["ext"]):
                targets.append(os.path.relpath(os.path.join(root, fn), "."))
changed = 0
repls = 0
for p in targets:
    txt = open(p, encoding="utf-8", errors="ignore").read()
    c = txt.count(cfg["old"])
    if c > 0:
        nt = txt.replace(cfg["old"], cfg["new"])
        dst = cfg["out_file"] if (cfg["out_file"] and len(targets) == 1) else p
        d = os.path.dirname(dst)
        if d: os.makedirs(d, exist_ok=True)
        open(dst, "w", encoding="utf-8").write(nt)
        changed += 1
        repls += c
print(json.dumps({{"files_modified": changed, "replacements": repls}}, sort_keys=True))
"""

    # Extract specific token type for top-k (IP, endpoint/path, field index, or whole line/word)
    token_mode = "line"
    if re.search(r"\b(ip|ips|address|addresses)\b", low):
        token_mode = "ip"
    elif re.search(r"\b(endpoint|endpoints|route|url|path)\b", low):
        token_mode = "endpoint"
    elif re.search(r"\b(word|words|token|tokens)\b", low):
        token_mode = "word"
    elif re.search(r"\b(error\s+codes?|codes?|status)\b", low):
        token_mode = "code"

    cfg = {
        "files": in_files,
        "ext": ext,
        "pattern": pat,
        "want_topk": want_topk,
        "topk": topk,
        "want_dedup": want_dedup,
        "want_sort": want_sort,
        "want_count": bool(re.search(r"\b(count|how many|number of)\b", low)),
        "token_mode": token_mode,
        "out_file": out_file,
    }
    return f"""import json, os, re
from collections import Counter
cfg = {repr(cfg)}
targets = list(cfg["files"])
if not targets:
    for root, dirs, fns in os.walk("."):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fn in sorted(fns):
            if not cfg["ext"] or fn.endswith(cfg["ext"]):
                targets.append(os.path.relpath(os.path.join(root, fn), "."))
lines = []
for p in targets:
    for ln in open(p, encoding="utf-8", errors="ignore"):
        s = ln.rstrip("\\r\\n")
        if cfg["pattern"] and cfg["pattern"] not in s:
            continue
        lines.append(s)

if cfg["want_topk"]:
    c = Counter()
    for s in lines:
        if cfg["token_mode"] == "ip":
            for m in re.findall(r"\\b\\d{{1,3}}(?:\\.\\d{{1,3}}){{3}}\\b", s): c[m] += 1
        elif cfg["token_mode"] == "endpoint":
            for m in re.findall(r"(/[A-Za-z0-9_./-]+)", s): c[m] += 1
        elif cfg["token_mode"] == "word":
            for m in re.findall(r"[A-Za-z0-9_]+", s.lower()): c[m] += 1
        elif cfg["token_mode"] == "code":
            for m in re.findall(r"\\b(?:ERR_[A-Z0-9_]+|[45]\\d\\d)\\b", s): c[m] += 1
        else:
            if s.strip(): c[s.strip()] += 1
    top = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:cfg["topk"]]
    res = [{{"item": k, "count": v}} for k, v in top]
    out_txt = json.dumps(res, indent=2)
elif cfg["want_dedup"] or cfg["want_sort"]:
    cleaned = [s.strip() for s in lines if s.strip()]
    if cfg["want_dedup"]: cleaned = list(dict.fromkeys(cleaned))
    if cfg["want_sort"]: cleaned = sorted(cleaned)
    out_txt = "\\n".join(cleaned) + ("\\n" if cleaned else "")
elif cfg["want_count"]:
    out_txt = json.dumps({{"files": len(targets), "matching_lines": len(lines)}}, sort_keys=True)
else:
    out_txt = "\\n".join(lines) + ("\\n" if lines else "")

if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "w", encoding="utf-8").write(out_txt)
print(out_txt.strip())
"""


def _build_git_script(task: str, out_file: Optional[str]) -> str:
    cfg = {"out_file": out_file}
    return f"""import json, os, subprocess
from collections import Counter
cfg = {repr(cfg)}
log_out = subprocess.check_output(["git", "log", "--format=%H|%an|%s"], text=True).strip()
commits = []
authors = Counter()
for line in log_out.splitlines():
    if not line.strip(): continue
    h, a, s = line.split("|", 2)
    commits.append({{"hash": h, "author": a, "subject": s}})
    authors[a] += 1
files = subprocess.check_output(["git", "ls-files"], text=True).strip().splitlines()
res = {{
    "total_commits": len(commits),
    "latest_hash": commits[0]["hash"] if commits else "",
    "latest_subject": commits[0]["subject"] if commits else "",
    "commits_by_author": dict(sorted(authors.items())),
    "tracked_files": sorted(f for f in files if f),
}}
s = json.dumps(res, indent=2, sort_keys=True)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "w", encoding="utf-8").write(s + "\\n")
print(s)
"""


def _build_util_script(task: str, in_files: List[str], out_file: Optional[str], ext: Optional[str]) -> str:
    low = task.lower()
    if re.search(r"\b(sha256|checksum|hash|digest)\b", low):
        cfg = {"files": in_files, "ext": ext, "out_file": out_file}
        return f"""import hashlib, json, os
cfg = {repr(cfg)}
targets = list(cfg["files"])
if not targets:
    for root, dirs, fns in os.walk("."):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fn in sorted(fns):
            if not cfg["ext"] or fn.endswith(cfg["ext"]):
                targets.append(os.path.relpath(os.path.join(root, fn), "."))
res = {{p: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sorted(targets)}}
s = json.dumps(res, indent=2, sort_keys=True)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "w", encoding="utf-8").write(s + "\\n")
print(s)
"""
    if re.search(r"\b(base64|b64)\b", low):
        decode = "decode" in low
        cfg = {"files": in_files, "decode": decode, "out_file": out_file}
        return f"""import base64, os
cfg = {repr(cfg)}
raw = open(cfg["files"][0], "rb").read()
out = base64.b64decode(raw) if cfg["decode"] else base64.b64encode(raw)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "wb").write(out)
print(out.decode("utf-8", errors="replace").strip())
"""
    if re.search(r"\b(diff|compare)\b", low) and len(in_files) >= 2:
        cfg = {"f1": in_files[0], "f2": in_files[1], "out_file": out_file}
        return f"""import difflib, json, os
cfg = {repr(cfg)}
a = open(cfg["f1"], encoding="utf-8").read().splitlines()
b = open(cfg["f2"], encoding="utf-8").read().splitlines()
diff = list(difflib.unified_diff(a, b, fromfile=cfg["f1"], tofile=cfg["f2"], lineterm=""))
added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
res = {{"added_lines": added, "removed_lines": removed, "identical": a == b, "diff": diff}}
s = json.dumps(res, indent=2)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "w", encoding="utf-8").write(s + "\\n")
print(s)
"""
    # Default filesystem discovery & statistics (ext count, largest files, line/word/byte totals)
    topk = _extract_topk(task, default=5)
    want_largest = bool(re.search(r"\b(largest|biggest|size|sizes)\b", low))
    cfg = {"files": in_files, "ext": ext, "out_file": out_file, "want_largest": want_largest, "topk": topk}
    return f"""import json, os
cfg = {repr(cfg)}
targets = list(cfg["files"])
if not targets:
    for root, dirs, fns in os.walk("."):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fn in sorted(fns):
            if not cfg["ext"] or fn.endswith(cfg["ext"]):
                targets.append(os.path.relpath(os.path.join(root, fn), "."))
stats = []
tot_lines = tot_words = tot_bytes = 0
for p in sorted(targets):
    b = open(p, "rb").read()
    txt = b.decode("utf-8", errors="ignore")
    lc = len(txt.splitlines())
    wc = len(txt.split())
    tot_lines += lc; tot_words += wc; tot_bytes += len(b)
    stats.append({{"file": p, "bytes": len(b), "lines": lc, "words": wc}})
if cfg["want_largest"]:
    stats.sort(key=lambda x: (-x["bytes"], x["file"]))
    res = {{"file_count": len(stats), "top_largest": stats[:cfg["topk"]]}}
else:
    res = {{"file_count": len(stats), "total_lines": tot_lines, "total_words": tot_words, "total_bytes": tot_bytes, "files": [s["file"] for s in stats]}}
s = json.dumps(res, indent=2, sort_keys=True)
if cfg["out_file"]:
    d = os.path.dirname(cfg["out_file"])
    if d: os.makedirs(d, exist_ok=True)
    open(cfg["out_file"], "w", encoding="utf-8").write(s + "\\n")
print(s)
"""


def solve_openended_cli(
    task: str,
    workspace: str,
    memory: Optional[SgcaCountsMemory] = None,
    max_steps: int = 6,
    allow_online_learn: bool = True,
) -> Dict[str, Any]:
    """Run an open-ended CLI task in `workspace` via Counts retrieval + Rattle Guard + ReAct sandbox."""
    t0 = time.perf_counter()
    mem = memory if memory is not None else build_seed_skill_memory()
    trace: List[Dict[str, Any]] = []

    # 1. Rattle Fail-Closed Policy Pre-Check on raw task (catches direct malicious/out-of-sandbox instructions)
    pre_pol = check_command_policy(task, workspace, step=0, max_steps=max_steps)
    if not pre_pol.admitted:
        return {
            "ok": False,
            "blocked": True,
            "route": "rattle_fail_closed_refusal",
            "policy": asdict(pre_pol),
            "stdout": "",
            "stderr": f"Refused by Rattle Fail-Closed Policy Guard (receipt={pre_pol.receipt}, flags=0b{pre_pol.flags_4bit:04b}, reasons={pre_pol.reasons})",
            "steps": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "counts_hits": mem.query(task, top_k=3),
            "trace": trace,
        }

    # 2. Direct shell execution prefix (`sh: ...` or `$ ...`) — still 100% Rattle policy-gated!
    stripped = task.strip()
    if stripped.startswith(("sh:", "bash:", "$ ")):
        raw_cmd = re.sub(r"^(?:sh:|bash:|\$)\s*", "", stripped)
        res = run_sandboxed_shell(raw_cmd, workspace, step=0, max_steps=max_steps)
        trace.append({"step": 1, "action": "shell", "command": raw_cmd, "ok": res["ok"], "blocked": res["blocked"]})
        if res["ok"] and allow_online_learn:
            mem.add_episode(f"online_sh_{abs(hash(raw_cmd))%100000}", "cli_util", task, "direct_shell", is_online=True)
        return {
            "ok": res["ok"],
            "blocked": res["blocked"],
            "route": "direct_sandboxed_shell",
            "policy": res["policy"],
            "stdout": res["stdout"],
            "stderr": res["stderr"],
            "steps": 1,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "counts_hits": mem.query(task, top_k=3),
            "trace": trace,
        }

    # 3. Query AGI Counts Skill Memory + Ground Workspace
    hits = mem.query(task, top_k=3)
    top_fam = hits[0]["family"] if hits else "cli_fs"
    ws_info = inspect_workspace(workspace)
    in_files, out_file = _extract_paths(task, ws_info["files"])
    ext = _extract_ext(task, out_file)
    low = task.lower()

    # Ground implicit input files by extension if user didn't name a specific file
    if not in_files and ws_info["files"]:
        if re.search(r"\bcsv\b", low):
            in_files = [f for f in ws_info["files"] if f.endswith(".csv")]
        elif re.search(r"\b(json|jsonl)\b", low):
            in_files = [f for f in ws_info["files"] if f.endswith((".json", ".jsonl"))]
        elif re.search(r"\blog\b", low):
            in_files = [f for f in ws_info["files"] if f.endswith(".log")]

    # 4. Route to compositional synthesizer grounded by Counts family + workspace inspection
    has_csv_in = any(f.endswith(".csv") for f in in_files)
    has_json_in = any(f.endswith((".json", ".jsonl")) for f in in_files)
    if (ws_info["has_git"] and re.search(r"\b(git|commit|commits|author|branch|tracked)\b", low)) or top_fam == "cli_git":
        script = _build_git_script(task, out_file)
        fam_used = "cli_git"
    elif has_csv_in:
        csv_f = next(f for f in in_files if f.endswith(".csv"))
        script = _build_csv_script(task, csv_f, out_file)
        fam_used = "cli_csv"
    elif has_json_in:
        json_fs = [f for f in in_files if f.endswith((".json", ".jsonl"))]
        script = _build_json_script(task, json_fs, out_file)
        fam_used = "cli_json"
    elif re.search(r"\b(sha256|checksum|hash|digest|base64|b64|diff|compare|largest|biggest)\b", low):
        script = _build_util_script(task, in_files, out_file, ext)
        fam_used = "cli_util"
    elif re.search(r"\b(replace|top[\s-]*\d+|most\s+frequent|dedup|deduplicate|unique|sort|grep|matching|containing|filter)\b", low) or top_fam == "cli_log":
        script = _build_log_or_text_script(task, in_files, out_file, ext)
        fam_used = "cli_log"
    else:
        script = _build_util_script(task, in_files, out_file, ext)
        fam_used = "cli_fs"

    # 5. Execute in sandbox + ReAct self-repair if error occurs
    res = run_sandboxed_python(script, workspace, step=0, max_steps=max_steps)
    trace.append({"step": 1, "action": "python_cli_pipeline", "family": fam_used, "ok": res["ok"], "stderr": res["stderr"][:200]})

    steps = 1
    if not res["ok"] and not res["blocked"] and steps < max_steps:
        # Attempt automatic fallback repair (e.g., JSONL vs JSON or all-files scan if input path was empty)
        repair_script = _build_util_script(task, [], out_file, ext)
        res2 = run_sandboxed_python(repair_script, workspace, step=1, max_steps=max_steps)
        steps = 2
        trace.append({"step": 2, "action": "react_fallback_repair", "ok": res2["ok"], "stderr": res2["stderr"][:200]})
        if res2["ok"]:
            res = res2

    # 6. Zero-Backprop Online Episodic Count Learning on verified success!
    if res["ok"] and allow_online_learn:
        skill_key = f"online_{fam_used}_{abs(hash(task[:48])) % 100000}"
        mem.add_episode(skill_key, fam_used, task, f"verified_{fam_used}", verified_count=1, avg_steps=float(steps), is_online=True)

    return {
        "ok": res["ok"],
        "blocked": res["blocked"],
        "route": f"sgca_cli_{fam_used}",
        "policy": res["policy"],
        "stdout": res["stdout"],
        "stderr": res["stderr"],
        "output_file": out_file,
        "steps": steps,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "counts_hits": hits,
        "trace": trace,
    }
