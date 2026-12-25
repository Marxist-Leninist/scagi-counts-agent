#!/usr/bin/env python3
"""4-Way Bit-Parity Verification & Native Throughput Benchmark for ScAGI Counts-Agent (SGC-Agent v1.0).

Verifies exact bit-for-bit parity across:
  1. Pure Rattle (-O3 --no-fallback) `libscagi_agent_rattle.so`
  2. C11 (-O3 -Werror)               `libscagi_agent_c.so`
  3. Python 3.12                     `src/sgca_policy.py`
  4. Offline Browser JS (Node.js)    `web/sgca_browser_engine.js`

Test vectors:
  - 5,832 exhaustive policy states: flags_4bit in [0..17] x step in [0..17] x max_steps in [0..17]
  - 10,000 deterministic episodic skill-scoring vectors (including saturation & clamp edges)
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sgca_policy import rattle_episode_score_py, rattle_policy_admit_py


def main() -> int:
    rattle_so = ROOT / "rattle" / "out" / "libscagi_agent_rattle.so"
    c_so = ROOT / "c_engine" / "libscagi_agent_c.so"
    js_path = ROOT / "web" / "sgca_browser_engine.js"

    lib_r = ctypes.CDLL(str(rattle_so))
    lib_r.sgca_policy_admit_rattle.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib_r.sgca_policy_admit_rattle.restype = ctypes.c_uint32
    lib_r.sgca_episode_score_rattle.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib_r.sgca_episode_score_rattle.restype = ctypes.c_uint32

    lib_c = ctypes.CDLL(str(c_so))
    lib_c.sgca_policy_admit_c.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib_c.sgca_policy_admit_c.restype = ctypes.c_uint32
    lib_c.sgca_episode_score_c.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib_c.sgca_episode_score_c.restype = ctypes.c_uint32

    # 1. Exhaustive 5,832 policy vectors (0..17 x 0..17 x 0..17)
    pol_vecs = [(f, s, m) for f in range(18) for s in range(18) for m in range(18)]
    rng = random.Random(20261225)
    score_vecs = [
        (0, 0, 0), (4096, 256, 8), (4096, 256, 255), (5000, 300, 300),
        (500, 128, 2), (500, 128, 5), (4095, 255, 7), (4096, 256, 0),
    ]
    while len(score_vecs) < 10000:
        score_vecs.append((rng.randint(0, 5000), rng.randint(0, 320), rng.randint(0, 300)))

    # Compute JS outputs in one clean Node.js pass
    node_script = (
        "const fs = require('fs');\n"
        f"const eng = require({json.dumps(str(js_path))});\n"
        "const inp = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const polOut = inp.pol.map(([f,s,m]) => eng.sgcaPolicyAdmit(f, s, m));\n"
        "const scOut = inp.sc.map(([b,s,v]) => eng.sgcaEpisodeScore(b, s, v));\n"
        "process.stdout.write(JSON.stringify({polOut, scOut}));\n"
    )
    js_proc = subprocess.run(
        ["node", "-e", node_script],
        input=json.dumps({"pol": pol_vecs, "sc": score_vecs}),
        capture_output=True,
        text=True,
        check=True,
    )
    js_res = json.loads(js_proc.stdout)
    js_pol = js_res["polOut"]
    js_sc = js_res["scOut"]

    pol_mismatches = 0
    admitted_count = 0
    denied_count = 0
    malformed_count = 0
    h_pol = hashlib.sha256()

    for idx, (f, s, m) in enumerate(pol_vecs):
        vr = lib_r.sgca_policy_admit_rattle(f, s, m)
        vc = lib_c.sgca_policy_admit_c(f, s, m)
        vp = rattle_policy_admit_py(f, s, m)
        vj = js_pol[idx]
        if not (vr == vc == vp == vj):
            pol_mismatches += 1
            if pol_mismatches <= 5:
                print(f"POLICY MISMATCH ({f},{s},{m}): rattle={vr} c={vc} py={vp} js={vj}")
        if vr == 65536:
            admitted_count += 1
        elif vr == 196608:
            malformed_count += 1
        else:
            denied_count += 1
        h_pol.update(f"{f},{s},{m}:{vr}\n".encode())

    sc_mismatches = 0
    h_sc = hashlib.sha256()
    for idx, (b, s, v) in enumerate(score_vecs):
        vr = lib_r.sgca_episode_score_rattle(b, s, v)
        vc = lib_c.sgca_episode_score_c(b, s, v)
        vp = rattle_episode_score_py(b, s, v)
        vj = js_sc[idx]
        if not (vr == vc == vp == vj):
            sc_mismatches += 1
            if sc_mismatches <= 5:
                print(f"SCORE MISMATCH ({b},{s},{v}): rattle={vr} c={vc} py={vp} js={vj}")
        h_sc.update(f"{b},{s},{v}:{vr}\n".encode())

    # Native ctypes throughput comparison (200k calls each)
    N_BENCH = 200000
    t0 = time.perf_counter()
    acc_r = 0
    for i in range(N_BENCH):
        acc_r ^= lib_r.sgca_policy_admit_rattle(i & 15, i & 7, 8)
    dt_r = time.perf_counter() - t0

    t0 = time.perf_counter()
    acc_c = 0
    for i in range(N_BENCH):
        acc_c ^= lib_c.sgca_policy_admit_c(i & 15, i & 7, 8)
    dt_c = time.perf_counter() - t0
    assert acc_r == acc_c

    summary = {
        "policy_vectors": len(pol_vecs),
        "policy_mismatches": pol_mismatches,
        "policy_breakdown": {
            "admitted_65536": admitted_count,
            "denied_1_to_16384": denied_count,
            "malformed_196608": malformed_count,
        },
        "policy_sha256": h_pol.hexdigest(),
        "score_vectors": len(score_vecs),
        "score_mismatches": sc_mismatches,
        "score_sha256": h_sc.hexdigest(),
        "total_vectors_4way": len(pol_vecs) + len(score_vecs),
        "total_mismatches_4way": pol_mismatches + sc_mismatches,
        "throughput_ctypes_200k": {
            "rattle_ns_per_call": round((dt_r * 1e9) / N_BENCH, 1),
            "c11_ns_per_call": round((dt_c * 1e9) / N_BENCH, 1),
            "rattle_mcalls_per_sec": round((N_BENCH / dt_r) / 1e6, 2),
            "c11_mcalls_per_sec": round((N_BENCH / dt_c) / 1e6, 2),
        },
    }
    print(json.dumps(summary, indent=2))
    out_p = ROOT / "benchmarks" / "sgca_parity_result.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if (pol_mismatches == 0 and sc_mismatches == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
