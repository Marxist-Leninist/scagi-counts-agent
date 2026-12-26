#!/usr/bin/env python3
import ctypes, hashlib, json, subprocess, time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-coder-v12-20261226/proofs")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = ["--antt", f"Lib.antt={WORK}/Lib.antt", "--antt", f"SgcaCoderV12.antt={WORK}/SgcaCoderV12.antt"]

def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-1500:], flush=True)
        print("STDERR:", p.stderr[-1500:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt

def sha256_file(p: Path): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rt = WORK / "sgca_coder_v12_rattle.rt"
    thm = WORK / "sgca_coder_v12_rattle.theorem"
    typ = WORK / "sgca_coder_v12_rattle.typing"
    elf = WORK / "sgca_coder_v12_rattle.elf"
    so = WORK / "libsgca_coder_v12_rattle.so"
    c_src = WORK / "sgca_coder_v12_c.c"
    c_so = WORK / "libsgca_coder_v12_c.so"

    _, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "sgca_coder_v12_rattle",
                     "--library-crates", "core", "--interface", str(CORE / "core.rti"),
                     "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
                     "--output", str(thm), str(rt)], "theorem")
    _, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "sgca_coder_v12_rattle",
                     "--library-crates", "core", "--interface", str(CORE / "core.rti"),
                     "--contracts", str(CORE / "core.contracts"), *logic_args, *proof_args,
                     "--output", str(typ), str(thm)], "typing")
    _, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1",
                     "--crate-name", "sgca_coder_v12_rattle", "--library-crates", "core",
                     *logic_args, "--output", str(elf), str(CORE / "core.theorem"), str(thm)], "verdict_elf")
    _, dt_run = run([str(elf)], "run_verdict_elf")

    run([R, "bodies", "--threads", "1", "--crate-name", "sgca_coder_v12_rattle",
         "--library-crates", "core", "--interface", str(CORE / "core.rti"),
         "--codegen-interface", str(CORE / "core.rtc"), "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
    run([R, "object", "-O3", "--no-fallback", "--threads", "1",
         "--crate-name", "sgca_coder_v12_rattle", "--library-crates", "core",
         "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
    run([R, "imports", "--library", "--crate-name", "sgca_coder_v12_rattle",
         "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
    run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
    _, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1",
                    "--crate-name", "sgca_coder_v12_rattle", "--library-crates", "core",
                    *logic_args, "--image", str(WORK / "v_base.so"), "--output", str(so),
                    str(CORE / "core.theorem"), str(thm)], "verdict_cdylib")
    run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_src), "-o", str(c_so)], "cc_c11")

    rlib, clib, u64 = ctypes.CDLL(str(so)), ctypes.CDLL(str(c_so)), ctypes.c_uint64
    sigs = {
        "sgca_v12_budget_ok": ([u64]*3, lambda a,m,cb: int(1<=m<=8 and 1<=cb<=65536 and a<m),
            [(0,4,512),(3,4,65536),(4,4,512),(0,0,512),(0,9,512),(0,4,0),(0,4,65537)]),
        "sgca_v12_sandbox_admit": ([u64]*4,
            lambda f,a,m,cb: 196608 if (f>255 or m==0 or m>8 or cb==0 or cb>65536) else (((f-32)+1 if f>=32 else f+1) if a>=m else (65536 if f==255 else f+1)),
            [(255,0,4,512),(254,0,4,512),(191,0,4,512),(127,0,4,512),(255,4,4,512),(31,4,4,512),(256,0,4,512),(255,0,0,512),(255,0,9,512),(255,0,4,0),(255,0,4,65537)]),
        "sgca_v12_signature_contract_ok": ([u64]*3, lambda a,b,c: int(a==1 and b==1 and c==1),
            [(1,1,1),(0,1,1),(1,0,1),(1,1,0),(2,1,1)]),
        "sgca_v12_selftest_contract_ok": ([u64]*3, lambda a,b,c: int(a==1 and b==1 and c>0),
            [(1,1,1),(1,1,5),(0,1,3),(1,0,3),(1,1,0)]),
        "sgca_v12_codet_score": ([u64]*5,
            lambda ad,pp,pt,cs,tp: 0 if (ad!=1 or pp>pt or pp>1000 or cs>32 or tp>1000) else pp*1000000+cs*tp,
            [(1,5,5,4,10),(0,5,5,4,10),(1,6,5,4,10),(1,0,0,3,8),(1,1000,1000,32,1000),(1,1,1,33,1)]),
        "sgca_v12_select_better": ([u64]*4,
            lambda aa,sa,ab,sb: (2 if ab==1 else 0) if aa!=1 else (1 if ab!=1 else (2 if sb>sa else 1)),
            [(0,999,0,999),(0,999,1,1),(1,1,0,999),(1,100,1,200),(1,200,1,200),(1,300,1,200)]),
        "sgca_v12_counts_repair_priority": ([u64]*3,
            lambda ex,vh,dl: 0 if (dl==0 or dl>64) else (1000 if ex==1 else 0)+min(vh,100)*100+(65-dl),
            [(1,3,4),(0,3,4),(1,200,1),(1,5,0),(1,5,65)]),
        "sgca_v12_dynamic_gpu_judge": ([u64]*6,
            lambda sp,st,fl,ld,ck,cz: int(st>0 and sp>=st and fl==1 and ld==1 and ck==1 and cz==1),
            [(11,11,1,1,1,1),(10,11,1,1,1,1),(11,11,0,1,1,1),(11,11,1,0,1,1),(11,11,1,1,0,1),(11,11,1,1,1,0),(0,0,1,1,1,1)]),
    }
    nchk = 0
    for fn, (argt, pyf, cases) in sigs.items():
        rf, cf = getattr(rlib, fn), getattr(clib, fn)
        rf.argtypes = cf.argtypes = argt
        rf.restype = cf.restype = u64
        for args in cases:
            e, r, c = pyf(*args), rf(*args), cf(*args)
            assert e == r == c, f"PARITY FAIL {fn}{args}: py={e} r={r} c={c}"
            nchk += 1
    print(f"[PARITY] {nchk}/{nchk} 3-way bit-exact PASS", flush=True)

    src_orig = rt.read_text()
    mutants = [
        ("m1_allow_over_max_attempts", "if max_attempts > 8 { return 0; }", "if max_attempts > 16 { return 0; }"),
        ("m2_allow_missing_atom_admit", "if flags_8bit == 255 { return 65536; }", "if flags_8bit >= 254 { return 65536; }"),
        ("m3_allow_exhausted_admit", "if attempt >= max_attempts {", "if attempt > max_attempts {"),
        ("m4_allow_none_return", "if has_non_none_return != 1 { return 0; }", "if has_non_none_return > 2 { return 0; }"),
        ("m5_allow_zero_assert_selftest", "if assert_count == 0 { return 0; }", "if assert_count > 999999 { return 0; }"),
        ("m6_allow_unadmitted_codet_score", "if admitted != 1 { return 0; }", "if admitted > 2 { return 0; }"),
        ("m7_allow_pick_unadmitted_a", "if admit_a != 1 {", "if admit_a > 2 {"),
        ("m8_allow_empty_diff_counts", "if diff_lines == 0 { return 0; }", "if diff_lines > 999999 { return 0; }"),
        ("m9_gpu_judge_ignores_causal_leak", "if causal_zero_leak != 1 { return 0; }", "if causal_zero_leak > 2 { return 0; }"),
        ("m10_gpu_judge_ignores_ckpt", "if ckpt_reloaded != 1 { return 0; }", "if ckpt_reloaded > 2 { return 0; }"),
    ]
    mres = {}
    for mn, old, new in mutants:
        assert old in src_orig, mn
        mrt, mthm = WORK / f"{mn}.rt", WORK / f"{mn}.theorem"
        mrt.write_text(src_orig.replace(old, new, 1))
        pm, dm = run([R, "theorem", "--threads", "1", "--crate-name", mn, "--library-crates", "core",
                      "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                      *logic_args, *proof_args, "--output", str(mthm), str(mrt)], mn, allow_fail=True)
        assert pm.returncode != 0, f"SOUNDNESS BUG: {mn} accepted!"
        mres[mn] = {"rejected": True, "rc": pm.returncode, "seconds": dm}

    ax_p = Path(str(elf) + ".axioms")
    ax_n = len([x for x in ax_p.read_text().splitlines() if x.strip()]) if ax_p.is_file() else 0
    rec = {
        "schema": "scagi.counts_agent.coder_v12_rattle_proof.v1",
        "unproved_flag_used": False, "verdict_elf_rc": 0, "axioms_lines": ax_n,
        "exports": list(sigs.keys()), "exports_count": len(sigs),
        "parity_3way_cases": nchk, "parity_3way_pass": True,
        "mutants_rejected": f"{len(mres)}/{len(mutants)}", "mutant_details": mres,
        "timings_s": {"theorem": dt_thm, "typing": dt_typ, "verdict_elf": dt_elf, "run_verdict_elf": dt_run, "verdict_cdylib": dt_so},
        "artifacts": {
            "sgca_coder_v12_rattle.elf": {"bytes": elf.stat().st_size, "sha256": sha256_file(elf)},
            "libsgca_coder_v12_rattle.so": {"bytes": so.stat().st_size, "sha256": sha256_file(so)},
            "libsgca_coder_v12_c.so": {"bytes": c_so.stat().st_size, "sha256": sha256_file(c_so)},
        },
        "scope_boundary": "Formally proved in Pure Rattle + AnTT (ZERO --unproved, 0 axioms): 8-atom fail-closed sandbox & return-contract bitmask, non-trivial self-test gate, bounded Best-of-K CodeT execution-consensus scorer and fail-closed candidate selector, structured Counts v2 Error->Diff repair priority, and 4-check dynamic GPU trainer judge. CPython AST parser, OS subprocess jail, PyTorch/CUDA runtime, and neural model weights remain outside the proved kernel.",
    }
    (WORK / "sgca_coder_v12_rattle_receipt.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print("[PROOFS_V12_COMPLETE]", json.dumps({"exports": len(sigs), "parity": f"{nchk}/{nchk}", "mutants_rejected": rec["mutants_rejected"], "elf_bytes": elf.stat().st_size, "so_bytes": so.stat().st_size, "axioms_lines": ax_n}), flush=True)

if __name__ == "__main__":
    main()
