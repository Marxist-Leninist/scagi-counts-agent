"""Physical CUDA GPU qualification suite for the durable always-on Transformer trainer.
Exercises real NVIDIA CUDA execution, mid-GPU process crash + resume, physical CUDA -> CPU
portable checkpoint fallback (without --allow-gpu on resume), live owner controls, single-GPU
mutual exclusion, stale epoch fencing, checkpoint corruption checks, and causal masking on CUDA.
"""
import hashlib
import io
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from sgca_always_on import PolicyError
from sgca_training_agent import TrainingAgent, validate
import sgca_transformer_task as T

BASE_AUTO = {
    "task": "train_transformer",
    "dataset": T.DATA,
    "architecture": T.ARCH,
    "device": "auto",
    "seed": 62,
    "target_steps": 96,
    "chunk_steps": 8,
}
BASE_STRICT = dict(BASE_AUTO, device="cuda")


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def assert_raises(fn):
    try:
        fn()
    except (PolicyError, ValueError):
        return
    raise AssertionError("expected denial")


def cli(db, *args, lease=60000, allow_gpu=False, expected=0):
    cmd = [
        sys.executable,
        str(HERE / "src" / "sgca_agent_cli.py"),
        "--durable-train",
        "--db",
        str(db),
        "--lease-ms",
        str(lease),
    ]
    if allow_gpu:
        cmd.append("--allow-gpu")
    cmd.extend(map(str, args))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert p.returncode == expected, (p.returncode, p.stdout, p.stderr, args)
    return json.loads(p.stdout)


def submit(db, s=BASE_AUTO, gid="train-gpu", claims=24, deadline=600):
    return cli(db, "submit", gid, canonical(s), "--claims", claims, "--deadline-s", deadline)


def status_of(db, gid="train-gpu"):
    return cli(db, "status", gid)[0]


def events_of(db, gid="train-gpu"):
    return cli(db, "events", gid)


def exact_checkpoint(db, gid="train-gpu", spec=BASE_AUTO):
    a = TrainingAgent(db, 60000, allow_gpu=False)
    r = a.tr_get(gid)
    a.close()
    b = r["checkpoint"]
    assert hashlib.sha256(b).hexdigest() == r["checkpoint_sha"]
    t = T.torch_module()
    m, _ = T.restore(t, b, dict(spec, device="cpu"), r["progress"])
    assert T.param_hash(m) == r["model_sha"]
    obj = t.load(io.BytesIO(b), map_location="cpu", weights_only=True)
    h = hashlib.sha256()

    def visit(v):
        if isinstance(v, dict):
            for k in sorted(v, key=lambda q: (type(q).__name__, str(q))):
                h.update(repr(k).encode() + b":")
                visit(v[k])
        elif isinstance(v, (list, tuple)):
            for k in v:
                visit(k)
        elif t.is_tensor(v):
            h.update(str(v.dtype).encode() + str(tuple(v.shape)).encode() + v.contiguous().numpy().tobytes())
        else:
            h.update(repr(v).encode())

    visit(obj["model"])
    visit(obj["opt"])
    return h.hexdigest(), r["model_sha"], len(b)


def max_cuda_peaks(evts):
    peak_alloc = 0
    peak_res = 0
    for e in evts:
        d = json.loads(e["detail"])
        peak_alloc = max(peak_alloc, int(d.get("cuda_peak_alloc_bytes") or 0))
        peak_res = max(peak_res, int(d.get("cuda_peak_reserved_bytes") or 0))
    return peak_alloc, peak_res


def main():
    t0 = time.monotonic()
    torch = T.torch_module()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Physical single CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_cap = list(torch.cuda.get_device_capability(0))

    checks = {}
    work = Path(tempfile.mkdtemp(prefix="qa-gpu-", dir=HERE))

    # 1. Continuous owner-admitted CUDA run (device='auto', --allow-gpu)
    db_cont = work / "cuda_continuous.sqlite"
    submit(db_cont, BASE_AUTO)
    ra = cli(db_cont, "run", "--seconds", 180, "--ticks", 50, allow_gpu=True)
    a = ra["status"][0]
    assert a["state"] == "done" and a["device"] == "cuda" and a["progress"] == 96 and a["spent"] == 15
    assert a["receipt"]["qualified"] and a["receipt"]["actual_device"] == "cuda"
    assert a["plan"]["device_policy"]["selected"] == "cuda"
    assert a["plan"]["device"]["gpu"] == gpu_name
    pk_alloc, pk_res = max_cuda_peaks(events_of(db_cont))
    assert 0 < pk_alloc <= T.GPU_ALLOC and 0 < pk_res <= T.GPU_RESERVED
    checks["cuda_continuous_auto"] = {
        "receipt": a["receipt"],
        "ticks": ra["ticks"],
        "peak_alloc_bytes": pk_alloc,
        "peak_reserved_bytes": pk_res,
    }

    # 2. Strict CUDA run (device='cuda', --allow-gpu) matches continuous auto bit-for-bit
    db_strict = work / "cuda_strict.sqlite"
    submit(db_strict, BASE_STRICT)
    rs = cli(db_strict, "run", "--seconds", 180, "--ticks", 50, allow_gpu=True)
    s_row = rs["status"][0]
    assert s_row["state"] == "done" and s_row["device"] == "cuda" and s_row["receipt"]["qualified"]
    ca = exact_checkpoint(db_cont)
    cs = exact_checkpoint(db_strict, spec=BASE_STRICT)
    assert ca == cs and a["receipt"]["metrics"] == s_row["receipt"]["metrics"]
    checks["cuda_continuous_strict_parity"] = {
        "model_optimizer_digest": cs[0],
        "model_sha": cs[1],
        "matches_auto_cuda_exact": True,
    }

    # 3. Real mid-CUDA process crash (os._exit(91) after GPU chunk compute, before SQLite commit) + autonomous CUDA resume
    db_crash = work / "cuda_crash.sqlite"
    submit(db_crash, BASE_STRICT)
    r_mid = cli(db_crash, "run", "--seconds", 180, "--ticks", 6, allow_gpu=True)["status"][0]
    assert r_mid["progress"] == 32 and r_mid["phase"] == "train" and r_mid["spent"] == 6 and r_mid["device"] == "cuda"
    crash_code = (
        "import os,sys;sys.path.insert(0,sys.argv[2]);"
        "from sgca_training_agent import TrainingAgent;"
        "a=TrainingAgent(sys.argv[1],60000,allow_gpu=True);"
        "c=a.claim_train();assert c['step']==32 and c['device']=='cuda';"
        "z=a.compute_train(c);assert z['step']==40 and 'checkpoint' in z and z.get('cuda_peak_alloc_bytes',0)>0;"
        "os._exit(91)"
    )
    crash_p = subprocess.run([sys.executable, "-c", crash_code, str(db_crash), str(HERE / "src")], timeout=90)
    assert crash_p.returncode == 91
    r_after = status_of(db_crash)
    assert r_after["progress"] == 32 and r_after["spent"] == 7 and r_after["state"] == "running"
    before_sha = r_after["checkpoint_sha"]
    cli(db_crash, "pause", "train-gpu", "--epoch", 1)
    cli(db_crash, "resume", "train-gpu", "--epoch", 2)
    rb = cli(db_crash, "run", "--seconds", 180, "--ticks", 50, allow_gpu=True)
    b = rb["status"][0]
    assert b["state"] == "done" and b["device"] == "cuda" and b["progress"] == 96 and b["spent"] == 16 and b["epoch"] == 3
    cb = exact_checkpoint(db_crash, spec=BASE_STRICT)
    assert ca == cb and a["receipt"]["metrics"] == b["receipt"]["metrics"]
    checks["cuda_crash_resume_exact"] = {
        "exit_code": 91,
        "committed_before_crash": 32,
        "checkpoint_sha_before": before_sha,
        "continuous_claims": 15,
        "resumed_claims": 16,
        "model_optimizer_digest": cb[0],
        "model_sha": cb[1],
        "checkpoint_bytes": cb[2],
        "exact_match_vs_continuous_cuda": True,
        "metrics_exact": True,
    }

    # 4. Physical CUDA -> CPU portable checkpoint fallback (train 48 steps on GTX 1650 CUDA, pause, fallback, finish on CPU WITHOUT --allow-gpu)
    db_fb = work / "cuda_to_cpu_fallback.sqlite"
    submit(db_fb, BASE_STRICT)
    r_cuda_half = cli(db_fb, "run", "--seconds", 180, "--ticks", 8, allow_gpu=True)["status"][0]
    assert r_cuda_half["progress"] == 48 and r_cuda_half["device"] == "cuda" and r_cuda_half["phase"] == "train"
    cuda_half_sha = r_cuda_half["checkpoint_sha"]
    # Fallback must be rejected while not paused
    assert cli(db_fb, "fallback", "train-gpu", "--epoch", 1, expected=2)["error"]
    p_res = cli(db_fb, "pause", "train-gpu", "--epoch", 1)
    assert p_res["epoch"] == 2 and p_res["state"] == "paused"
    fb_res = cli(db_fb, "fallback", "train-gpu", "--epoch", 2)
    assert fb_res["epoch"] == 3 and fb_res["state"] == "paused"
    r_fb_state = status_of(db_fb)
    assert r_fb_state["device"] == "cpu" and r_fb_state["spec"]["device"] == "cpu"
    assert len(r_fb_state["plan"]["device_history"]) == 1
    assert r_fb_state["plan"]["device_history"][0]["device"] == "cuda"
    assert r_fb_state["plan"]["device_history"][0]["gpu"] == gpu_name
    # Second fallback on now-CPU goal must be rejected
    assert cli(db_fb, "fallback", "train-gpu", "--epoch", 3, expected=2)["error"]
    cli(db_fb, "resume", "train-gpu", "--epoch", 3)
    # Resume WITHOUT --allow-gpu to prove zero GPU dependency after fallback!
    rf = cli(db_fb, "run", "--seconds", 180, "--ticks", 50, allow_gpu=False)
    f_row = rf["status"][0]
    assert f_row["state"] == "done" and f_row["device"] == "cpu" and f_row["progress"] == 96 and f_row["epoch"] == 4
    assert f_row["receipt"]["qualified"] and f_row["receipt"]["actual_device"] == "cpu"
    cf = exact_checkpoint(db_fb, spec=dict(BASE_STRICT, device="cpu"))
    checks["cuda_to_cpu_physical_fallback"] = {
        "cuda_steps_before_fallback": 48,
        "cpu_steps_after_fallback": 48,
        "cuda_checkpoint_sha_at_handover": cuda_half_sha,
        "final_device": f_row["device"],
        "device_history": f_row["plan"]["device_history"],
        "resumed_without_allow_gpu": True,
        "qualified": f_row["receipt"]["qualified"],
        "dev_bpb_fallback": f_row["receipt"]["metrics"]["dev"]["bpb"],
        "test_bpb_fallback": f_row["receipt"]["metrics"]["test"]["bpb"],
        "dev_bpb_pure_cuda": a["receipt"]["metrics"]["dev"]["bpb"],
        "test_bpb_pure_cuda": a["receipt"]["metrics"]["test"]["bpb"],
        "abs_delta_dev_bpb": abs(f_row["receipt"]["metrics"]["dev"]["bpb"] - a["receipt"]["metrics"]["dev"]["bpb"]),
        "abs_delta_test_bpb": abs(f_row["receipt"]["metrics"]["test"]["bpb"] - a["receipt"]["metrics"]["test"]["bpb"]),
        "final_model_sha": cf[1],
        "bit_identical_to_pure_cuda": (cf[1] == ca[1]),
    }

    # 5. Live CUDA pause / stale-chunk rejection / steer / resume
    db_steer = work / "cuda_steer.sqlite"
    submit(db_steer, BASE_STRICT)
    cli(db_steer, "run", "--ticks", 3, "--seconds", 90, allow_gpu=True)
    ag = TrainingAgent(db_steer, 60000, allow_gpu=True)
    c = ag.claim_train()
    assert c["step"] == 8 and c["device"] == "cuda"
    z = ag.compute_train(c)
    assert z["step"] == 16
    ag.control_train("train-gpu", "pause", 1)
    assert not ag.finish_train(c, z)
    assert ag.tr_get("train-gpu")["progress"] == 8
    assert_raises(lambda: ag.control_train("train-gpu", "resume", 1))
    ag.control_train("train-gpu", "steer", 2, target=48, chunk=4)
    ag.control_train("train-gpu", "resume", 3)
    ag.close()
    st_row = cli(db_steer, "run", "--ticks", 30, "--seconds", 120, allow_gpu=True)["status"][0]
    assert st_row["state"] == "done" and st_row["device"] == "cuda" and st_row["progress"] == 48 and st_row["epoch"] == 4
    assert st_row["receipt"]["qualified"]
    checks["cuda_live_pause_steer_resume"] = {
        "stale_cuda_chunk_rejected": True,
        "steered_target_steps": 48,
        "steered_chunk_steps": 4,
        "final_epoch": 4,
        "qualified": True,
        "dev_bpb": st_row["receipt"]["metrics"]["dev"]["bpb"],
    }

    # 6. In-flight CUDA cancel fencing
    db_cancel = work / "cuda_cancel.sqlite"
    submit(db_cancel, BASE_STRICT)
    ag = TrainingAgent(db_cancel, 60000, allow_gpu=True)
    c = ag.claim_train()
    z = ag.compute_train(c)
    ag.control_train("train-gpu", "cancel", 1)
    assert not ag.finish_train(c, z)
    assert ag.tr_get("train-gpu")["state"] == "cancelled"
    ag.close()
    checks["cuda_inflight_cancel"] = True

    # 7. Expired lease reclaim on CUDA
    db_to = work / "cuda_timeout.sqlite"
    submit(db_to, BASE_STRICT)
    a1 = TrainingAgent(db_to, 100, allow_gpu=True)
    a2 = TrainingAgent(db_to, 10000, allow_gpu=True)
    c1 = a1.claim_train()
    time.sleep(0.15)
    c2 = a2.claim_train()
    assert c2 and c1["token"] != c2["token"]
    z2 = a2.compute_train(c2)
    assert a2.finish_train(c2, z2)
    assert not a1.finish_train(c1, z2)
    a1.close()
    a2.close()
    checks["cuda_expired_lease_reclaim"] = True

    # 8. Concurrent two-process CUDA worker race -> single commit
    db_race = work / "cuda_race.sqlite"
    submit(db_race, BASE_STRICT)
    cmd = [sys.executable, str(HERE / "src" / "sgca_agent_cli.py"), "--durable-train", "--db", str(db_race), "--allow-gpu", "tick"]
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    outs = [q.communicate(timeout=90) for q in procs]
    assert all(q.returncode == 0 for q in procs), outs
    parsed = [json.loads(x[0]) for x in outs]
    assert sum(x.get("committed", False) for x in parsed) == 1 and sum(x.get("idle", False) for x in parsed) == 1, parsed
    assert status_of(db_race)["spent"] == 1
    checks["cuda_concurrent_race_single_commit"] = True

    # 9. Single-GPU mutual exclusion between two CUDA goals in the same DB
    db_mutex = work / "cuda_mutex.sqlite"
    submit(db_mutex, BASE_STRICT, gid="gpu-a")
    submit(db_mutex, BASE_STRICT, gid="gpu-b")
    ag = TrainingAgent(db_mutex, 60000, allow_gpu=True)
    # Plan gpu-a -> device becomes 'cuda'
    c_a_plan = ag.claim_train()
    assert c_a_plan["id"] == "gpu-a"
    assert ag.finish_train(c_a_plan, ag.compute_train(c_a_plan))
    # Now claim gpu-a preflight (active running CUDA lease); gpu-b MUST NOT be claimed concurrently!
    c_a_pre = ag.claim_train()
    assert c_a_pre["id"] == "gpu-a" and c_a_pre["device"] == "cuda"
    assert ag.claim_train() is None, "Second CUDA goal must be blocked while first holds active CUDA lease"
    assert ag.finish_train(c_a_pre, ag.compute_train(c_a_pre))
    ag.close()
    checks["cuda_single_gpu_mutual_exclusion"] = True

    # 10. Negative controls: strict CUDA denied without --allow-gpu, corrupted checkpoint denied on claim & fallback, CUDA causal mask
    db_no_admit = work / "cuda_no_admit.sqlite"
    submit(db_no_admit, BASE_STRICT)
    na = cli(db_no_admit, "run", "--ticks", 5, "--seconds", 20, allow_gpu=False)["status"][0]
    assert na["state"] == "failed" and "strict CUDA requested" in na["reason"]

    db_corrupt_fb = work / "cuda_corrupt_fb.sqlite"
    submit(db_corrupt_fb, BASE_STRICT)
    cli(db_corrupt_fb, "run", "--ticks", 3, "--seconds", 90, allow_gpu=True)
    ag = TrainingAgent(db_corrupt_fb, 60000, allow_gpu=True)
    ag.control_train("train-gpu", "pause", 1)
    row = ag.tr_get("train-gpu")
    bad_buf = bytearray(row["checkpoint"])
    bad_buf[-1] ^= 1
    ag.db.execute("UPDATE training_goals SET checkpoint=? WHERE id='train-gpu'", (bytes(bad_buf),))
    ag.db.commit()
    assert_raises(lambda: ag.control_train("train-gpu", "fallback", 2))
    ag.control_train("train-gpu", "resume", 2)
    ag.tick_train()
    assert ag.tr_get("train-gpu")["reason"] == "checkpoint checksum mismatch"
    ag.close()

    # Exact causal future-token leak test ON CUDA for both tiny & 2.2M architectures!
    causal_checks = {}
    for arch, dataset in [(T.ARCH, T.DATA), (T.ARCH_2M, T.DATA_WIKI)]:
        prof = T.get_profile(arch, dataset)
        torch.manual_seed(62)
        m = T.model(torch, prof).to("cuda").eval()
        x = torch.tensor([[65, 66, 67, 68, 69, 70, 71, 72]], dtype=torch.long, device="cuda")
        y = x.clone()
        y[0, -1] = 90
        with torch.no_grad():
            q = m(x)
            w = m(y)
            prefix_max_diff = float((q[:, :-1] - w[:, :-1]).abs().max())
            last_max_diff = float((q[:, -1] - w[:, -1]).abs().max())
            assert prefix_max_diff == 0.0 and last_max_diff > 0.0
        causal_checks[arch] = {"prefix_max_diff": prefix_max_diff, "last_pos_max_diff": last_max_diff}

    # Profile validation bounds check
    base_2m = {
        "task": "train_transformer",
        "dataset": T.DATA_WIKI,
        "architecture": T.ARCH_2M,
        "device": "cuda",
        "seed": 62,
        "target_steps": 1024,
        "chunk_steps": 64,
    }
    assert validate(base_2m) == base_2m
    for bad in [
        dict(base_2m, dataset=T.DATA),
        dict(base_2m, target_steps=2049),
        dict(base_2m, chunk_steps=129),
        dict(BASE_STRICT, target_steps=257),
        dict(BASE_STRICT, chunk_steps=17),
    ]:
        assert_raises(lambda b=bad: validate(b))

    checks["cuda_negative_controls"] = {
        "strict_cuda_denied_without_owner": True,
        "corrupted_ckpt_denied_on_fallback_and_claim": True,
        "causal_future_leak_cuda": causal_checks,
        "profile_allowlist_bounds_enforced": True,
    }

    out = {
        "gpu": gpu_name,
        "cuda_capability": gpu_cap,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "passed_groups": len(checks),
        "wall_seconds": round(time.monotonic() - t0, 3),
        "max_parent_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "max_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "checks": checks,
        "scope": (
            "Physical GTX 1650 CUDA qualification of durable SQLite WAL trainer: continuous CUDA, "
            "mid-GPU crash + exact resume, physical CUDA->CPU fallback without --allow-gpu, "
            "live pause/steer/resume/cancel, single-GPU mutex, and CUDA causal masking."
        ),
    }
    out_path = HERE / "experiments" / "gpu-qualification-receipt.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
