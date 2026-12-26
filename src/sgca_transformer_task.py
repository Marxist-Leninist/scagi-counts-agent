"""Fixed allowlisted causal Transformer tasks; no arbitrary data/code, network or subprocess.
Supports two closed allowlisted profiles:
  1. tiny-causal-byte-transformer-v1 + synthetic-language-v1 (26,368 params; synthetic grammar control)
  2. gpu-causal-byte-transformer-2m-v1 + wikitext2-docs-v1 (2,201,088 params; CC-BY-SA-3.0 WikiText-2 docs)
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import gzip
import hashlib
import io
import json
import math
import random
import shutil
import time
from pathlib import Path

ARCH = "tiny-causal-byte-transformer-v1"
DATA = "synthetic-language-v1"
ARCH_2M = "gpu-causal-byte-transformer-2m-v1"
DATA_WIKI = "wikitext2-docs-v1"

VOCAB = 128
SEQ = 32
WIDTH = 32
HEADS = 4
LAYERS = 2
BATCH = 8
MAX_CHECKPOINT = 16 * 1024 * 1024
GPU_FREE = 2 * 1024**3
GPU_ALLOC = 256 * 1024**2
GPU_RESERVED = 512 * 1024**2
TORCH_VERSION = "2.7.1"
ALLOWED_TORCH_VERSIONS = ("2.7.1", "2.10.0", "2.14.1")
MAX_STAGE_S = 45

WIKITEXT2_GZ_PATH = Path(__file__).resolve().parents[1] / "data" / "wikitext2_docs_v1.json.gz"
WIKITEXT2_GZ_SHA256 = "4f59518b2fedd36a6611c77b6885f72356223fb06171dbdb72c20b48b552a26f"
WIKITEXT2_RAW_SHA256 = "e3ef56d2d812a1b1e27941fa3dda16ab82838f1df993249da25d92fd7865aa2e"

PROFILES = {
    (ARCH, DATA): {
        "arch": ARCH,
        "data": DATA,
        "vocab": VOCAB,
        "seq": SEQ,
        "width": WIDTH,
        "heads": HEADS,
        "layers": LAYERS,
        "ff": 2 * WIDTH,
        "batch": BATCH,
        "lr": 0.003,
        "warmup_steps": 0,
        "decay_start": 0,
        "min_lr": 0.003,
        "max_target_steps": 256,
        "max_chunk_steps": 16,
        "max_checkpoint": MAX_CHECKPOINT,
        "gpu_free": GPU_FREE,
        "gpu_alloc": GPU_ALLOC,
        "gpu_reserved": GPU_RESERVED,
        "max_stage_s": MAX_STAGE_S,
        "eval_batch": 1,
        "ref_check_windows": None,
    },
    (ARCH_2M, DATA_WIKI): {
        "arch": ARCH_2M,
        "data": DATA_WIKI,
        "vocab": 256,
        "seq": 128,
        "width": 192,
        "heads": 6,
        "layers": 6,
        "ff": 512,
        "batch": 32,
        "lr": 0.0015,
        "warmup_steps": 32,
        "decay_start": 256,
        "min_lr": 0.0002,
        "max_target_steps": 2048,
        "max_chunk_steps": 128,
        "max_checkpoint": 48 * 1024 * 1024,
        "gpu_free": 2 * 1024**3,
        "gpu_alloc": 1024 * 1024**2,
        "gpu_reserved": 2048 * 1024**2,
        "max_stage_s": 180,
        "eval_batch": 32,
        "ref_check_windows": 8,
    },
}

_DOC_CACHE = {}


def get_profile(arch=ARCH, data=DATA):
    key = (arch, data)
    if key not in PROFILES:
        raise ValueError("unknown task/dataset/architecture")
    return PROFILES[key]


def max_checkpoint_for(spec):
    return get_profile(spec["architecture"], spec["dataset"])["max_checkpoint"]


def lr_for_step(prof, step):
    if prof["warmup_steps"] <= 0:
        return prof["lr"]
    if step < prof["warmup_steps"]:
        return prof["lr"] * float(step + 1) / float(prof["warmup_steps"])
    if prof["decay_start"] > 0 and step >= prof["decay_start"]:
        scale = math.sqrt(float(prof["decay_start"]) / float(step + 1))
        return max(prof["min_lr"], prof["lr"] * scale)
    return prof["lr"]


def torch_module():
    import torch
    ver = torch.__version__.split("+")[0]
    if ver not in ALLOWED_TORCH_VERSIONS:
        raise ValueError(f"unpinned torch version: {ver}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


def docs(dataset=DATA):
    if dataset in _DOC_CACHE:
        return _DOC_CACHE[dataset]
    if dataset == DATA:
        # Frozen authored grammar. Split by distinct complete documents, not adjacent windows.
        people = ("Ada", "Ben", "Cora", "Dina", "Eli", "Finn", "Gail", "Hana")
        animals = ("cat", "dog", "hare", "fox", "bird", "mole", "duck", "goat")
        places = ("park", "yard", "hill", "wood", "pond", "barn", "lane", "field")
        actions = ("sees", "helps", "calls", "finds", "likes", "feeds", "follows", "greets")
        out = {"train": [], "dev": [], "test": []}
        for i, p in enumerate(people):
            for j, a in enumerate(animals):
                for k, l in enumerate(places):
                    s = f"{p} {actions[(i + j + k) % 8]} a {a} near the {l}.\n"
                    mod = int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 10
                    out["test" if mod == 0 else "dev" if mod == 1 else "train"].append(s)
        assert len(set(sum(out.values(), []))) == 512
        _DOC_CACHE[dataset] = out
        return out
    if dataset == DATA_WIKI:
        if not WIKITEXT2_GZ_PATH.is_file():
            raise ValueError("bundled wikitext2 corpus missing")
        gz_raw = WIKITEXT2_GZ_PATH.read_bytes()
        if hashlib.sha256(gz_raw).hexdigest() != WIKITEXT2_GZ_SHA256:
            raise ValueError("wikitext2 corpus gzip sha256 mismatch")
        raw = gzip.decompress(gz_raw)
        if hashlib.sha256(raw).hexdigest() != WIKITEXT2_RAW_SHA256:
            raise ValueError("wikitext2 corpus payload sha256 mismatch")
        obj = json.loads(raw.decode("utf-8"))
        if obj.get("schema") != DATA_WIKI:
            raise ValueError("wikitext2 corpus schema mismatch")
        out = obj["splits"]
        seen = set()
        for sp in ("train", "dev", "test"):
            for doc in out[sp]:
                b = doc.encode("utf-8")
                if b"\x00" in b:
                    raise ValueError("unexpected nul byte in corpus")
                h = hashlib.sha256(b).hexdigest()
                if h in seen:
                    raise ValueError("cross-split document overlap")
                seen.add(h)
        _DOC_CACHE[dataset] = out
        return out
    raise ValueError("unknown dataset")


def data_receipt(dataset=DATA):
    return {
        k: {
            "sha256": hashlib.sha256("".join(v).encode("utf-8")).hexdigest(),
            "docs": len(v),
            "bytes": sum(len(s.encode("utf-8")) for s in v),
        }
        for k, v in docs(dataset).items()
    }


def model(torch, prof=None):
    if prof is None:
        prof = PROFILES[(ARCH, DATA)]
    nn = torch.nn
    width, heads, layers, ff, vocab, seq = (
        prof["width"],
        prof["heads"],
        prof["layers"],
        prof["ff"],
        prof["vocab"],
        prof["seq"],
    )

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.proj = nn.Linear(width, width)
            self.ln2 = nn.LayerNorm(width)
            self.fc = nn.Linear(width, ff)
            self.out = nn.Linear(ff, width)

        def forward(self, x):
            B, T, D = x.shape
            q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, heads, D // heads).permute(2, 0, 3, 1, 4).unbind(0)
            a = q @ k.transpose(-2, -1) / (D // heads) ** 0.5
            a = a.masked_fill(torch.ones(T, T, device=x.device, dtype=torch.bool).triu(1), float("-inf"))
            z = (a.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D)
            y = x + self.proj(z)
            return y + self.out(torch.nn.functional.gelu(self.fc(self.ln2(y))))

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, width)
            self.pos = nn.Embedding(seq, width)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, vocab, bias=False)

        def forward(self, ids):
            z = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
            for b in self.blocks:
                z = b(z)
            return self.head(self.norm(z))

    return Transformer()


def batch(torch, ds, seed, step, device, prof=None):
    if prof is None:
        prof = PROFILES[(ARCH, DATA)]
    seq, bsz = prof["seq"], prof["batch"]
    # Restart has no RNG cursor: each exact absolute optimizer step determines rows and offsets.
    rng = random.Random((seed << 32) + step)
    rows = []
    for _ in range(bsz):
        s = ds[rng.randrange(len(ds))].encode("utf-8")
        off = rng.randrange(max(1, len(s) - seq))
        t = s[off:off + seq + 1]
        # Ignore unused positions in loss; causal mask ensures padding never affects earlier targets.
        rows.append(list(t) + [0] * (seq + 1 - len(t)))
    v = torch.tensor(rows, dtype=torch.long, device=device)
    return v[:, :-1], v[:, 1:]


def param_hash(m):
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode() + b"\0")
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def checkpoint(torch, m, opt, step, spec):
    prof = get_profile(spec["architecture"], spec["dataset"])
    b = io.BytesIO()
    torch.save({
        "arch": prof["arch"],
        "data": prof["data"],
        "seed": spec["seed"],
        "step": step,
        "model": m.state_dict(),
        "opt": opt.state_dict(),
        "model_sha": param_hash(m),
    }, b)
    v = b.getvalue()
    if len(v) > prof["max_checkpoint"]:
        raise ValueError("checkpoint size cap")
    return v


def restore(torch, payload, spec, step):
    prof = get_profile(spec["architecture"], spec["dataset"])
    torch.manual_seed(spec["seed"])
    m = model(torch, prof).to(spec["device"])
    opt = torch.optim.AdamW(m.parameters(), lr=prof["lr"], foreach=False)
    if payload is not None:
        if len(payload) > prof["max_checkpoint"]:
            raise ValueError("checkpoint size")
        obj = torch.load(io.BytesIO(payload), map_location=spec["device"], weights_only=True)
        if (obj["arch"], obj["data"], obj["seed"], obj["step"]) != (prof["arch"], prof["data"], spec["seed"], step):
            raise ValueError("checkpoint identity")
        m.load_state_dict(obj["model"], strict=True)
        opt.load_state_dict(obj["opt"])
        if param_hash(m) != obj["model_sha"]:
            raise ValueError("model checksum mismatch")
    return m, opt


def device_guard(torch, device, allow_gpu, prof=None):
    if prof is None:
        prof = PROFILES[(ARCH, DATA)]
    if device == "cpu":
        return {"device": "cpu", "threads": torch.get_num_threads(), "torch": torch.__version__}
    if not allow_gpu:
        raise ValueError("GPU worker allocation not authorized")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("requires exactly one owner-selected visible CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    if free < prof["gpu_free"]:
        raise ValueError("GPU free-memory admission below 2 GiB")
    # This controls allocator reservations by THIS process, not other processes or total board memory.
    torch.cuda.set_per_process_memory_fraction(min(1.0, prof["gpu_reserved"] / total), 0)
    if torch.cuda.memory_allocated() > prof["gpu_alloc"] or torch.cuda.memory_reserved() > prof["gpu_reserved"]:
        raise ValueError("GPU process memory cap")
    return {
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "admitted_free": free,
        "total": total,
        "gpu_alloc_cap": prof["gpu_alloc"],
        "gpu_reserved_cap": prof["gpu_reserved"],
    }


def guard_stage(torch, device, started, deadline, prof=None):
    if prof is None:
        prof = PROFILES[(ARCH, DATA)]
    if time.monotonic() - started >= prof["max_stage_s"] or time.time_ns() // 1000000 >= deadline:
        raise TimeoutError("stage time bound")
    if device == "cuda":
        if torch.cuda.memory_allocated() > prof["gpu_alloc"] or torch.cuda.memory_reserved() > prof["gpu_reserved"]:
            raise ValueError("GPU process memory cap")


def _ref_logits(torch, m, x, prof=None):
    if prof is None:
        prof = PROFILES[(ARCH, DATA)]
    width, heads = prof["width"], prof["heads"]
    # Explicit independent forward expression for the held-out verifier (different shape/attention
    # formulation from batched native model forward). Same underlying torch ops, not independent hardware.
    F = torch.nn.functional
    z = m.emb(x) + m.pos(torch.arange(x.size(1), device=x.device))
    for b in m.blocks:
        def linear(t, layer):
            return t @ layer.weight.T + layer.bias if layer.bias is not None else t @ layer.weight.T
        def norm(t, layer):
            return F.layer_norm(t, (width,), layer.weight, layer.bias, layer.eps)
        q, k, v = linear(norm(z, b.ln1), b.qkv).chunk(3, dim=-1)
        heads_out = []
        for h in range(heads):
            a = h * (width // heads)
            end = a + width // heads
            qq, kk, vv = q[:, :, a:end], k[:, :, a:end], v[:, :, a:end]
            scores = (qq @ kk.transpose(1, 2)) / (width // heads) ** 0.5
            for p in range(scores.size(1)):
                scores[:, p, p + 1:] = float("-inf")
            heads_out.append(torch.softmax(scores, -1) @ vv)
        z = z + linear(torch.cat(heads_out, -1), b.proj)
        z = z + linear(F.gelu(linear(norm(z, b.ln2), b.fc)), b.out)
    return linear(norm(z, m.norm), m.head)


def evaluate(torch, m, split, device, started, deadline, prof=None):
    if prof is None:
        prof = PROFILES[(ARCH, DATA)]
    seq = prof["seq"]
    eval_bsz = prof["eval_batch"]
    ref_cap = prof["ref_check_windows"]
    m.eval()
    total = 0.0
    count = 0
    correct = 0
    maxdiff = 0.0
    ref_checked = 0
    with torch.no_grad():
        if eval_bsz <= 1:
            for s in docs(prof["data"])[split]:
                t = list(s.encode("utf-8"))
                for start in range(0, len(t) - 1, seq):
                    window = t[start:start + seq + 1]
                    x = torch.tensor([window[:-1]], device=device)
                    y = torch.tensor(window[1:], device=device)
                    ref = _ref_logits(torch, m, x, prof)[0]
                    normal = m(x)[0]
                    maxdiff = max(maxdiff, float((ref - normal).abs().max()))
                    ref_checked += 1
                    l = -ref.double().log_softmax(-1).gather(1, y[:, None]).sum()
                    total += float(l)
                    count += len(window) - 1
                    correct += int((ref.argmax(-1) == y).sum())
                guard_stage(torch, device, started, deadline, prof)
        else:
            full_windows = []
            tail_windows = []
            for s in docs(prof["data"])[split]:
                t = list(s.encode("utf-8"))
                for start in range(0, len(t) - 1, seq):
                    w = t[start:start + seq + 1]
                    if len(w) == seq + 1:
                        full_windows.append(w)
                    elif len(w) >= 2:
                        tail_windows.append(w)
            for i in range(0, len(full_windows), eval_bsz):
                chunk = full_windows[i:i + eval_bsz]
                arr = torch.tensor(chunk, dtype=torch.long, device=device)
                x, y = arr[:, :-1], arr[:, 1:]
                logits = m(x)
                if ref_cap is None or ref_checked < ref_cap:
                    need = len(chunk) if ref_cap is None else min(len(chunk), ref_cap - ref_checked)
                    ref = _ref_logits(torch, m, x[:need], prof)
                    maxdiff = max(maxdiff, float((ref - logits[:need]).abs().max()))
                    ref_checked += need
                logp = logits.double().log_softmax(-1)
                nll = -logp.gather(2, y.unsqueeze(-1)).squeeze(-1).sum()
                total += float(nll)
                count += int(y.numel())
                correct += int((logits.argmax(-1) == y).sum())
                guard_stage(torch, device, started, deadline, prof)
            for w in tail_windows:
                x = torch.tensor([w[:-1]], dtype=torch.long, device=device)
                y = torch.tensor(w[1:], dtype=torch.long, device=device)
                logits = m(x)[0]
                if ref_cap is None or ref_checked < ref_cap:
                    ref = _ref_logits(torch, m, x, prof)[0]
                    maxdiff = max(maxdiff, float((ref - logits).abs().max()))
                    ref_checked += 1
                l = -logits.double().log_softmax(-1).gather(1, y[:, None]).sum()
                total += float(l)
                count += len(w) - 1
                correct += int((logits.argmax(-1) == y).sum())
            guard_stage(torch, device, started, deadline, prof)
    m.train()
    if maxdiff > 2e-4 or not math.isfinite(total):
        raise ValueError("independent forward parity or finite loss failed")
    return {
        "tokens": count,
        "nll_nats": total / count,
        "bpb": total / count / math.log(2),
        "top1": correct / count,
        "max_ref_logit_error": maxdiff,
        "ref_windows_checked": ref_checked,
    }


def compute(c, allow_gpu, db_parent):
    started = time.monotonic()
    spec = c["spec"]
    phase = c["phase"]
    prof = get_profile(spec["architecture"], spec["dataset"])
    torch = torch_module()
    dev = device_guard(torch, spec["device"], allow_gpu, prof)
    if spec["device"] == "cuda":
        torch.cuda.reset_peak_memory_stats()
    guard_stage(torch, spec["device"], started, c["deadline"], prof)
    if shutil.disk_usage(db_parent).free < 64 * 1024**2:
        raise ValueError("disk free below 64 MiB")
    if phase == "plan":
        return {
            "phase": "preflight",
            "plan": {
                "architecture": prof["arch"],
                "dataset": prof["data"],
                "data": data_receipt(prof["data"]),
                "device": dev,
                "total_steps": spec["target_steps"],
                "chunk_steps": spec["chunk_steps"],
                "checkpoint_limit": prof["max_checkpoint"],
            },
        }
    if phase == "preflight":
        m, opt = restore(torch, None, spec, 0)
        initial = evaluate(torch, m, "dev", spec["device"], started, c["deadline"], prof)
        payload = checkpoint(torch, m, opt, 0, spec)
        out = {
            "phase": "train",
            "checkpoint": payload,
            "step": 0,
            "initial_dev": initial,
            "params": sum(p.numel() for p in m.parameters()),
            "model_sha": param_hash(m),
        }
        if spec["device"] == "cuda":
            out["cuda_peak_alloc_bytes"] = int(torch.cuda.max_memory_allocated())
            out["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        return out
    if c["checkpoint"] is None:
        raise ValueError("missing checkpoint")
    m, opt = restore(torch, c["checkpoint"], spec, c["step"])
    if phase == "train":
        losses = []
        m.train()
        stop = min(c["step"] + spec["chunk_steps"], spec["target_steps"])
        train_docs = docs(prof["data"])["train"]
        for step in range(c["step"], stop):
            guard_stage(torch, spec["device"], started, c["deadline"], prof)
            lr = lr_for_step(prof, step)
            for pg in opt.param_groups:
                pg["lr"] = lr
            x, y = batch(torch, train_docs, spec["seed"], step, spec["device"], prof)
            opt.zero_grad(set_to_none=True)
            logits = m(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, prof["vocab"]), y.reshape(-1), ignore_index=0)
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite train loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        guard_stage(torch, spec["device"], started, c["deadline"], prof)
        out = {
            "phase": "verify" if stop == spec["target_steps"] else "train",
            "step": stop,
            "checkpoint": checkpoint(torch, m, opt, stop, spec),
            "model_sha": param_hash(m),
            "train_nll_mean": sum(losses) / len(losses),
            "elapsed_s": time.monotonic() - started,
        }
        if spec["device"] == "cuda":
            out["cuda_peak_alloc_bytes"] = int(torch.cuda.max_memory_allocated())
            out["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        return out
    if phase == "verify":
        metrics = {
            "dev": evaluate(torch, m, "dev", spec["device"], started, c["deadline"], prof),
            "test": evaluate(torch, m, "test", spec["device"], started, c["deadline"], prof),
        }
        # Baseline test is evaluated only here, with frozen final checkpoint, never used for training or selection.
        initial, _ = restore(torch, None, spec, 0)
        metrics["initial_test"] = evaluate(torch, initial, "test", spec["device"], started, c["deadline"], prof)
        out = {
            "phase": "done",
            "step": c["step"],
            "model_sha": param_hash(m),
            "metrics": metrics,
            "qualified": metrics["dev"]["nll_nats"] < c["initial_dev"]["nll_nats"]
            and metrics["test"]["nll_nats"] < metrics["initial_test"]["nll_nats"],
        }
        if spec["device"] == "cuda":
            out["cuda_peak_alloc_bytes"] = int(torch.cuda.max_memory_allocated())
            out["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        return out
    raise ValueError("unknown phase")
