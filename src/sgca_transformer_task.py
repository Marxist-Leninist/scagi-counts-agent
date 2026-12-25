"""Fixed, tiny causal Transformer task; no arbitrary data/code, network or subprocess.
Synthetic English-like toy language; held-out document split, not natural language competence.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import hashlib, io, json, math, random, shutil, time

ARCH="tiny-causal-byte-transformer-v1"
DATA="synthetic-language-v1"
VOCAB=128
SEQ=32
WIDTH=32
HEADS=4
LAYERS=2
BATCH=8
MAX_CHECKPOINT=16*1024*1024
GPU_FREE=2*1024**3
GPU_ALLOC=256*1024**2
GPU_RESERVED=512*1024**2
TORCH_VERSION="2.7.1"
MAX_STAGE_S=45

def torch_module():
    import torch
    if torch.__version__.split('+')[0]!=TORCH_VERSION:raise ValueError("unpinned torch version")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch

def docs():
    # Frozen authored grammar. Split by distinct complete documents, not adjacent windows.
    people=("Ada","Ben","Cora","Dina","Eli","Finn","Gail","Hana")
    animals=("cat","dog","hare","fox","bird","mole","duck","goat")
    places=("park","yard","hill","wood","pond","barn","lane","field")
    actions=("sees","helps","calls","finds","likes","feeds","follows","greets")
    out={"train":[],"dev":[],"test":[]}
    for i,p in enumerate(people):
        for j,a in enumerate(animals):
            for k,l in enumerate(places):
                s=f"{p} {actions[(i+j+k)%8]} a {a} near the {l}.\n"
                mod=int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%10
                out["test" if mod==0 else "dev" if mod==1 else "train"].append(s)
    assert len(set(sum(out.values(),[])))==512
    return out

def data_receipt():
    return {k:{"sha256":hashlib.sha256("".join(v).encode()).hexdigest(),"docs":len(v),"bytes":sum(map(len,v))} for k,v in docs().items()}

def model(torch):
    nn=torch.nn
    class Block(nn.Module):
        def __init__(self):
            super().__init__();self.ln1=nn.LayerNorm(WIDTH);self.qkv=nn.Linear(WIDTH,3*WIDTH);self.proj=nn.Linear(WIDTH,WIDTH);self.ln2=nn.LayerNorm(WIDTH);self.fc=nn.Linear(WIDTH,2*WIDTH);self.out=nn.Linear(2*WIDTH,WIDTH)
        def forward(self,x):
            B,T,D=x.shape
            q,k,v=self.qkv(self.ln1(x)).view(B,T,3,HEADS,D//HEADS).permute(2,0,3,1,4).unbind(0)
            a=q@k.transpose(-2,-1)/(D//HEADS)**0.5
            a=a.masked_fill(torch.ones(T,T,device=x.device,dtype=torch.bool).triu(1),float("-inf"))
            z=(a.softmax(-1)@v).transpose(1,2).reshape(B,T,D)
            y=x+self.proj(z)
            return y+self.out(torch.nn.functional.gelu(self.fc(self.ln2(y))))
    class Transformer(nn.Module):
        def __init__(self):
            super().__init__();self.emb=nn.Embedding(VOCAB,WIDTH);self.pos=nn.Embedding(SEQ,WIDTH);self.blocks=nn.ModuleList(Block() for _ in range(LAYERS));self.norm=nn.LayerNorm(WIDTH);self.head=nn.Linear(WIDTH,VOCAB,bias=False)
        def forward(self,ids):
            z=self.emb(ids)+self.pos(torch.arange(ids.shape[1],device=ids.device))
            for b in self.blocks:z=b(z)
            return self.head(self.norm(z))
    return Transformer()

def batch(torch, ds, seed, step, device):
    # Restart has no RNG cursor: each exact absolute optimizer step determines rows and offsets.
    rng=random.Random((seed<<32)+step)
    rows=[]
    for _ in range(BATCH):
        s=ds[rng.randrange(len(ds))].encode()
        off=rng.randrange(max(1,len(s)-SEQ))
        t=s[off:off+SEQ+1]
        # Ignore unused positions in loss; causal mask ensures padding never affects earlier targets.
        rows.append(list(t)+[0]*(SEQ+1-len(t)))
    v=torch.tensor(rows,dtype=torch.long,device=device)
    return v[:,:-1],v[:,1:]

def param_hash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()+b"\0");h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def checkpoint(torch,m,opt,step,spec):
    b=io.BytesIO();torch.save({"arch":ARCH,"data":DATA,"seed":spec["seed"],"step":step,"model":m.state_dict(),"opt":opt.state_dict(),"model_sha":param_hash(m)},b)
    v=b.getvalue()
    if len(v)>MAX_CHECKPOINT:raise ValueError("checkpoint size cap")
    return v

def restore(torch, payload, spec, step):
    torch.manual_seed(spec["seed"])
    m=model(torch).to(spec["device"])
    opt=torch.optim.AdamW(m.parameters(),lr=0.003,foreach=False)
    if payload is not None:
        if len(payload)>MAX_CHECKPOINT:raise ValueError("checkpoint size")
        obj=torch.load(io.BytesIO(payload),map_location=spec["device"],weights_only=True)
        if (obj["arch"],obj["data"],obj["seed"],obj["step"])!=(ARCH,DATA,spec["seed"],step):raise ValueError("checkpoint identity")
        m.load_state_dict(obj["model"],strict=True)
        opt.load_state_dict(obj["opt"])
        if param_hash(m)!=obj["model_sha"]:raise ValueError("model checksum mismatch")
    return m,opt

def device_guard(torch,device,allow_gpu):
    if device=="cpu":return {"device":"cpu","threads":torch.get_num_threads(),"torch":torch.__version__}
    if not allow_gpu:raise ValueError("GPU worker allocation not authorized")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError("requires exactly one owner-selected visible CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    free,total=torch.cuda.mem_get_info()
    if free<GPU_FREE:raise ValueError("GPU free-memory admission below 2 GiB")
    # This controls allocator reservations by THIS process, not other processes or total board memory.
    torch.cuda.set_per_process_memory_fraction(min(1.0,GPU_RESERVED/total),0)
    if torch.cuda.memory_allocated()>GPU_ALLOC or torch.cuda.memory_reserved()>GPU_RESERVED:raise ValueError("GPU process memory cap")
    return {"device":"cuda","gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,"admitted_free":free,"total":total}

def guard_stage(torch,device,started,deadline):
    if time.monotonic()-started>=MAX_STAGE_S or time.time_ns()//1000000>=deadline:raise TimeoutError("stage time bound")
    if device=="cuda":
        if torch.cuda.memory_allocated()>GPU_ALLOC or torch.cuda.memory_reserved()>GPU_RESERVED:raise ValueError("GPU process memory cap")

def _ref_logits(torch,m,x):
    # Explicit independent forward expression for the held-out verifier (different shape/attention
    # formulation from batched native model forward). Same underlying torch ops, not independent hardware.
    F=torch.nn.functional
    z=m.emb(x)+m.pos(torch.arange(x.size(1),device=x.device))
    for b in m.blocks:
        def linear(t,layer):return t@layer.weight.T+layer.bias if layer.bias is not None else t@layer.weight.T
        def norm(t,layer):return F.layer_norm(t,(WIDTH,),layer.weight,layer.bias,layer.eps)
        q,k,v=linear(norm(z,b.ln1),b.qkv).chunk(3,dim=-1)
        heads=[]
        for h in range(HEADS):
            a=h*(WIDTH//HEADS);end=a+WIDTH//HEADS
            qq,kk,vv=q[:,:,a:end],k[:,:,a:end],v[:,:,a:end]
            scores=(qq@kk.transpose(1,2))/(WIDTH//HEADS)**.5
            for p in range(scores.size(1)):scores[:,p,p+1:]=float("-inf")
            heads.append(torch.softmax(scores,-1)@vv)
        z=z+linear(torch.cat(heads,-1),b.proj)
        z=z+linear(F.gelu(linear(norm(z,b.ln2),b.fc)),b.out)
    return linear(norm(z,m.norm),m.head)

def evaluate(torch,m,split,device,started,deadline):
    m.eval();total=0.;count=0;correct=0;maxdiff=0.
    with torch.no_grad():
        for s in docs()[split]:
            # Entire document, each next byte once. For tails use a rolling causal window.
            t=list(s.encode())
            for start in range(0,len(t)-1,SEQ):
                # Every byte after the initial byte contributes, no duplication.
                window=t[start:start+SEQ+1]
                x=torch.tensor([window[:-1]],device=device);y=torch.tensor(window[1:],device=device)
                ref=_ref_logits(torch,m,x)[0];normal=m(x)[0]
                maxdiff=max(maxdiff,float((ref-normal).abs().max()))
                l=-ref.double().log_softmax(-1).gather(1,y[:,None]).sum()
                total+=float(l);count+=len(window)-1;correct+=int((ref.argmax(-1)==y).sum())
            guard_stage(torch,device,started,deadline)
    m.train()
    if maxdiff>2e-4 or not math.isfinite(total):raise ValueError("independent forward parity or finite loss failed")
    return {"tokens":count,"nll_nats":total/count,"bpb":total/count/math.log(2),"top1":correct/count,"max_ref_logit_error":maxdiff}

def compute(c,allow_gpu,db_parent):
    started=time.monotonic();spec=c["spec"];phase=c["phase"];torch=torch_module()
    dev=device_guard(torch,spec["device"],allow_gpu)
    guard_stage(torch,spec["device"],started,c["deadline"])
    if shutil.disk_usage(db_parent).free<64*1024**2:raise ValueError("disk free below 64 MiB")
    if phase=="plan":
        return {"phase":"preflight","plan":{"architecture":ARCH,"dataset":DATA,"data":data_receipt(),"device":dev,"total_steps":spec["target_steps"],"chunk_steps":spec["chunk_steps"],"checkpoint_limit":MAX_CHECKPOINT}}
    if phase=="preflight":
        m,opt=restore(torch,None,spec,0)
        initial=evaluate(torch,m,"dev",spec["device"],started,c["deadline"])
        payload=checkpoint(torch,m,opt,0,spec)
        return {"phase":"train","checkpoint":payload,"step":0,"initial_dev":initial,"params":sum(p.numel() for p in m.parameters()),"model_sha":param_hash(m)}
    if c["checkpoint"] is None:raise ValueError("missing checkpoint")
    m,opt=restore(torch,c["checkpoint"],spec,c["step"])
    if phase=="train":
        losses=[];m.train();stop=min(c["step"]+spec["chunk_steps"],spec["target_steps"])
        for step in range(c["step"],stop):
            guard_stage(torch,spec["device"],started,c["deadline"])
            x,y=batch(torch,docs()["train"],spec["seed"],step,spec["device"])
            opt.zero_grad(set_to_none=True);logits=m(x)
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,VOCAB),y.reshape(-1),ignore_index=0)
            if not bool(torch.isfinite(loss)):raise ValueError("nonfinite train loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(float(loss.detach()))
        guard_stage(torch,spec["device"],started,c["deadline"])
        return {"phase":"verify" if stop==spec["target_steps"] else "train","step":stop,"checkpoint":checkpoint(torch,m,opt,stop,spec),"model_sha":param_hash(m),"train_nll_mean":sum(losses)/len(losses)}
    if phase=="verify":
        metrics={"dev":evaluate(torch,m,"dev",spec["device"],started,c["deadline"]),"test":evaluate(torch,m,"test",spec["device"],started,c["deadline"])}
        # Baseline test is evaluated only here, with frozen final checkpoint, never used for training or selection.
        initial,_=restore(torch,None,spec,0)
        metrics["initial_test"]=evaluate(torch,initial,"test",spec["device"],started,c["deadline"])
        return {"phase":"done","step":c["step"],"model_sha":param_hash(m),"metrics":metrics,"qualified":metrics["dev"]["nll_nats"]<c["initial_dev"]["nll_nats"] and metrics["test"]["nll_nats"]<metrics["initial_test"]["nll_nats"]}
    raise ValueError("unknown phase")
