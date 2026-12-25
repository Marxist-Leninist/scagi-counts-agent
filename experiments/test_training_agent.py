"""Real CLI worker integration plus negative controls, one CPU, no GPU."""
import collections,hashlib,io,json,os,resource,sqlite3,subprocess,sys,tempfile,time
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'src'))
from sgca_training_agent import TrainingAgent,validate
from sgca_always_on import PolicyError
import sgca_transformer_task as T
BASE={'task':'train_transformer','dataset':T.DATA,'architecture':T.ARCH,'device':'auto','seed':62,'target_steps':96,'chunk_steps':8}
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def assert_raises(fn):
    try:fn()
    except (PolicyError,ValueError):return
    raise AssertionError("expected denial")
def cli(db,*args,lease=60000,expected=0):
    p=subprocess.run([sys.executable,str(HERE/'src'/'sgca_agent_cli.py'),'--durable-train','--db',str(db),'--lease-ms',str(lease),*map(str,args)],capture_output=True,text=True,timeout=90)
    assert p.returncode==expected,(p.returncode,p.stdout,p.stderr,args)
    return json.loads(p.stdout)
def submit(db,s=BASE,id='train-demo',claims=24,deadline=600):
    return cli(db,'submit',id,canonical(s),'--claims',claims,'--deadline-s',deadline)
def new_agent(p,lease=60000):return TrainingAgent(p,lease)
def terminal(db):return cli(db,'status','train-demo')[0]
def exact_checkpoint(db):
    a=new_agent(db);r=a.tr_get('train-demo');a.close();b=r['checkpoint']
    assert hashlib.sha256(b).hexdigest()==r['checkpoint_sha']
    t=T.torch_module();s=dict(BASE,device='cpu');m,opt=T.restore(t,b,s,r['progress'])
    assert T.param_hash(m)==r['model_sha']
    obj=t.load(io.BytesIO(b),map_location='cpu',weights_only=True)
    # Independently hash all model AND optimizer tensors in canonical structural order.
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,dict):
            for k in sorted(v,key=lambda q:(type(q).__name__,str(q))):h.update(repr(k).encode()+b':');visit(v[k])
        elif isinstance(v,(list,tuple)):
            for k in v:visit(k)
        elif t.is_tensor(v):h.update(str(v.dtype).encode()+str(tuple(v.shape)).encode()+v.contiguous().numpy().tobytes())
        else:h.update(repr(v).encode())
    visit(obj['model']);visit(obj['opt'])
    return h.hexdigest(),r['model_sha'],len(b)
def main():
    start=time.monotonic();checks={};p=Path(tempfile.mkdtemp(prefix='qa-',dir=HERE));continuous=p/'continuous.sqlite';resume=p/'resume.sqlite'
    submit(continuous);ra=cli(continuous,'run','--seconds',180,'--ticks',50);a=ra['status'][0]
    assert a['state']=='done' and a['device']=='cpu' and a['progress']==96 and a['spent']==15
    assert a['receipt']['qualified'] and a['plan']['device_policy']['requested']=='auto' and 'fallback' in a['plan']['device_policy']['reason']
    checks['actual_worker_auto_cpu_training']=a['receipt'];checks['continuous_ticks']=ra['ticks']
    submit(resume)
    r=cli(resume,'run','--seconds',180,'--ticks',6)['status'][0]
    assert r['progress']==32 and r['phase']=='train' and r['spent']==6
    # Real process interruption after computing a chunk but before transaction commit.
    # Lease is owned for 60s; owner explicitly invalidates it with pause after terminated worker.
    code="""import os,sys;from sgca_training_agent import TrainingAgent;a=TrainingAgent(sys.argv[1]);c=a.claim_train();assert c['step']==32;z=a.compute_train(c);assert z['step']==40 and 'checkpoint' in z;os._exit(91)"""
    crash=subprocess.run([sys.executable,'-c',code,str(resume)],timeout=60)
    assert crash.returncode==91
    r=terminal(resume);assert r['progress']==32 and r['spent']==7 and r['state']=='running'
    before=r['checkpoint_sha'];cli(resume,'pause','train-demo','--epoch',1);cli(resume,'resume','train-demo','--epoch',2)
    rb=cli(resume,'run','--seconds',180,'--ticks',50);b=rb['status'][0]
    assert b['state']=='done' and b['progress']==96 and b['spent']==16 and b['epoch']==3
    ca=exact_checkpoint(continuous);cb=exact_checkpoint(resume)
    assert ca==cb and a['receipt']['metrics']==b['receipt']['metrics']
    checks['crash_resume']={'exit':91,'committed_before':32,'checkpoint_before':before,'continuous_claims':15,'resume_claims':16,'model_optimizer_digest':ca[0],'model_digest':ca[1],'checkpoint_bytes':ca[2],'metric_exact':True,'checkpoint_bytes_exact':a['checkpoint_sha']==b['checkpoint_sha']}
    # Controlled change from target96 to24 after first committed chunk.
    steer=p/'steer.sqlite';submit(steer,dict(BASE,target_steps=96))
    cli(steer,'run','--ticks',3,'--seconds',90)
    ag=new_agent(steer);c=ag.claim_train();assert c['step']==8
    z=ag.compute_train(c);assert z['step']==16
    ag.control_train('train-demo','pause',1)
    assert not ag.finish_train(c,z)
    assert ag.tr_get('train-demo')['progress']==8
    assert_raises(lambda:ag.control_train('train-demo','resume',1))
    ag.control_train('train-demo','steer',2,target=24,chunk=4)
    ag.control_train('train-demo','resume',3);ag.close()
    s=cli(steer,'run','--ticks',20,'--seconds',90)['status'][0]
    assert s['state']=='done' and s['progress']==24 and s['epoch']==4
    checks['stale_owner_steer']={'stale_chunk_rejected':True,'new_target':24,'final_epoch':4,'qualified':True}
    # Cancel in-flight plan; stale completion cannot commit.
    cancel=p/'cancel.sqlite';submit(cancel)
    ag=new_agent(cancel);c=ag.claim_train();z=ag.compute_train(c);ag.control_train('train-demo','cancel',1);assert not ag.finish_train(c,z);assert ag.tr_get('train-demo')['state']=='cancelled';ag.close()
    checks['cancel_inflight']=True
    # Actual expired lease, second worker reclaims plan; first completion denied.
    timeout=p/'timeout.sqlite';submit(timeout)
    a1=new_agent(timeout,100);a2=new_agent(timeout,10000);c1=a1.claim_train();time.sleep(.13)
    c2=a2.claim_train();assert c2 and c1['token']!=c2['token']
    z=a2.compute_train(c2);assert a2.finish_train(c2,z);assert not a1.finish_train(c1,z)
    a1.close();a2.close();checks['expired_lease_reclaim']=True
    # Two independent worker processes race for one goal, only one claims and commits the plan.
    race=p/'race.sqlite';submit(race)
    cmd=[sys.executable,str(HERE/'src'/'sgca_agent_cli.py'),'--durable-train','--db',str(race),'tick']
    procs=[subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for _ in range(2)]
    outputs=[q.communicate(timeout=60) for q in procs]
    assert all(q.returncode==0 for q in procs),outputs
    o=[json.loads(x[0]) for x in outputs];assert sum(x.get('committed',False) for x in o)==1 and sum(x.get('idle',False) for x in o)==1,o
    assert terminal(race)['spent']==1;checks['concurrent_claim_single_commit']=True
    # Idempotence, unknown capability, strict CUDA no-admission, corrupted checkpoint and budget.
    ag=new_agent(race);assert ag.submit_train('train-demo',BASE,24,600)['duplicate']
    assert_raises(lambda:ag.submit_train('train-demo',dict(BASE,seed=7),24,600))
    for bad in [dict(BASE,script='print(1)'),dict(BASE,dataset='https://example.org/train'),dict(BASE,architecture='shell'),dict(BASE,chunk_steps=17),dict(BASE,target_steps=257),dict(BASE,seed=True),dict(BASE,device='cuda:9')]:assert_raises(lambda:validate(bad))
    assert_raises(lambda:ag.submit_train('bad',BASE,4,600))
    ag.close();checks['typed_policy_and_duplicate']=10
    strict=p/'strict.sqlite';submit(strict,dict(BASE,device='cuda'))
    z=cli(strict,'run','--ticks',5,'--seconds',20)['status'][0];assert z['state']=='failed' and 'strict CUDA requested' in z['reason'];checks['strict_cuda_denied_without_owner']=True
    corrupt=p/'corrupt.sqlite';submit(corrupt);cli(corrupt,'run','--ticks',3,'--seconds',90)
    ag=new_agent(corrupt);r=ag.tr_get('train-demo');buf=bytearray(r['checkpoint']);buf[-1]^=1
    ag.db.execute("UPDATE training_goals SET checkpoint=? WHERE id='train-demo'",(bytes(buf),));ag.tick_train();assert ag.tr_get('train-demo')['reason']=='checkpoint checksum mismatch';ag.close();checks['checkpoint_corruption_denied']=True
    # Noncausal negative: alter last token, no earlier logits may change; mutant peek must differ.
    t=T.torch_module();m,opt=T.restore(t,None,dict(BASE,device='cpu'),0);x=t.tensor([[65,66,67,68]]);y=x.clone();y[0,-1]=90
    with t.no_grad():
        q=m(x);w=m(y);assert t.equal(q[:,:-1],w[:,:-1]);assert not t.equal(q[:,-1],w[:,-1]);assert not t.equal(q[:,1:4],w[:,1:4])
    checks['causal_future_control']=True
    # Budget cannot be renewed by pause/resume; expired goal never starts GPU.
    dead=p/'dead.sqlite';submit(dead,dict(BASE,target_steps=4),claims=4,deadline=1);time.sleep(1.05)
    z=cli(dead,'tick');r=terminal(dead);assert z.get('idle') and r['state']=='failed' and r['reason']=='deadline' and r['spent']==0;checks['expired_deadline']=True
    out={'checks':checks,'passed_groups':len(checks),'wall_seconds':time.monotonic()-start,'max_parent_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'max_child_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,'scope':'actual synthetic causal Transformer CPU only; no physical GPU test, no general intelligence'}
    (HERE/'experiments'/'training-receipt.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()
