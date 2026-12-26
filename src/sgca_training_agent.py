"""Durable fixed Transformer training goal. Extends existing owner-local SQLite agent."""
import argparse,hashlib,json,math,sqlite3,time,uuid
from pathlib import Path
from sgca_always_on import Agent,PolicyError,identifier,canonical,parse_json,reject,artifact_commit_ok
import sgca_transformer_task as T

MAX_CLAIMS=64
SCHEMA="""
CREATE TABLE IF NOT EXISTS training_goals(
 id TEXT PRIMARY KEY,request_hash TEXT NOT NULL,spec TEXT NOT NULL,epoch INTEGER NOT NULL,
 state TEXT NOT NULL,phase TEXT NOT NULL,spent INTEGER NOT NULL,max_claims INTEGER NOT NULL,
 deadline INTEGER NOT NULL,lease TEXT,lease_until INTEGER,plan TEXT,device TEXT,
 progress INTEGER NOT NULL,checkpoint BLOB,checkpoint_sha TEXT,model_sha TEXT,
 initial_dev TEXT,params INTEGER,receipt TEXT,reason TEXT);
CREATE TABLE IF NOT EXISTS training_events(seq INTEGER PRIMARY KEY AUTOINCREMENT,ts INTEGER NOT NULL,
 goal_id TEXT NOT NULL,event TEXT NOT NULL,epoch INTEGER,detail TEXT NOT NULL);
"""
def jd(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(b):return hashlib.sha256(b).hexdigest()
def validate(s):
    reject(type(s) is not dict or set(s)!={'task','dataset','architecture','device','seed','target_steps','chunk_steps'},'exact training spec required')
    reject(s['task']!='train_transformer','unknown task/dataset/architecture')
    try:prof=T.get_profile(s['architecture'],s['dataset'])
    except ValueError:raise PolicyError('unknown task/dataset/architecture')
    reject(s['device'] not in ('auto','cpu','cuda'),'device policy')
    reject(type(s['seed']) is not int or not 0<=s['seed']<=2147483647,'seed bound')
    reject(type(s['target_steps']) is not int or not 1<=s['target_steps']<=prof['max_target_steps'],'training step bound')
    reject(type(s['chunk_steps']) is not int or not 1<=s['chunk_steps']<=prof['max_chunk_steps'],'chunk step bound')
    return s

class TrainingAgent(Agent):
    def __init__(self,path,lease_ms=60000,allow_gpu=False):
        super().__init__(path,lease_ms);self.db.executescript(SCHEMA);self.allow_gpu=allow_gpu;self.path=Path(path)
    def tr_log(self,n,id,event,epoch,detail):self.db.execute('INSERT INTO training_events(ts,goal_id,event,epoch,detail) VALUES(?,?,?,?,?)',(n,id,event,epoch,jd(detail)))
    def tr_get(self,id):
        r=self.db.execute('SELECT * FROM training_goals WHERE id=?',(identifier(id),)).fetchone();reject(r is None,'training goal not found');return dict(r)
    def submit_train(self,id,s,claims=40,deadline_s=600):
        identifier(id);validate(s)
        reject(type(claims) is not int or not 4<=claims<=MAX_CLAIMS,'claim budget')
        reject(type(deadline_s) is not int or not 1<=deadline_s<=3600,'deadline bound')
        reject(math.ceil(s['target_steps']/s['chunk_steps'])+3>claims,'insufficient claim budget for requested work')
        ss=canonical(s);rh=sha(jd([s,claims,deadline_s]).encode())
        with self.tx():
            n=self.now();r=self.db.execute('SELECT request_hash FROM training_goals WHERE id=?',(id,)).fetchone()
            if r:reject(r[0]!=rh,'duplicate id with changed spec');return {'id':id,'duplicate':True}
            reject(self.db.execute('SELECT count(*) FROM training_goals').fetchone()[0]>=32,'training goal capacity')
            self.db.execute("""INSERT INTO training_goals VALUES(?,?,?,1,'ready','plan',0,?,?,NULL,NULL,NULL,NULL,0,NULL,NULL,NULL,NULL,NULL,NULL,NULL)""",(id,rh,ss,claims,n+deadline_s*1000))
            self.tr_log(n,id,'submitted',1,{'spec':s,'max_claims':claims});return {'id':id,'epoch':1}
    def tr_fail(self,n,r,why):
        self.db.execute("UPDATE training_goals SET state='failed',lease=NULL,lease_until=NULL,reason=? WHERE id=?",(why,r['id']))
        self.tr_log(n,r['id'],'failed',r['epoch'],{'reason':why,'progress':r['progress']})
    def control_train(self,id,action,epoch,target=None,chunk=None):
        reject(type(epoch) is not int or epoch<1,'owner epoch required')
        with self.tx():
            n=self.now();r=self.tr_get(id);reject(r['epoch']!=epoch,'stale owner epoch')
            reject(r['state'] in ('done','failed','cancelled'),'terminal goal')
            state=r['state'];phase=r['phase'];s=parse_json(r['spec']);plan=r['plan'];receipt=r['receipt']
            if action=='pause':reject(state=='paused','already paused');state='paused'
            elif action=='resume':reject(state!='paused','not paused');state='ready'
            elif action=='cancel':state='cancelled'
            elif action=='steer':
                reject(state!='paused','pause at committed boundary before steering')
                if target is not None:s['target_steps']=target
                if chunk is not None:s['chunk_steps']=chunk
                validate(s);reject(s['target_steps']<r['progress'],'cannot undo committed training steps')
                remaining=math.ceil((s['target_steps']-r['progress'])/s['chunk_steps'])+1
                if r['phase']=='plan':remaining+=2
                elif r['phase']=='preflight':remaining+=1
                reject(remaining>r['max_claims']-r['spent'],'remaining claim budget')
                if r['checkpoint'] is not None:phase='verify' if s['target_steps']==r['progress'] else 'train'
                if plan:
                    p=json.loads(plan);p['total_steps']=s['target_steps'];p['chunk_steps']=s['chunk_steps'];plan=jd(p)
                receipt=None
            elif action=='fallback':
                reject(state!='paused' or r['device']!='cuda','fallback requires paused CUDA goal')
                if r['checkpoint'] is not None:reject(sha(r['checkpoint'])!=r['checkpoint_sha'],'checkpoint checksum mismatch')
                s['device']='cpu';p=json.loads(plan);p['device_history']=p.get('device_history',[])+[p['device']];p['device']={'device':'cpu','reason':'owner directed portable checkpoint fallback'}
                plan=jd(p);self.db.execute("UPDATE training_goals SET device='cpu' WHERE id=?",(id,))
            else:raise PolicyError('control action')
            e=epoch+1
            self.db.execute('UPDATE training_goals SET epoch=?,state=?,phase=?,spec=?,plan=?,receipt=?,lease=NULL,lease_until=NULL,reason=? WHERE id=?',(e,state,phase,canonical(s),plan,receipt,action,id))
            self.tr_log(n,id,action,e,{'previous_epoch':epoch,'progress':r['progress'],'spec':s});return {'id':id,'epoch':e,'state':state}
    def claim_train(self):
        with self.tx():
            n=self.now()
            rows=self.db.execute("SELECT * FROM training_goals WHERE state IN ('ready','running') AND (lease IS NULL OR lease_until<=?) ORDER BY id",(n,)).fetchall()
            for row in rows:
                r=dict(row);id=r['id']
                if n>=r['deadline']:self.tr_fail(n,r,'deadline');continue
                if r['spent']>=r['max_claims']:self.tr_fail(n,r,'budget');continue
                s=validate(parse_json(r['spec']))
                if r['checkpoint'] is not None and sha(r['checkpoint'])!=r['checkpoint_sha']:self.tr_fail(n,r,'checkpoint checksum mismatch');continue
                # A single admitted GPU claim per DB; owner still must reserve device across DBs/processes.
                if (r['device']=='cuda' or (r['phase']=='plan' and s['device'] in ('auto','cuda') and self.allow_gpu)) and self.db.execute("SELECT 1 FROM training_goals WHERE id<>? AND state='running' AND lease_until>? AND device='cuda'",(id,n)).fetchone():continue
                token=uuid.uuid4().hex;until=min(n+self.lease_ms,r['deadline'])
                self.db.execute("UPDATE training_goals SET state='running',lease=?,lease_until=?,spent=spent+1 WHERE id=?",(token,until,id))
                self.tr_log(n,id,'claimed',r['epoch'],{'phase':r['phase'],'progress':r['progress'],'attempt':r['spent']+1,'reclaim':bool(r['lease'])})
                return {'id':id,'epoch':r['epoch'],'token':token,'phase':r['phase'],'spec':s,'device':r['device'],'step':r['progress'],'checkpoint':r['checkpoint'],'checkpoint_sha':r['checkpoint_sha'],'model_sha':r['model_sha'],'initial_dev':json.loads(r['initial_dev']) if r['initial_dev'] else None,'deadline':min(r['deadline'],until)}
            return None
    def compute_train(self,c):
        c=dict(c);c['spec']=dict(c['spec'])
        try:
            if c['phase']=='plan':
                requested=c['spec']['device'];chosen='cpu';reason='explicit CPU'
                if requested in ('auto','cuda'):
                    # Never touch CUDA absent owner worker admission. On unavailable/denied GPU,
                    # auto selects CPU without waiting or trying a second device.
                    if not self.allow_gpu:reason='GPU not owner-admitted; CPU fallback'
                    else:
                        try:T.device_guard(T.torch_module(),'cuda',True,T.get_profile(c['spec']['architecture'],c['spec']['dataset']));chosen='cuda';reason='owner-admitted CUDA'
                        except (ValueError,RuntimeError) as e:reason='GPU unavailable or denied: '+str(e)[:120]+'; CPU fallback'
                    if requested=='cuda' and chosen!='cuda':raise ValueError(reason+' (strict CUDA requested)')
                c['spec']['device']=chosen
                result=T.compute(c,self.allow_gpu,self.path.parent)
                result['plan']['device_policy']={'requested':requested,'selected':chosen,'reason':reason};result['device']=chosen
                return result
            c['spec']['device']=c['device']
            return T.compute(c,self.allow_gpu,self.path.parent)
        except (ValueError,RuntimeError,TimeoutError,ImportError,OSError) as e:return {'error':str(e)[:250]}
    def finish_train(self,c,z):
        with self.tx():
            n=self.now();r=self.tr_get(c['id'])
            if not artifact_commit_ok(c['epoch'],r['epoch'],int(r['lease']==c['token']),int(r['phase']==c['phase']),int(r['state']=='running'),n,r['lease_until'] or 0,r['deadline'],int(r['checkpoint_sha']==c['checkpoint_sha']),1):
                self.tr_log(n,c['id'],'stale_completion',r['epoch'],{'claimed_epoch':c['epoch'],'phase':c['phase']});return False
            if 'error' in z:self.tr_fail(n,r,z['error']);return False
            s=parse_json(r['spec']);phase=z['phase'];state='ready';p=r['plan'];device=r['device'];step=r['progress'];blob=r['checkpoint'];hs=r['checkpoint_sha'];ms=r['model_sha'];initial=r['initial_dev'];params=r['params'];receipt=r['receipt']
            if r['phase']=='plan':
                reject(phase!='preflight' or z['device'] not in ('cpu','cuda'),'bad plan transition');p=jd(z['plan']);device=z['device']
            elif r['phase']=='preflight':
                reject(phase!='train' or z['step']!=0,'bad preflight transition');initial=jd(z['initial_dev']);params=z['params'];blob=z['checkpoint'];ms=z['model_sha'];hs=sha(blob)
            elif r['phase']=='train':
                expected=min(step+s['chunk_steps'],s['target_steps'])
                reject(z['step']!=expected or phase!=('verify' if expected==s['target_steps'] else 'train'),'bad progress transition')
                step=z['step'];blob=z['checkpoint'];hs=sha(blob);ms=z['model_sha']
            elif r['phase']=='verify':
                reject(phase!='done' or z['step']!=step or step!=s['target_steps'] or z['model_sha']!=ms,'bad verifier transition')
                m=z['metrics'];qual=m['dev']['nll_nats']<json.loads(initial)['nll_nats'] and m['test']['nll_nats']<m['initial_test']['nll_nats']
                reject(bool(z['qualified'])!=qual,'inconsistent verifier qualification')
                receipt=jd({'checkpoint_sha':hs,'model_sha':ms,'step':step,'params':params,'initial_dev':json.loads(initial),'metrics':m,'qualified':qual,'plan':json.loads(p),'actual_device':device})
                state='done' if qual else 'failed'
            else:raise PolicyError('unknown transition')
            if blob is not None:reject(len(blob)>T.max_checkpoint_for(s) or sha(blob)!=hs,'checkpoint bound/integrity')
            self.db.execute('UPDATE training_goals SET state=?,phase=?,plan=?,device=?,progress=?,checkpoint=?,checkpoint_sha=?,model_sha=?,initial_dev=?,params=?,receipt=?,lease=NULL,lease_until=NULL,reason=? WHERE id=?',(state,phase,p,device,step,blob,hs,ms,initial,params,receipt,'heldout gate failed' if state=='failed' else None,r['id']))
            self.tr_log(n,r['id'],'committed',r['epoch'],{'phase':phase,'step':step,'checkpoint_sha':hs,'model_sha':ms,'train_nll_mean':z.get('train_nll_mean'),'qualified':z.get('qualified'),'elapsed_s':z.get('elapsed_s'),'cuda_peak_alloc_bytes':z.get('cuda_peak_alloc_bytes'),'cuda_peak_reserved_bytes':z.get('cuda_peak_reserved_bytes')});return True
    def tick_train(self):
        c=self.claim_train()
        if c is None:return {'idle':True}
        z=self.compute_train(c);ok=self.finish_train(c,z)
        return {'id':c['id'],'phase':c['phase'],'committed':ok,'error':z.get('error')}
    def status_train(self,id=None):
        rows=[self.tr_get(id)] if id else [dict(r) for r in self.db.execute('SELECT * FROM training_goals ORDER BY id')]
        out=[]
        for r in rows:
            b=r.pop('checkpoint');r['checkpoint_bytes']=len(b) if b else 0;r.pop('lease');r.pop('request_hash')
            for k in ('spec','plan','receipt','initial_dev'):
                if r[k]:r[k]=json.loads(r[k])
            out.append(r)
        return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--db',required=True);p.add_argument('--lease-ms',type=int,default=60000);p.add_argument('--allow-gpu',action='store_true',help='owner has independently reserved a single CUDA device; never starts rental')
    sub=p.add_subparsers(dest='cmd',required=True)
    z=sub.add_parser('submit');z.add_argument('id');z.add_argument('spec');z.add_argument('--claims',type=int,default=40);z.add_argument('--deadline-s',type=int,default=600)
    for action in ('pause','resume','steer','cancel','fallback'):
        z=sub.add_parser(action);z.add_argument('id');z.add_argument('--epoch',type=int,required=True)
        if action=='steer':z.add_argument('--target-steps',type=int);z.add_argument('--chunk-steps',type=int)
    z=sub.add_parser('status');z.add_argument('id',nargs='?');z=sub.add_parser('events');z.add_argument('id')
    sub.add_parser('tick')
    z=sub.add_parser('run');z.add_argument('--ticks',type=int,default=100);z.add_argument('--seconds',type=int,default=600);z.add_argument('--interval',type=float,default=.05)
    a=p.parse_args(argv);ag=None
    try:
        ag=TrainingAgent(a.db,a.lease_ms,a.allow_gpu)
        if a.cmd=='submit':out=ag.submit_train(a.id,parse_json(a.spec),a.claims,a.deadline_s)
        elif a.cmd in ('pause','resume','steer','cancel','fallback'):out=ag.control_train(a.id,a.cmd,a.epoch,getattr(a,'target_steps',None),getattr(a,'chunk_steps',None))
        elif a.cmd=='status':out=ag.status_train(a.id)
        elif a.cmd=='events':out=[dict(r) for r in ag.db.execute('SELECT * FROM training_events WHERE goal_id=? ORDER BY seq',(identifier(a.id),))]
        elif a.cmd=='tick':out=ag.tick_train()
        else:
            reject(not 1<=a.ticks<=1000 or not 1<=a.seconds<=3600 or not math.isfinite(a.interval) or not .01<=a.interval<=60,'runner limits')
            start=time.monotonic();count=idle=0
            for i in range(a.ticks):
                if time.monotonic()-start>=a.seconds:break
                x=ag.tick_train();count+=1;idle+=bool(x.get('idle'))
                # Return once all submitted training work reaches terminal; paused/idle goals can be steered.
                if ag.db.execute("SELECT count(*) FROM training_goals WHERE state NOT IN ('done','failed','cancelled')").fetchone()[0]==0:break
                time.sleep(min(a.interval,max(0,a.seconds-(time.monotonic()-start))))
            out={'ticks':count,'idle_ticks':idle,'status':ag.status_train()}
        print(jd(out));return 0
    except (PolicyError,sqlite3.Error) as e:print(jd({'error':str(e)}));return 2
    finally:
        if ag:ag.close()
if __name__=='__main__':raise SystemExit(main())
