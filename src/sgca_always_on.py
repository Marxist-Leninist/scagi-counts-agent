#!/usr/bin/env python3
"""Durable local typed workflow agent. No shell, generated code, network, or credentials."""
from __future__ import annotations
import argparse, collections, contextlib, decimal, hashlib, json, math, re, sqlite3, time, uuid
from pathlib import Path
from sgca_counts_memory import build_seed_skill_memory
from sgca_policy import rattle_policy_admit_py

MAX_BYTES=65536
MAX_ITEMS=2048
MAX_STEPS=16
NAME=re.compile(r'^[A-Za-z0-9_-]{1,64}$')
NUM=re.compile(r'^-?(?:0|[1-9][0-9]{0,17})(?:\.[0-9]{1,6})?$')
WORD=re.compile(r'[A-Za-z0-9]+')
OPS={'sort_unique':('log_dedup_sort',set()),'group_sum':('csv_groupby_agg',{'group','value'}),
     'word_counts':('log_topk_freq',set()),'extract':('json_extract_transform',{'path'}),
     'hash':('util_hash_encode',set())}
TERMINAL={'done','failed','cancelled'}
class PolicyError(ValueError):pass

def reject(cond,msg):
    if cond:raise PolicyError(msg)
def identifier(s):
    reject(not isinstance(s,str) or NAME.fullmatch(s) is None,'invalid opaque identifier')
    return s
def check_json(x):
    n=0
    def walk(v,depth):
        nonlocal n
        n+=1
        reject(n>MAX_ITEMS or depth>12,'JSON structural cap')
        if v is None or type(v) is bool:return
        if type(v) is int:reject(abs(v)>10**18,'integer magnitude');return
        if isinstance(v,str):reject(len(v.encode())>4096,'string cap');return
        if isinstance(v,list):
            for z in v:walk(z,depth+1)
            return
        if isinstance(v,dict):
            for k,z in v.items():
                reject(not isinstance(k,str) or len(k.encode())>128,'key cap')
                walk(z,depth+1)
            return
        raise PolicyError('unsupported JSON scalar; use exact decimal strings, no floats')
    walk(x,0)
    out=json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    reject(len(out.encode())>MAX_BYTES,'JSON byte cap')
    return out
def parse_json(s):
    reject(not isinstance(s,str) or len(s.encode())>MAX_BYTES,'JSON byte cap')
    def unique(xs):
        d={}
        for k,v in xs:
            reject(k in d,'duplicate JSON key');d[k]=v
        return d
    try:v=json.loads(s,object_pairs_hook=unique,parse_constant=lambda v:(_ for _ in ()).throw(PolicyError('nonfinite JSON')))
    except (json.JSONDecodeError,RecursionError) as e:raise PolicyError('invalid JSON') from e
    check_json(v);return v
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def canonical(v):return check_json(v)
def exact_num(x):
    reject(type(x) not in (int,str) or NUM.fullmatch(str(x)) is None,'invalid exact decimal')
    return decimal.Decimal(str(x))
def numstr(x):
    reject(not x.is_finite(),'nonfinite result')
    if not x:return '0'
    s=format(x,'f')
    return s.rstrip('0').rstrip('.') if '.' in s else s

def artifact_commit_ok(claim_epoch,current_epoch,token_ok,phase_ok,running,now,lease_until,deadline,source_ok,verified_ok):
    # Numeric projection of final commit conditions. The actual SQLite transaction and
    # exact reference verification above/below establish the flags; not an OS proof.
    scalars=(claim_epoch,current_epoch,token_ok,phase_ok,running,now,lease_until,deadline,source_ok,verified_ok)
    if any(type(x) is not int or not 0<=x<=2**64-1 for x in scalars):return 0
    if claim_epoch!=current_epoch or any(x!=1 for x in (token_ok,phase_ok,running,source_ok,verified_ok)):return 0
    return int(now<lease_until and now<deadline)

def validate_spec(s):
    check_json(s);reject(not isinstance(s,dict) or set(s)!={'source','intent','ops'},'exact goal fields: source,intent,ops')
    source=s['source'];reject(not isinstance(source,dict) or set(source)!={'kind','id'} or source['kind'] not in ('object','goal'),'source kind')
    identifier(source['id']);reject(not isinstance(s['intent'],str) or not s['intent'].strip() or len(s['intent'])>512,'intent cap')
    ops=s['ops'];reject(not isinstance(ops,list) or not 1<=len(ops)<=4,'operation count')
    for o in ops:
        reject(not isinstance(o,dict) or 'op' not in o or not isinstance(o['op'],str) or o['op'] not in OPS,'tool not allowlisted')
        reject(set(o)!={'op'}|OPS[o['op']][1],'unrecognized tool arguments')
        if o['op']=='group_sum':identifier(o['group']);identifier(o['value']);reject(o['group']==o['value'],'group/value collision')
        if o['op']=='extract':
            reject(not isinstance(o['path'],list) or not 1<=len(o['path'])<=4,'path keys only')
            for k in o['path']:identifier(k)
    return s

def execute_op(o,v,exact=False):
    """Typed pure operations only. Tentative float sum must pass exact independent verification."""
    name=o['op']
    if name=='sort_unique':
        reject(not isinstance(v,list) or any(not isinstance(x,str) for x in v),'sort expects strings')
        out=sorted(set(v))
    elif name=='word_counts':
        reject(not isinstance(v,str),'word_counts expects text')
        out=dict(collections.Counter(x.lower() for x in WORD.findall(v)))
    elif name=='extract':
        reject(not isinstance(v,list),'extract expects array')
        out=[]
        for z in v:
            for k in o['path']:
                reject(not isinstance(z,dict) or k not in z,'missing JSON key');z=z[k]
            out.append(z)
    elif name=='group_sum':
        reject(not isinstance(v,list),'sum expects array of records');acc={}
        for row in v:
            reject(not isinstance(row,dict) or o['group'] not in row or o['value'] not in row,'missing group/value')
            k=row[o['group']];reject(not isinstance(k,str) or len(k.encode())>128,'group key')
            x=exact_num(row[o['value']])
            acc[k]=acc.get(k,decimal.Decimal(0) if exact else 0.)+(x if exact else float(x))
        out={k:numstr(x if exact else decimal.Decimal(str(x))) for k,x in acc.items()}
    elif name=='hash':out=digest(canonical(v))
    else:raise PolicyError('unknown tool')
    check_json(out);return out

def verify_ref(o,v):
    """Independent simple reference; exact decimal sum via integer scale, no float."""
    n=o['op']
    if n=='sort_unique':
        reject(not isinstance(v,list) or any(type(x) is not str for x in v),'sort type')
        a=sorted(v);out=[x for i,x in enumerate(a) if i==0 or x!=a[i-1]]
    elif n=='word_counts':
        reject(not isinstance(v,str),'text type');out={};word=''
        for ch in v+' ':
            if ch.isascii() and ch.isalnum():word+=ch.lower()
            elif word:out[word]=1+out.get(word,0);word=''
    elif n=='extract':
        reject(not isinstance(v,list),'array type');out=[]
        for z in v:
            def follow(a,ks):
                if not ks:return a
                reject(not isinstance(a,dict) or ks[0] not in a,'missing key')
                return follow(a[ks[0]],ks[1:])
            out.append(follow(z,o['path']))
    elif n=='group_sum':
        reject(not isinstance(v,list),'record type');total={}
        for z in v:
            reject(not isinstance(z,dict) or o['group'] not in z or o['value'] not in z,'missing fields')
            k=z[o['group']];reject(not isinstance(k,str) or len(k.encode())>128,'group key')
            x=z[o['value']];reject(type(x) not in (int,str) or NUM.fullmatch(str(x)) is None,'numeric input')
            t=str(x);negative=t.startswith('-');t=t.lstrip('-');a,_,b=t.partition('.');scaled=int(a)*1000000+int((b+'000000')[:6]);total[k]=total.get(k,0)+(-scaled if negative else scaled)
        out={}
        for k,vv in total.items():
            sign='-' if vv<0 else '';q,r=divmod(abs(vv),1000000)
            out[k]=sign+str(q)+('.'+str(r).zfill(6).rstrip('0') if r else '')
    elif n=='hash':out=hashlib.sha256(check_json(v).encode('utf8')).hexdigest()
    else:raise PolicyError('unknown verifier tool')
    check_json(out);return out

SCHEMA="""
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS objects(name TEXT PRIMARY KEY, version INTEGER NOT NULL, value TEXT NOT NULL, digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS goals(id TEXT PRIMARY KEY, request_hash TEXT NOT NULL, spec TEXT NOT NULL,
 epoch INTEGER NOT NULL, state TEXT NOT NULL, phase TEXT NOT NULL, spent INTEGER NOT NULL, max_steps INTEGER NOT NULL,
 deadline INTEGER NOT NULL, due INTEGER NOT NULL, lease TEXT, lease_until INTEGER, plan TEXT, cursor INTEGER NOT NULL,
 draft TEXT, retry INTEGER NOT NULL, mode TEXT NOT NULL, reason TEXT);
CREATE TABLE IF NOT EXISTS artifacts(goal_id TEXT PRIMARY KEY REFERENCES goals(id),epoch INTEGER NOT NULL,value TEXT NOT NULL,digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,ts INTEGER NOT NULL,goal_id TEXT,event TEXT NOT NULL,epoch INTEGER,detail TEXT NOT NULL);
"""
class Agent:
    def __init__(self,path,lease_ms=2000):
        reject(type(lease_ms) is not int or not 100<=lease_ms<=60000,'lease bound')
        path=Path(path);reject(path.is_symlink() or not path.parent.is_dir(),'owner DB path invalid')
        self.lease_ms=lease_ms
        self.db=sqlite3.connect(path,timeout=5,isolation_level=None)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON');self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL');self.db.execute('PRAGMA busy_timeout=5000')
        self.db.executescript(SCHEMA)
        self.memory=build_seed_skill_memory()
    def close(self):self.db.close()
    @contextlib.contextmanager
    def tx(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:yield
        except BaseException:self.db.rollback();raise
        else:self.db.commit()
    def now(self):
        n=time.time_ns()//1000000
        old=self.db.execute("SELECT v FROM meta WHERE k='last_clock'").fetchone()
        reject(old is not None and n<old[0],'wall clock moved backwards; fail closed')
        self.db.execute("INSERT INTO meta VALUES('last_clock',?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",(n,))
        return n
    def log(self,n,id,event,epoch,detail):
        self.db.execute('INSERT INTO events(ts,goal_id,event,epoch,detail) VALUES(?,?,?,?,?)',(n,id,event,epoch,canonical(detail)))
    def get(self,id):
        row=self.db.execute('SELECT * FROM goals WHERE id=?',(identifier(id),)).fetchone()
        reject(row is None,'goal not found');return dict(row)
    def put(self,name,value):
        identifier(name);s=canonical(value);h=digest(s)
        with self.tx():
            n=self.now();r=self.db.execute('SELECT version,digest FROM objects WHERE name=?',(name,)).fetchone()
            if r and r['digest']==h:return {'name':name,'version':r['version'],'digest':h,'unchanged':True}
            reject(r is None and self.db.execute('SELECT count(*) FROM objects').fetchone()[0]>=512,'object capacity')
            v=1 if r is None else r['version']+1
            self.db.execute('INSERT INTO objects VALUES(?,?,?,?) ON CONFLICT(name) DO UPDATE SET version=excluded.version,value=excluded.value,digest=excluded.digest',(name,v,s,h))
            self.log(n,None,'put',None,{'name':name,'version':v,'digest':h})
            return {'name':name,'version':v,'digest':h}
    def ensure_acyclic(self,id,spec):
        seen={id};source=spec['source']
        while source['kind']=='goal':
            sid=source['id'];reject(sid in seen,'dependency cycle');seen.add(sid)
            row=self.db.execute('SELECT spec FROM goals WHERE id=?',(sid,)).fetchone()
            if row is None:return
            source=validate_spec(parse_json(row[0]))['source']
    def submit(self,id,spec,steps=12,deadline_s=600,mode='durable'):
        identifier(id);validate_spec(spec);reject(type(steps) is not int or not 1<=steps<=MAX_STEPS,'step budget');reject(type(deadline_s) is not int or not 1<=deadline_s<=3600,'deadline cap');reject(mode not in ('durable','single'),'invalid mode')
        reject(spec['source']=={'kind':'goal','id':id},'self dependency')
        encoded=canonical(spec);rh=digest(canonical({'spec':spec,'steps':steps,'deadline_s':deadline_s,'mode':mode}))
        with self.tx():
            n=self.now();r=self.db.execute('SELECT request_hash FROM goals WHERE id=?',(id,)).fetchone()
            if r:reject(r[0]!=rh,'duplicate request id with different payload');return {'id':id,'duplicate':True}
            self.ensure_acyclic(id,spec)
            reject(self.db.execute('SELECT count(*) FROM goals').fetchone()[0]>=1024,'goal capacity')
            self.db.execute("""INSERT INTO goals VALUES(?,?,?,1,'ready','plan',0,?,?,?,NULL,NULL,NULL,0,NULL,0,?,NULL)""",(id,rh,encoded,steps,n+1000*deadline_s,n,mode))
            self.log(n,id,'submitted',1,{'max_steps':steps,'mode':mode});return {'id':id,'epoch':1}
    def steer(self,id,spec,epoch):
        validate_spec(spec);reject(spec['source']=={'kind':'goal','id':id},'self dependency')
        return self.control(id,'steer',epoch,spec)
    def control(self,id,action,epoch,spec=None):
        reject(type(epoch) is not int or epoch<1,'expected epoch required')
        reject(action not in ('pause','resume','cancel','steer'),'action')
        with self.tx():
            n=self.now();r=self.get(id);reject(r['epoch']!=epoch,'stale owner epoch');reject(r['state'] in TERMINAL,'terminal goal')
            e=epoch+1;state=r['state'];phase=r['phase'];plan=r['plan'];draft=r['draft'];cursor=r['cursor'];ss=r['spec']
            if action=='pause':reject(state=='paused','already paused');state='paused'
            elif action=='resume':reject(state!='paused','not paused');state='ready'
            elif action=='cancel':state='cancelled';plan=draft=None;cursor=0
            else:
                self.ensure_acyclic(id,spec);ss=canonical(spec);phase='plan';plan=draft=None;cursor=0
                state='paused' if state=='paused' else 'ready'
            self.db.execute('UPDATE goals SET epoch=?,state=?,phase=?,spec=?,plan=?,draft=?,cursor=?,lease=NULL,lease_until=NULL,due=?,reason=? WHERE id=?',(e,state,phase,ss,plan,draft,cursor,n,action,id))
            self.log(n,id,action,e,{'previous_epoch':epoch,'spent':r['spent']});return {'id':id,'epoch':e,'state':state,'spent':r['spent']}
    def source(self,spec):
        s=spec['source']
        if s['kind']=='object':
            r=self.db.execute('SELECT version,value,digest FROM objects WHERE name=?',(s['id'],)).fetchone()
            if not r:return None,None
            reject(digest(r['value'])!=r['digest'],'object integrity mismatch')
            return {'kind':'object','id':s['id'],'version':r['version'],'digest':r['digest']},parse_json(r['value'])
        g=self.db.execute('SELECT state FROM goals WHERE id=?',(s['id'],)).fetchone()
        if g and g['state'] in ('failed','cancelled'):raise PolicyError('dependency terminal without artifact')
        if not g or g['state']!='done':return None,None
        a=self.db.execute('SELECT epoch,value,digest FROM artifacts WHERE goal_id=?',(s['id'],)).fetchone()
        reject(a is None,'done dependency has no artifact')
        reject(digest(a['value'])!=a['digest'],'artifact integrity mismatch')
        return {'kind':'goal','id':s['id'],'version':a['epoch'],'digest':a['digest']},parse_json(a['value'])
    def fail(self,n,r,reason):
        self.db.execute("UPDATE goals SET state='failed',lease=NULL,lease_until=NULL,draft=NULL,reason=? WHERE id=?",(reason,r['id']))
        self.log(n,r['id'],'failed',r['epoch'],{'reason':reason,'spent':r['spent']})
    def claim(self):
        with self.tx():
            n=self.now()
            candidates=self.db.execute("SELECT * FROM goals WHERE state IN ('ready','running','waiting') AND due<=? AND (lease IS NULL OR lease_until<=?) ORDER BY due,id",(n,n)).fetchall()
            for row in candidates:
                r=dict(row);id=r['id']
                if n>=r['deadline']:self.fail(n,r,'deadline');continue
                if r['spent']>=r['max_steps']:self.fail(n,r,'budget');continue
                try:
                    spec=validate_spec(parse_json(r['spec']));ref,data=self.source(spec)
                except PolicyError as e:self.fail(n,r,str(e));continue
                if ref is None:
                    self.db.execute("UPDATE goals SET state='waiting',due=?,lease=NULL,lease_until=NULL,reason='waiting for input/dependency' WHERE id=?",(n+100,id));continue
                # Explicit typed in-DB capabilities are the only admitted operations. Existing
                # numeric mirror is supplemental, never a proof that arbitrary OS input is safe.
                reject(rattle_policy_admit_py(15,r['spent'],r['max_steps'])!=65536,'numeric budget guard')
                token=uuid.uuid4().hex;until=min(n+self.lease_ms,r['deadline'])
                self.db.execute("UPDATE goals SET state='running',lease=?,lease_until=?,spent=spent+1 WHERE id=?",(token,until,id))
                self.log(n,id,'claimed',r['epoch'],{'phase':r['phase'],'step':r['spent']+1,'reclaim':bool(r['lease'])})
                return {'id':id,'epoch':r['epoch'],'token':token,'until':until,'phase':r['phase'],'spec':spec,'source':ref,'input':data,'plan':parse_json(r['plan']) if r['plan'] else None,'cursor':r['cursor'],'draft':parse_json(r['draft']) if r['draft'] else None,'retry':r['retry'],'mode':r['mode']}
            return None
    def compute(self,c):
        # Only bounded pure operations, no external side effects even if owner invalidates epoch.
        spec=c['spec'];phase=c['phase']
        try:
            validate_spec(spec)
            if phase=='plan':
                hints=self.memory.query(spec['intent'],top_k=5)
                allowed={OPS[o['op']][0] for o in spec['ops']}
                scores=[{'skill':h['skill_id'],'score':h['total_score'],'admitted_hint':h['skill_id'] in allowed} for h in hints]
                # Counts ranks hints/fast candidate for explicit typed capability; never authorizes a new tool.
                fast=any(h['skill_id']=='csv_groupby_agg' for h in hints) and c['retry']==0
                return {'kind':'plan','plan':{'source':c['source'],'exact':not fast,'hints':scores},'cursor':0,'draft':c['input']}
            if c['plan'] is None or c['plan']['source']!=c['source']:return {'kind':'retry','reason':'source version changed'}
            if phase=='execute':
                reject(not 0<=c['cursor']<len(spec['ops']),'cursor')
                out=execute_op(spec['ops'][c['cursor']],c['draft'],exact=c['plan']['exact'])
                return {'kind':'step','draft':out,'cursor':c['cursor']+1}
            if phase=='verify':
                expected=c['input']
                for o in spec['ops']:expected=verify_ref(o,expected)
                if canonical(expected)!=canonical(c['draft']):return {'kind':'retry','reason':'independent verifier mismatch'}
                return {'kind':'verified','value':expected}
            raise PolicyError('unknown phase')
        except (PolicyError,decimal.DecimalException,OverflowError,TypeError,KeyError) as e:return {'kind':'error','reason':str(e)[:160]}
    def finish(self,c,result):
        with self.tx():
            n=self.now();r=self.get(c['id'])
            if r['state']!='running' or r['epoch']!=c['epoch'] or r['lease']!=c['token'] or r['phase']!=c['phase'] or n>=r['lease_until'] or n>=r['deadline']:
                self.log(n,c['id'],'stale_completion',r['epoch'],{'claim_epoch':c['epoch'],'phase':c['phase']});return False
            # Recheck source within the committing transaction. No stale snapshot artifact.
            try:ref,input_data=self.source(validate_spec(parse_json(r['spec'])))
            except PolicyError as e:self.fail(n,r,str(e));return False
            if ref!=c['source']:result={'kind':'retry','reason':'source changed before commit'}
            elif result.get('kind')=='verified':
                # Reconstruct exact reference in the committing transaction. Even a faulty
                # pure worker cannot publish a wrong draft by claiming verification.
                try:
                    expected=input_data
                    for op in validate_spec(parse_json(r['spec']))['ops']:expected=verify_ref(op,expected)
                    if canonical(expected)!=r['draft'] or canonical(expected)!=canonical(result.get('value')):
                        result={'kind':'retry','reason':'commit verifier mismatch'}
                except (PolicyError,decimal.DecimalException,OverflowError,TypeError,KeyError) as e:
                    result={'kind':'error','reason':str(e)[:160]}
            kind=result['kind'];phase=r['phase'];state='ready';plan=r['plan'];cursor=r['cursor'];draft=r['draft'];retry=r['retry'];reason=None
            if kind=='error':self.fail(n,r,result['reason']);return False
            if kind=='retry':
                reason=result['reason']
                if r['mode']=='single' or retry>=2:self.fail(n,r,reason);return False
                phase='plan';plan=draft=None;cursor=0;retry+=1
            elif kind=='plan':
                reject(phase!='plan','wrong result phase');phase='execute';plan=canonical(result['plan']);cursor=0;draft=canonical(result['draft'])
            elif kind=='step':
                reject(phase!='execute' or result['cursor']!=cursor+1,'wrong cursor');cursor=result['cursor'];draft=canonical(result['draft'])
                if cursor==len(c['spec']['ops']):phase='verify'
            elif kind=='verified':
                reject(phase!='verify','wrong verification phase')
                # Result is produced by local independent reference, never trusted from outside CLI.
                value=canonical(result['value']);reject(value!=draft,'unverified draft')
                reject(artifact_commit_ok(c['epoch'],r['epoch'],int(r['lease']==c['token']),int(r['phase']==c['phase']),int(r['state']=='running'),n,r['lease_until'],r['deadline'],int(ref==c['source']),int(value==r['draft']))!=1,'artifact commit contract')
                self.db.execute('INSERT INTO artifacts VALUES(?,?,?,?)',(r['id'],r['epoch'],value,digest(value)))
                state='done';draft=None;reason='verified'
            else:raise PolicyError('unrecognized computation result')
            self.db.execute('UPDATE goals SET state=?,phase=?,plan=?,cursor=?,draft=?,retry=?,lease=NULL,lease_until=NULL,due=?,reason=? WHERE id=?',(state,phase,plan,cursor,draft,retry,n,reason,r['id']))
            self.log(n,r['id'],kind,r['epoch'],{'phase':phase,'cursor':cursor,'reason':reason,'spent':r['spent']})
            return True
    def tick(self):
        c=self.claim()
        if not c:return {'idle':True}
        res=self.compute(c);ok=self.finish(c,res);return {'id':c['id'],'epoch':c['epoch'],'phase':c['phase'],'result':res['kind'],'committed':ok}
    def status(self,id=None):
        rows=[self.get(id)] if id else [dict(x) for x in self.db.execute('SELECT * FROM goals ORDER BY id')]
        out=[]
        for r in rows:
            a=self.db.execute('SELECT epoch,value,digest FROM artifacts WHERE goal_id=?',(r['id'],)).fetchone()
            out.append({'id':r['id'],'epoch':r['epoch'],'state':r['state'],'phase':r['phase'],'spent':r['spent'],'max_steps':r['max_steps'],'retry':r['retry'],'reason':r['reason'],'artifact':dict(a) if a else None,'plan':parse_json(r['plan']) if r['plan'] else None})
        return out
    def events(self,id):
        identifier(id);return [dict(x) for x in self.db.execute('SELECT * FROM events WHERE goal_id=? ORDER BY seq',(id,))]

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--db',required=True);p.add_argument('--lease-ms',type=int,default=2000)
    commands=p.add_subparsers(dest='cmd',required=True)
    q=commands.add_parser('put');q.add_argument('name');q.add_argument('value')
    q=commands.add_parser('submit');q.add_argument('id');q.add_argument('spec');q.add_argument('--steps',type=int,default=12);q.add_argument('--deadline-s',type=int,default=600);q.add_argument('--mode',choices=['durable','single'],default='durable')
    for k in ['pause','resume','cancel','steer']:
        q=commands.add_parser(k);q.add_argument('id');q.add_argument('--epoch',type=int,required=True)
        if k=='steer':q.add_argument('spec')
    q=commands.add_parser('status');q.add_argument('id',nargs='?');q=commands.add_parser('events');q.add_argument('id')
    commands.add_parser('tick');q=commands.add_parser('run');q.add_argument('--ticks',type=int,default=100);q.add_argument('--interval',type=float,default=.1);q.add_argument('--seconds',type=int,default=60)
    a=p.parse_args(argv);ag=None
    try:
        ag=Agent(a.db,a.lease_ms)
        if a.cmd=='put':out=ag.put(a.name,parse_json(a.value))
        elif a.cmd=='submit':out=ag.submit(a.id,parse_json(a.spec),a.steps,a.deadline_s,a.mode)
        elif a.cmd in ('pause','resume','cancel'):out=ag.control(a.id,a.cmd,a.epoch)
        elif a.cmd=='steer':out=ag.steer(a.id,parse_json(a.spec),a.epoch)
        elif a.cmd=='status':out=ag.status(a.id)
        elif a.cmd=='events':out=ag.events(a.id)
        elif a.cmd=='tick':out=ag.tick()
        else:
            reject(not 1<=a.ticks<=1000 or not math.isfinite(a.interval) or not .01<=a.interval<=60 or not 1<=a.seconds<=3600,'runner limits')
            start=time.monotonic();count=0;idle=0
            for i in range(a.ticks):
                if time.monotonic()-start>=a.seconds:break
                result=ag.tick();count+=1;idle+=bool(result.get('idle'))
                if i+1<a.ticks:time.sleep(min(a.interval,max(0,a.seconds-(time.monotonic()-start))))
            out={'ticks':count,'idle_ticks':idle,'status':ag.status()}
        print(json.dumps(out,sort_keys=True,ensure_ascii=False));return 0
    except (PolicyError,sqlite3.Error) as e:print(json.dumps({'error':str(e)}));return 2
    finally:
        if ag:ag.close()
if __name__=='__main__':raise SystemExit(main())
