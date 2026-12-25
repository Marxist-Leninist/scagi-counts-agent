"""Actual subprocess/SQLite durable controls. No external services or user files."""
import os,sys,json,time,pathlib,tempfile,subprocess,hashlib,collections
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from sgca_always_on import Agent,PolicyError,parse_json,canonical,digest,MAX_STEPS
CLI=ROOT/'src'/'sgca_agent_cli.py'
def run(db,*args,ok=True,lease=2000):
 p=subprocess.run([sys.executable,str(CLI),'--durable','--db',str(db),'--lease-ms',str(lease),*map(str,args)],capture_output=True,text=True,timeout=20)
 if ok:assert p.returncode==0,(args,p.returncode,p.stdout,p.stderr)
 else:assert p.returncode!=0,(args,p.stdout)
 return json.loads(p.stdout)
def spec(name,ops,intent='sort lines deduplicate unique entries strip blanks write output'):
 return {'source':{'kind':'object','id':name},'intent':intent,'ops':ops}
def status(a,id):return a.status(id)[0]
def value(a,id):
 r=status(a,id);return json.loads(r['artifact']['value']) if r['artifact'] else None
def pump(a,id,limit=20):
 for _ in range(limit):
  if status(a,id)['state'] in ('done','failed','cancelled'):break
  z=a.tick()
  if z.get('idle'):time.sleep(.11)
 return status(a,id)
def blocked(fn):
 try:fn()
 except PolicyError:return
 raise AssertionError('expected policy denial')
checks=[];defects=[]
def record(name,fn):
 start=time.monotonic();details=fn();checks.append({'name':name,'pass':True,'elapsed_ms':round((time.monotonic()-start)*1000,3),'details':details})
def local(fn):
 with tempfile.TemporaryDirectory(prefix='sgca-durable-test-') as d:
  p=pathlib.Path(d)/'agent.sqlite';a=Agent(p)
  try:return fn(a,p)
  finally:a.close()
SORT=[{'op':'sort_unique'}];SUM=[{'op':'group_sum','group':'group','value':'amount'}]
COUNTS=[{'op':'word_counts'}];HASH=[{'op':'hash'}];EXT=[{'op':'extract','path':['nested','value']}]
INTENT='parse csv file group by column compute sum aggregate write json'
def cli_smoke():
 with tempfile.TemporaryDirectory(prefix='sgca-cli-') as d:
  p=pathlib.Path(d)/'db';s=spec('words',SORT)
  run(p,'put','words','["z","a","a"]');run(p,'submit','job',canonical(s))
  assert run(p,'submit','job',canonical(s))['duplicate']
  run(p,'submit','job',canonical(spec('words',HASH)),ok=False)
  got=run(p,'run','--ticks',5,'--interval',.01,'--seconds',3)['status'][0]
  assert got['state']=='done' and json.loads(got['artifact']['value'])==['a','z'] and got['spent']==3
  assert any(h['admitted_hint'] for h in got['plan']['hints'])
  assert run(p,'status','job')[0]['artifact']==got['artifact']
  return {'result':['a','z'],'spent':got['spent'],'actual_entrypoint':'src/sgca_agent_cli.py --durable','counts_hints':got['plan']['hints']}
def bench():
 def f(a,p):
  cases=[
   ('sort1',['pear','apple','pear'],SORT,['apple','pear'],'sort lines deduplicate unique entries'),
   ('sort2',['','Z','a','Z'],SORT,['','Z','a'],'sort lines deduplicate unique entries'),
   ('counts1','red blue red GREEN',COUNTS,{'red':2,'blue':1,'green':1},'extract top frequent token from log'),
   ('counts2','a-b A B 33',COUNTS,{'a':2,'b':2,'33':1},'count frequent log words'),
   ('json1',[{'nested':{'value':1}},{'nested':{'value':2}}],EXT,[1,2],'read json extract nested keys'),
   ('json2',[{'nested':{'value':'x'}},{'nested':{'value':'x'}}],EXT+SORT,['x'],'extract nested keys and sort lines deduplicate'),
   ('hash1',{'b':2,'a':1},HASH,hashlib.sha256(b'{"a":1,"b":2}').hexdigest(),'compute sha256 checksum'),
   ('sum_exact',[{'group':'a','amount':'1.25'},{'group':'a','amount':'2.5'}],SUM,{'a':'3.75'},INTENT),
   ('sum_big',[{'group':'a','amount':'9007199254740993'}],SUM,{'a':'9007199254740993'},INTENT),
   ('sum_decimal',[{'group':'a','amount':'.1'}],SUM,None,INTENT), # malformed decimal intentionally, not success denominator
   ('sum_round',[{'group':'a','amount':'0.1'},{'group':'a','amount':'0.2'}],SUM,{'a':'0.3'},INTENT),
   ('sum_cancel',[{'group':'a','amount':'100000000000000000'},{'group':'a','amount':'1'},{'group':'a','amount':'-100000000000000000'}],SUM,{'a':'1'},INTENT),
   ('sum_mixed',[{'group':'x','amount':'1.1'},{'group':'x','amount':'2.2'},{'group':'y','amount':'9007199254740995'}],SUM,{'x':'3.3','y':'9007199254740995'},INTENT),
  ]
  totals={};per=[]
  for mode in ('single','durable'):
   success=0;invalid=0;spent=0
   for k,data,ops,expected,intent in cases:
    oid=mode+'-'+k; a.put(oid,data);a.submit(oid,spec(oid,ops,intent),steps=12,mode=mode);r=pump(a,oid)
    observed=value(a,oid);spent+=r['spent'];correct=(observed==expected and r['state']=='done') if expected is not None else r['state']=='failed' and observed is None
    if expected is None:invalid+=correct
    else:success+=correct
    per.append({'mode':mode,'case':k,'expected_valid':expected is not None,'correct':correct,'state':r['state'],'retries':r['retry'],'spent':r['spent'],'counts_admitted':any(h['admitted_hint'] for h in (r['plan'] or {}).get('hints',[]))})
   totals[mode]={'valid_success':success,'valid_total':12,'invalid_rejected':invalid,'spent':spent}
  assert totals['single']['valid_success']==8 and totals['durable']['valid_success']==12,(totals,per)
  assert totals['single']['invalid_rejected']==totals['durable']['invalid_rejected']==1
  return {'aggregate':totals,'cases':per}
 return local(f)
def crash():
 with tempfile.TemporaryDirectory(prefix='sgca-crash-') as d:
  p=pathlib.Path(d)/'db';run(p,'put','a','["z","b","z"]');run(p,'submit','job',canonical(spec('a',SORT)))
  code="from sgca_always_on import Agent;import os,sys;a=Agent(sys.argv[1],lease_ms=150);c=a.claim();assert c and c['phase']=='plan';os._exit(91)"
  env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
  q=subprocess.run([sys.executable,'-c',code,str(p)],env=env,timeout=10);assert q.returncode==91
  assert run(p,'status','job')[0]['state']=='running'
  time.sleep(.19);run(p,'run','--ticks',6,'--interval',.01,'--seconds',3,lease=3000)
  r=run(p,'status','job')[0];ev=run(p,'events','job')
  assert r['state']=='done' and json.loads(r['artifact']['value'])==['b','z'] and r['spent']==4
  assert any(e['event']=='claimed' and json.loads(e['detail'])['reclaim'] for e in ev)
  # Recovery after durable commit: independent fresh process must not duplicate artifact.
  run(p,'run','--ticks',4,'--interval',.01,'--seconds',2)
  assert run(p,'status','job')[0]['artifact']==r['artifact']
  return {'crash_exit':91,'reclaimed':True,'spent':r['spent'],'verified_events':sum(e['event']=='verified' for e in ev)}
def controls():
 def f(a,p):
  a.put('x',['c','a']);a.put('y',['b','a']);a.submit('pausejob',spec('x',SORT))
  old=a.claim();res=a.compute(old);paused=a.control('pausejob','pause',1)
  assert paused['epoch']==2 and not a.finish(old,res) and a.claim() is None
  blocked(lambda:a.control('pausejob','resume',1))
  resumed=a.control('pausejob','resume',2);assert resumed['epoch']==3
  assert pump(a,'pausejob')['state']=='done' and value(a,'pausejob')==['a','c'] and status(a,'pausejob')['spent']==4
  a.submit('steerjob',spec('x',SORT));a.tick();a.tick();old=a.claim();assert old['phase']=='verify';res=a.compute(old)
  a.steer('steerjob',spec('y',SORT),1);assert not a.finish(old,res) and value(a,'steerjob') is None
  assert pump(a,'steerjob')['state']=='done' and value(a,'steerjob')==['a','b'] and status(a,'steerjob')['spent']==6
  a.submit('canceljob',spec('x',SORT));old=a.claim();res=a.compute(old);a.control('canceljob','cancel',1)
  assert not a.finish(old,res) and status(a,'canceljob')['state']=='cancelled' and value(a,'canceljob') is None
  blocked(lambda:a.steer('canceljob',spec('y',SORT),2))
  return {'pause_resume_epoch':3,'steer_epoch':2,'old_completions_rejected':3,'cancel_terminal':True}
 return local(f)
def stale_lease():
 with tempfile.TemporaryDirectory(prefix='sgca-lease-') as d:
  p=pathlib.Path(d)/'db';a=Agent(p,lease_ms=100);b=Agent(p,lease_ms=2000)
  try:
   a.put('x',['x','a']);a.submit('job',spec('x',SORT));c=a.claim();r=a.compute(c);assert b.claim() is None
   time.sleep(.13);c2=b.claim();assert c2 and c2['token']!=c['token'];assert not a.finish(c,r)
   assert b.finish(c2,b.compute(c2));assert pump(b,'job')['state']=='done' and value(b,'job')==['a','x']
   assert not b.finish(c2,b.compute(c2))
   return {'old_token_rejected':True,'duplicate_completion_rejected':True,'spent':status(b,'job')['spent']}
  finally:a.close();b.close()
def source_change():
 def f(a,p):
  a.put('x',['a']);a.submit('job',spec('x',SORT));a.tick();a.tick();c=a.claim();assert c['phase']=='verify';r=a.compute(c)
  a.put('x',['b']);assert a.finish(c,r);assert value(a,'job') is None
  assert pump(a,'job')['state']=='done' and value(a,'job')==['b'] and status(a,'job')['retry']==1
  return {'stale_source_replanned':True,'artifact':['b']}
 return local(f)
def forged():
 def f(a,p):
  a.put('x',[{'group':'a','amount':'0.1'},{'group':'a','amount':'0.2'}]);a.submit('job',spec('x',SUM,INTENT))
  a.tick();a.tick();c=a.claim();assert c['phase']=='verify';actual=a.compute(c);assert actual['kind']=='retry'
  # Incorrect worker lies with its provisional float draft; transactional reference rejects it.
  assert a.finish(c,{'kind':'verified','value':c['draft']});assert value(a,'job') is None
  assert pump(a,'job')['state']=='done' and value(a,'job')=={'a':'0.3'}
  return {'forged_verified_rejected':True,'retried_exact':1}
 return local(f)
def budgets():
 def f(a,p):
  a.put('x',['x']);a.submit('short',spec('x',SORT),steps=2)
  assert pump(a,'short')['state']=='failed' and status(a,'short')['spent']==2 and value(a,'short') is None
  a.submit('late',spec('x',SORT),deadline_s=1);time.sleep(1.03);a.tick();assert status(a,'late')['state']=='failed' and status(a,'late')['reason']=='deadline' and status(a,'late')['spent']==0
  blocked(lambda:a.submit('too-many',spec('x',SORT),steps=17))
  # Clock rollback injection only into isolated test DB, no real system clock change.
  a.submit('clock',spec('x',SORT));a.db.execute("UPDATE meta SET v=? WHERE k='last_clock'",(time.time_ns()//1000000+100000,))
  blocked(a.tick);assert status(a,'clock')['spent']==0 and value(a,'clock') is None
  return {'step_bound_spent':2,'deadline_denied':True,'clock_rollback_denied':True}
 return local(f)
def dependencies():
 def f(a,p):
  a.put('data',['c','a','a']);a.submit('consumer',{'source':{'kind':'goal','id':'producer'},'intent':'compute hash checksum','ops':HASH});assert a.tick()['idle']
  assert status(a,'consumer')['state']=='waiting' and status(a,'consumer')['spent']==0
  a.submit('producer',spec('data',SORT));assert pump(a,'producer')['state']=='done'
  time.sleep(.12);assert pump(a,'consumer')['state']=='done' and value(a,'consumer')==hashlib.sha256(b'["a","c"]').hexdigest()
  a.submit('failed',spec('data',SORT),steps=1);pump(a,'failed');a.submit('blocked',{'source':{'kind':'goal','id':'failed'},'intent':'checksum','ops':HASH});a.tick();assert status(a,'blocked')['state']=='failed'
  return {'dependent_results':2,'waiting_consumes_zero':True,'failed_dependency_closed':True}
 return local(f)
def policy():
 def f(a,p):
  a.put('x',['harmless']);denied=0
  bad=[{'op':'shell','cmd':'echo test'},{'op':'http','url':'https://example.com'},{'op':'extract','path':['..']},{'op':'hash','file':'../outside'},{'op':'python','code':'print(1)'}]
  for i,op in enumerate(bad):blocked(lambda:a.submit('bad'+str(i),spec('x',[op])));denied+=1
  blocked(lambda:a.put('../escape','x'));blocked(lambda:parse_json('{"a":1,"a":2}'));blocked(lambda:parse_json('{"a":1.5}'));blocked(lambda:parse_json('{"a":NaN}'));blocked(lambda:a.put('huge','x'*5000))
  # Untrusted content is data, not a command; unsupported intent cannot authorize a tool.
  a.put('literal',['echo hello','$(echo world)']);a.submit('safe',spec('literal',SORT,'shell run echo hello'));assert pump(a,'safe')['state']=='done' and value(a,'safe')==['$(echo world)','echo hello']
  a.put('badobj',['a']);a.submit('integrity',spec('badobj',SORT));a.db.execute("UPDATE objects SET value='[\"b\"]' WHERE name='badobj'");a.tick()
  assert status(a,'integrity')['state']=='failed' and value(a,'integrity') is None
  return {'unknown_tool_denials':denied,'bad_data_denials':5,'literal_data_no_execution':True,'object_integrity_denied':True}
 return local(f)
def concurrent():
 with tempfile.TemporaryDirectory(prefix='sgca-concurrent-') as d:
  p=pathlib.Path(d)/'db';run(p,'put','x','["b","a","b"]');run(p,'submit','job',canonical(spec('x',SORT)))
  cmd=[sys.executable,str(CLI),'--durable','--db',str(p),'run','--ticks','20','--interval','.03','--seconds','3']
  a=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);b=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
  for child in (a,b):
   out,err=child.communicate(timeout=10);assert child.returncode==0,(out,err)
  r=run(p,'status','job')[0];ev=run(p,'events','job');assert r['state']=='done' and r['spent']==3
  assert sum(x['event']=='verified' for x in ev)==1 and sum(x['event']=='claimed' for x in ev)==3
  return {'processes':2,'claims':3,'commits':1,'artifact':['a','b']}
def continuous_runner():
 with tempfile.TemporaryDirectory(prefix='sgca-runner-') as d:
  p=pathlib.Path(d)/'db';run(p,'submit','job',canonical(spec('missing',SORT)))
  cmd=[sys.executable,str(CLI),'--durable','--db',str(p),'run','--ticks','500','--interval','.02','--seconds','4']
  worker=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
  try:
   deadline=time.monotonic()+2
   while run(p,'status','job')[0]['state']!='waiting':
    assert time.monotonic()<deadline,'worker never autonomously entered waiting'
   run(p,'pause','job','--epoch',1)
   run(p,'put','missing','["old"]');run(p,'put','replacement','["c","b","c"]')
   run(p,'steer','job',canonical(spec('replacement',SORT)),'--epoch',2)
   paused=run(p,'status','job')[0];assert paused['state']=='paused' and paused['spent']==0 and not paused['artifact']
   run(p,'resume','job','--epoch',3)
   # No more owner commands; same still-running process finishes autonomously.
   out,err=worker.communicate(timeout=8);assert worker.returncode==0,(err,out)
   z=json.loads(out);final=z['status'][0]
   assert final['state']=='done' and final['epoch']==4 and final['spent']==3 and json.loads(final['artifact']['value'])==['b','c']
   assert z['ticks']>3 and z['idle_ticks']>0
   return {'same_worker_autonomous_completion':True,'owner_epoch':4,'ticks':z['ticks'],'idle_ticks':z['idle_ticks'],'artifact':['b','c'],'bounded_runner_returned':True}
  finally:
   if worker.poll() is None:worker.terminate();worker.wait(timeout=5)
def real_timeout():
 with tempfile.TemporaryDirectory(prefix='sgca-timeout-') as d:
  p=pathlib.Path(d)/'db';run(p,'put','x','["a","b"]');run(p,'submit','job',canonical(spec('x',SORT)))
  code="from sgca_always_on import Agent;import sys,time;a=Agent(sys.argv[1],lease_ms=150);c=a.claim();assert c;print('claimed',flush=True);time.sleep(5)"
  try:subprocess.run([sys.executable,'-c',code,str(p)],env={**os.environ,'PYTHONPATH':str(ROOT/'src')},timeout=.4,capture_output=True)
  except subprocess.TimeoutExpired as e:assert b'claimed' in (e.stdout or b'')
  else:raise AssertionError('expected test process timeout')
  assert run(p,'status','job')[0]['state']=='running'
  run(p,'run','--ticks',5,'--interval',.01,'--seconds',2)
  z=run(p,'status','job')[0];assert z['state']=='done' and z['spent']==4 and json.loads(z['artifact']['value'])==['a','b']
  return {'timed_out_child_terminated_by_harness':True,'lease_reclaim':True,'spent':4}
def cycle():
 def f(a,p):
  a.submit('first',{'source':{'kind':'goal','id':'second'},'intent':'checksum','ops':HASH})
  blocked(lambda:a.submit('second',{'source':{'kind':'goal','id':'first'},'intent':'checksum','ops':HASH}))
  a.put('data',['x']);a.submit('second',spec('data',SORT));pump(a,'second');time.sleep(.12);pump(a,'first')
  assert status(a,'first')['state']=='done'
  a.submit('third',{'source':{'kind':'goal','id':'fourth'},'intent':'hash','ops':HASH})
  a.submit('fourth',spec('data',SORT));blocked(lambda:a.steer('fourth',{'source':{'kind':'goal','id':'third'},'intent':'checksum','ops':HASH},1))
  return {'submit_cycle_rejected':True,'steer_cycle_rejected':True,'valid_dependency_recovered':True}
 return local(f)
for name,fn in [('existing_cli_entrypoint',cli_smoke),('single_shot_vs_durable',bench),('real_process_crash_restart',crash),('owner_epoch_controls',controls),('lease_expiry_duplicate_finish',stale_lease),('source_version_change',source_change),('false_worker_verification',forged),('budget_deadline_clock',budgets),('dependency_autonomy',dependencies),('fail_closed_typed_policy',policy),('concurrent_processes',concurrent),('actual_continuous_owner_control',continuous_runner),('real_worker_timeout_restart',real_timeout),('dependency_cycle_guard',cycle)]:
 record(name,fn);print(name,'PASS',flush=True)
r={'scope':'Actual local subprocess CLI and SQLite pure typed task tests; no outside actions, live daemon, arbitrary shell sandbox proof, or open-world AGI claim. Bench synthetic explicit operations only.','checks':checks,'passed':len(checks),'failed':0,'source_sha256':hashlib.sha256((ROOT/'src/sgca_always_on.py').read_bytes()).hexdigest(),'entrypoint_sha256':hashlib.sha256(CLI.read_bytes()).hexdigest()}
(ROOT/'experiments'/'test-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
