import ast,time,hashlib,json,os,pathlib,subprocess,sys,resource,collections
from synth import synthesize
from ast_safe import run as evaluate,Reject
P=pathlib.Path(__file__).resolve().parent
f=P/'FROZEN.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='3acea8e7913fd9678b40a6683a5117470bd44adae9b66835a5d5c07926865cd1'
panel=json.loads(f.read_bytes());start=time.monotonic();out=[]
def score(row,code):
 if not code:return {'status':'abstain','pass':0,'total':len(row.get('hidden_tests',row.get('hidden_multi',row.get('structural',[]))))}
 if 'structural' in row:
  tree=ast.parse(code)
  attrs={x.attr for x in ast.walk(tree) if isinstance(x,ast.Attribute)}
  mods={a.name for x in ast.walk(tree) if isinstance(x,ast.Import) for a in x.names}|{x.module or '' for x in ast.walk(tree) if isinstance(x,ast.ImportFrom)}
  checks=[any(x.startswith('torch') for x in mods),'Embedding' in attrs,bool(attrs&{'triu','masked_fill','generate_square_subsequent_mask','scaled_dot_product_attention'}),bool(attrs&{'MultiheadAttention','scaled_dot_product_attention','TransformerEncoder','TransformerEncoderLayer'}),bool(attrs&{'cross_entropy','CrossEntropyLoss'}),'backward' in attrs,'AdamW' in attrs,'step' in attrs,'save' in attrs,'is_available' in attrs,bool(attrs&{'eval','no_grad'})]
  return {'status':'structural diagnostic only','pass':sum(checks),'total':len(checks),'checks':dict(zip(row['structural'],checks))}
 tests=row.get('hidden_multi') or [([a],y) for a,y in row['hidden_tests']]
 counts=collections.Counter();rs=[]
 for args,expected in tests:
  try:actual=evaluate(code,row['name'],args);ok=type(actual) is int and actual==expected;rs.append({'actual':actual,'expected':expected,'pass':ok});counts['pass' if ok else 'wrong']+=1
  except (Reject,ValueError,TypeError,IndexError,KeyError,ZeroDivisionError,OverflowError,AttributeError,SyntaxError) as e:counts['unsupported']+=1;rs.append({'error':str(e)[:100],'expected':expected,'pass':False})
 return {'status':'tested by closed AST interpreter','pass':counts['pass'],'total':len(tests),'wrong':counts['wrong'],'unsupported':counts['unsupported'],'details':rs}
for row in panel['rows']:
 wd=P/'work'/row['id'];wd.mkdir(parents=True);assert not list(wd.iterdir())
 examples=row['public_examples']
 # Both arms see precisely the same I/O example content. Hidden cases never passed.
 prompt=row['prompt']+(' Public examples (input -> output): '+json.dumps(examples) if examples else '')
 env=dict(os.environ,PYTHONPATH=str(P/'src'),PYTHONHASHSEED='0')
 t=time.monotonic()
 proc=subprocess.run([sys.executable,str(P/'cli_ast_only.py'),'--workdir',str(wd),'--target','solution.py','--task',prompt,'--mode','auto','--max-steps','1','--no-online-learn','--json'],env=env,capture_output=True,text=True,timeout=15)
 original=json.loads(proc.stdout);code=original.get('code','')
 if (wd/'solution.py').exists():assert (wd/'solution.py').read_text()==code
 base={'raw_code':code,'route':original['route'],'reported_ok':original['ok'],'elapsed_ms':1000*(time.monotonic()-t),'score':score(row,code)}
 # Same public examples but no private hidden expected values passed into search.
 s=synthesize(row['name'],examples);s['score']=score(row,s.get('code',''))
 out.append({'id':row['id'],'original':base,'search':s})
 print(row['id'],base['score']['pass'],base['score']['total'],s['score']['pass'],s['score']['total'],s.get('term'),flush=True)
receipt={'frozen_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'source_hashes':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted((P/'src').glob('*.py'))},'scope':'examples-driven bounded vector grammar vs original template agent, not broad coding or neural model; no generated code execution','wall_s':time.monotonic()-start,'parent_maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'child_maxrss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,'rows':out}
(P/'RECEIPT.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
