"""Independent frozen-output re-score and interpreter negative controls.
No synthesis function invoked; no hidden examples supplied to candidate search."""
import hashlib,json,pathlib,ast,collections
from ast_safe import run,Reject
P=pathlib.Path(__file__).resolve().parent
receipt=P/'RECEIPT.json';panel=P/'FROZEN.json'
assert hashlib.sha256(receipt.read_bytes()).hexdigest()=='537fe274347dd790f83c01ddf342519a23f5a3c8c792f7e30a2acb9d4a8a2031'
assert hashlib.sha256(panel.read_bytes()).hexdigest()=='3acea8e7913fd9678b40a6683a5117470bd44adae9b66835a5d5c07926865cd1'
rows=json.loads(receipt.read_bytes())['rows'];truth=json.loads(panel.read_bytes())['rows']
def term(t,x):
 op=t[0]
 if op=='input':return list(x)
 if op=='const':return t[1]
 a=term(t[1],x)
 if len(t)==3:
  b=term(t[2],x)
  return {'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'min':lambda:min(a,b),'max':lambda:max(a,b)}[op]()
 if op=='reverse':return a[::-1]
 if op=='sort':return sorted(a)
 if op=='unique':return [v for i,v in enumerate(a) if v not in a[:i]]
 if op=='diff':return [a[i]-a[i-1] for i in range(1,len(a))]
 if op=='map_abs':return [abs(v) for v in a]
 if op=='map_square':return [v**2 for v in a]
 if op=='map_neg':return [-v for v in a]
 if op=='positive':return [v for v in a if 0<v]
 if op=='negative':return [v for v in a if 0>v]
 if op=='nonzero':return [v for v in a if v]
 if op=='zero':return [v for v in a if not v]
 if op=='even':return [v for v in a if (v&1)==0]
 if op=='odd':return [v for v in a if (v&1)==1]
 if op=='length':return len(a)
 if op=='sum':return sum(a)
 if op=='max0':return max(a) if a else 0
 if op=='min0':return min(a) if a else 0
 if op=='abs':return abs(a)
 if op=='neg':return -a
 if op=='square':return a*a
 raise AssertionError(op)
cs=collections.Counter();failed=[]
for row,ref in zip(rows,truth):
 assert row['id']==ref['id']
 s=row['search'];b=row['original']
 if 'hidden_tests' in ref or 'hidden_multi' in ref:
  cases=ref.get('hidden_multi') or [([x],y) for x,y in ref['hidden_tests']]
  n=0
  for args,y in cases:
   try:actual=run(b['raw_code'],ref['name'],args);n+=type(actual)==int and actual==y
   except (Reject,ValueError,TypeError,IndexError,KeyError,ZeroDivisionError,OverflowError,AttributeError,SyntaxError):pass
  assert n==b['score']['pass'];cs['original_hidden_vectors']+=len(cases)
 if s['status']=='candidate':
  n=0
  for x,y in ref['hidden_tests']:
   v=term(s['term'],x);actual=run(s['code'],ref['name'],[x]);assert v==actual
   n+=v==y;cs['search_independent_parity_vectors']+=1
   if v!=y:failed.append({'id':row['id'],'input':x,'expected':y,'actual':v})
  assert n==s['score']['pass']
  for x,y in ref['public_examples']:assert term(s['term'],x)==run(s['code'],ref['name'],[x])==y;cs['public_example_parity']+=1
 assert row['original']['reported_ok'] is True or row['original']['reported_ok'] is False
bad=[
 ('import os\ndef f(nums): return 0','unsupported top-level'),
 ('def f(nums): return open("forbidden")','unsupported expression'),
 ('def f(nums): return nums.__class__','unsupported expression'),
 ('def f(nums): return __import__("os")','unsupported expression'),
 ('def f(nums):\n while True: pass','fuel'),
 ('def f(nums): return [1] * 1000000000','multiplication cap'),
 ('def f(nums): return list(range(1000000000))','range cap'),
]
for code,reason in bad:
 try:run(code,'f',[[1]]);raise AssertionError('unsafe candidate admitted')
 except Reject as e:assert reason in str(e),(reason,str(e));cs['negative_interpreter_controls']+=1
assert cs['search_independent_parity_vectors']==160 and len(failed)==7
out={'verification':'separate direct recursive DSL semantics vs closed AST evaluator; same frozen candidate outputs, no rerun synthesis','receipt_sha256':hashlib.sha256(receipt.read_bytes()).hexdigest(),'counts':dict(cs),'all_candidate_failures':failed,'no_generated_python_execution':True}
(P/'VERIFICATION.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,sort_keys=True))
