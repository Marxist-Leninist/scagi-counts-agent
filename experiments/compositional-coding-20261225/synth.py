"""Bounded typed enumerative synthesis from public input/output examples only.
No problem-name dispatch, natural-language model, hidden cases, or generated code execution.
"""
import json, math, time, re
V='vector';I='integer'
MAX_COST=6
MAX_CANDIDATES=50000
MAX_EXAMPLES=16
MAX_INPUT=64
# Generic unary vector and scalar compositional primitives, fixed global grammar.
VOPS={
 'reverse':lambda xs:tuple(reversed(xs)),
 'sort':lambda xs:tuple(sorted(xs)),
 'unique':lambda xs:tuple(dict.fromkeys(xs)),
 'diff':lambda xs:tuple(b-a for a,b in zip(xs,xs[1:])),
 'map_abs':lambda xs:tuple(abs(x) for x in xs),
 'map_square':lambda xs:tuple(x*x for x in xs),
 'map_neg':lambda xs:tuple(-x for x in xs),
 'positive':lambda xs:tuple(x for x in xs if x>0),
 'negative':lambda xs:tuple(x for x in xs if x<0),
 'nonzero':lambda xs:tuple(x for x in xs if x!=0),
 'zero':lambda xs:tuple(x for x in xs if x==0),
 'even':lambda xs:tuple(x for x in xs if x%2==0),
 'odd':lambda xs:tuple(x for x in xs if x%2!=0)}
AGG={'length':len,'sum':sum,'max0':lambda xs:max(xs,default=0),'min0':lambda xs:min(xs,default=0)}
IOPS={'abs':abs,'neg':lambda a:-a,'square':lambda a:a*a}
BOPS={'add':lambda a,b:a+b,'sub':lambda a,b:a-b,'mul':lambda a,b:a*b,'min':min,'max':max}
def emit(t):
 op=t[0]
 if op=='input':return 'nums'
 if op=='const':return str(t[1])
 if op in BOPS:
  a,b=map(emit,t[1:])
  if op in ('min','max'):return f'{op}({a}, {b})'
  return f'({a} {{"add":"+","sub":"-","mul":"*"}}[{op!r}] {b})' if False else f'({a} '+{'add':'+','sub':'-','mul':'*'}[op]+f' {b})'
 a=emit(t[1])
 if op=='length':return f'len({a})'
 if op=='sum':return f'sum({a})'
 if op in ('max0','min0'):return f'{op[:-1]}({a}, default=0)'
 if op=='abs':return f'abs({a})'
 if op=='neg':return f'(-{a})'
 if op=='square':return f'({a} * {a})'
 if op=='reverse':return f'list(reversed({a}))'
 if op=='sort':return f'sorted({a})'
 if op=='unique':return f'list(dict.fromkeys({a}))'
 if op=='diff':return f'[b - a for a, b in zip({a}, ({a})[1:])]'
 if op=='map_abs':return f'[abs(x) for x in {a}]'
 if op=='map_square':return f'[x * x for x in {a}]'
 if op=='map_neg':return f'[-x for x in {a}]'
 pred={'positive':'x > 0','negative':'x < 0','nonzero':'x != 0','zero':'x == 0','even':'x % 2 == 0','odd':'x % 2 != 0'}[op]
 return f'[x for x in {a} if {pred}]'
def synthesize(name, examples):
 started=time.perf_counter()
 if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}',name) or not 2<=len(examples)<=MAX_EXAMPLES:return {'status':'abstain','reason':'unsupported name/example schema'}
 if any(type(a)!=list or len(a)>MAX_INPUT or any(type(x)!=int or abs(x)>1000 for x in a) or type(y)!=int or abs(y)>10**9 for a,y in examples):return {'status':'abstain','reason':'unsupported example schema'}
 wanted=tuple(y for _,y in examples);layers={V:{},I:{}};seen={V:set(),I:set()};attempts=0;retained=0;found=None
 def add(kind,cost,term,sig):
  nonlocal attempts,retained,found
  attempts+=1
  if attempts>MAX_CANDIDATES:raise TimeoutError('candidate cap')
  # Enforce fixed value bounds to avoid huge intermediate arithmetic.
  vals=(x for v in sig for x in v) if kind==V else iter(sig)
  if any(type(x)!=int or abs(x)>10**12 for x in vals) or sig in seen[kind]:return
  seen[kind].add(sig);retained+=1
  layers[kind].setdefault(cost,[]).append((term,sig))
  if kind==I and sig==wanted and found is None:found=(term,cost)
 try:
  add(V,1,('input',),tuple(tuple(a) for a,_ in examples))
  for n in (0,1,-1):add(I,1,('const',n),tuple(n for _ in examples))
  for cost in range(2,MAX_COST+1):
   if found:break
   for t,sig in layers[V].get(cost-1,[]):
    for op,fn in VOPS.items():add(V,cost,(op,t),tuple(fn(x) for x in sig))
    for op,fn in AGG.items():add(I,cost,(op,t),tuple(fn(x) for x in sig))
   for t,sig in layers[I].get(cost-1,[]):
    for op,fn in IOPS.items():add(I,cost,(op,t),tuple(fn(x) for x in sig))
   for a in range(1,cost-1):
    b=cost-1-a
    for l,x in layers[I].get(a,[]):
     for r,y in layers[I].get(b,[]):
      for op,fn in BOPS.items():add(I,cost,(op,l,r),tuple(fn(i,j) for i,j in zip(x,y)))
   if found:break
 except TimeoutError:pass
 out={'attempts':attempts,'retained':retained,'elapsed_ms':1000*(time.perf_counter()-started),'status':'candidate' if found else 'abstain','reason':None if found else 'no program in fixed grammar/budget'}
 if found:
  t,cost=found
  out.update(term=t,cost=cost,code=f'def {name}(nums):\n    return {emit(t)}\n')
 return out

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('public_examples',help='JSON examples only; no hidden data accepted')
 a=p.parse_args();print(json.dumps(synthesize(a.name,json.loads(a.public_examples)),sort_keys=True))
