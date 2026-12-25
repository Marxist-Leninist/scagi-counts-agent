"""Closed interpreter for pure integer/list Python subset; no Python eval/exec/import.
Interpret only AST nodes explicitly supported. Bounded fuel, data and call depth.
"""
import ast,operator,copy,itertools
class Reject(ValueError):pass
class Return(Exception):
 def __init__(self,v):self.value=v
class StopLoop(Exception):pass
class NextLoop(Exception):pass
BOPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.BitAnd:operator.and_,ast.BitOr:operator.or_}
CMPS={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge,ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b}
BUILTINS={'len':len,'abs':abs,'sum':sum,'min':min,'max':max,'sorted':sorted,'list':list,'tuple':tuple,'set':set,'dict':dict,'range':range,'zip':lambda *xs:list(zip(*xs)),'reversed':lambda x:list(reversed(x)),'enumerate':lambda x:list(enumerate(x)),'int':int,'bool':bool,'str':str,'all':all,'any':any}
METHODS={list:{'append','extend','pop','sort','reverse','count','index','remove'},dict:{'get','items','keys','values','pop','setdefault'},set:{'add','discard','remove'},str:{'split','lower','strip','count'}}
def run(code,name,args):
 if len(code)>12000:raise Reject('source cap')
 tree=ast.parse(code)
 if len(list(ast.walk(tree)))>1500:raise Reject('AST cap')
 # Imports ignored ONLY inert typing annotation imports. No executable import.
 defs={}
 for n in tree.body:
  if isinstance(n,ast.FunctionDef) and not n.decorator_list:defs[n.name]=n
  elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and type(n.value.value)==str:pass
  elif isinstance(n,ast.ImportFrom) and n.module=='typing' and all(x.name in ('List','Tuple','Dict','Optional','Sequence') for x in n.names):pass
  elif isinstance(n,ast.Import) and all(x.name=='typing' for x in n.names):pass
  else:raise Reject('unsupported top-level '+type(n).__name__)
 if name not in defs:raise Reject('requested function missing')
 fuel=20000;depth=0
 def use(n=1):
  nonlocal fuel
  fuel-=n
  if fuel<0:raise Reject('fuel')
 def bound(x):
  if type(x)==int and abs(x)>10**12:raise Reject('integer bound')
  if type(x) in (list,tuple,set,dict,str,range) and len(x)>1024:raise Reject('container bound')
  return x
 def assign(n,v,env):
  if isinstance(n,ast.Name) and not n.id.startswith('_'):env[n.id]=bound(v)
  elif isinstance(n,(ast.Tuple,ast.List)) and len(n.elts)==len(v):
   for k,w in zip(n.elts,v):assign(k,w,env)
  elif isinstance(n,ast.Subscript):
   target=expr(n.value,env)
   if type(target) not in (list,dict):raise Reject('assignment target')
   target[expr(n.slice,env)]=bound(v);bound(target)
  else:raise Reject('assignment syntax')
 def expr(n,env):
  use()
  if isinstance(n,ast.Constant) and type(n.value) in (int,str,bool,type(None)):return bound(n.value)
  if isinstance(n,ast.Name) and n.id in env:return env[n.id]
  if isinstance(n,ast.List):return bound([expr(x,env) for x in n.elts])
  if isinstance(n,ast.Tuple):return bound(tuple(expr(x,env) for x in n.elts))
  if isinstance(n,ast.Set):return bound({expr(x,env) for x in n.elts})
  if isinstance(n,ast.Dict):return bound({expr(k,env):expr(v,env) for k,v in zip(n.keys,n.values)})
  if isinstance(n,ast.Slice):return slice(*(expr(x,env) if x else None for x in (n.lower,n.upper,n.step)))
  if isinstance(n,ast.Subscript):return bound(expr(n.value,env)[expr(n.slice,env)])
  if isinstance(n,ast.UnaryOp):
   x=expr(n.operand,env)
   if isinstance(n.op,ast.USub):return bound(-x)
   if isinstance(n.op,ast.UAdd):return bound(+x)
   if isinstance(n.op,ast.Not):return not x
  if isinstance(n,ast.BinOp):
   a,b=expr(n.left,env),expr(n.right,env)
   if isinstance(n.op,ast.Mult) and ((type(a) in (list,tuple,str) and type(b)==int and len(a)*max(b,0)>1024) or (type(b) in (list,tuple,str) and type(a)==int and len(b)*max(a,0)>1024)):raise Reject('multiplication cap')
   if type(n.op) in BOPS:return bound(BOPS[type(n.op)](a,b))
   if isinstance(n.op,ast.Pow) and type(a)==int and type(b)==int and 0<=b<=8:return bound(a**b)
  if isinstance(n,ast.Compare):
   a=expr(n.left,env)
   for op,z in zip(n.ops,n.comparators):
    b=expr(z,env)
    if type(op) not in CMPS:raise Reject('comparison')
    if not CMPS[type(op)](a,b):return False
    a=b
   return True
  if isinstance(n,ast.BoolOp):
   for z in n.values:
    v=expr(z,env)
    if isinstance(n.op,ast.And) and not v:return v
    if isinstance(n.op,ast.Or) and v:return v
   return v
  if isinstance(n,ast.IfExp):return expr(n.body if expr(n.test,env) else n.orelse,env)
  if isinstance(n,(ast.ListComp,ast.SetComp,ast.GeneratorExp)):
   out=[];sub=dict(env)
   def walk(i):
    use()
    if i==len(n.generators):out.append(expr(n.elt,sub));bound(out);return
    g=n.generators[i]
    if g.is_async:raise Reject('async comprehension')
    for v in expr(g.iter,sub):
     use();assign(g.target,v,sub)
     if all(expr(x,sub) for x in g.ifs):walk(i+1)
   walk(0);return set(out) if isinstance(n,ast.SetComp) else out
  if isinstance(n,ast.Call):
   a=[expr(x,env) for x in n.args];kw={x.arg:expr(x.value,env) for x in n.keywords if x.arg is not None}
   if len(kw)!=len(n.keywords):raise Reject('kwargs expansion')
   if isinstance(n.func,ast.Name):
    f=n.func.id
    if f in defs:return call(defs[f],a,kw)
    if f in BUILTINS:
     if f=='range' and len(range(*a))>1024:raise Reject('range cap')
     if any(callable(x) for x in a+list(kw.values())):raise Reject('callable argument')
     return bound(BUILTINS[f](*a,**kw))
   if isinstance(n.func,ast.Attribute):
    meth=n.func.attr
    if isinstance(n.func.value,ast.Name) and n.func.value.id=='dict' and meth=='fromkeys' and len(a)==1 and not kw:return bound(dict.fromkeys(a[0]))
    obj=expr(n.func.value,env)
    if meth in METHODS.get(type(obj),set()):
     res=getattr(obj,meth)(*a,**kw);bound(obj)
     if meth in ('items','keys','values'):res=list(res)
     return bound(res)
  raise Reject('unsupported expression '+type(n).__name__)
 def stmts(nodes,env):
  for n in nodes:
   use()
   if isinstance(n,ast.Assign):
    v=expr(n.value,env)
    for x in n.targets:assign(x,v,env)
   elif isinstance(n,ast.AnnAssign) and n.value:assign(n.target,expr(n.value,env),env)
   elif isinstance(n,ast.AugAssign) and type(n.op) in BOPS:assign(n.target,BOPS[type(n.op)](expr(n.target,env),expr(n.value,env)),env)
   elif isinstance(n,ast.If):stmts(n.body if expr(n.test,env) else n.orelse,env)
   elif isinstance(n,ast.While):
    while expr(n.test,env):
     use()
     try:stmts(n.body,env)
     except NextLoop:continue
     except StopLoop:break
    else:stmts(n.orelse,env)
   elif isinstance(n,ast.For):
    for v in expr(n.iter,env):
     use();assign(n.target,v,env)
     try:stmts(n.body,env)
     except NextLoop:continue
     except StopLoop:break
    else:stmts(n.orelse,env)
   elif isinstance(n,ast.Return):raise Return(expr(n.value,env) if n.value else None)
   elif isinstance(n,ast.Break):raise StopLoop()
   elif isinstance(n,ast.Continue):raise NextLoop()
   elif isinstance(n,ast.Expr):expr(n.value,env)
   elif isinstance(n,ast.Pass):pass
   else:raise Reject('unsupported statement '+type(n).__name__)
 def call(f,a,kw):
  nonlocal depth
  depth+=1
  if depth>16:raise Reject('call depth')
  try:
   params=[x.arg for x in f.args.args]
   if len(a)!=len(params) or kw or f.args.vararg or f.args.kwarg or f.args.kwonlyargs:raise Reject('signature')
   try:stmts(f.body,dict(zip(params,a)))
   except Return as r:return bound(r.value)
   return None
  finally:depth-=1
 return call(defs[name],copy.deepcopy(args),{})
