import ast,collections,hashlib,json,operator,os,pathlib,subprocess,sys
P=pathlib.Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
f=P/'frozen-panel.json';assert sha(f.read_bytes())=='5de8db72282157d5e2a3a221fec47f1ef82a55126b33daabaf1fc8031b53ed0b'
panel=json.loads(f.read_bytes())
# Closed interpreter for simple pure functions: only arithmetic, comparisons, fixed
# local variables, indexed immutable input, len(), if/while/return; no import/open,
# attributes, dynamic calls, or Python execution. Independent fixed fuel.
def interpret(tree,fn,args):
    if any(not isinstance(x,ast.FunctionDef) for x in tree.body):raise ValueError('module not pure function definitions')
    fun=next((x for x in tree.body if x.name==fn),None)
    if fun is None or fun.decorator_list or (fun.returns is not None and not (isinstance(fun.returns,ast.Name) and fun.returns.id=='int')) or len(fun.args.args)!=len(args):raise ValueError('function signature')
    env={a.arg:v for a,v in zip(fun.args.args,args)};fuel=10000
    bop={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
    cmp={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}
    def spend():
        nonlocal fuel
        fuel-=1
        if fuel<0:raise ValueError('fuel cap')
    def ev(n):
        spend()
        if isinstance(n,ast.Constant) and type(n.value) in (int,bool):return n.value
        if isinstance(n,ast.Name) and n.id in env:return env[n.id]
        if isinstance(n,ast.Tuple):return tuple(ev(x) for x in n.elts)
        if isinstance(n,ast.Subscript):return ev(n.value)[ev(n.slice)]
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return -ev(n.operand)
        if isinstance(n,ast.BinOp) and type(n.op) in bop:return bop[type(n.op)](ev(n.left),ev(n.right))
        if isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in cmp:return cmp[type(n.ops[0])](ev(n.left),ev(n.comparators[0]))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='len' and len(n.args)==1 and not n.keywords:return len(ev(n.args[0]))
        raise ValueError('unsupported expression '+type(n).__name__)
    class Ret(Exception):
        def __init__(self,x):self.x=x
    def st(nodes):
        for n in nodes:
            spend()
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):env[n.targets[0].id]=ev(n.value)
            elif isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Tuple) and all(isinstance(x,ast.Name) for x in n.targets[0].elts):
                values=ev(n.value)
                if not isinstance(values,tuple) or len(values)!=len(n.targets[0].elts):raise ValueError('tuple arity')
                env.update((x.id,v) for x,v in zip(n.targets[0].elts,values))
            elif isinstance(n,ast.If):st(n.body if ev(n.test) else n.orelse)
            elif isinstance(n,ast.While) and not n.orelse:
                while ev(n.test):spend();st(n.body)
            elif isinstance(n,ast.Return):raise Ret(ev(n.value))
            else:raise ValueError('unsupported statement '+type(n).__name__)
    try:st(fun.body)
    except Ret as r:return r.x
    raise ValueError('missing return')
def static_transformer(tree,fn):
    names={n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    modules={a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}|{n.module or '' for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
    attrs={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
    required={'torch import':any(s=='torch' or s.startswith('torch.') for s in modules),'actual embedding':'Embedding' in attrs,'causal mask':bool(attrs&{'triu','masked_fill','generate_square_subsequent_mask','scaled_dot_product_attention'}),'self-attention':bool(attrs&{'MultiheadAttention','scaled_dot_product_attention','TransformerEncoder','TransformerEncoderLayer'}) or ('matmul' in attrs and 'softmax' in attrs),'cross-entropy':bool(attrs&{'cross_entropy','CrossEntropyLoss'}),'backward call':'backward' in attrs,'AdamW':'AdamW' in attrs,'optimizer step':'step' in attrs,'checkpoint save':'save' in attrs,'CPU/CUDA selection':'is_available' in attrs,'held-out evaluation':bool(attrs&{'eval','no_grad'})}
    return required,fn in names
def main():
    out=[]
    source=pathlib.Path(os.environ['SGCA_ORIGINAL_SRC'])
    for case in panel['cases']:
        wd=P/'empty'/case['id'];wd.mkdir(parents=True)
        assert not list(wd.iterdir())
        cmd=[sys.executable,str(P/'cli_ast_only.py'),'--task',case['prompt'],'--workdir',str(wd),'--target','solution.py','--mode','auto','--max-steps','1','--no-online-learn','--json']
        env=dict(os.environ,PYTHONPATH=str(source),PYTHONHASHSEED='0')
        proc=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=15)
        result=json.loads(proc.stdout);code=result.get('code','');path=wd/'solution.py'
        if path.exists():assert path.read_text()==code
        row={'id':case['id'],'exit':proc.returncode,'reported_ok':result['ok'],'blocked':result['blocked'],'route':result['route'],'strategy_hits':[{k:h.get(k) for k in ('skill_id','strategy_tag','total_score')} for h in result.get('counts_hits',[])],'stdout':result.get('stdout'),'stderr':result.get('stderr'),'code_sha256':sha(code.encode()),'code':code}
        tree=ast.parse(code) if code else ast.Module(body=[],type_ignores=[])
        if 'tests' in case:
            results=[]
            for args,expected in case['tests']:
                try:actual=interpret(tree,case['required_function'],args);results.append({'expected':expected,'actual':actual,'pass':actual==expected and type(actual) is type(expected)})
                except (ValueError,IndexError,TypeError,ZeroDivisionError) as e:results.append({'expected':expected,'error':str(e),'pass':False})
            row['hidden']=results;row['passed']=sum(x['pass'] for x in results);row['total']=len(results)
        else:
            checks,signature=static_transformer(tree,case['required_function']);row['function_present']=signature;row['structural']=checks;row['passed']=sum(checks.values());row['total']=len(checks);row['dynamic']='not executed: structural prerequisite failed' if not all(checks.values()) or not signature else 'unverified, no generated code execution permitted'
        out.append(row)
    receipt={'panel_sha256':sha(f.read_bytes()),'source_hashes':{p.name:sha(p.read_bytes()) for p in (source/'sgca_agent_cli.py',source/'sgca_python_agent.py',source/'sgca_counts_memory.py',source/'sgca_policy.py')},'scope':'CLI synthesis unchanged; syntax-only sandbox interception; no generated code executed; hidden pure cases independently AST-interpreted; no trainer solution or hidden tests supplied. One attempt each. Fresh workspaces. Not benchmark of open-ended task success.','rows':out}
    (P/'blind-receipt.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('code','hidden','strategy_hits')} for r in out],indent=2))
if __name__=='__main__':main()
