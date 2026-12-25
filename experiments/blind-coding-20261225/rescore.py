"""Correct the evaluator's over-restrictive annotation/tuple-assignment guards.
Use identical already-generated output bytes; never rerun or repair the agent.
"""
import ast,hashlib,json,pathlib
from run_blind import interpret,static_transformer
P=pathlib.Path(__file__).resolve().parent
orig=P/'initial-evaluator-receipt.json'
assert hashlib.sha256(orig.read_bytes()).hexdigest()=='0bb35613b6fa8078ba8de95287cca91b4007194f734f3cad46b986bb66bfcee4'
o=json.loads(orig.read_bytes());cases=json.loads((P/'frozen-panel.json').read_bytes())['cases']
for r,c in zip(o['rows'],cases):
 assert r['id']==c['id']
 assert hashlib.sha256(r['code'].encode()).hexdigest()==r['code_sha256']
 tree=ast.parse(r['code'])
 if 'tests' in c:
    ans=[]
    for args,expected in c['tests']:
      try:
        actual=interpret(tree,c['required_function'],args);ans.append({'expected':expected,'actual':actual,'pass':actual==expected and type(actual) is type(expected)})
      except (ValueError,IndexError,TypeError,ZeroDivisionError) as e:ans.append({'expected':expected,'error':str(e),'pass':False})
    r['hidden']=ans;r['passed']=sum(x['pass'] for x in ans)
 else:
    chk,fn=static_transformer(tree,c['required_function']);assert r['structural']==chk and r['function_present']==fn
o['evaluator_correction']='Initial evaluator falsely rejected supported return annotation int and tuple assignment; added only inert annotation acceptance and local tuple destructuring to bounded AST interpreter. Same frozen cases, same generated code, no agent rerun or repair.'
(P/'blind-receipt.json').write_text(json.dumps(o,sort_keys=True,indent=2)+'\n')
print([(r['id'],r['passed'],r['total'],r['route']) for r in o['rows']])
assert [r['passed'] for r in o['rows']]==[9,0,0]
