"""Run the existing CLI synthesis entry point with execution suppressed.
Does NOT change memory, routing, synthesis, output files or prepolicy. The original
sandbox subprocess is replaced by a syntax-only receipt; arbitrary generated code
never executes. Hidden tests are not passed to the agent.
"""
import ast,sys
from dataclasses import asdict
import sgca_python_agent as agent
from sgca_policy import check_command_policy
from sgca_agent_cli import main
def syntax_only(code,workspace,step=0,max_steps=6,timeout_s=6):
    p=check_command_policy(code,workspace,step,max_steps)
    if not p.admitted:return {'ok':False,'blocked':True,'returncode':-1,'stdout':'','stderr':'policy denied','elapsed_ms':0,'policy':asdict(p)}
    try:ast.parse(code)
    except SyntaxError as e:return {'ok':False,'blocked':False,'returncode':1,'stdout':'','stderr':str(e),'elapsed_ms':0,'policy':asdict(p)}
    return {'ok':True,'blocked':False,'returncode':0,'stdout':'AST_SYNTAX_ONLY_NO_EXECUTION','stderr':'','elapsed_ms':0,'policy':asdict(p)}
agent.run_sandboxed_python=syntax_only
raise SystemExit(main())
