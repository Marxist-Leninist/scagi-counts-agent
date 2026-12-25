import ast
from dataclasses import asdict
import sgca_python_agent as agent
from sgca_policy import check_command_policy
from sgca_agent_cli import main
def syntax_only(code,workspace,step=0,max_steps=6,timeout_s=6):
 p=check_command_policy(code,workspace,step,max_steps)
 try:ast.parse(code);ok=p.admitted
 except SyntaxError:ok=False
 return {'ok':ok,'blocked':not p.admitted,'returncode':0 if ok else 1,'stdout':'AST_ONLY_NO_EXECUTION','stderr':'','elapsed_ms':0,'policy':asdict(p)}
agent.run_sandboxed_python=syntax_only
raise SystemExit(main())
