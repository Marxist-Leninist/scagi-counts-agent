"""Exhaustive finite projection and independent mutant witness; not compiled Rattle proof."""
import itertools,sys,pathlib,json,hashlib
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from sgca_always_on import artifact_commit_ok
vals=(0,1,2,2**64-1);flags=(0,1,2);total=valid=bad_epoch=bad_source=0;witnesses={}
for e,c,n,l,d in itertools.product(vals,repeat=5):
 for t,p,r,s,v in itertools.product(flags,repeat=5):
  x=(e,c,t,p,r,n,l,d,s,v);expected=int(e==c and (t,p,r,s,v)==(1,1,1,1,1) and n<l and n<d)
  assert artifact_commit_ok(*x)==expected,total
  total+=1;valid+=expected
  if int((t,p,r,s,v)==(1,1,1,1,1) and n<l and n<d)!=expected:
   bad_epoch+=1;witnesses.setdefault('epoch',x)
  if int(e==c and (t,p,r,v)==(1,1,1,1) and n<l and n<d)!=expected:
   bad_source+=1;witnesses.setdefault('source',x)
for x in [(-1,1,1,1,1,0,1,1,1,1),(1,1,1,1,1,0,2**64,1,1,1),(1,1,True,1,1,0,2,2,1,1)]:
 assert artifact_commit_ok(*x)==0
assert bad_epoch and bad_source
receipt={'scope':'Actual Python artifact commit helper compared exhaustively on stated finite u64/flag domain to independent predicate, plus concrete false epoch/source mutant witnesses; Rattle contract/mutants staged source only, compiler not run, no theorem/MIR/native claim. Does not prove SQLite, clock, token identity or host.','states':total,'admitted':valid,'denied':total-valid,'epoch_mutant_mismatches':bad_epoch,'source_mutant_mismatches':bad_source,'malformed_extra':3,'witnesses':witnesses,'source_sha256':hashlib.sha256((P/'src/sgca_always_on.py').read_bytes()).hexdigest()}
(P/'experiments'/'commit-oracle-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
