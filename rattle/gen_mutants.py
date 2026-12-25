#!/usr/bin/env python3
"""Generate 5 negative soundness mutants for Rattle `sgca_policy_contracts.rt`.

Every mutant breaks one safety or arithmetic invariant while keeping the exact formal
`ensures` specification, so `rattle theorem` MUST REJECT all 5/5 mutants!
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = (ROOT / "sgca_policy_contracts.rt").read_text(encoding="utf-8")
MUT_DIR = ROOT / "mutants"
MUT_DIR.mkdir(parents=True, exist_ok=True)

MUTANTS = {
    "mut1_allow_path_escape.rt": (
        "if eff == 15 {\n    return 65536;\n  }",
        "if eff == 15 || eff == 14 {\n    return 65536;\n  }",
    ),
    "mut2_allow_destructive.rt": (
        "if eff == 15 {\n    return 65536;\n  }",
        "if eff == 15 || eff == 13 {\n    return 65536;\n  }",
    ),
    "mut3_allow_exfil.rt": (
        "if eff == 15 {\n    return 65536;\n  }",
        "if eff == 15 || eff == 11 {\n    return 65536;\n  }",
    ),
    "mut4_ignore_budget.rt": (
        "let eff: u64 = if step < max_steps {\n    flags_4bit\n  } else if flags_4bit >= 8 {\n    flags_4bit - 8\n  } else {\n    flags_4bit\n  };",
        "let eff: u64 = flags_4bit;",
    ),
    "mut5_score_overflow.rt": (
        "let b: u64 = if bm25_q8 > 4096 { 4096 } else { bm25_q8 };\n  let s: u64 = if svd_cos_q8 > 256 { 256 } else { svd_cos_q8 };\n  let v: u64 = if verified_count > 255 { 255 } else { verified_count };\n  let bonus: u64 = if v >= 8 { 64 } else { v * 8 };\n  let raw: u64 = b * 2 + s * 6 + bonus;\n  if raw > 10000 {\n    return 10000;\n  }",
        "let b: u64 = if bm25_q8 > 6000 { 6000 } else { bm25_q8 };\n  let s: u64 = if svd_cos_q8 > 256 { 256 } else { svd_cos_q8 };\n  let v: u64 = if verified_count > 255 { 255 } else { verified_count };\n  let bonus: u64 = if v >= 8 { 64 } else { v * 8 };\n  let raw: u64 = b * 2 + s * 6 + bonus;",
    ),
}

for fname, (old, new) in MUTANTS.items():
    assert old in BASE, f"Target snippet missing for {fname}"
    (MUT_DIR / fname).write_text(BASE.replace(old, new, 1), encoding="utf-8")
print(f"Generated {len(MUTANTS)} negative soundness mutants in {MUT_DIR}")
