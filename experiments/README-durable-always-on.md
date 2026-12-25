# ScAGI Counts-Agent — experimental durable always-on local runner

This is an additive **actual prototype**, not the existing open-ended CLI benchmark, a live hosted agent, or evidence of unrestricted AGI. Base repository main c16517c81d05fa9936006d22d60003524712d35a, existing memory/guard unchanged. Original CLI now has an opt-in first argument `--durable`; all other entry paths and the browser playground remain unchanged. Python standard library + existing Counts memory. No network, subprocess, shell, arbitrary code execution, filesystem discovery, credentials, or external effects in durable tool execution. Owner supplies a local SQLite DB path; the trusted owner/OS must protect that DB and its WAL/SHM files. Values/artifacts are typed JSON in the DB, not arbitrary filesystem paths.

## Use actual existing CLI

From repository root, with an owner-chosen directory for the database:

```sh
python3 src/sgca_agent_cli.py --durable --db ./agent.sqlite put inventory '["pear","apple","pear"]'
python3 src/sgca_agent_cli.py --durable --db ./agent.sqlite submit sort-job '{"source":{"kind":"object","id":"inventory"},"intent":"sort and deduplicate lines","ops":[{"op":"sort_unique"}]}' --steps 12 --deadline-s 600
python3 src/sgca_agent_cli.py --durable --db ./agent.sqlite run --ticks 500 --interval .2 --seconds 100
```

The worker keeps making autonomous ticks (including waiting for dependencies and new owner submissions) while its **explicitly bounded** run is active. It does not require new human input for each phase. In another terminal, owner controls the same DB using status, pause, resume, steer and cancel with the current epoch:

```sh
python3 src/sgca_agent_cli.py --durable --db ./agent.sqlite status sort-job
python3 src/sgca_agent_cli.py --durable --db ./agent.sqlite pause sort-job --epoch 1
python3 src/sgca_agent_cli.py --durable --db ./agent.sqlite steer sort-job --epoch 2 '{"source":{"kind":"object","id":"inventory"},"intent":"hash canonical inventory","ops":[{"op":"hash"}]}'
python3 src/sgca_agent_cli.py --durable --db ./agent.sqlite resume sort-job --epoch 3
```

A completed/cancelled/failed goal is terminal; the pause/steer example applies while a goal is pending or in flight, not after completion. Every successful control increments epoch, old owner epochs rejected. Submit a new goal with a new ID to request new work. Status returns the committed artifact only after verification; events shows claim, replan, commit and control audit events. A run terminates after its tick/time cap (max1000 ticks/max3600 seconds). Restart with the same DB to resume existing work; no service is installed or started in background on user machines. An operator may choose a trusted local supervisor in later deployment, but this prototype does not configure or claim continuous uptime itself.

Typed tools: `sort_unique` (array of strings), `word_counts` (ASCII word tokens in text), `group_sum` (records and explicit group/value keys, exact integer/decimal string), `extract` (array of records and up to4 nested keys), `hash` (SHA-256 of canonical JSON). Up to4 compositional operations, source can be named JSON object or a completed goal artifact (`{"kind":"goal","id":"other-job"}`). Missing input/dependency causes bounded waiting without consuming steps; dependency terminal failure or cycle rejects. No implicit permission or new tool from natural-language intent: existing seed Counts feature/ranking memory supplies advisory ranked skill hints, explicit typed goal authorizes permitted operation. Existing Rattle-aligned integer guard is supplemental budget check, not proof of OS sandbox. No online weight training or open-ended autonomous goal creation.

## Durable safety and verification
SQLite WAL, FULL sync, atomic transaction ID, request hash, immutable source version/digest snapshot, epoch+opaque per-claim lease and source verification, per-goal ≤16 steps and ≤3600s deadline. Claims consume steps even when worker crashes; no free retries. Exact independent pure reference rechecks candidate before final transaction, and artifact insert is atomic with terminal state. Float64 candidate for group sums is tentative, always exact-verified; mismatches replan using exact Decimal (independent verifier scaled integers). Stale completion after pause/steer/cancel/expired lease cannot publish; pure already-running computation may finish locally but has no external effects and is rejected. Source changed before commit causes replan, not stale output. Owner-supplied DB and trusted workers are not a security boundary against a malicious process with filesystem write access. Wall-clock rollback fails closed; trusted clock required; no claim of crash recovery under arbitrary storage corruption or power-loss hardware faults. Input JSON, structural and queue caps, no dynamic eval. No proof of Python, SQLite, OS, scheduler, or hardware.

## Actual local tests and bounded proof source
Run `python3 experiments/test_durable.py` then `python3 experiments/commit_oracle.py` (single CPU if desired). 14/14 runtime groups pass, including existing CLI entrypoint, two concurrent processes (exact 3 claims/1 committed artifact), real child crash after claim and fresh recovery, real child timeout killed by test harness and recovered, owner controls stale epoch/lease/duplicate denial, forged worker verification independently rejected, source version change replan, step/deadline/backwards-clock guards, dependency autonomous completion and cycle denial, fail-closed typed input/tool policy, and actual same-process continuous worker while owner pause/put/steer/resume from separate CLI commands. That worker returned after its 4s bound after verified completion without any further human instruction, epoch4, 3 charged steps. See exact receipt.

Matched synthetic typed task benchmark (not the existing peer 100-task benchmark): same first plan/tool/verification, 12 valid +1 malformed task each. Single-shot 8/12 valid, durable12/12 valid; both reject malformed. Four deliberate numerical boundary cases fail exact float verification, durable replans exact and passes, single-shot safely stops. 39 vs51 charged steps including malformed task. No wrong result published. This measures replan recovery inside explicit typed operation family, not general open-ended reasoning.

`artifact_commit_ok` is actual Python numeric projection in the final transaction. Finite independent exhaustive oracle: 248,832 states over stated epochs/times and flag domains, 56 admitted/248,776 denied; 3 extra malformed rejected. Dropping epoch check gives168 counterexamples, dropping source flag gives112. Rattle source contract and corresponding false mutants under `rattle/` are only staged; no Rattle compiler available in this cloud run, no theorem/MIR/native verdict asserted. Numeric flags and transaction/OS semantics remain separate proof obligations. Original peer Rattle four-atom proof is not reused as an OS/always-on proof. Prior staged runtime receipts preserved before numeric helper and before runner/cycle extension.

No paid compute, user data, live hosting, new background daemon, or changes to original main/legacy web routes. This branch is a starting point for a constrained, observable, steerable always-on system; later work would need verified richer tools and real task performance, explicit external-action authorizations, durable external idempotency protocols and OS isolation.
