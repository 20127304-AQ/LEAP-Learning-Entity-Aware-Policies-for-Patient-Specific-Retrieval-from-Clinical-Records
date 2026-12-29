# Named checks — LEAP Portable UIT Package

| Command | What it verifies | Needs |
|---|---|---|
| `leap check metrics-example` | 3 gold units, hits at ranks 2 and 4 → Recall@5 = 2/3, Complete@5 = 0, RR = 0.5 | CPU |
| `leap check date-parsing` | Date parsing edge cases (both boundary-rule sets) | CPU |
| `leap check replay` | Temporal replay equals direct scoring (synthetic run) | CPU |
| `leap check inactive-mask` | An inactive mask gives ON = OFF | CPU |
| `leap check stale-cache` | A changed cache is detected, never silently reused | CPU |
| `leap check adapter-switching` | Correct adapter accepted; wrong patient / snapshot / teacher / split / tampered weights rejected | CPU |
| `leap check answer-extraction --file F` | Final-answer-line vs full-text branches; MCQ invalid rate on saved outputs | CPU |
| `leap check query-truncation --file Q.jsonl` | Retained question/history/expansion tokens at each cap | MedCPT tokenizer |
| `leap check table3-arm-matching --run R` | Same ordered concepts, slots, weights and depth across the Concept-only and policy arms; search counts | ranking files |
| `leap check teacher-overlap --dataset forge` | Teacher–benchmark overlap (aggregates only) | teacher outputs + questions |
| `leap check vendored` | Vendored frozen modules are byte-identical | CPU |
| `leap check all-synthetic` / `leap synthetic smoke` | Synthetic end-to-end run of Tables 1–3, statistics and every check above | CPU |
| `leap doctor [--synthetic-test]` | Sanitized diagnostics: GPU name/free memory, CUDA/driver, Python/uv, disk/quota, paths, Slurm context | any |
