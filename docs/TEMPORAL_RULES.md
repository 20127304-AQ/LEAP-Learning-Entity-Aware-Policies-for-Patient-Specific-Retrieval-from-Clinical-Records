# Temporal rules — LEAP Portable UIT Package

## Scoring contract (`--temporal off|on|both`)
- **OFF** uses factor 1.0. **ON** uses factor 1.5, a fixed value (`config validate` refuses any other).
- The factor multiplies the nonnegative component scores of the **eligible chunks matched by the question's time window**. It is applied once, before per-channel sorting and fusion; unmatched chunks are unchanged.
- Channel scores are made nonnegative first: a vector with negative values is shifted by its minimum.
- Hybrid = 0.5·minmax(BM25) + 0.5·minmax(MedCPT). A constant component contributes 0.
- Ties are broken by store row, i.e. (visit/note order, chunk index).
- Fusion is weighted RRF with k = 60. The question channel has weight 1; entity channels share a total weight of 1.
- If no entity search is usable, the question channel is used alone and the fallback is logged.
- Information cutoffs are enforced in both states.
- `retrieve` stores the complete pre-boost per-channel component scores in `cache/<system>__<retriever>/<qid>.npz`: chunk IDs, store rows, weights, normalization inputs, mask, eligibility and an input hash.
- Both states are ranked **from the stored cache**, so ON is a CPU replay and needs no regeneration and no retraining. Each state gets its own ranking file.
- `--verify-direct` re-scores the question directly and checks that replay equals direct scoring (exact order, scores within 1e-12).

## Time window = current question only
`temporal.question_mask(question, chunk_ids, links, date_format, boundary_rules)` is the only entry point. It accepts only a string. Pseudo-documents, policies, history and reader outputs never reach it. On Chat, only the current turn is parsed. The dataset date format is explicit:
- `forge` uses `dmy` (dd/mm/yyyy).
- `chat` and `ds` use `mdy` (MIMIC, US mm/dd/yyyy, shifted dates).

The frozen executor hard-coded the Forge rule for every dataset; this has been fixed.

## Boundary rules (`temporal.boundary_rules`, open setting)
| Operator | `explicit_v1` (default) | `legacy_preflight` |
|---|---|---|
| before / prior to / preceding D | document date < start(D) | strictly before |
| after / following / post D | document date > end(D) | strictly after |
| since / from / starting / as of D | document date ≥ start(D) | after (exclusive); a lone "from D" = same day |
| until / till / through / up to / by D | document date ≤ end(D) | strictly before |
| between D1 and D2, from D1 to D2 | start(D1) ≤ date ≤ end(D2) | inclusive |
| bare D (day) | frozen dataset rule: Forge = same day, otherwise nearest within 3 days; MIMIC = first note on/after D within 60 days, otherwise nearest within 365 days | same |
| bare month / year | whole period | vendored resolver |

Precision rules:
- start/end of a date are its day, its month (1st to last day) or its year (1 Jan to 31 Dec).
- Document dates are compared at day level.
- A document without a date never matches, so its scores are unchanged.
- Ambiguous slash dates are read in the dataset order. If that reading is invalid but the swapped one is valid, the date is swapped and flagged `slash_swapped`.

**Extraction under `explicit_v1`.** The operator is kept for month and year dates. "between/from X and/to Y" is kept as one term. A bare year counts only after a temporal preposition and never before a dose unit, so "2000 mg" is not a year. A weak operator ("by", "through") counts only when it directly precedes the date. Non-date terms (ordinals, relative windows) still use the vendored resolver.

Test suite: `leap check date-parsing` runs 22 synthetic cases. `explicit_v1` passes 22/22; `legacy_preflight` passes 13/22, which documents the difference.
