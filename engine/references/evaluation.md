# Labeled model and selection evaluation (RC7)

The evaluator accepts saved race reports, never contacts a provider, and recomputes correctness against explicitly supplied references. It does not change runtime selection or use the judge's opinion as ground truth.

## Offline example

From the package root, on Linux/macOS:

```sh
node scripts/evaluate.mjs < references/evaluation-fixture.json
```

PowerShell:

```powershell
Get-Content -Raw references/evaluation-fixture.json | node scripts/evaluate.mjs
```

All fixture responses are deliberately synthetic, not responses from the named providers. Eight hand-authored reference tasks exercise correct, incorrect, truncated, failed and missing results. Do not use the resulting scores as a provider benchmark.

## Input

A UTF-8 JSON object with exactly `cases`, `targets` and `runs`:

- `cases`: 1–200 unique case IDs, each with `id`, `prompt` and `reference`. `reference` is either `{"kind":"exact-text","accepted":["queue","Queue"]}` (case sensitive after trimming outer whitespace), or `{"kind":"number","expected":4,"absoluteTolerance":0}`. Tolerance is optional and defaults to zero. Unsafe integer references are rejected; JSON decimal parsing has finite precision. Numeric answers must consist only of a bounded numeric literal. JSON and code syntax alone are not correctness references.
- `targets`: 1–6 unique `{id,provider,model}` entries; fix these before collecting results. One identity per configured provider/model. A custom model identity is not proof of its actual endpoint or backend.
- `runs`: zero or one `{caseId,report}` per declared case; use the actual JSON report from `race.mjs`. Result identity must match the declared target. Missing runs and missing target rows are recorded rather than dropped. Invalid IDs, duplicated entries, invalid selections and mismatched models are rejected. Maximum input is 16 MB. The supplied prompt/case association is not authenticated by the report; record collection provenance yourself.

Output contains per-case outcomes, correct/incorrect/incomplete/error/notCalled/missing counts, accuracy across all cases, accuracy among complete responses (null if none), and provisional selection accuracy across all cases. No prompt or candidate text is emitted. The utility recognizes completion by provider protocol and ignores prior candidate check-pass fields. Neither the evaluator nor the fixture proves general correctness, semantic equivalence, functional code correctness or actual model quality.

## Live acceptance protocol (not executed)

1. Freeze a separately reviewed labeled test set and target identities before testing. Use held-out tasks covering the intended product workload; the eight-case fixture is not sufficient. Fix model IDs, settings, prompt text and sample collection policy. For repeat trials, give each planned trial a distinct case ID.
2. For every planned race, obtain explicit buyer approval for provider/model IDs, exact prompt, token/request limits and estimated charges. Use `--plan` first; no silent fallback or retries. Do not provide the reference labels to the models. Save reports locally only with approval. For accuracy comparisons, use parallel mode without passing the reference as a runtime check; fallback may deliberately leave targets uncalled.
3. Combine reports with the previously frozen reference set using case IDs. Run the offline evaluator. Include all cases, including timeouts and missing reports. Report sample size, dates, model IDs, all-case and complete-only rates, and selection accuracy separately. Compare only identical task sets and comparable settings. No accuracy-improvement claim without sufficient independent evidence.
4. Independently review any ambiguous labels, provider/API behavior, privacy, charges and platform invocation; retain evidence without credentials or private prompts. Open-ended questions, code execution, judge quality and statistical significance require additional evaluation methods. Do not publish until the release gates are reviewed.


## RC91 — quality audit and incorrect agreement

Use the same saved, explicitly labeled evaluation dataset, wrapped in an object with `task` (general, code, math, writing, analysis), `evaluation` and optional integer `minSamples` (10–200, default 10), then run `node scripts/quality-audit.mjs` with the JSON on stdin. No network calls, new inference, automatic routing changes or persistence. The RC89 accuracy-profile validator also applies: repeated normalized prompts cannot inflate sample counts and custom provider identities are excluded. The output can be used to review an `accuracyProfile` before deliberately using accuracy-cost routing.

Only protocol-complete, nonblank results participate. For each supplied reference the audit compares whole trimmed responses, groups exact matches by target IDs (never response text or digest), and labels each group correct or incorrect against the supplied reference. A wrong shared group has at least two mismatches; a wrong majority is strictly more than half of complete responses; wrong unanimity requires all complete responses to share one wrong text. Report partial coverage separately from full-coverage wrong unanimity. All-complete-wrong is tracked even when responses differ. Numeric equivalents with different literal spellings are not considered exact agreement. No semantic equivalence or truth claim.

Aggregate rates use cases with at least two complete responses as their denominator, and are null when there are none. Model accuracy still uses all declared cases (missing, incomplete, errored and uncalled results count against it). Completion, observed accuracy and sample eligibility are separate fields. The 95% Wilson interval is a descriptive calculation over observed all-case correctness; statistical inference would require representative independent sampling, which this tool cannot establish. It is not a calibrated confidence score or universal reliability claim. `accuracyProfile` is the existing RC89 schema; it does not contain raw answers or authenticated provenance. Independently verify labels and consider the intended workload, dates, model versions, costs and collection bias before using it.

## RC92 — difficulty-specific evidence

Run `node scripts/accuracy-profile.mjs --difficulty` with a JSON object containing exactly
`task` and `evaluations`. The latter is a mapping from one or more of `simple`, `standard`,
and `complex` to complete ordinary labeled evaluation inputs. Use the same target identities
and comparable independently labeled tasks wherever possible. The command reuses the existing
strict evaluator, checks normalized prompt duplication within and across buckets, and returns
`{task, difficultyProfiles, scope, disclaimer}` with only aggregate counts, not sample texts.
A supplied label is not a verified measure of difficulty. Keep the selected bucket separate when
using the new routing policy described in setup.md; never fill missing samples with model votes or
synthetic test results. Wilson intervals describe uncertainty in the supplied scores, not
guaranteed real-world accuracy.

## RC94 — dated evidence timeline

Build a fresh aggregate timeline from an archive of independently labeled evaluations:

```sh
node scripts/accuracy-profile.mjs --timeline < labeled-batches.json
```

Input includes exactly `task` and `batches` (1–24). Each batch has `difficulty`
(`simple|standard|complex`), `evaluatedOn` (UTC calendar date YYYY-MM-DD, actual
evaluation date), and `evaluation` in the existing labeled input format (1–200 cases).
Use at most one consolidated batch per difficulty and date. Use the same configured
model identities and comparable task populations. Dates and labels are operator-supplied.
The builder validates each dataset, rejects duplicates of normalized prompts across
the entire archive, and emits a deterministic `{schemaVersion:1,task,batches:[{difficulty,evaluatedOn,profile}]}`.
Only aggregate counts are emitted; raw prompts, references, answers and hashes
remain in the caller's separately controlled archive. Rebuild after adding newly
labeled batches; the engine does not collect feedback, run a hidden benchmark,
persist raw samples or update itself. Respect the existing input-size limits.

Aggregate timelines supplied directly to the planner cannot be authenticated, and
the consumer cannot prove that their cases are disjoint or representative. Renamed,
retired or changed model identities require an updated explicit timeline. Never
invent evaluation dates or treat user satisfaction, model votes or synthetic
fixtures as independently labeled correctness. Use later measurements to revisit
model choice, not to claim general truth or provider improvement.
