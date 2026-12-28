# RC9 single-provider acceptance procedure

The smoke tool is intentionally narrow: one approved model, one request, one fixed arithmetic prompt, expected result 42, no retries, no arbitrary user data, no judge. Default mode is offline planning. A plan is not a successful live test. A smoke PASS is not an accuracy benchmark, proof of billing accuracy, or acceptance by an agent host.

Prerequisites: Node.js 22 or newer, a user-approved installed Ollama model or a configured cloud provider account, and explicit permission for each actual request. Never paste credentials into the JSON. Set credentials in the buyer's own environment. Cloud requests require user-supplied current rates and an estimated budget; estimates are not guaranteed invoice caps. Do not automatically discover, download or install models.

## PowerShell (local example)

Replace YOUR_INSTALLED_MODEL with the exact installed model ID. First run only the plan:

```powershell
$request = '{"provider":"ollama","model":"YOUR_INSTALLED_MODEL"}'
$request | node scripts/acceptance.mjs --plan
```

After confirming the model is local and obtaining explicit execution approval:

```powershell
$request | node scripts/acceptance.mjs --execute
$LASTEXITCODE
```

## Linux/macOS shell

```sh
printf '%s\n' '{"provider":"ollama","model":"YOUR_INSTALLED_MODEL"}' | node scripts/acceptance.mjs --plan
```

Use `--execute` only after approval. For cloud providers, use the same JSON fields plus `allowCloud: true`, `rate` containing numeric `inputUsdPerMillion` and `outputUsdPerMillion`, and numeric `estimatedBudgetUsd`. Select a real model ID and pricing yourself; do not reuse illustrative prices. Optional `maxTokens` (default 64) and `timeoutMs` (default 30000) obey the race engine limits. Only the configured provider receives the fixed prompt. A reasoning model may require a larger output allowance; this does not authorize another call. The tool uses the usual provider adapter and returns metadata, not raw responses. Exit 0 = plan or passed smoke (distinguish by JSON status), 1 = invalid configuration or CLI error, 2 = failed smoke.

## Evidence to collect

Save the JSON output outside the package directory. For each provider record the date, model, runtime, status, completion, usage, estimated cost and separately checked billing, if applicable. No real provider tests have been run in this release. A plan, simulated response or loopback fixture is not live evidence. Do not put secrets or private prompts in evidence files. For Claude Code, Codex, Cursor, and Agensi separately document actual installation, permission prompts, invocation and observed behavior. Do not infer agent compatibility from an OS-only test.

## OS regression CI template

`ci-matrix-template.yml` is an example to install in a separate authorized repository at `.github/workflows/sumai-regression.yml`, with the extracted release committed under `package/` (the same layout as `ci-final-template.yml`); it watches `package/**` and runs `node package/scripts/test-all.mjs`. It is not active CI, has not been run on Windows or macOS, and does not perform live API calls. The workflow deliberately omits package-inventory validation in a Git checkout (which includes extra files); perform manifest verification on an extracted release ZIP instead. Before enabling CI, review action pins and permissions in the target repository. The example regression matrix uses Node 22, 24 and 26 major versions and the portable test runner, no npm installation or secrets. It is not the exact-version final acceptance matrix; use the pinned runtimes, preflight and memory reports described in `start-here.md` for final acceptance.

## RC16 batch acceptance (one selected model per provider)

Use `node scripts/acceptance-batch.mjs --plan` with JSON on stdin. Example local-only request (replace the fixture model ID with your confirmed installed local model):

```json
{"targets":[{"provider":"ollama","model":"YOUR_INSTALLED_MODEL"}],"allowCloud":false,"maxCalls":1,"maxCloudCalls":0,"estimatedBudgetUsd":0}
```

For a mixed batch, supply the single-provider input objects described above, one per distinct provider (maximum seven). Explicitly approve cloud usage both in the batch and each cloud target, and provide a total `estimatedBudgetUsd` alongside the individual rate and budget fields. `maxCalls` and `maxCloudCalls` are mandatory. Every selected target is validated before any dispatch. The aggregate compares canonical decimal representations of the single-target numeric estimates; those underlying estimates still use approximate token assumptions and floating-point calculations. It is not an invoice cap. The default is planning, with no network. Only use `--execute` after approval for all selected providers/models, the fixed prompt, token and call limits, rates and costs. Calls execute sequentially, exactly once per selected provider under ordinary operation; a regular provider failure does not trigger a retry or add a target. An unexpected thrown failure stops further calls and marks remaining targets not run. A local service's upstream behavior is not verified by SumAI. Exit 0 = planned or all selected smoke tests passed, 1 = invalid configuration/CLI error, 2 = at least one failed/unknown/unattempted result. Save reports outside the package. A passing injected fixture test is not live evidence.

## RC87 controlled beta acceptance procedure (not executed)

This is the procedure for the next step, controlled real-user beta acceptance. Nothing in it has been run. Every live step needs the owner's separate written approval, naming the providers, models, call limits and a budget in US dollars. A plan, fixture, loopback or CI result is not live evidence, and no step here publishes, charges, or creates a stable release.

### 1. Owner approval record (before any request)

Write and keep, outside the package, one record per session: date, approver, providers and exact model IDs, maximum calls per provider, maximum total estimated cost, whether the judge is included, the privacy mode, and the data the prompts may contain (fixed fixture prompts only, unless the owner approves otherwise). Stop if any field is missing.

### 2. Privacy and pricing inputs

- Choose `privacy.mode`. For `allowlist`, list only approved providers. An attestation entry (`noTraining`, `zeroDataRetention`, `retentionDays`, `source`, `checkedAt`) must come from a document the operator actually checked: a contract, data processing agreement, account setting or provider documentation. SumAI does not verify these claims; it only refuses missing, stale or insufficient ones.
- Build a pricing catalog from current provider price pages or contracts, with `retrievedAt` and `source`. Do not reuse fixture prices. Use `onStale: "refuse"` for acceptance. An unknown token category yields an unknown cost, not zero.
- Run every request first with `--plan` and confirm that the plan shows the expected targets, privacy decisions, catalog version and planned estimate.

### 3. Single-provider and batch smoke

Use the RC9 and RC16 procedures above (fixed prompt, expected 42, no retries). Record status, completion, usage categories and estimated cost per provider.

### 4. Multi-provider race, fallback and judge

With approval, run one parallel race and one fallback race over the approved targets, each with `privacy` and `pricing` set and a small `maxTokens`. If the judge is approved, use the same privacy policy (the combined flow refuses a mismatch) and a rubric of at most eight criteria. Record `selectionStatus`, per-target status, `budget.observedEstimatedUsd`, `budget.observedByTarget`, and the rubric's `preferenceConsistency`.

### 5. Invoice reconciliation

After the provider's billing data is available, compare its charges with the recorded estimates per provider and per token category. Record the difference. Estimates are never treated as invoices; a mismatch is a finding, not a test failure to hide.

### 6. Agent host acceptance

For each host (Claude Code, Codex, Cursor, and Agensi only where the owner has access), document separately: installation from the release package, permission prompts shown, one planned invocation, one approved invocation, and the observed result. Do not infer one host's behaviour from another or from an OS-only test. Do not describe Agensi capabilities that were not observed.

### 7. Trace and evidence

Export traces only with `optIn: true`, keep the default digest-only response text, and write them outside the package (`writeTrace` refuses to overwrite). Review each trace for private material before sharing. Collect the session record, plans, reports, traces and reconciliation notes in one dated folder.

### 8. Stop conditions

Stop and report to the owner on any of these: a privacy refusal not explained by the policy, a stale or missing price for an approved target, an observed estimate above the approved budget, an unexpected provider or model in a report, credential text in any output, or any request not covered by the approval record.
