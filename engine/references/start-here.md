# Start here — 1.0 RC65 (evaluation only)

## 1. Check before installing

Obtain the ZIP and its independently trusted SHA-256 digest from the owner. Compare before extracting to a fresh directory. Windows PowerShell: `Get-FileHash -Algorithm SHA256 .\SumAI-Agent-v1.0-rc75.zip`. Linux: `sha256sum SumAI-Agent-v1.0-rc75.zip`. macOS: `shasum -a 256 SumAI-Agent-v1.0-rc75.zip`. An unsigned checksum alone does not authenticate a publisher. Review code and permissions before running. Do not execute an untrusted package just to test integrity.

Requires Node.js 22 or later, no npm runtime dependencies. In the extracted, stable, trusted directory:

```text
node --version
node scripts/integrity.mjs
node scripts/doctor.mjs
node scripts/test-all.mjs
```

The doctor and integrity checks make no external calls. The tests use fixtures and loopback listeners, not live AI providers. Do not share API keys or put them in configuration files or chat. No model installation, download, account creation or publication is automatic.

## 2. First local acceptance

Only after verifying that Ollama is installed and the chosen model executes locally, replace `YOUR_LOCAL_MODEL` with its installed model ID. These commands plan without connecting. PowerShell:

```powershell
$request = '{"provider":"ollama","model":"YOUR_LOCAL_MODEL"}'
$request | node scripts/acceptance.mjs --plan
```

Bash/zsh:

```sh
printf '%s\n' '{"provider":"ollama","model":"YOUR_LOCAL_MODEL"}' | node scripts/acceptance.mjs --plan
```

After explicitly approving that one local request, replace `--plan` with `--execute`. Do not confuse planned status with an actual pass. Exit code 0 is a plan or pass, 2 is an attempted smoke failure, 1 is a CLI/configuration error. Inspect `execution` and `status` in the JSON. A successful response only verifies a fixed arithmetic smoke task, not general model quality.

## 3. Cloud providers and agents

Follow `live-acceptance.md` and `setup.md` for buyer-managed credentials, independently verified model IDs/rates, explicit consent and estimated budget. No automatic live validation or retry. Run approved smoke tests for each advertised provider, then compare two approved models. Validate actual installation and invocation in Claude Code, Codex and Cursor, including network approvals and stdin. No Agensi integration or marketplace acceptance is claimed. Check the current marketplace terms before submission.

## 4. Report problems

Record OS, Node version, actual provider/model, non-sensitive error category and whether the run used a fixture or live endpoint. Do not include private prompts, raw secrets, account tokens or private workspace data. Report any discrepancies in provider charges separately; estimates are not a hard cap.

See `release-checklist.md` for unresolved publication gates and `license-decision.md` for owner decisions. RC54 is not a commercial release.

## 5. Portable offline preflight (RC11)

After independently verifying the ZIP digest and trusting the extracted code, run:

```text
node scripts/preflight.mjs
```

The command verifies the extracted inventory, supported Node runtime, a local-only *plan* using a fixture model name, and the packaged offline/loopback regression suite. It fails if any regression is skipped, cancelled, marked todo or fails, or if the exact release test count (1017) is not met. It emits a compact unsigned JSON report, omitting raw test logs and API keys. It does not install a model, access provider APIs or establish agent-host/marketplace acceptance. Save the output **outside** the package directory so the inventory remains unchanged. On Windows, for example, `node scripts/preflight.mjs | Set-Content -Encoding utf8 ../sumai-preflight.json`; inspect `$LASTEXITCODE` and the JSON status. Use a separate report for each OS and runtime; do not present a report from one platform as evidence for another.

All JSON-based operational CLIs reject duplicate object names (including escape-equivalent names), rather than silently accepting the final occurrence. Provider JSON envelopes and advisory verdicts also reject duplicate names. The optional bare JSON candidate check also rejects duplicate object names (RC21); it is not a schema validator.

## 6. Release evidence (RC25)

Run the full preflight and `node --expose-gc scripts/memory-gate.mjs` on each required platform only at feature freeze. Save both JSON reports outside the extracted package. To validate the consistency of two reports, send one JSON object with keys `preflight` and `memory` containing their parsed JSON objects to `node scripts/evidence-pair.mjs` via stdin. The checker verifies their shared manifest digest against the current extracted package, release version, platform/architecture/runtime, exact regression count and recomputed retention metrics. This is a single-environment consistency check of unsigned reports, not authentication or proof of execution. The CI matrix must still be verified independently. Real APIs and actual agent invocation remain separate gates.

### Full offline matrix evidence

At final freeze, collect nine pairs of preflight and memory reports for Windows, Linux and macOS on exactly Node.js 22.24.0, 24.24.0 and 26.15.0 (the pinned compatibility baseline, not an assertion of current latest releases). Each pair is an object with `preflight` and `memory` fields containing the parsed JSON reports. Save the array of nine pairs outside the package, then pipe the JSON to `node scripts/evidence-matrix.mjs` (PowerShell: `Get-Content -Raw ../matrix.json | node scripts/evidence-matrix.mjs`). This rejects duplicate, absent, stale or inconsistent evidence and recomputes the totals. It does not run tests, authenticate unsigned evidence, verify agent execution or approve commercial distribution. Consult the corresponding CI run and job logs independently.

### Collect downloaded CI evidence (RC50)

Instead of manually merging JSON, organize the downloaded report artifacts in a separate trusted directory, with exactly nine subdirectories named `<platform>-<node>` (for example `win32-22.24.0`, `linux-24.24.0`, `darwin-26.15.0`). Use the three exact platforms and three pinned runtimes listed above. Each folder must contain exactly `preflight.json` and `memory.json`, from the two required commands above. Run `node scripts/evidence-collect.mjs ../reports`. This is read-only: it rejects missing/extra entries, links at inspected entries, wrong folder labels, malformed or oversized (over 100,000 bytes) reports, stale releases and inconsistent evidence. It returns the same validated matrix summary. Use stable trusted directory ancestry and verify CI provenance separately. Fixture-based tests of the collector do not constitute a real matrix run.

### Produce CI reports (RC51)

On an exact pinned matrix runtime, create an external reports parent directory and run `node scripts/evidence-run.mjs ../reports/linux-22.24.0` (substitute the actual platform and exact Node version). The command runs the complete preflight and required fetch-based memory gate with bounded child processes and a restricted environment, validates both reports, then creates a new matching directory with the two JSON files. Existing output directories are refused. Use stable trusted directories. This consumes local CPU/time; do not run before feature freeze unless deliberately validating a candidate. See `ci-final-template.yml` for the private, manually dispatched GitHub Actions workflow; it is not active in this package. Commit exact extracted bytes under `package/` (use `.gitattributes` with `package/** -text` before adding files), review the immutable action pins documented in `ci-action-pins.md`, and verify job logs and the exact release digest. Do not rerun partial attempts with old artifact sets; start a fresh workflow run. No CI dispatch or live provider calls are automatic.

RC52: Both inactive CI templates pin official action releases by full commit SHA; see `ci-action-pins.md`. The final workflow rejects reruns in both jobs to avoid mixed artifact attempts. This is static template validation, not a successful GitHub Actions run.

## 7. Local support diagnostic (RC54)

Run `node scripts/support-report.mjs` after verifying and trusting the extracted package. It reports package identity, runtime/platform and provider configuration statuses without copying raw environment values, model IDs or endpoint URLs. Review before sharing. It does not run tests or make API calls. See `data-and-support.md` for data handling and support boundaries.
