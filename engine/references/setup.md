# Setup (1.0-rc75)

Node.js 22 or newer; no dependency install or hosted SumAI server. Buyer supplies local models or their own provider API access. Cloud calls may cost money even if timed out; output-token bounds are not monetary caps. Only the selected providers receive the approved prompt. No automatic retries, telemetry, file upload, caching or persistence. The host agent may independently retain conversation/output according to its own policies.

| Provider ID | Model environment variable | Key environment variable |
|---|---|---|
| openai | SUMAI_OPENAI_MODEL | OPENAI_API_KEY |
| anthropic | SUMAI_ANTHROPIC_MODEL | ANTHROPIC_API_KEY |
| gemini | SUMAI_GEMINI_MODEL | GEMINI_API_KEY |
| deepseek | SUMAI_DEEPSEEK_MODEL | DEEPSEEK_API_KEY |
| groq | SUMAI_GROQ_MODEL | GROQ_API_KEY |
| ollama | SUMAI_OLLAMA_MODEL | none |
| custom | SUMAI_CUSTOM_MODEL | SUMAI_CUSTOM_API_KEY |

Choose model identifiers currently enabled for your own account and compatible with the provider's text API. OpenAI uses Chat Completions; Anthropic uses Messages; Gemini uses generateContent; DeepSeek/Groq use Chat Completions-compatible endpoints. Ollama uses its loopback chat endpoint on port 11434. No request-level endpoint override or OpenRouter dependency. Optional custom provider configuration is described in 0.8 below. Model-specific parameters, availability and regional policies can vary. Never put real keys in a shared file or in the skill ZIP. Configure keys securely in your runtime environment outside the agent conversation.

PowerShell example (requires Ollama running locally and an already installed local model named llama3; substitute your own local model ID):

```powershell
$env:SUMAI_OLLAMA_MODEL = 'llama3'
@{prompt='Explain a mutex';providers=@('ollama');maxTokens=256;timeoutMs=30000;allowCloud=$false} | ConvertTo-Json -Compress | node scripts/race.mjs
```

To compare with an already configured OpenAI account, set SUMAI_OPENAI_MODEL to an available compatible model, configure OPENAI_API_KEY securely, and use providers @('ollama','openai') with allowCloud=$true only after approval. In parallel mode every selected target is called once concurrently; fallback mode attempts each at most once, in the specified order. Use the `targets` interface below to select multiple distinct models per provider. Pricing is optional and must be supplied by the buyer; no prices are hardcoded. Exit codes: 0 at least one successful response; 1 invalid input/configuration; 2 all calls failed. Check JSON status for partial results. Run `node --test tests/race.test.mjs tests/routing.test.mjs tests/review.test.mjs` for offline tests. These tests use mock responses, not live provider credentials.

This is a preview: live integration tests and actual host/marketplace compatibility checks are required before paid release. No Agensi MCP tools are required or integrated at this stage.

## Execution modes and cost preflight

- `mode`: `parallel` (default) or `fallback`. Fallback stops at the first response with a recognized completion reason. Errors, truncated responses, failed requested checks and unknown finish reasons advance to the next explicitly approved target. It is not a quality-based automatic router. All selected providers must be configured and approved before any call; uncalled providers appear as `not_called`.
- `maxCloudCalls`: integer 0–6. Defaults to the number of selected cloud targets. A smaller limit than the full plan is rejected before network activity, even in fallback mode.
- `rates`: optional mapping of selected cloud target IDs (legacy provider IDs when using `providers`) to `inputUsdPerMillion` and `outputUsdPerMillion` (nonnegative USD amounts). Prices must correspond to the selected model.
- `estimatedBudgetUsd`: optional nonnegative estimated request budget, up to 1000 USD. When supplied, missing rates or a planned estimate over the threshold reject the request before network activity.

Example JSON (illustrative rates only, **not actual model pricing**):

```json
{"prompt":"Explain a mutex.","providers":["ollama","openai"],"allowCloud":true,"mode":"fallback","maxCloudCalls":1,"maxTokens":256,"timeoutMs":30000,"estimatedBudgetUsd":0.01,"rates":{"openai":{"inputUsdPerMillion":1,"outputUsdPerMillion":3}}}
```

The plan assumes UTF-8 prompt bytes plus 128 input tokens and the requested output token limit, and estimates the cost of every selected cloud target, even those that may not be called. The token assumption is heuristic, not a guaranteed bound. Returned usage and supplied rates produce a separate observed estimate where all attempted cloud requests report usable usage. Unknown pricing, missing usage or failed calls yield null rather than an invented zero. Cached tokens, reasoning tokens, provider-specific charges, taxes and other billing rules may change the actual bill. Local inference has no API fee in this estimate, but consumes computing resources. Configure real spending controls at the provider when available.

Candidate diagnostics provide exact text matches (after trimming), bounded Unicode token-set Jaccard overlap, completion status, length, latency and optional checks. They do not measure correctness. The host agent performs the evidence-based qualitative review described in SKILL.md.

## Changes in 0.2

Ordered fallback, maximum cloud-call preflight, user-supplied pricing estimates, estimated budget preflight, and structural candidate diagnostics. 23 offline tests cover original and added behavior. No provider API keys or live calls are included.

## Changes in 0.3

34 offline tests (23 existing, 11 added). Legacy `providers` input continues to work. A request can instead specify up to six distinct provider/model targets, with unique IDs. Do not combine `providers` and `targets`. Explicit target models override the legacy environment model variables; provider keys remain environment-only. Each cloud target counts separately toward the call limit. Rates must be keyed by target ID, not provider name. No request-level endpoint overrides are accepted.

```json
{"prompt":"Return only the number 6 times 7.","targets":[{"id":"local-a","provider":"ollama","model":"llama3"},{"id":"local-b","provider":"ollama","model":"qwen2.5"}],"allowCloud":false,"maxCloudCalls":0,"check":{"kind":"number","expected":42}}
```

The model IDs are examples, not claims that they are installed. Select models actually installed and approved by the user. Parallel and fallback behavior is unchanged unless a check is supplied. Optional checks require a complete passing candidate before provisional selection; fallback continues after a failed check. Output `verificationStatus` distinguishes no check, passed check, and no complete verified candidate. The existing top-level `status` describes successful text retrieval, not verification success; inspect both fields. `provisionalTargetId` and `provisionalModel` disambiguate models from the same provider.

| Check | What it establishes | Limitations |
|---|---|---|
| `number` | Bare finite number matches an independent reference within absolute tolerance | IEEE-754 floating-point; not a symbolic solver or proof |
| `json` | Bare JSON parses | No schema, content, or safety guarantees |
| `javascript-script-syntax` | Bare JavaScript parses as a script via Node vm.Script | No execution, modules, runtime or functional tests |

No generated code is executed by these checks. Check inputs over 100,000 characters fail the check. Jaccard overlap compares normalized token sets on a bounded prefix, ignoring order, negation, and frequency; it is not semantic similarity or a truth metric. Review meaning independently in the host agent. No live API, real Ollama model, actual host integration, or Agensi marketplace acceptance was tested in this revision.


## Changes in 0.4

48 offline tests (34 retained, 14 added). No live API requests in the suite. Routing reorders the full already-approved target set; it never discovers or silently adds providers. All planned cloud targets must pass consent, key, call-limit and estimated-budget checks, even if fallback will not call every target.

| Policy | Behavior |
|---|---|
| given-order | Preserve input order (default) |
| local-first | Move Ollama targets before cloud targets |
| lowest-estimate | Sort by unrounded planned API cost, unknown costs last; local hardware costs excluded |
| task-fit | Move targets with buyer-declared capability for selected task first |

Ties preserve input order. Allowed task labels: `general`, `code`, `math`, `writing`, `analysis`. Example (model IDs and capabilities are illustrative):

```json
{"prompt":"Explain a mutex","targets":[{"id":"a","provider":"ollama","model":"llama3"},{"id":"b","provider":"ollama","model":"qwen2.5"}],"allowCloud":false,"mode":"fallback","routing":{"policy":"task-fit","task":"code","capabilities":{"b":["code"]}},"maxConcurrency":1}
```

Run `node scripts/race.mjs --plan` with the same JSON on stdin to obtain a no-network plan. The plan does not disclose configured keys or the prompt; cloud targets still require explicit approval and valid key configuration. Remove `--plan` only after reviewing the plan and getting authorization. `maxConcurrency` is 1–6, defaults to target count, and caps simultaneous parallel requests. It does not change the maximum total number of cloud calls or the per-call timeout. With limited concurrency, total wall time can exceed a single call timeout.

`selectionStatus` reports `provisional_complete` or `no_complete_candidate`. No truncated or unknown-completion response is provisionally selected, even without a deterministic check. The top-level status describes retrieval. CLI exit code 2 also indicates no eligible complete candidate, even if text retrieval succeeded; inspect selection status independently. Exact echoes of any configured API key in candidate text are rejected with `credential_echo`; this is not a general data-loss-prevention mechanism. Candidate text is never executed or automatically sent to another model by this engine. Prompt injection remains a risk in the host agent, which must treat all candidate text as data.

## Host installation (manual, unverified runtime)

Extract the ZIP into a directory named `sumai-agent`. Keep SKILL.md, scripts, references and tests together. For project-local use, copy that directory to the host's skills directory (Codex: `.agents/skills/`; Claude Code: `.claude/skills/`; Cursor: `.cursor/skills/`). Consult the host's current documentation and reload the workspace if required. Node.js 22+ must be available in the host execution environment. Run the offline suite and a local `--plan` before enabling network access. Do not bypass host sandbox or permission prompts. For actual integration, confirm discovery, invoke the skill explicitly, run an approved local model, then test approved cloud models. None of those host runtime steps has yet been verified in a real host session.

Agensi: root SKILL.md and relative supporting files are included. No Agensi tools are required; external provider access is buyer-managed. Do not publish this preview as a paid product until live provider, host, marketplace and licensing checks are complete.

## Changes in 0.5

63 tests: 48 preserved and 15 additional tests, including three real HTTP loopback tests using a test-only transport mapping to an ephemeral localhost server. The production provider endpoint allowlist is unchanged. No live model provider was contacted. Test HTTP uses fabricated credentials only.

- `review.candidates`: randomly ordered text-only candidate records for host review, limited to recognized complete responses satisfying any requested check. `review.identityMap` maps labels to actual models. `review.exactAgreementGroups` lists identical trimmed texts. The complete report still exposes identities; this is a bias-reduction procedure, not secure anonymization. The host agent synthesizes an answer, without extra model requests by this script.
- Errors contain `errorCategory` and optional `retryAfterSeconds`. The hint is limited to 0–604800 seconds; `retryAfterStatus` distinguishes absent, valid and unusable HTTP hints. No default retry. Only a separately approved explicit retry policy may act on a valid hint within the delay and deadline limits; an unusable hint stops retries. Error bodies are not included. A 429 can represent rate limits or exhausted quota; the hint does not distinguish them.
- Exact configured credentials in prompts or target/model IDs are rejected at validation. This is a narrow safeguard; never include any secrets in prompts.
- `scripts/benchmark.mjs` summarizes supplied race reports offline, without writing files. It accepts a JSON array of 1–1000 reports (16 MB input cap). It groups by provider/model, separates skipped calls from attempts and reports nearest-rank p50 and p95 over all attempted latencies (including failed calls). Check counts cover successful text responses on which a check was performed; a pass requires recognized completion. Error calls have no check result. Do not mix heterogeneous prompts, modes or configurations and interpret the results as a model leaderboard. Reports are not authenticated, and duplicate runs cannot be detected. No learned automatic routing is enabled.

PowerShell example, after deliberately saving two approved run reports locally:

```powershell
$reports = @((Get-Content ./run1.json -Raw | ConvertFrom-Json), (Get-Content ./run2.json -Raw | ConvertFrom-Json))
ConvertTo-Json -InputObject $reports -Depth 30 -Compress | node scripts/benchmark.mjs
```

Linux/macOS example using Python to combine two existing reports without contacting a provider:

```sh
python3 -c 'import json,sys; print(json.dumps([json.load(open(p)) for p in sys.argv[1:]]))' run1.json run2.json | node scripts/benchmark.mjs
```

Protect and delete saved run reports as appropriate: they can contain private model output. The summary omits candidate text. Run all tests with `node --test tests/*.test.mjs` in a shell that expands globs, or use the explicit three filenames above. HTTP tests require local loopback sockets.

## Changes in 0.6

78 tests (63 retained, 15 added), including the previous three loopback HTTP tests. No real model API requests. All options below are optional; earlier documented inputs continue to work, except unknown fields now fail closed.

| Option | Validation and behavior |
|---|---|
| `maxTotalCalls` | integer 1–6, defaults to approved target count; reserve all targets |
| `maxTotalOutputTokens` | integer 1–12288; reserve target count times `maxTokens`, even in fallback |
| `circuitBreaker.failureThreshold` | integer 1–6; optional, disabled by default |
| `routing.policy: observed-performance` | sort sufficiently sampled approved targets by completed/attempted descending, then p95 ascending |
| `routing.minSamples` | integer 1–1000, default 5 |
| `routing.history` | 0–6 unique approved provider/model records; exactly the five fields shown below, validated bounded integer counts and latency |

Example using two illustrative local model IDs and invented history solely for demonstrating the schema (replace with real comparable observations before use):

```json
{"prompt":"Explain a mutex","targets":[{"id":"a","provider":"ollama","model":"llama3"},{"id":"b","provider":"ollama","model":"qwen2.5"}],"allowCloud":false,"maxTokens":256,"maxTotalCalls":2,"maxTotalOutputTokens":512,"maxConcurrency":1,"circuitBreaker":{"failureThreshold":2},"routing":{"policy":"observed-performance","minSamples":5,"history":[{"provider":"ollama","model":"llama3","attempted":10,"complete":9,"p95LatencyMs":900},{"provider":"ollama","model":"qwen2.5","attempted":10,"complete":10,"p95LatencyMs":1200}]}}
```

Use `--plan` first. To prepare history from `benchmark.mjs` output, explicitly select only approved targets and copy only `provider`, `model`, `attempted`, `complete`, and `p95LatencyMs` from each model with at least one attempt. Do not mix different workloads, settings or selection biases and interpret the resulting order as model intelligence. No automatic recording, durable reputation, or independent quality prediction is implemented.

The circuit counts provider-level transport/response, timeout and 5xx failures cumulatively per dispatched attempt in one invocation (including intermediate retry failures; successes do not reset the count); 429, 401/403 and credential echo errors open immediately. Other request rejections do not count. An opened circuit prevents later queued requests and further retries for that provider, but requests already dispatched can finish and may be billed. No timer, half-open probe, automatic retry or persisted state. Use concurrency 1 when preventing further queued same-provider calls is important. The plan reports configured limits; actual results report circuit states and `not_called` with `circuit_open`. The prior cloud-call and estimated cost preflight remains in force. Aggregate output reservation controls requested limits only; actual provider usage, reasoning tokens and charges may differ.

All network endpoints remain hardcoded. Unknown top-level and target fields are now rejected; keys may only be supplied through the named environment variables, must be nonempty printable ASCII without whitespace, and are capped at 8192 characters. Exact known key values from unused providers are also checked in prompts, IDs and returned text/finish reason. This is not a comprehensive secret scanner. Run the full suite with Node.js 22+ from the extracted package directory: `node --test` (works without shell glob expansion). No npm dependencies or installation scripts are required. This is a preview, not a paid release; independent security review, live provider/host tests, marketplace acceptance and licensing remain outstanding.

## Changes in 0.7

### Offline configuration doctor

Run `node scripts/doctor.mjs`. It reports whether the Node version is supported and the presence/shape of configured credentials and legacy model IDs, never their values. A configured credential is not a verified credential. Explicit targets may use other approved model IDs. No network calls.

### User-controlled performance snapshots

`node scripts/history.mjs` reads one JSON object from stdin (16 MB maximum). Example structure:

```json
{"targets":[{"provider":"ollama","model":"llama3"}],"report":{"results":[{"provider":"ollama","model":"llama3","status":"ok","finish":"stop","latencyMs":200}]}}
```

These sample metrics are invented for schema illustration. Supply an actual prior report for useful measurements. The output has `snapshot` (schema version 1, latest 1000 reports), `history` (only selected model IDs with actual attempted samples, directly usable as `routing.history`), and `sha256` (digest of canonical JSON, not a signature). To append a later report, include the prior snapshot as `previous`. To recalculate for a new target list, omit `report`. Model/provider IDs, status, latency, recognized completion and limited check results are retained; prompt, answer, usage, arbitrary error details and other free text are discarded. Never use private information in model IDs. Known credentials in model IDs are rejected, but this is not general secret detection. Duplicate observations are not detected. Mix only comparable workloads. No automatic recording or reading files. The CLI `--save-new ./history-001.json` explicitly writes the sanitized snapshot to a new user-approved file; existing paths are rejected, including existing symlinks. Use a trusted directory; writes are not transactional or crash-proof. Snapshot filenames must be portable (no Windows device names, alternate data stream syntax, or control characters); Windows UNC/device paths and drive-relative paths are rejected. Ordinary Unicode names and spaces are supported. This is lexical validation, not filesystem isolation; trusted parent directories remain required. File mode 0600 is requested on POSIX; Windows permissions depend on the directory ACL. The original race report may still contain private text. No network access. The snapshot is not authenticated.

### Explicit incident recovery

Add a `recovery` array to an approved race request. Example (expired timestamp deliberately chosen for illustration):

```json
{"provider":"openai","category":"rate_limit_or_quota","untilMs":0,"allowProbe":true}
```

Soft categories: `rate_limit_or_quota`, `provider_server_error`, `timeout`, `transport_or_response_error`. A future hold blocks every request to that provider (`cooldown_active`). At or after expiry, `allowProbe:false` still blocks it (`probe_not_approved`). Explicit `allowProbe:true` admits at most one already-approved target for that provider, even in parallel mode; remaining targets receive `recovery_probe_limit`. No additional calls, retries, timer, automatic state loading or automatic reopening. `untilMs` is Unix milliseconds, no more than seven days into the future; use the actual incident's time and any provider retry hint, not the example. Hard categories `authentication_or_permission` and `security_rejection` require `untilMs:null, allowProbe:false`; remain blocked with `manual_review_required`. Resolve the underlying issue before manually removing the hold. Plan output includes the evaluated recovery decisions. Race output includes decisions and probe-dispatch flags. A probe is a normal billed request, not a free health check. The existing run-scoped breaker and all budget/consent reservations remain active. Reusing or removing a hold is a user decision; the engine does not persist incidents automatically.

Built-in provider endpoints remain hardcoded. The optional custom endpoint in 0.8 follows a restricted buyer-configured URL policy. Live provider/host/marketplace acceptance checks remain outstanding. No additional npm dependencies.

## Changes in 0.8: optional custom provider and advisory review

### Custom OpenAI-compatible endpoint

A seventh adapter (`custom`) is supported for a user-controlled configuration. It sends standard Chat Completions requests with `max_tokens` and bearer authentication. It supports only the exact canonical URL `https://<trusted-dns-host>/v1/chat/completions` with the default HTTPS port. Host names must be lowercase ASCII DNS names with multiple labels; IP literals, local/reserved suffixes, URL credentials, alternate ports, path overrides, queries, fragments and redirects are rejected. This is deliberately narrower than full OpenAI-compatible API support. A service with a different base path is not supported. Use the real service documentation and independently verify ownership before setting these values. Illustrative configuration (not a real provider recommendation):

```powershell
# Replace with your independently approved real service and model.
$env:SUMAI_CUSTOM_TRUSTED_HOST = 'api.vendor.com'
$env:SUMAI_CUSTOM_ENDPOINT = 'https://api.vendor.com/v1/chat/completions'
$env:SUMAI_CUSTOM_MODEL = 'vendor/model'
# Set SUMAI_CUSTOM_API_KEY securely outside the agent conversation.
node scripts/doctor.mjs
@{prompt='Explain a mutex';providers=@('custom');allowCloud=$true;maxTokens=256;maxCloudCalls=1} | ConvertTo-Json -Compress | node scripts/race.mjs --plan
```

Review the configuration and the plan before removing `--plan` to execute. The plan does not display the endpoint or key: approve the actual endpoint separately. `custom` is always considered cloud. Use a distinct credential rather than reusing any configured built-in provider key. No endpoint supplied by JSON or candidate data is accepted. The custom transport pins one validated public IPv4 resolution per request, rejects mixed private/public results, and retains TLS hostname verification. This is not a network sandbox or a guarantee against all SSRF risks. IPv6-only endpoints are not supported. The buyer is responsible for host trust, DNS/TLS, runtime integrity, network policy and provider retention. No model-supplied endpoint discovery. Existing provider count limit remains six targets per run, from seven available adapters. Custom results are deliberately rejected by offline history/benchmark aggregation (remove them only in a deliberately prepared separate report for built-in providers); endpoint identity is not yet persisted. No requirement to use OpenRouter or Agensi tools.

### Separate advisory LLM judge

The race remains independent and never automatically triggers another request. To get an additional provider's opinion, prepare an explicit JSON input using actual complete, check-eligible candidates. Example data (invented for illustration):

```json
{
  "prompt": "Explain a mutex.",
  "candidates": [
    {"label":"R1","text":"A mutual exclusion primitive.","provider":"openai","model":"approved-model-a"},
    {"label":"R2","text":"A lock that protects a critical section.","provider":"anthropic","model":"approved-model-b"}
  ],
  "judge": {"provider":"ollama","model":"approved-local-model"},
  "approveCandidateTransfer": true,
  "maxTokens": 512,
  "timeoutMs": 30000
}
```

Use `node scripts/judge.mjs --plan` with that JSON via stdin. After confirming the exact candidate data, local model or cloud recipient, and cost, run `node scripts/judge.mjs` with the same input. For cloud, set `allowCloud:true`, `estimatedBudgetUsd` and `rate:{"inputUsdPerMillion":...,"outputUsdPerMillion":...}` (substitute numeric current buyer-supplied estimates). This is a separate budget and at most one call, with no retries. The original race budget is not automatically combined with the judge budget. A cloud judge must use a distinct configured provider from all candidates, but underlying model independence cannot be proven. The input has a bounded size; the resulting judge prompt must fit the race's 24,000-character maximum. No automatic truncation of candidate evidence. `approveCandidateTransfer:true` is required even for local review. Metadata is used for provider separation; the judge receives the question and candidate labels/text, not provider/model identity fields. Candidate text can still self-identify.

Output: `advisory_verdict` includes `verdict.preferredLabel` (one supplied label or null), `rationale`, `synthesis`, provider/model, usage and cost estimates. Null is abstention. Malformed, truncated, invalid-label, extra-field or credential-echo responses yield `no_verdict` without raw response text. Exit code 0 for advisory verdict (or valid plan), 1 for invalid input/configuration, 2 for no verdict. No external factual verification, secure prompt-injection isolation, or guarantee of correctness is provided. Treat all model-produced text as untrusted. The judge uses the same bounded HTTP and credential controls as the race; known-key matching cannot detect every secret or encoding.

### Tests and release status

Run all tests with `node --test tests/*.test.mjs` or explicitly list all six `*.test.mjs` files in the tests directory if your shell does not expand globs. 112 tests pass in the local Node.js 22 environment, including the previous 96 tests and 16 new controlled custom/judge tests. No live custom or external LLM provider calls were made. This is still a preview; actual Codex, Claude Code, Cursor and Agensi acceptance, live APIs, commercial licensing and independent security review remain release gates.

## 0.9: Combined reservation for an already-completed race and an optional review

The combined command preserves a separate approval boundary. It does not run the original race. First run the original approved race normally; then select real complete, eligible candidates from its review packet and obtain separate user approval to send the exact texts to the distinct judge. Pass the original unchanged race request and actual judge request via stdin. Example (illustrative names, rates and candidate texts only; replace with actual approved data):

```json
{
  "raceRequest": {
    "prompt": "Explain a mutex.",
    "targets": [
      {"id":"a","provider":"openai","model":"approved-model-a"},
      {"id":"b","provider":"anthropic","model":"approved-model-b"}
    ],
    "allowCloud": true,
    "maxTokens": 128,
    "rates": {
      "a":{"inputUsdPerMillion":1,"outputUsdPerMillion":1},
      "b":{"inputUsdPerMillion":1,"outputUsdPerMillion":1}
    }
  },
  "judgeRequest": {
    "prompt":"Explain a mutex.",
    "candidates":[
      {"label":"R1","text":"Actual eligible answer A","provider":"openai","model":"approved-model-a"},
      {"label":"R2","text":"Actual eligible answer B","provider":"anthropic","model":"approved-model-b"}
    ],
    "judge":{"provider":"ollama","model":"approved-local-model"},
    "approveCandidateTransfer":true,
    "maxTokens":128
  },
  "limits":{"maxCalls":3,"maxCloudCalls":2,"maxOutputTokens":384,"estimatedBudgetUsd":0.1}
}
```

`node scripts/combined.mjs --plan` performs validation without network access. After confirmation, `node scripts/combined.mjs --review` makes at most one judge call. A cloud judge additionally requires its own `allowCloud:true`, `estimatedBudgetUsd` and `rate`. Both phases reserve the full declared target count and requested output token limits, even if the previous race used fewer calls. All cloud rates must be known and approved. Candidate text and previous usage are not authenticated, and the reservation is not a persistent or global spending ledger. It cannot constrain other scripts, previous/future runs, provider billing, reasoning tokens or inaccurate rate inputs. Never submit illustrative example model names or prices as real values. If an estimate or limit is exceeded, report the refusal and seek separate authorization for any change.

## Package verification and release readiness

Extract the ZIP to a new trusted directory. Compare its SHA-256 against a separately trusted release digest (PowerShell `Get-FileHash .\SumAI-Agent-v0.9-preview.zip -Algorithm SHA256`; Linux `sha256sum SumAI-Agent-v0.9-preview.zip`; macOS `shasum -a 256 SumAI-Agent-v0.9-preview.zip`). Inspect scripts before running. From the extracted folder, `node scripts/integrity.mjs` checks the exact file inventory, SHA-256 hashes and rejects unexpected files and symlinks. An unsigned digest does not prove publisher identity. Run `node --test tests/*.test.mjs` in a POSIX shell; see the existing platform-specific commands above for Windows. The symlink fixture requires the OS to allow symlink creation. No external model calls are made by the integrity checker or regression suite (local HTTP fixtures only). See `references/release-checklist.md`.

## Release candidate 1.0-rc2

Run `node --test tests/*.test.mjs` (PowerShell on Windows: `Get-ChildItem tests/*.test.mjs | ForEach-Object { $_.FullName }` to enumerate the files and pass them to `node --test`; alternatively run `node --test` from the package root). All seven adapters have loopback HTTP contract fixtures with synthetic credentials; these do not contact provider hosts or prove live model availability. Ollama requires the final non-streaming `done:true` response. Gemini `outputTokens` includes reported `thoughtsTokenCount`; when total usage does not reconcile, `observedEstimatedUsd` is null. Provider-reported token totals still do not establish final charges. See `rc-validation.md` before any live testing.

## RC2 hardening

Observed cost estimates are unknown when cached token pricing is not covered by the configured two-rate model or when token totals are inconsistent. Do not interpret unknown cost as free. Standalone judge requests reject duplicate provider/model identities, even under different labels. Invalid UTF-8 response bodies and inconsistent HTTP-date retry hints are rejected. CLI `race.mjs` returns exit 2 when no eligible complete candidate exists, even when a provider returned text. The five reference arithmetic tests check the deterministic verifier, not actual model accuracy. See `references/rc-validation.md` for current release gates.

## RC3 network and resource hardening

Production custom API requests use direct HTTPS with normal hostname certificate verification and one pinned IPv4 DNS result. All returned IPv4 addresses must pass a conservative public-address filter; private, loopback, link-local, shared, multicast and selected special-use ranges are rejected. IPv6-only endpoints and private custom endpoints are unsupported. DNS results are not resolved again by the connection. Redirects and compressed custom responses are rejected; the custom transport requests identity encoding. This is not full network isolation: public addresses can route to private infrastructure, DNS and OS trust remain necessary, and a deliberately trusted public provider can receive approved data. Injected test transports bypass production DNS/TLS. No live TLS handshake was verified. Built-in provider endpoints remain fixed and Ollama remains loopback-only.

Response bodies are capped at 2,000,000 bytes and decoded candidate text at 100,000 UTF-16 code units. Oversized results cannot reach candidate review. Error handling does not wait indefinitely for stream cancellation. Up to six targets and the configured concurrency cap remain enforced. For a portable offline test command, use `node scripts/test-all.mjs` on Node.js 22. Windows and macOS execution are not yet verified.

## RC4: local-only quickstart

Node 22+ and a running, independently verified local Ollama installation are required for actual inference. Replace `llama3:8b` with the exact installed model identifier. Do not install or pull a model automatically. The helper emits JSON only; no credentials or cloud requests are needed.

PowerShell:

```powershell
$request = node scripts/quickstart.mjs --local llama3:8b
if ($LASTEXITCODE -ne 0) { throw 'Quickstart failed' }
$request | node scripts/race.mjs --plan
# After reviewing the plan and explicitly approving local inference:
$request | node scripts/race.mjs
```

POSIX shell:

```sh
request=$(node scripts/quickstart.mjs --local llama3:8b) || exit 1
printf '%s\n' "$request" | node scripts/race.mjs --plan
# After reviewing the plan and explicitly approving local inference:
printf '%s\n' "$request" | node scripts/race.mjs
```

The smoke test expects the number 42, not an accuracy benchmark. It uses one local target, no cloud calls, 64 requested output tokens and a 30-second timeout. Run `node scripts/doctor.mjs` for a local configuration-shape check. Neither helper verifies an installed model or live daemon. The offline `node scripts/resource-check.mjs` benchmark runs 20 fixed synthetic races with six targets and concurrency two; it measures in-process response processing and memory usage, not real inference. Run `node scripts/test-all.mjs` for all regression tests.

## RC5 repeatable checks

`node scripts/test-all.mjs` runs the regression suite. `node scripts/http-soak.mjs` runs 100 rounds of six synthetic responses through a temporary loopback HTTP server, with concurrency limited to two. Run on a trusted local machine with permission to bind loopback; no external provider is called. The RSS samples may grow, and do not establish a memory leak or prove its absence.

The number check uses bounded decimal arithmetic: maximum 256 mantissa digits and absolute exponent 400. The reference and tolerance are canonical decimal renderings of parsed JSON numbers, not arbitrary-precision reference strings. Invalid or oversized candidate literals fail closed. The check only compares against a supplied reference.

## RC6 memory profiling

Run `node --expose-gc scripts/memory-profile.mjs` on a trusted local machine with loopback permission. This fixed workload runs 200 races with six synthetic responses each and at most two concurrent requests. It records RSS, heap used, external and array buffer memory, including before/after forced GC. It does not connect to external providers, run inference or incur API costs. Forced GC changes runtime behavior; compare like-for-like fresh processes only. This is not a production soak or proof of leak absence.

## RC7 labeled evaluation

See `evaluation.md` for the offline evaluator, input schema, synthetic example and live acceptance protocol. No actual model inference is included in the synthetic fixture.

## RC8 accuracy-informed routing (opt-in)

1. Prepare the RC7 evaluator input with independently labeled, comparable tasks and actual reports. Wrap it in an object with `task` (`general`, `code`, `math`, `writing`, or `analysis`) and `evaluation` (the evaluator input). Task labels are user declared, not inferred. Run `node scripts/accuracy-profile.mjs` with that JSON via stdin. No requests are made. The builder rejects custom endpoint models and duplicate normalized prompt strings; it does not establish semantic independence or report authenticity.
2. Pass the resulting profile object as `routing.accuracyProfile`, with `routing.policy` set to `observed-accuracy` and `routing.task` set to the matching task. Optional `minSamples` is an integer 10–200 (default 10). Run `node scripts/race.mjs --plan` with the approved race request before dispatch. Do not combine this policy with operational history or nonempty capabilities.
3. The profile includes a shared case count (1–200) and six outcome counts for each explicitly approved provider/model. Counts must sum to the shared denominator. A model needs at least the requested number of observed attempts (correct + incorrect + incomplete + error) and total cases. Missing and not-called cases cannot qualify as attempts. Only eligible models are sorted within their existing slots by all-case correct count; ties and unmeasured slots remain in order. No model is added or removed. Fallback stops at the first eligible complete response as before; the parallel provisional winner remains latency based.

Example routing object (illustrative synthetic counts, not benchmark evidence):

```json
{"policy":"observed-accuracy","task":"math","minSamples":10,"accuracyProfile":{"schemaVersion":1,"task":"math","caseCount":12,"models":[{"provider":"ollama","model":"model-a","correct":4,"incorrect":8,"incomplete":0,"error":0,"notCalled":0,"missing":0},{"provider":"ollama","model":"model-b","correct":10,"incorrect":2,"incomplete":0,"error":0,"notCalled":0,"missing":0}]}}
```

Never use this example as measured model performance. The profile has no signature or verified provenance; a manually constructed profile can fabricate counts. A ten-case floor is a scheduling guard, not statistical proof. No persistence, live inference, automatic profiling or custom endpoint history was added. Select trustworthy, representative evidence yourself and obtain approval before cloud calls. Existing limits and recovery policies still apply.

## RC89 accuracy-cost routing (opt-in)

Use the same independently labeled accuracy profile described above, with `routing.policy: "accuracy-cost"`, a matching `task`, and an integer `minAccuracyPercent` from 1 to 100 that the user explicitly chooses. Optional `minSamples` is 10–200 (default 10). Example: take the illustrative RC8 routing object, change the policy to `accuracy-cost`, and add `"minAccuracyPercent": 80`. The example counts are synthetic, never model-performance evidence.

- Among models whose all-case correct proportion meets the threshold with enough attempts, prefer the lowest **known estimated cloud cost**, then greater observed accuracy, then the original order. Local models have zero estimated cloud cost, not zero hardware or energy cost.
- Below-threshold measured models follow, ranked by accuracy then estimate; insufficiently measured models remain in their original relative order at the end. Unpriced cloud estimates remain unknown, not free.
- `routing.decision` in both the plan and result reports case count, sample floor, selected threshold, whether it was met, and ordered target admission evidence (correct/attempted counts, status, known price). It does not contain prompts, responses or credentials. This threshold is a preference, **not a hard admission filter**; fallback can still try other approved models when the first fails. Never infer future accuracy from an unverified historical profile.
- Capability requirements can exclude a model without invalidating its otherwise valid profile entry. Privacy, cloud consent, total/token/cost reservation, retries, recovery, and circuit-breaker checks remain binding for all approved calls. The policy cannot be combined with session stickiness, operational history or task-fit capability declarations. Parallel dispatch still uses all eligible targets; answer selection remains unchanged.

Run `race.mjs --plan` with the exact request and get approval before dispatch, including the threshold, ranked fallback order and worst-case budget. No automatic model calls, automatic profiling or paid retry are introduced.

## RC15 project installation

Use `node scripts/host-install.mjs codex ABSOLUTE_PROJECT_PATH` for a no-write plan, or replace `codex` with `claude-code` or `cursor`. Append `--execute` only after the user approves copying this verified package to the chosen existing project. Use a trusted, stable source and project (including ancestors); stop agents and other writers during installation. Existing skill directories are never replaced. A failed copy removes only the newly created skill directory; parent directories may remain. The installer checks the copied inventory and layout but never runs an agent, uses credentials, or connects to a network. It is not a defense against concurrent malicious filesystem mutation, an authenticity check, or proof of agent discovery. Do not install the package inside itself. Unexpected empty directories are rejected by package integrity verification.

RC17: regenerate performance summaries from historical snapshots before using prior metrics to route requests. Foreign-provider finish codes now count as incomplete. Already exported aggregates are not automatically corrected.

### Canonical decimal budget aggregation (RC18)
Race, combined review and batch acceptance now sum the canonical decimal representations of the individually calculated estimates using integer decimal arithmetic. Combined review uses the individual target estimates rather than the rounded displayed race subtotal. Budget comparison occurs before dispatch and before conversion of the aggregate back to a Number for display. Individual estimates, rates and token assumptions remain approximate; observed estimates are unchanged, displayed totals can round, and no hard invoice or cross-run spending cap is promised.

RC19: prompts and individual judge candidate texts are checked for exact configured credentials before transfer, including decoded, individually valid JSON string tokens in standalone JSON and surrounding prose (RC27). Matches are rejected before transport even for local targets. This does not detect all encodings or arbitrary sensitive information; never include secrets in model inputs.

RC20 observed-cost policy: explicit malformed or unsupported nonzero recognized usage detail categories make the two-rate observed estimate unknown; this does not by itself reject text. Pricing remains approximate and is not a verified invoice.

RC21: explicit JSON candidate checks require unique decoded object names. Duplicate keys fail the check and cannot stop fallback or qualify for the review packet. Unchecked text remains unchanged. Recompute older JSON-check summaries from original evidence before comparing them to the new policy.


### Explicit configuration limits (RC22)
Omit an optional limit to use its documented default; JSON `null` is not a valid substitute. Race token, timeout, mode, cloud-call, total-call, total-output, concurrency and rate fields, numeric reference tolerance, and judge/smoke token and timeout fields reject explicit null before dispatch. Existing zero-valued limits retain their original validation. No changes to estimated-cost guarantees or cloud consent requirements.

### Endpoint identity and observed-performance routing (RC23)

Custom endpoints remain available for explicitly approved ordinary requests. Do not use `custom` provider/model observations in `observed-performance` history: a model name alone does not identify a custom service or endpoint. Such entries are rejected before any dispatch, consistently with history exports and observed-accuracy profiles. A custom target without history remains eligible as an unmeasured target, after sufficiently sampled targets. Use `given-order` to preserve explicit ordering. Nonempty `capabilities` cannot be combined with `observed-performance`; use `task-fit` separately. Operational history remains user-supplied, unauthenticated and not a measure of factual accuracy.

RC24 bounds expanded payload size to 50,000,000 bytes in aggregate before payload hashing and limits relative paths to 240 characters. The existing 8,000,000-byte per-file cap remains. Use a short trusted extraction path; this is not an archive-extraction sandbox, a Windows absolute-path guarantee or a publisher signature.

### Local transport

The Ollama adapter uses a dedicated direct HTTP agent and the fixed IPv4 loopback URL. It does not use the global fetch dispatcher or global HTTP agent. Compressed responses and redirects are rejected; ordinary HTTP error status and Retry-After are retained. This is not an operating-system network sandbox or authentication of the process on port 11434. Do not point local software at an untrusted listener.

### Built-in cloud transport (RC31)

OpenAI, Anthropic, Gemini, DeepSeek and Groq now use a dedicated direct HTTPS agent and exact provider-specific endpoints. TLS certificate and hostname verification remain enabled; TLS 1.2 or newer is required. Redirects and non-identity content encodings are rejected, with security rejection reported to the optional circuit breaker. Normal HTTP errors retain status and bounded Retry-After diagnostics. No automatic proxy, connection reuse across requests, or fallback to a different network route is provided. Networks requiring an explicit corporate proxy may no longer work; do not circumvent network policy. System DNS, CA trust, routing and egress controls still apply; unlike custom endpoints, built-in DNS addresses are not pinned or filtered. No live provider TLS handshake or inference was verified in this release. Injected test transports bypass production connection establishment. Cloud approval and budget checks remain unchanged.

### Explicit byte-counted transport backpressure (RC32)

Built-in cloud, local Ollama and custom HTTPS transports share an explicit 16,384-byte Web-stream queue backpressure threshold instead of relying on the upstream high-water mark or runtime defaults. The 2,000,000-byte application body limit is unchanged. Cancellation destroys the source; read errors propagate. The queue threshold is not a hard limit on single chunks, socket buffers, parser allocations or total process RSS. No live API, cross-platform or performance improvement is asserted.

### Custom HTTPS transport policy (RC33)

The custom transport rechecks the original URL against the same canonical endpoint rules as operator configuration, before DNS resolution. Normalization must not silently admit explicit ports, dot segments, whitespace, empty query/fragment suffixes, uppercase host/scheme, IP literals or reserved hostnames. The transport explicitly requires TLS 1.2 or newer, retains normal certificate/hostname verification and pins a validated public IPv4 address. This does not authenticate the endpoint owner or establish network isolation. Controlled transport tests only; no live TLS handshake or provider calls.


### Exact decimal input boundary (RC37)

User-supplied JSON read from stdin by planning, execution, evaluation, history and evidence tools now rejects non-finite numbers and decimal literals whose mathematical decimal value differs from the canonical JavaScript Number representation. For example, `1e-400`, `4e-324` and `9007199254740993` are rejected; `1.2300`, `123e-2` and `5e-324` are accepted. This prevents silent rounding before budget, routing, integer-limit and metrics validation. Values passed directly through the JavaScript API are already parsed Numbers; original literal precision cannot be recovered. Model response parsing and syntax-only JSON checks are unchanged. This is decimal round-trip validation, not a guarantee of exact binary floating-point representation or verified billing.

### Request deadlines

The configured timeout covers asynchronous transport waits and body reads. An explicitly enabled retry sequence shares one monotonic elapsed-time budget, independent of UTC clock changes. A late response cannot become a candidate, even before a delayed timer callback fires. The response reader yields under dense fragmentation and refuses more than 1024 consecutive empty chunks. These safeguards do not isolate same-process injected JavaScript. Custom transport cleanup is best-effort; a remote provider may continue processing and charge even after timeout. This is not a hard CPU-time limit, and it cannot force an injected transport to stop its own work.

### Offline metric data boundary (RC47)
Direct JavaScript benchmark/history calls now reject inherited, non-enumerable or accessor-based metric fields and non-data array entries. New report projection ignores unrelated prompt/answer data, including accessors on discarded fields. Prior history snapshots must be canonical plain data. JSON report formats and nearest-rank latency calculations are unchanged for normal reports. No authentication or same-process hostile code isolation is provided.

RC52: Both inactive CI templates pin official action releases by full commit SHA; see `ci-action-pins.md`. The final workflow rejects reruns in both jobs to avoid mixed artifact attempts. This is static template validation, not a successful GitHub Actions run.

RC54: `node scripts/support-report.mjs` emits a local diagnostic with release/manifest identity, runtime and provider configuration statuses only; review before sharing. See `data-and-support.md`. No live tests, automatic logging or external communication.

RC55: custom endpoint configuration, offline planning, and transport share canonical URL validation, including valid ASCII IDNA labels. Malformed Punycode is rejected before DNS or dispatch. This is a syntax check, not endpoint ownership or availability verification.

RC57: direct `node scripts/test-all.mjs` execution uses the same minimal child environment allowlist as preflight. Provider keys, arbitrary environment secrets, proxy settings and NODE_OPTIONS are not forwarded to test children. This does not undo startup options already applied to the parent Node process or sandbox trusted test code; use a trusted runtime and directory.

## Removing or replacing an exact installed release

From the separately retained, trusted **same release** source, run `node scripts/host-remove.mjs codex ABSOLUTE_PROJECT_PATH` (or `claude-code` / `cursor`) to plan without writes. Append `--execute` only after explicit approval to remove that exact installed skill. Stop agents and other writers first; both trees and their ancestors must be trusted and stable. The command rejects modified packages, extra files or directories, linked skill paths and overlapping source/destination trees. It removes only the verified skill directory, leaving parents and siblings untouched. It does not remove user configuration, launch agents or use the network. Removal is not transactional if the filesystem fails mid-operation; do not use it for concurrent or untrusted trees. To upgrade, retain the old archive, back up user files separately, remove the exact old release using its own trusted source, then install the new verified release. No implicit overwrite is attempted. An explicit staged upgrade is available below.


## Explicit staged upgrade

From the trusted **new** extracted package, run `node scripts/host-upgrade.mjs HOST ABSOLUTE_PROJECT_PATH ABSOLUTE_PREVIOUS_SOURCE` to plan without writes. Append `--execute` only after explicit approval. The prior source must be a separately retained, trusted copy matching the installed release; stop all hosts and other writers. Both sources and the project must be stable and trusted. The command stages and verifies the new package before moving the old installation, then verifies the new active layout. On success it retains the exact previous installation in the returned project-relative `backupRelativeDirectory`; do not commit that workspace. On a handled swap failure it attempts to restore the prior install and retains the staging workspace. A status of `upgrade_recovery_required` requires manual inspection of the returned workspace; never blindly delete it. The operation is not crash-atomic, does not support concurrent writers, and can fail on filesystem boundaries. No provider calls or host invocation. Retain separate trusted archives and user backups.


## Restore a retained upgrade backup

From a trusted extracted package containing `host-restore.mjs`, run `node scripts/host-restore.mjs HOST ABSOLUTE_PROJECT_PATH WORKSPACE ABSOLUTE_PREVIOUS_SOURCE`. Use the exact `.sumai-upgrade-XXXXXX` workspace name returned by the upgrade, or identified by manual inspection after interruption. The previous source must be a separately retained trusted copy of the old release, not the workspace or backup itself. The default command checks that the skill slot is vacant and the retained `previous-release` exactly matches the trusted old manifest; it does not write. Append `--execute` only after explicit approval. Restoration copies and verifies the previous release and retains the entire workspace. If a skill directory already exists (even empty or modified), stop and inspect it; no replacement or automatic deletion is attempted. Keep hosts and all writers stopped and use stable trusted directories and ancestors. This is a targeted recovery tool, not a crash-atomic transaction, automatic rollback of an active installation, or a publisher signature check. If a restore itself is interrupted, keep the backup and inspect the active slot before trying again. No agent launch or provider calls.

### Inspect interrupted upgrade (read-only)

From an independently trusted extracted package containing the diagnostic, run:

`node scripts/host-upgrade-status.mjs HOST ABSOLUTE_PROJECT_PATH WORKSPACE ABSOLUTE_PREVIOUS_SOURCE ABSOLUTE_NEXT_SOURCE`

Use the exact retained workspace name and two separately retained trusted source releases with different manifests. Stop hosts and other writers. The report classifies only the active skill, retained backup and staged skill as `previous`, `next`, `absent`, `other_verified` or `invalid_or_unreadable`, based on exact file inventory and hashes. It does not follow linked slot directories, does not establish transaction history or authenticity, and does not modify or delete any file. A vacant active slot with a matching previous backup is a reason to review the separate restore plan, not automatic permission to restore. Preserve the workspace in every case. All rename targets in upgrade/rollback must be vacant, including empty directories; this is not an atomic no-replace guarantee against concurrent writers.



### Independent installation verification

Run `host-layout.mjs --check` and `host-smoke.mjs` from a separately retained, trusted extracted source, never from the installed skill itself. Canonically resolved source and installed directories must not coincide or overlap. Layout-only `checkLayout` remains available for self-consistency checks. Separate paths alone do not establish provenance or publisher authenticity; stable trusted trees and a separately trusted archive digest are still required.

Package verification requires ordinary files with exactly one hard link (including MANIFEST.sha256). Use fresh extraction or independent copies, not hard-linked release trees. This does not protect against concurrent filesystem changes or authenticate the publisher.


### Offline installation lifecycle diagnostic (RC65)

Run `node scripts/host-lifecycle.mjs` from the trusted extracted release. It creates temporary projects for Claude Code, Codex and Cursor layouts and a minimal synthetic previous release. For each layout it verifies installation, staged upgrade, backup and staged slots, installed offline CLI planning, removal, restoration planning and execution, final removal, and preservation of a sibling and backup. It deletes its own temporary fixture on exit and accepts no project path or other arguments. Save the JSON report outside the package. This does not run actual agent applications, contact providers, simulate a crash, or establish cross-platform or publisher acceptance.

## RC66 — Complete-response comparison

Only protocol-complete responses contribute to lexical similarity and exact matches. Incomplete rows remain visible with their original candidate IDs and empty comparison arrays. Comparison availability requires two complete responses. Agreement is not factual verification. Three regression cases added; expected inventory 997.


## RC90 — bounded advisory debate

Plan offline with `node scripts/debate.mjs --plan` (JSON stdin), then execute the same user-approved inputs with `--review`. Example using configured local providers:

```json
{
  "prompt": "What is the answer?",
  "candidates": [
    {"label":"R1","text":"42","provider":"openai","model":"a"},
    {"label":"R2","text":"41","provider":"anthropic","model":"b"}
  ],
  "reviewers": [
    {"id":"first","provider":"ollama","model":"judge-a"},
    {"id":"second","provider":"lmstudio","model":"judge-b"}
  ],
  "approveCandidateTransfer":true,
  "allowCloud":false,
  "maxTokens":256,
  "limits":{"maxCalls":2,"maxCloudCalls":0,"maxOutputTokens":512,"estimatedBudgetUsd":0},
  "privacy":{"mode":"local_only"}
}
```

Reviewers must number two or three, have distinct IDs and provider IDs, and use providers different from every candidate provider. The explicit approval applies to all selected reviewers; no transfer is implicit. For cloud reviewers use `allowCloud:true`, each cloud reviewer's `rate:{inputUsdPerMillion,outputUsdPerMillion}` from a trusted price list, and adequate shared limits including total estimated budget. Local reviewer rate fields are refused. Review output reservation is the number of reviewers times `maxTokens` (1–2048, default 1024). The plan validates every call before dispatch, including shared privacy and optional `timeoutMs` and `rubric`. Execution is sequential, with no retries. `debate_complete`, `partial_debate` and `no_verdict` indicate coverage. Agreement aggregates only valid advisory verdicts (at least two); a partial result is not full consensus. Costs are estimates, not invoice caps; unknown cost is null, not zero. Configured provider distinction does not guarantee independent models or factual correctness.

For an optional synthesis, use a new request with `--synthesis-plan` and, only after separate explicit approval, `--synthesize`. Its fields are `prompt`, `reviews` (2–3 selected records with exactly label, provider, model, rationale and synthesis), `judge:{provider,model}`, `approveReviewTransfer:true`, `allowCloud`, and the existing single-judge optional `privacy`, `rubric`, `maxTokens`, `timeoutMs`; a cloud judge also needs `rate` and `estimatedBudgetUsd`. Select labels R1 etc. for the reviewer answers, not the original candidates. The synthesis judge must differ from all selected review providers. Supplied review records are caller-controlled, not authenticated provenance. Never automatically submit all review text or a follow-up call; no debate stage executes model-supplied code.

The separately exported commercial orchestration functions `runCommercialDebate` and `runCommercialDebateSynthesis` account for each approved phase through the existing advanced task gate and idempotent ledger. They are not part of the Agensi distribution, which has no entitlement integration. No change to subscription terms or marketplace publication is made by these commands.


## RC91 — reference checks at runtime

A race can take `"check":{"kind":"exact-text","accepted":["Paris","PARIS"]}` alongside the prompt and approved targets. This is a local, case-sensitive comparison of the entire trimmed response; the reference must come from the caller's independently established knowledge, not model consensus. Up to ten distinct nonblank accepted texts, each at most 10000 characters; duplicate trimmed entries, unknown fields, malformed arrays and configured provider credentials are refused. References are not sent to providers. The offline plan reports type, accepted count and local-only check. Existing numeric checks are unchanged. Neither syntax nor schema success establishes factual correctness.

For exact-text and numeric checks, `referenceAgreement` reports complete response and total target counts, full coverage, mismatch count, target IDs grouped by identical trimmed wrong text, and boolean majority/unanimity among complete responses. Groups require two or more complete mismatching answers; missing and truncated responses are excluded. A strict majority is more than half of complete responses. One incorrect answer alone is not consensus. Reference-matching complete answers remain eligible under the existing selection and fallback rules. If no candidate passes, there is no provisional winner. No additional provider calls beyond the pre-approved race plan. Benchmark and history retain exact-text check type/pass flags, not references or answers.

## RC92 — difficulty-adaptive routing (opt-in)

Build independent, difficulty-labeled evaluations using the format in evaluation.md. Run
`node scripts/accuracy-profile.mjs --difficulty` with `{"task":"math","evaluations":{"simple":{…},"complex":{…}}}`
on stdin. The output contains `difficultyProfiles` (the existing accuracy-profile schema in each bucket).
The caller chooses the task and one of `simple`, `standard`, `complex`; neither the engine nor the
offline builder classifies prompts or claims that a label is correct.

Use the following routing fields on a normal, explicitly approved race request:

- `policy: "difficulty-adaptive"`, `task`, `difficulty`;
- `difficultyProfiles`: the supplied difficulty-specific profiles (only the selected bucket is ranked);
- `minAccuracyPercent`: explicitly chosen integer 1–100, applied to the descriptive 95% Wilson **lower bound**;
- optional `minSamples`: 10–200, default 10, applied to both case count and attempted cases;
- optional provider capability `requirements` as before.

A missing selected bucket is an error, not permission to use easier cases. Every supplied bucket
must be valid and match configured model identities and task. The builder rejects identical normalized
prompts across buckets, but cannot prove independence, correct labeling, or representative sampling.
The execution API also accepts independently supplied aggregate profiles and cannot authenticate them.

Among sufficiently sampled models whose lower bound meets the explicit threshold, choose lower
known estimated cloud cost, then stronger bound. Below-threshold models are ordered by stronger
bound, then cost; insufficient evidence comes last. Unknown prices remain unknown. The threshold
is not an admission rule: if none meets it, the decision reports that fact and ranks the remaining
approved targets. Explicit fallback may proceed; parallel dispatch remains parallel. No automatic
extra dispatch/benchmark, new model, self-escalation, or quality guarantee. Show the plan's decision
before execution. All pre-existing privacy, consent, output, retry, and worst-case spend limits apply.
Do not combine this policy with a general accuracy profile, history, task-fit or session stickiness.
No prompt, reference or profile is transferred to a provider by the router.

## RC93 — bounded adaptive cascade (opt-in)

Use `routing.policy: "adaptive-cascade"` with `mode: "fallback"`, a task, the RC92
`difficultyProfiles`, `minAccuracyPercent` (1–100), and optional `minSamples` (10–200).
Set `difficulty` to an explicit tier or `"auto"`. Automatic classification is a local,
deterministic input-shape heuristic v1, not a trained classifier: code/analysis task types,
long or multi-line inputs and code fences are treated as complex; only a narrowly shaped
short arithmetic expression with a math task is simple; everything else is standard.
The plan reports the tier and fixed signal names, not prompt text. It can misclassify
any task; explicit caller override is available. A missing tier is refused rather than
substituting another tier. All buckets are validated.

Explicitly supply `routing.cascade: {"acceptance":"reference","maxTargets":2}` (limit 1–6)
or request `"acceptance":"qualified"`:

- **Reference** requires a caller-supplied numeric or exact-text check. Among sufficiently
  sampled targets, start with the lowest known cloud cost (unknown costs last); if none
  is sampled, make a bounded probe of a configured target without claiming quality.
  On a failed/incomplete/mismatching response, try the remaining approved targets in
  strongest measured lower-bound order, then cost, unsampled last. A complete reference
  match stops dispatch. The reference remains local; matching it does not prove wider truth.
- **Qualified** restricts visits to sufficiently sampled targets meeting the RC92
  descriptive lower-bound threshold, ordered by lower known cloud cost first. Stop on
  normal completion and a pass of any requested check. Without a reference this result
  remains provisional. If there is no qualifying target, refuse before dispatch.

Both policies authorize only the planned `permittedTargetIds`. A cap of 2 never
adds a third provider call. Retry is refused for this opt-in policy (existing modes
retain their original retry behavior); cancellation and existing circuit/recovery gates
can further reduce dispatch. The original entire approved pool is still reserved for
cloud calls, output tokens and estimated spend, even if the visit list is shorter.
Cloud consent, privacy, capability and credential checks apply before planning.
Budget savings are possible from early stopping; estimates are not actual invoices.
A failed cascade does not silently switch to another tier/provider or accept an
unverified answer. Review the offline plan including difficulty, evidence, selected
targets and maxProviderCalls before explicitly approving execution. No hidden model
inference, self-assessed confidence, candidate-code execution or response-driven
approval is introduced.

## RC94 — recent evidence for adaptive routing (opt-in)

For `difficulty-adaptive` (RC92) or `adaptive-cascade` (RC93), replace
`routing.difficultyProfiles` with `routing.evidenceTimeline` (the output of
`accuracy-profile.mjs --timeline`) and explicit integer `maxEvidenceAgeDays`
(1–365). The two evidence modes cannot be mixed. Optionally set
`evidenceAsOf` to the UTC date reported in the offline plan; if the host's
UTC day changes, the runtime refuses with `evidence_day_changed` so the caller
can obtain a new plan. This does not freeze or override the actual clock.

- All 1–24 batches must be valid, refer to the same task and configured model
  identities, and have a real UTC date no later than today. Dates are checked
  even for unused or expired batches.
- Only the selected difficulty and dates within the inclusive UTC calendar-day
  window are considered. If that tier has no fresh evidence, the plan is refused
  (`fresh_evidence_required`). No fallback to another tier or old data.
- Combine whole fresh batches newest first, up to the existing 200-case bound.
  Stop when the next batch would exceed it; do not cherry-pick smaller older
  batches or partially count them. A model absent from a selected batch receives
  missing cases for that batch, and failed/incomplete cases still count against
  all-case accuracy. Sample sufficiency and Wilson bounds work as in RC92.
- The decision includes `freshness`: as-of UTC date, expired/excluded batch counts,
  selected dates and case counts, and descriptive point changes between the two
  newest included batches for targets meeting both sample minima. Point changes
  are informational, not a significance test or another hidden ranking score.
- The host date is read once per planning/execution, shared with existing privacy
  and pricing checks. Use the optional day pin and review a changed timeline/plan
  before approving a run; the engine cannot authenticate the clock or timestamps.

New independently labeled batches can change qualification and routing (including
downgrading a regressed model) while the full approved-pool reservation, local
reference checks, cloud consent, capability and privacy gates remain unchanged.
No automatic calls, persistent raw prompts, new providers, live cost inference,
or general accuracy guarantee. See evaluation.md for building the timeline.

## RC95 — caller-directed context budgets and static workflow plans

Optional race request field (all keys shown are mandatory when context is used):

```json
{
  "context": {
    "approveTransfer": true,
    "inputBudgetTokens": 1600,
    "modelWindows": [{"targetId":"a","contextTokens":4096}],
    "blocks": [
      {"id":"facts","text":"User-approved source data","required":true,
       "priority":100,"dependsOn":[],"allowedTargetIds":["a"]},
      {"id":"background","text":"Optional user-approved data","required":false,
       "priority":20,"dependsOn":["facts"],"allowedTargetIds":["a"]}
    ]
  }
}
```

Merge this object into an ordinary approved race request with matching target IDs
and output limit. Supply one window per approved target. The engine estimates
actual JSON-framed prompt input as UTF-8 bytes plus 128; it uses the smaller of
the input budget and the smallest caller-declared window minus maxTokens.
The existing 24,000-character request ceiling still applies. These are
conservative text estimates, not provider tokenization, measured window limits,
or a guarantee that no provider will reject a request.

All required blocks and transitive dependencies must fit and allow the full
approved target pool (even filtered or fallback targets); otherwise planning
fails. Optional blocks are included by descending declared priority, with
stable caller-order ties and atomic dependency closure. Omitted blocks are
never sent, not summarized or silently rewritten. Context data is JSON-framed
as untrusted input, but framing is not a prompt-injection guarantee. A block's
audience restriction and context approval do not bypass existing transfer,
privacy, credential, cloud, rate, or budget checks. Plan metadata contains
IDs/reasons/counts, not raw block texts; model responses can still echo shared
data. Inspect the exact selected blocks before approval. Combined and automatic
commercial review of context-augmented races is refused; use a separately
approved context-aware review.

For larger tasks, `node scripts/workflow-plan.mjs --plan` accepts JSON
`{"stages":[{"id":"draft","dependsOn":[],"request":{...ordinary race request...}},
{"id":"review","dependsOn":["draft"],"request":{...ordinary race request...}}],
"limits":{"maxCalls":6,"maxCloudCalls":2,"maxOutputTokens":1024,"estimatedBudgetUsd":0.1}}`.
Use real complete race requests and their existing controls. The example with
ellipsis is schematic, not executable JSON. The plan validates 1–6 stages,
sorts declared dependencies, and sums worst-case approved-pool reservations,
including fallback and retry calls. Unknown estimates or exceeded aggregate
caps refuse. No provider call, automatic decomposition, model-output transfer,
execution, or budget enforcement across later independent invocations is
performed by this planner. Before executing stages individually, obtain
approval; after a dependency output, review exactly what will transfer,
explicitly approve it and replan against the remaining budget.

## RC96 — process-local, explicitly approved workflow sessions

The RC95 static `workflow-plan` remains plan-only. RC96 adds
`workflow-session.mjs --plan`, also offline, and a trusted local host API
`createWorkflowSession(workflow, options)` for controlled execution.
The input is the same stages and limits as RC95 **plus** an explicit
`handoffs` array (empty for ordering-only dependencies); every stage must
use explicit `targets` with model IDs. For example, a handoff declaration is:

```json
{"from":"draft","to":"review","blockId":"draft-result","maxChars":2000,
 "allowedTargetIds":["reviewer"]}
```

The destination must have a direct dependency on the source and an ordinary
RC95 context configuration (including at least one static context block).
The handoff block ID must be unique in that destination and the audience
must include exactly all approved destination targets, even filtered or
fallback targets. The previous stage's single provisional complete candidate
(passing any supplied local check) is appended as a required context block,
not as an instruction or a new configuration field. No implicit transfer,
truncation, or arbitrary alternative output; missing, oversized or
unadmitted data stops the session. A dependency without an edge imposes
ordering only. Origin cloud consent and privacy policies carry transitively
along declared handoff edges; without explicit upstream cloud consent,
derived data remains local. New downstream approval cannot override an
upstream privacy restriction.

The trusted host must use these steps:

1. Create the session and inspect its `initialPlan`. This performs no
   provider calls and reserves no actual usage.
2. Call `prepareNext()` to receive the exact outgoing framed prompt
   (including generated dependency text), all approved provider/model IDs,
   planned limits/estimated cost and the aggregate reservations including
   future base requests. Show this preview to the human operator. The preview
   and selected result intentionally contain potentially sensitive text;
   do not persist them in logs or feed them to another model.
3. Only after explicit human consent to the exact preview, invoke
   `approveNext({approvalId:preview.approvalId,approveExecution:true,
   approveHandoff:preview.requiresHandoffApproval})`. A pending approval
   is single-use and process-local; it is not an identity/security token.
   Never construct this approval from model output or approve it automatically.
4. The session revalidates the request, inherited privacy, evidence, pricing
   and total caps immediately before dispatch. Changed plans require a new
   preview/approval. A full approved-pool estimated reservation is charged
   once and never refunded, even for failed/cancelled/skipped provider calls.
   Future not-yet-known handoff costs may make later stages impossible; the
   session will stop before sending any over-budget request.
5. Inspect the stage result, then prepare and approve the next stage.
   `status()` exposes only metadata; `stop()` invalidates approvals,
   clears retained handoff text, and cancels active transport in the host API.
   A failed/incomplete/check-failing stage blocks the remaining workflow
   (including otherwise independent stages).

A local interactive CLI is available with `--session` for hosts that maintain
a private persistent stdin/stdout connection. Send one LF-terminated JSON
command at a time, wait for one JSON reply, and present previews privately:
`{"action":"start","workflow":<complete workflow>}`,
`{"action":"prepare"}`, `{"action":"approve","approval":<approved object>}`,
`{"action":"status"}`, or `{"action":"stop"}`. The angle-bracket
placeholders above must be replaced with actual JSON objects. The CLI is
sequential; stop commands are accepted between dispatches, not while a stage
is awaiting its result. Use host cancellation for an active call. Each input
line is limited to 512000 bytes and the session to 32 commands. It exits on
completion, stop, block, malformed command or premature EOF. A host that
only launches a script with one stdin JSON document should use `--plan`;
do not invent a repeated approval protocol across separate processes.

This is an opt-in, single-process BYOK/local workflow, not a persistent
scheduler, automatic decomposition, signed authorization backend,
commercial quota mechanism, data-loss prevention scanner, factual verifier,
or invoice cap. Reopening a session does not restore past reservations.
Model responses remain untrusted and framing does not guarantee resistance to
prompt injection. Actual marketplace host interactive support and live provider
behavior require separate verification.

## RC97 — local authenticated workflow checkpoints

The RC96 process-local workflow session remains the default. A trusted local
host that can maintain an existing private directory on a stable local
filesystem can opt into `createDurableWorkflowSession` from
`scripts/workflow-journal.mjs`. This is a host API, not a marketplace command.
The same complete RC96 workflow (including explicit handoffs, targets,
consents and limits) is required on creation and resume.

- Create a dedicated, empty directory and generate an independent random
  32-byte key (64 lowercase hexadecimal characters), e.g.
  `randomBytes(32).toString('hex')` in a trusted local host. Retain the key
  separately in secure storage. Never pass it to a model, log it, put it in
  the workflow, or reuse a provider API key. Losing it prevents recovery.
- Call `await createDurableWorkflowSession(workflow, {directory,key,
  mode:'create',durability:'strict'})`. Each preparation and approval
  follows the RC96 protocol, with a fresh exact preview and explicit
  execution/handoff approval. No resume approval is inherited.
- Before any stage dispatch, write and synchronize an authenticated,
  exclusive, no-overwrite reservation for all approved calls, cloud calls,
  output tokens and exact decimal estimate terms. Revalidate after storage
  I/O; changed or expired plans block without dispatch/refund. After a
  complete, eligible response, authenticate and publish the outcome
  before returning that response to the host. Failed or stopped active
  stages are terminal and retain their reservation. A competing process
  cannot publish the same stage reservation.
- To reopen, call the same API with `mode:'resume'`, the same workflow,
  directory, durability, configuration and key. Stored full-pool
  estimates remain included; future base requests and new handoff context
  are replanned against the original aggregate limits. A reservation
  without a valid outcome is marked **dispatch uncertain** and is never
  replayed (even if a provider may not have received it).
- For an already completed stage whose text is still required in a future
  handoff, the host must independently retain the exact selected result
  in its own secure storage and explicitly supply
  `recoveryOutputs:[{stageId:'draft',text:exactSelectedText}]` on resume.
  The journal checks the keyed output fingerprint. Missing/changed/extra
  text is refused without starting a new reservation. The new receiving
  stage still requires exact-preview consent and passes the original
  inherited privacy rules. Ordering-only dependencies need no text.
- A stop between stages or a process exit after a committed completion
  leaves a resumable prefix; no active uncertain call is retried. Inspect
  `status()` for restored reservation totals, stages and uncertainty.
  A publication conflict or write/flush failure is fail-closed; reload the
  journal for authoritative local status rather than retrying the call.
  Do not delete reservation files to override this behavior.

The JSON records contain stage identifiers, full-pool usage estimates,
outcome metadata and HMAC-SHA-256 fingerprints. They do not contain raw
prompts, context, responses, approval IDs, journal or provider keys.
Provider key configuration and the custom endpoint configuration are
bound to the workflow by a keyed fingerprint; configuration/key changes
require a separately reviewed new workflow, not resetting the journal.
The key and any separately retained raw outputs remain the host's
responsibility. Provider credential screening is bounded to known keys,
not general secret detection.

Strict durability requires exclusive publication and successful content and
directory synchronization. Some filesystems/platforms (including Windows
configurations where Node cannot flush a directory) do not support this;
strict mode then refuses rather than claiming durability. For workflows
whose targets are **all local**, a host may explicitly opt into
`durability:'process_crash_only'`: unsupported directory synchronization
is accepted, but hard-link publication and content sync still must succeed.
It does not claim protection against host crash/power loss. Neither mode
proves physical media write durability; use trusted stable local storage.

This is a per-workflow journal, not a distributed exactly-once provider
protocol, verified invoice, commercial quota, authenticated user identity,
automatic retry or account-wide budget. A provider may have billed a
request with an unknown result. Deliberate deletion/rollback of an entire
valid journal prefix or compromise of the host/key is outside the
guarantee; no anti-rollback authority is available. The actual persistent
filesystem and key-management behavior of the Agensi host have not been
established, so this host-only module is deliberately excluded from
the isolated marketplace ZIP; the RC96 session/plan commands remain.

## RC98 — offline recovery advice

Run `node scripts/recovery-advice.mjs --plan` with one JSON object on stdin.
It accepts exactly these fields:

- `originalRequest`: the exact previously approved race request, with explicit
  target IDs, providers and models; `originalPlannedAtMs`: caller-retained
  original UTC Unix milliseconds (not in the future). Current configuration
  must still allow reconstructing that plan. No provider calls occur.
- `report`: the original race JSON report, or `null` when dispatch/outcome
  is unknown. The advisor compares ordered result identities, plan mode,
  full output reservation, planned cloud calls and estimates. It recomputes
  any local check from response text rather than trusting the report's
  claimed winner or verification flag. Neither this consistency check
  nor a timestamp authenticates the report. Keep it private.
- `alternatives`: 1–6 mutually exclusive choices `{id,request}`. Each request
  is an independently valid race with explicit targets, the same prompt,
  exact packed outgoing context and caller check/privacy policy, no new
  context recipients and no increased cloud consent. Capability requirements
  and declared accuracy/cascade admission gates must remain intact.
  Prior provider holds, earlier retries with unknown failure details,
  already attempted provider/model pairs, automatic retry in the replacement,
  new recovery holds, weaker circuit thresholds and custom endpoints are
  excluded. A replacement's own fresh plan
  (including prices, dated evidence and current environment) must be valid.
- `limits`: aggregate `{maxCalls,maxCloudCalls,maxOutputTokens,estimatedBudgetUsd}`
  (1–36 calls, 0–36 cloud calls, 1–73728 output tokens, finite USD 0–1000).
  These include the **full original reservation**, including all fallback
  positions, capability-filtered targets and approved retries, plus the full
  cost of one alternative. Unknown estimates refuse; failed requests
  are not refunded. The exact-decimal comparison uses the caller-supplied
  rates and assumed input/output token budgets, not a verified charge.
- `history`: 0–42 unique caller-supplied aggregates
  `{provider,model,attempted,complete,p95LatencyMs}`. Models must be in one of
  the declared requests; custom endpoints are excluded. Counts are 1–1000
  attempts and 0–attempted complete; latency is 0–3600000 milliseconds.
  `minSamples`: 1–1000. `ranking`: `reliability_first` or `cost_first`.
  For each eligible replacement pool, compute the smallest 95% Wilson
  lower bound for completion and largest p95 latency across targets, only
  if all have enough supplied samples. Missing evidence stays unknown.
  The ranking compares completion evidence and exact estimated cost in
  the chosen priority order, then latency and declared order. These
  measurements are neither authenticated nor factual-accuracy evidence.

The output contains classified target findings, reservations, fixed reason
codes, eligibility and ranked alternative IDs, not raw prompts, responses,
references, context or credentials. A complete candidate means no recovery
is needed. Security rejection, cancelled or uncertain dispatch, refusals
and unsupported tool requests require manual review. A timeout or other
provider-level failure excludes that provider from all choices, even if
another target would have been filtered out. The advisor does not generate
replacement requests, probe providers, execute, authorize, or update the
durable journal. Even its first-ranked choice needs independent human
review, a fresh plan and explicit approval; never run the full list.
Reconcile unknown dispatch, retain reservations independently and do not
override RC97's authenticated journal boundary with a caller-supplied
report. No provider billing, truthful response, global quota, authenticated
historical evidence or actual marketplace runtime guarantee is implied.

## RC99 — recent performance monitoring and routing

All steps below are explicitly local/offline until a separately approved race
runs. No background monitoring, automatic collection, new provider queries or
persistent data store are added.

**1. Record a supplied race report.** Send JSON to
`node scripts/performance-monitor.mjs --record`:

```json
{"runId":"run-1","observedOn":"2026-12-28","report":{"results":[{"provider":"ollama","model":"local-model","status":"ok","finish":"stop","latencyMs":120}]}}
```

The date and result are illustrative fixture data, not a real benchmark.
Replace them with an independently retained observation. The output's
`observation` contains only `runId`, `observedOn` and `results` rows
`{provider,model,outcome,latencyMs}`. Finish is classified using the provider's
completion protocol. One sample means one attempted target execution in a
race, not one HTTP call: retry latency is aggregate when reported by the race.
Known terminal results have bounded latency; skipped rows have null latency
and do not count as attempts. A not-called row with recorded attempts is
`uncertain`, counts against completion, and has null latency. No text,
verification claims, credentials or arbitrary error strings are exported;
known configured keys in identifiers are refused. The command does not write
a file or authenticate the date, identity or report.

**2. Analyze a comparable task's recorded observations.** Supply exactly
`{targets,task,evidence,policy}` to `--analyze`, where:

- `targets`: 1–6 explicit `{id,provider,model}` rows (distinct IDs and model
  identities, no custom endpoints).
- `task`: general, code, math, writing or analysis.
- `evidence`: `{schemaVersion:1,task,runs:[observation,...]}`, same declared
  task, 0–1000 runs. Each ID is unique even among expired runs, each model can
  occur once per run, and all rows must match declared identities. Dates
  must be valid UTC calendar days not later than the host's current day.
  Models absent in a run are missing, not assumed successes or failures.
  Do not mix incomparable task populations, model builds or deployment
  configurations; IDs and measurements cannot be authenticated by this tool.
- `policy`: exact fields `asOf` (current UTC date, mandatory approval-day
  pin), `recentDays` (1–30), `baselineDays` (1–90), `minSamples` (5–200
  attempted targets per window), `preferredCompletionPercent` (1–100,
  preference for recent 95% Wilson lower bound), `completionDropPoints`
  (1–100), `latencyIncreasePercent` (1–1000), `minLatencyIncreaseMs`
  (1–3600000). Recent includes today and the preceding recentDays-1 days;
  baseline is the immediately preceding, disjoint window. Older valid
  observations are excluded, not silently substituted for recent data.
  A stale day pin refuses, including execution after UTC rollover.

Results include attempted, complete, incomplete, error, uncertain, skipped
and missing counts; attempt coverage relative to all supplied window runs;
observed completion and, with enough samples, descriptive Wilson intervals.
p95 is nearest-rank over known terminal latencies, including failed calls,
and is null for insufficient samples or any uncertain latency. Completion
drop alarm requires both windows' sample minima, nonoverlapping intervals
in the decreasing direction, and the declared percentage-point decline.
Latency alarm requires both fully measured percentiles and the declared
relative and absolute increase. These are descriptive operational flags;
dependencies, selection bias and differing task populations can invalidate
statistical interpretation. No causal, accuracy or future-quality guarantee.

Order models by recent tier (meets preference with no detected degradation,
degraded but meets preference, below preference, insufficient recent),
then descending recent Wilson lower bound, ascending p95 (unknown last)
and original target order. Missing baseline alone does not establish
stability. `recentHistory` exports the existing RC98 recovery-history row
format for adequately sampled models with a fully known p95 only. The caller
may explicitly reuse that subset for applicable recovery alternatives
without granting approval or replacing RC98's budget and incident gates.

**3. Optional runtime ordering.** Set
`routing:{policy:"recent-performance",task,performanceEvidence:evidence,
performancePolicy:policy}` on a separately approved race request and run
`race.mjs --plan` first. Inspect the ordered pool, dated decision, evidence
coverage and reservations. The new policy neither adds nor removes approved
targets on its own. Capabilities still filter; original full-pool budget,
privacy, consent, retries, recovery, circuit and reference verification
remain binding. Fallback uses the ranked order; parallel may change start
order but not selection of the fastest eligible complete response. Do not
combine with older history, accuracy, difficulty/cascade, task-fit or sticky
session policies, or use this as a factual-quality admission threshold.
Custom endpoints are excluded from this policy since model names do not
identify them. Race CLI keeps its existing 128 KB input ceiling; use a
bounded comparable evidence set fitting that ceiling rather than silently
discarding records. No automatic replan or execution on a new day.

### RC101 provider resilience

Only consistent HTTP response status and success fields establish HTTP error categories; transport exceptions cannot invent HTTP status. All native transports preserve duplicate Retry-After fields as a combined value, which the strict single-hint parser rejects. A malformed, ambiguous, too-distant or inaccessible hint is `retryAfterStatus: "unusable"`, never a zero-delay substitute. No raw header is retained. A valid hint greater than the approved delay ceiling or remaining elapsed budget stops retries. Without a hint, explicit retry backoff is unchanged. The optional provider circuit observes each completed attempt before backoff and takes precedence over retry; in-flight requests are not recalled. Redacted trace metadata includes only the bounded status and seconds, not raw header content. Default execution remains single-attempt, and full call/token/cost reservations remain unchanged. Tested with synthetic provider responses and real loopback HTTP; provider TLS, model behavior, actual billing and marketplace runtime still require separate authorized acceptance.

### RC102 response-processing efficiency and extended retention diagnostics

Strict JSON parsing retains native syntax validation, decoded duplicate-key rejection and exact-number checks where requested. The scanner jumps between quotation marks and tests backslash-run parity; response text is not interpreted or executed. Character counts remain Unicode code-point counts (including lone surrogate units). Lexical comparison still uses NFKC/lowercased words from the first 24,000 UTF-16 code units and first 4,000 token occurrences; only complete candidates participate in the race's comparison matrix. Equal prefixes share a token set only within the current invocation. Full trimmed exact-text groups stay independent of prefix similarity, preserve labels, and never promote incomplete or failed-reference responses. No global answer cache, output truncation, or change to provider dispatch, budget, credential screening or reference checks.

The existing matrix memory gate remains 1,000 rounds / 6,000 real loopback requests, with unchanged forced-GC sampling and thresholds. For a longer local diagnostic, run from the extracted package:

```sh
node --expose-gc scripts/memory-gate.mjs --extended-native-diagnostic
node --expose-gc scripts/memory-gate.mjs --extended-fetch-diagnostic
```

Each explicitly selected mode runs 2,000 rounds / 12,000 requests, samples every 200 rounds, keeps the original heap/external/ArrayBuffer growth thresholds and reports RSS early, middle and late window medians, differences and last-sample span. RSS includes runtime allocator/transport state and remains informational. The distinct extended status and schedule cannot substitute for the standard evidence pair. These are synthetic identical-response fixtures, not live inference or a guarantee of leak absence, memory plateau or production performance; preserve raw measurements and rerun on the target platform. No forced GC is introduced into production requests. Save reports outside the package inventory.

### RC103 — strict evidence-qualified cost routing (opt-in)

For `mode: "fallback"`, choose `routing.policy: "qualified-cost"` with a declared
`task`, explicit `difficulty` (simple, standard or complex), `minAccuracyPercent`,
optional `minSamples` (default 10), dated `evidenceTimeline`, `maxEvidenceAgeDays`
and required `evidenceAsOf` (current UTC date). Supply RC99's
`performanceEvidence` and complete `performancePolicy` for that same task;
its `asOf` must also match the current UTC date. Finally set
`qualification: {maxP95LatencyMs: 2500, maxTargets: 2}` (caller-chosen limits,
1–3,600,000 ms, 1–6 targets).

Admission requires the accuracy Wilson lower bound to meet the threshold, the
recent completion Wilson lower bound to meet `preferredCompletionPercent`, sufficient
samples in both operational windows, fully observed p95 in both windows, recent
p95 at most the explicit bound, no detected completion drop or latency increase,
and a known planned price estimate (local targets use the existing zero API-cost
estimate, not zero hardware/electricity cost). All supplied evidence is validated,
including evidence for capability-filtered targets. No qualified target means
`no_qualified_provider` before dispatch. Static profiles, history, session
stickiness, auto classification, other cascade options and retries are incompatible.

Among qualified targets, exact estimated cost wins, followed by stronger accuracy
bound, completion bound, lower recent p95 and declared order. Only the first
`maxTargets` qualified targets are permitted; an unspecified or failed requested
check never expands the pool. Nonpermitted targets retain the shared dispatch
reason `cascade_not_permitted`. The original full-pool call, token and price
reservations, privacy, consent and recovery gates still apply. Recovery advice
must preserve the policy and operational criteria and cannot loosen its thresholds,
freshness, p95 bound or call cap. Review the aggregate qualification decision in
the plan and obtain explicit approval before any actual call.

Dates, labels, outcome counts and prices are caller supplied, not authenticated;
sample coverage and window metrics are descriptive and may be biased. Neither
completion nor absence of a detected deterioration establishes future accuracy,
latency, stability, or billed cost. No background collection or automatic spending.
