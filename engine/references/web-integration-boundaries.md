# SumAI Web integration boundaries (RC87)

This is a dependency map for a possible future SumAI Web build. It does not change the
packaged Node.js agent, and no web service, hosted backend or browser build exists today.
The aim is to make reuse possible without rewriting working code.

## Portable core

These modules use only standard JavaScript (no `node:` imports, no `Buffer`, no `process`,
no dynamic imports) and import only each other. A browser or server-side web build may reuse
them as they are. `tests/rc87-web-boundaries.test.mjs` fails if one of them gains a Node-only
dependency, and if this list and the test's list drift apart.

- `scripts/completion.mjs` — completion and truncation classification
- `scripts/cost-policy.mjs` — plan cost limits
- `scripts/credentials.mjs` — exact configured-key detection
- `scripts/dense-array.mjs` — dense array validation
- `scripts/estimate.mjs` — token and cost estimates (estimates, not invoices)
- `scripts/metrics-data.mjs` — metric record validation
- `scripts/plans.mjs` — commercial plan definitions (business rules; unchanged in RC87)
- `scripts/policy.mjs` — routing policy validation
- `scripts/pricing.mjs` — versioned price catalog, freshness and per-category cost
- `scripts/privacy-policy.mjs` — privacy policy validation and target admission
- `scripts/providers.mjs` — provider catalog and capabilities
- `scripts/recovery.mjs` — recovery option validation
- `scripts/release-info.mjs` — release identity
- `scripts/request-data.mjs` — accessor-free request snapshots
- `scripts/resilience.mjs` — circuit breaker and retry validation
- `scripts/schema-check.mjs` — bounded JSON Schema subset
- `scripts/strict-json.mjs` — strict JSON parsing

## Node-bound

Everything else depends on Node.js and stays in the agent package:

- Transport and network: `cloud-network`, `local-network`, `network`, `transport-body`,
  `input-body`, `response-body`, `sse` (use `node:http(s)`, `node:dns`, `node:net` or `Buffer`).
- Orchestration with CLI wrappers: `race`, `judge`, `combined`, `route` (through
  `accuracy-profile`), `verify` (uses `node:vm` for the limited JavaScript check),
  `judge-calibration`, `debate`, `quality-audit` and `task-orchestrator`. Their pure logic could be separated later; RC87
  deliberately does not move code.
- Storage and publication: `atomic-storage`, `exclusive-publish`, `history`,
  `usage-accounting`, `trace-export`, `host-*`, `integrity`.
- Licensing and payments: `license`, `payments`, `commercial-gate` (use `node:crypto`).
- Execution: `isolated-test` (spawns a permission-restricted Node child).
- Release tooling: `evidence-*`, `preflight`, `doctor`, `support-report`, `memory-*`,
  `transport-profile`, `benchmark`, `http-soak`, `resource-check`, `quickstart`, `test-all`.

## Rules for a future web build

- A web build must not receive provider credentials in the browser. Provider calls belong on a
  server the operator controls, under the same consent, privacy-policy and budget checks.
- Privacy admission (`privacy-policy.mjs`) and pricing (`pricing.mjs`) must run before any
  dispatch, exactly as `race.mjs` does, so fallback, retry and judge calls stay covered.
- Commercial plan rules in `plans.mjs` are shared, not reimplemented.
- Filesystem publication guarantees (hard-link exclusivity, directory claims) are specific to
  the local agent; a web backend needs its own storage guarantees and must state them
  separately.
- No hosted endpoint, account system or payment flow is implied by this document.
