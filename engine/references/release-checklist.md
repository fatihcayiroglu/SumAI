# SumAI Agent 1.0-rc75 — release acceptance gates

Not a commercial release. No marketplace submission, no provider credits, no signed distribution, no bundled keys. Node.js 22+; no third-party npm runtime dependencies. Seven provider adapters; at most six original race targets and one explicitly approved separate judge. The package can operate without Agensi-specific tools or a seller-hosted service.

| Gate | Evidence / required work |
|---|---|
| Regression suite | Run every test; no skips or expected failures. Local HTTP fixtures and simulated provider responses are not live API acceptance. |
| Package integrity | Check archive extraction, exact payload inventory and unsigned hashes. Independently publish a trusted release digest and establish signing before claiming authenticity. |
| Real APIs | For each advertised provider, use an approved buyer-managed account/model; verify response format, completion, usage, error handling, privacy, charges and timeouts. Record actual model IDs and dates; never log keys or private prompts. |
| Platform runtime | Install and invoke on real Claude Code, Codex and Cursor environments. Test agent permission prompts, stdin, Node version, network access and error output. |
| Agensi | Verify current seller terms, format and allowed networking; upload only after owner approval and marketplace checks. No claim of acceptance until confirmed. |
| Security | Independent review of prompt injection, credential handling, DNS/TLS trust, custom endpoint, dependency/runtime and local file boundaries. Fix findings and rerun tests. |
| Financial controls | Validate estimates against real usage; document that neither the race nor combined planner offers an enforced invoice cap or cross-run ledger. |
| Evaluation | Compare on independent labeled tasks, include failures and uncertainty; an LLM judge is advisory. No accuracy improvement claim without evidence. |
| Custom history | Keep custom reports out of persistent history until endpoint-scoped identity, privacy and migration tests are designed. |
| Licensing and seller documentation | Owner must confirm rights and commercial license, support scope, disclosures, refund terms and payment/tax arrangements. No license chosen on owner's behalf. |

Do not publish automatically. Obtain owner approval before store submission or billable model testing. Record evidence and unresolved issues rather than marking gates complete based on simulated tests.

RC6 evidence and status: see `rc-validation.md`. Marketplace copy is a draft in `marketplace-draft.md`; no terms or license have been accepted.

RC6 forced-GC comparison provides limited retained-heap evidence; RSS and heap still vary and a sustained production-load/leak gate remains open. Internal review is not an independent security audit.

RC7 adds an offline labeled evaluator and synthetic demonstration. Independent real-model accuracy and live host/API gates remain NOT RUN; the new evaluator is infrastructure, not proof of model quality. See `evaluation.md`.

RC8 adds opt-in accuracy-informed scheduling based on user-supplied aggregate labeled outcomes. Synthetic tests validate ordering and fallback, not a live improvement in accuracy. No release gates for live APIs, hosts, licensing, independent audit, memory leak absence or marketplace acceptance are closed by this change.

RC9 adds an opt-in single-model acceptance smoke tool (offline plan by default) and an inactive OS regression CI template. The Linux fixture suite does not close live provider or agent-host gates. See `live-acceptance.md` for the procedure and evidence requirements.

RC10 hardens response envelopes, checks reported output reservations after receiving responses, and detects exact configured credentials escaped in standalone JSON. This does not close the financial, independent-security or live-host gates. See `start-here.md` for concise operator instructions.

RC11: use `node scripts/preflight.mjs` for compact offline evidence per extracted release and OS/runtime. A successful result is not live provider, agent host, independent security audit, billing, memory-leak or commercial approval evidence. Duplicate JSON fields are now rejected at operational boundaries; general prompt injection and semantic validation remain open limitations.

RC13 exact archive passed the nine-runtime GitHub Actions matrix including bounded memory retention; see `rc-validation.md`. RC14 requires its own matrix run. The new `host-layout.mjs` is a read-only preparation/check tool, not actual agent execution evidence. Independent security review and actual host/provider acceptance remain mandatory.

RC15 adds explicit project-scoped installation and exact release test count enforcement. Layout and copy tests are not actual agent execution or independent security acceptance.

RC16 adds an opt-in batch smoke planner/executor for up to seven distinct providers. Run the complete final candidate matrix after feature freeze; intermediate development uses targeted regressions. RC14 is the latest independently observed successful matrix in this development sequence. RC15 and RC16 have not completed their own nine-environment matrices. No live provider or actual agent invocation is implied by these results.

### Canonical decimal budget aggregation (RC18)
Race, combined review and batch acceptance now sum the canonical decimal representations of the individually calculated estimates using integer decimal arithmetic. Combined review uses the individual target estimates rather than the rounded displayed race subtotal. Budget comparison occurs before dispatch and before conversion of the aggregate back to a Number for display. Individual estimates, rates and token assumptions remain approximate; observed estimates are unchanged, displayed totals can round, and no hard invoice or cross-run spending cap is promised.


### Explicit configuration limits (RC22)
Omit an optional limit to use its documented default; JSON `null` is not a valid substitute. Race token, timeout, mode, cloud-call, total-call, total-output, concurrency and rate fields, numeric reference tolerance, and judge/smoke token and timeout fields reject explicit null before dispatch. Existing zero-valued limits retain their original validation. No changes to estimated-cost guarantees or cloud consent requirements.

### Endpoint identity and observed-performance routing (RC23)

Custom endpoints remain available for explicitly approved ordinary requests. Do not use `custom` provider/model observations in `observed-performance` history: a model name alone does not identify a custom service or endpoint. Such entries are rejected before any dispatch, consistently with history exports and observed-accuracy profiles. A custom target without history remains eligible as an unmeasured target, after sufficiently sampled targets. Use `given-order` to preserve explicit ordering. Nonempty `capabilities` cannot be combined with `observed-performance`; use `task-fit` separately. Operational history remains user-supplied, unauthenticated and not a measure of factual accuracy.

RC24 bounds expanded payload size to 50,000,000 bytes in aggregate before payload hashing and limits relative paths to 240 characters. The existing 8,000,000-byte per-file cap remains. Use a short trusted extraction path; this is not an archive-extraction sandbox, a Windows absolute-path guarantee or a publisher signature.

RC25 uses a single release identity and adds manifest SHA-256 to offline integrity evidence. Preflight and memory gate bind to that identity; the memory gate verifies the package before running. `evidence-pair.mjs` validates unsigned report consistency against the current package and recalculates retention; it cannot authenticate provenance or certify live API/host execution. The final matrix must use this version's reports, not older RC evidence.

- At final freeze use `scripts/evidence-matrix.mjs` with all nine report pairs and independently inspect actual CI jobs and logs. Pinned runtime versions: 22.24.0, 24.24.0, 26.15.0. Report consistency is not provenance or commercial approval.

RC29 adds an installed CLI smoke check for each host layout (`scripts/host-smoke.mjs`). A pass verifies only the installed offline commands, not the host application itself. Require actual agent discovery and invocation separately before claiming tested host support.

RC41: recovery incident lists must be dense, with exactly four own enumerable data fields (`provider`, `category`, `untilMs`, `allowProbe`). Inherited, hidden and accessor-backed incident fields are rejected before dispatch. This closes a direct JavaScript input issue; JSON usage and valid recovery decisions are unchanged. It is not a sandbox for hostile JavaScript proxies.

RC48 optional transport diagnostic: `node scripts/transport-profile.mjs` measures both generic fetch and the real native Ollama HTTP adapter against the same synthetic loopback fixture (2,400 requests total). Store the output outside the package. No new performance acceptance threshold; the existing retention gate and full matrix remain required.

RC49 optional native retention diagnostic: `node --expose-gc scripts/memory-gate.mjs --native-diagnostic` runs 1,000 rounds (6,000 local HTTP requests) through the native Ollama transport with the same forced-GC sampling schedule and provisional thresholds as the existing fetch-based gate. It has a distinct status and cannot replace the required matrix memory report. No live inference or cloud calls; the fixture port is remapped. RSS remains informational. Save reports outside the extracted package.

RC50: the final matrix collector reads a fixed nine-folder artifact layout and validates the complete set against the current extracted manifest. It is an offline, read-only convenience tool, not CI execution or report authentication. The final matrix remains NOT RUN for RC50. See `start-here.md` for artifact names and command. The existing CI template is a regression-only example, not the final matrix workflow.

RC51: `evidence-run.mjs` creates one report pair for an exact pinned platform/runtime, outside the package, after successful preflight and memory commands. `ci-final-template.yml` is a separate manual-only private workflow template for nine jobs plus collection. The older regression-only template remains unchanged. Review action versions and pin immutable SHAs before deployment. No workflow has been installed or executed; full matrix and independent provenance verification remain open.

RC52: Both inactive CI templates pin official action releases by full commit SHA; see `ci-action-pins.md`. The final workflow rejects reruns in both jobs to avoid mixed artifact attempts. This is static template validation, not a successful GitHub Actions run.

RC54: local support diagnostic and buyer data-handling/support documentation are included. These do not establish an approved privacy policy, license, support commitment, real provider acceptance or marketplace approval. Owner decisions and independent review remain required.

Evidence pair writer validates the exact serialized JSON before creating report files; this does not authenticate report origin.

RC58: the host layout CLI requires exact source-release manifest and payload-count equality, as does the installer after copying. The installed CLI smoke uses the same source-match verifier. The lower-level layout-only API remains available for fixtures. Unsigned digests do not authenticate the publisher; actual agent discovery and invocation are still required.

Package verification requires ordinary files with exactly one hard link (including MANIFEST.sha256). Use fresh extraction or independent copies, not hard-linked release trees. This does not protect against concurrent filesystem changes or authenticate the publisher.

RC65: upgrade and rollback refuse occupied rename targets, including empty directories, under the existing stopped-writer contract. The read-only upgrade-status command classifies the three known slots against two independent verified release trees. This is not crash recovery automation, a transaction journal, or a guarantee against concurrent changes.

RC65 additionally rejects ACE labels that fail actual Unicode decoding and canonical re-encoding on the installed Node runtime; this does not authenticate domain ownership.


### Offline installation lifecycle diagnostic (RC65)

Run `node scripts/host-lifecycle.mjs` from the trusted extracted release. It creates temporary projects for Claude Code, Codex and Cursor layouts and a minimal synthetic previous release. For each layout it verifies installation, staged upgrade, backup and staged slots, installed offline CLI planning, removal, restoration planning and execution, final removal, and preservation of a sibling and backup. It deletes its own temporary fixture on exit and accepts no project path or other arguments. Save the JSON report outside the package. This does not run actual agent applications, contact providers, simulate a crash, or establish cross-platform or publisher acceptance.

RC102 optional extended retention diagnostics: `node --expose-gc scripts/memory-gate.mjs --extended-native-diagnostic` or `--extended-fetch-diagnostic` run 2,000 rounds / 12,000 synthetic loopback requests using the explicitly selected transport. They retain the original heap/external/ArrayBuffer thresholds and report descriptive RSS windows, not a demonstrated plateau. Distinct diagnostic statuses cannot satisfy standard 1,000-round evidence acceptance. No production GC, network to cloud providers, or real inference.
