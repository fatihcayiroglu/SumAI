# SumAI Agent 1.0-rc35 — Acceptance evidence and operator checklist

Release status: engineering candidate; commercial publication blocked. Existing web repository not modified.

## Verified locally

- Node.js 22.16.0 on Linux; dependency-free runtime.
- Baseline 0.9: 130 tests pass; the 130 previous test cases retained in RC1 (four mock test files corrected to include the final Ollama `done:true` flag).
- RC1: seven loopback HTTP contract fixtures, eight incomplete/blocked/tool/refusal regression cases and three Gemini accounting cases. All new tests use synthetic credentials. HTTP fixtures explicitly redirect test requests to ephemeral loopback listeners via injected test fetchers; production endpoints are unchanged.
- The code review in this iteration inspected the routing, response parsing, budget, judge, history, recovery, review, doctor and integrity modules. Findings repaired: cross-protocol completion acceptance, missing final Ollama flag, mixed tool/text and refusal selection, and missing Gemini thinking-token accounting. This is an internal review, not an independent exhaustive security audit.
- The fixture `42` checks response plumbing, not independent LLM accuracy. No comparative live quality claim.

## RC2 evidence

- All 148 RC1 tests retained without edits; 21 new regression tests (169 total).
- Hardened usage accounting for cached tokens and inconsistent totals; unknown costs remain unknown. Two-rate estimates do not cover every billing category.
- Rejected invalid UTF-8, duplicate judge model identities, inconsistent HTTP dates. CLI reports no eligible candidate as exit 2.
- Five independently specified arithmetic reference pairs verify rejection of incorrect numerical fixture answers. These are not real model benchmarks.
- Internal review only; no independent security audit, real provider credentials or marketplace invocation.

## Live API validation (not run)

For each provider: OpenAI, Anthropic, Gemini, DeepSeek, Groq, Ollama and custom. Confirm the exact account, model, region, endpoint, data policy, and pricing independently. Use a non-sensitive prompt such as `Return only the number 42.` Use a single target and a limited output budget. For cloud, obtain explicit approval and provide independently verified rates; use environment-only buyer credentials. For local, ensure the selected model is installed and the daemon does not proxy to a cloud model.

Example PowerShell, local only (replace the example model with your installed local model):

```powershell
$request = @{prompt='Return only the number 42.';targets=@(@{id='local';provider='ollama';model='llama3'});allowCloud=$false;maxTokens=64;maxTotalCalls=1;maxCloudCalls=0;timeoutMs=30000;check=@{kind='number';expected=42}} | ConvertTo-Json -Depth 8 -Compress
$request | node scripts/race.mjs --plan
# Only after reviewing the plan and confirming local execution:
$request | node scripts/race.mjs
```

Check actual response status, finish reason, verification, model, latency, usage, and any observed estimate. Never retry a billed request blindly. Separately test two approved targets, partial failure, and explicitly authorized judge review. Record date, platform, model ID, test outcome and non-sensitive token counts; no keys or private prompts. Compare billing with provider records when available. Do not deliberately exhaust quotas or provoke unauthorized API failures.

| Gate | Status |
|---|---|
| Local regression and HTTP contract fixtures | PASS on Linux |
| Live provider API validation (7 adapters) | NOT RUN |
| Actual local Ollama inference | NOT RUN |
| Windows/macOS runtime | NOT RUN |
| Real Codex, Claude Code, Cursor skill invocation | NOT RUN |
| Independent labeled quality evaluation | NOT RUN |
| Independent security audit | NOT RUN |
| Custom endpoint-scoped persistent history | DEFERRED; excluded |
| Commercial license and rights confirmation | OWNER DECISION REQUIRED |
| Agensi review, tool integration and marketplace acceptance | NOT RUN |

Do not claim 1.0 final or publish until applicable gates are evidenced. Package checksum is unsigned; verify it via a separately trusted channel. No invoice cap, no truth guarantee and no bundled AI credits.

## RC3 evidence

- All 169 RC2 tests passed unchanged; 19 new cases passed (188 total), no skipped or failed tests.
- Added an IPv4-only, direct TLS custom transport with one validated DNS result pinned in the connection lookup callback. The TLS hostname and certificate validation are retained. Mixed private/public IPv4 answers fail closed. The custom transport rejects redirects and compression; test cases exercise a simulated DNS and HTTPS transport, not a live handshake.
- Added a decoded candidate length limit, and avoid blocking on cancellation of failed/oversized streams. A six-target loopback HTTP stress fixture with concurrency two confirms the resource and scheduling boundaries for that scenario. No maximum-RSS benchmark was conducted.
- Portable test runner `node scripts/test-all.mjs` enumerates files without shell globs. Linux tested; Windows/macOS still need execution. No CI workflow was pushed or run.
- No external API requests, commercial license approval, marketplace submission or agent-host execution. Network filtering is a defense in depth, not a sandbox; IPv6-only custom providers are deliberately unsupported. Existing web repository untouched.

## RC4 evidence

- RC3 archive digest verified; 188 existing tests retained unchanged. Eight additional tests cover the local quickstart, CLI errors, strict UTF-8 input and a repeated synthetic workload (196 total).
- Local quickstart emits only a bounded, validated request. No installation, model discovery, model downloads, configuration writes or network calls.
- Race, judge and combined JSON input decoding rejects malformed UTF-8 instead of silently replacing bytes.
- Standalone synthetic resource fixture executed on Linux/Node 22.16.0: 20 rounds, 120 simulated responses of 85,000 characters, peak concurrency two. P50 22.70 ms, P95 52.65 ms, process peak RSS 80,160 KiB (78.28 MiB). No actual model inference or external API; memory and timing are specific to this run, not guarantees or leak proof.
- License decision worksheet added. It grants no rights and does not select a license for the owner. No marketplace submission or external testing performed. Existing web repository remains unchanged.

## RC5 evidence

- Verified the RC4 archive digest and reran all 196 tests before editing. Retained all prior test files unchanged; 14 added regressions passed (210 total).
- Exact bounded decimal comparison prevents underflow-to-zero and floating-point rounding false positives in candidate checks. References remain parsed JSON numbers, so original reference precision is not guaranteed.
- Strict UTF-8 decoding in history/benchmark, benchmark secret and model-ID validation, rejection of unknown benchmark CLI flags, immutable validated price snapshot for a running request, and fail-closed handling of malformed custom response headers.
- Executed 100 rounds of six synthetic responses via real loopback HTTP on Linux Node v22.16.0: 600 successful calls, peak concurrency 2, 85,000 characters per response; round P50 32.75 ms, P95 44.68 ms, process peak RSS 120,892 KiB (118.06 MiB). Sampled RSS rose from 70,615,040 bytes (round 10) to 122,392,576 bytes (round 100). This is a short repeated workload, not a production soak or proof of a memory leak/absence; further profiling remains open.
- Internal targeted code review, not an independent audit. No live provider calls, actual model inference, marketplace review, platform-host tests, commercial license approval or GitHub writes. Custom endpoint-scoped history remains excluded. No claims of API accuracy or marketplace acceptance.

## RC6 evidence

- RC5 ZIP digest verified and all 210 tests passed before changes; existing tests unchanged. Ten new tests verify equivalence to the earlier lexical diagnostic algorithm, bounded prefixes, Unicode normalization and code-point counts, candidate order and exact agreement. Total 220 tests.
- Token sets computed once per candidate, each pair computed once, no temporary union set or spread character array; exact-match trimming reused. Comparison meaning and candidate selection unchanged.
- Identical memory-profile fixture executed in separate Linux/Node 22.16.0 processes against RC5 and RC6: 200 rounds, 1,200 successful loopback HTTP requests each, six 85,000-character responses per round, peak concurrent requests two. RC5 P50/P95 30.92/39.52 ms, peak RSS 97,144 KiB; RC6 19.57/26.81 ms, peak RSS 93,372 KiB. Forced-GC heap at round 20/200: RC5 8.70/9.29 MiB; RC6 8.70/9.17 MiB. Final sampled RSS after GC at round 200 was 88.87 MiB for RC5 and 91.06 MiB for RC6. Single run per version, with GC every 20 rounds; no production or leak-absence guarantee.
- Live model APIs, actual host/platform runs, independent security and quality assessments, commercial licensing and Agensi acceptance remain open. No external API billing or GitHub writes.

## RC7 evidence

- RC6 archive SHA-256 verified and all 220 tests rerun before editing. Existing test files retained unchanged; 18 new regression cases passed (238 total).
- Added offline reference evaluation independent of runtime candidate check flags, latency-based selection and advisory judge. Explicit numeric/exact-text references; provider-specific completion, target identity validation, missing/failed task accounting, complete-only and all-case accuracy, and provisional-selection accuracy. Reports and case linkage are user supplied and unauthenticated. No general semantic scoring or functional code execution.
- Included eight hand-authored reference tasks and explicitly synthetic response reports, including a missing case, incorrect answers, incomplete and failed calls. The fixture tests evaluation mechanics only; it is not a model benchmark. Real API/host validation, independent labeled evaluation and security audit, licensing, memory-leak gate and Agensi approval remain open. No external API requests or GitHub writes.

## RC8 evidence

- RC7 archive digest verified and all 238 tests passed before editing. All previous test files retained unchanged. Added 22 regression tests, total 260.
- Offline accuracy profile builder projects evaluator outcomes without prompts or answers. Rejects normalized duplicate prompts, custom endpoint identities, malformed profiles, duplicate identities, incompatible tasks, unapproved targets and inconsistent counts. Minimum sample floor of 10 observed attempts and shared case count; missing and not-called are not attempts. Only sufficiently sampled targets reorder in their existing slots by all-case correct count. Ties preserve order. Default routing and latency-based parallel selection unchanged; fallback and consent tested using simulated responses.
- Profile data is unauthenticated; manual fabrication, semantic duplicates, stale models and dataset bias remain possible. No live provider calls, independent quality claim, commercial approval, GitHub writes or agent-host tests. Existing memory and security gates remain open.

## RC9 evidence

- RC8 ZIP digest verified and all 260 tests rerun. Previous test files unchanged; 18 new tests pass (278 total).
- Single-model acceptance utility defaults to no-network planning; explicit execution mode and cloud consent/rates/budget are required. One fixed numeric reference, no retries, no raw answer in report. Correct, incorrect, truncated, quota, invalid input, CLI and one real loopback HTTP scenario tested. No external provider called.
- Reject HTTP 200 payloads with top-level error fields or non-object JSON, even when text is present. Attempt stream cancellation on read failure or size rejection before releasing reader lock. Regression tests confirm no winner on malformed or interrupted responses.
- Inactive cross-platform CI template for Linux, Windows and macOS with Node 22/24; only Linux Node 22.16.0 ran in this session. No GitHub changes, independent audit, live inference, host acceptance, license decision or marketplace approval. Existing memory and security gates remain open.

## RC10 evidence

- RC9 archive SHA-256 and package manifest verified; all 278 baseline tests rerun. Previous test files unchanged. Added 28 tests (306 total), including a real loopback acceptance fixture.
- Reject ambiguous multi-candidate responses and contradictory explicit roles, invalid message shapes, malformed Gemini parts, malformed Anthropic text blocks and malformed tool lists. Missing optional role fields remain supported for compatibility. This is targeted validation, not full schema conformance for every provider.
- Report `reported_output_limit_exceeded` if normalized output usage exceeds the request reservation; no candidate or advisory verdict from that response. Unknown usage remains unknown. This post-response check cannot stop or refund charges and does not guarantee that reported usage is truthful or complete.
- Detect exact configured keys in escaped string tokens of valid standalone JSON, including duplicate keys and large inputs, without executing text. Does not detect arbitrary secret transformations or encoded secrets embedded in non-JSON text.
- Added compact cross-platform start guide; no live APIs, real local inference, independent security audit, Windows/macOS execution, agent host checks, licensing or Agensi acceptance. No GitHub writes. Linux Node 22.16.0 only. Ollama, Codex, Claude and Cursor executables not found on PATH in the test environment. Existing memory investigation remains open.

## RC11 evidence

- Verified RC10 archive SHA-256 and manifest; reran 306 baseline tests. Previous 306 test cases retained without edits. Added 36 tests (342 total).
- Strict iterative JSON key validation rejects duplicate names (including escaped-equivalent names) in eight input CLIs, provider response envelopes and structured judge verdicts. The original JSON syntax-only candidate check retains its semantics. This prevents silent last-key-wins ambiguity, not every malformed schema or prompt injection.
- Added portable offline preflight: manifest verification, Node runtime check, fixture local plan, credential-minimized child process and regression summary checking with no skipped/todo/cancelled cases. Tested Linux Node 22.16.0; Windows/macOS execution remains unverified. Report is unsigned and local-only; not proof of actual inference or authentication.
- No external model calls, real local model inference, independent audit, platform-host test, owner license decision or marketplace approval. No GitHub writes. Memory investigation remains open.

## RC12 runtime compatibility patch

- RC11 on Node 24.11.1: 342 regression tests passed; preflight failed because the default reporter emitted spec rather than TAP.
- Force TAP reporter explicitly in the portable runner, preserving strict preflight checks and all previous test cases. Add a subprocess regression for reporter selection.
- Expand the example CI matrix to Node 22/24/26; this template is not a completed CI run.
- Latest patched Node 22/24/26 versions require independent testing. No live API, agent-host, or marketplace acceptance is implied.

## RC13 evidence

- RC12 baseline integrity and 343 tests verified locally. RC12 GitHub Actions run 49794689382 at commit 4f2f0d89db5e256addbc756be40d5db90302dd9a completed all nine jobs and the common acceptance job successfully. This evidence applies to RC12, not RC13.
- Added a 1,000-round retention gate with six synthetic responses per round, loopback only, concurrency two. Fixed provisional limits: 8 MiB retained heap, 8 MiB ArrayBuffers, 16 MiB external memory growth; compare medians of rounds 200–400 versus 800–1,000 after forced GC. RSS is informational. 15 new regression cases, 358 total; previous tests unchanged.
- Linux Node 22.16.0 and 24.11.1 each completed 6,000 fixture requests and passed the retention gate. Heap median changes +751,672 and -364,600 bytes respectively; ArrayBuffers and external median changes zero. RSS medians increased, particularly on Node 24. This does not establish absence of leaks or production capacity. Single run per runtime; thresholds are provisional engineering choices.
- RC13 exact archive needs its own nine-platform matrix. Real provider inference, actual Claude Code/Codex/Cursor host verification, independent security review, licensing and marketplace approval remain open. No paid provider calls or publication.

## RC14 evidence

- RC13 GitHub Actions run 49796657587 at commit 9821fcd8c8f94d043adf7273861385483fdc162c completed all nine platform/runtime jobs and the common acceptance job successfully. 358 tests per environment, 6,000 synthetic HTTP calls per environment. Applies to RC13 only.
- Verified RC13 archive digest; 25 new portable-path and read-only skill-layout regression tests, 383 total. Prior test files retained unchanged. Reject ambiguous extracted file paths across case-sensitive and case-insensitive platforms, reserved Windows device names and trailing dots. No claim about arbitrary ZIP extractor security or TOCTOU protection.
- Added project-scoped layout plan/check for Claude Code, Codex and Cursor. Fixture tests do not launch agents. Actual host discovery, execution, permission behavior, live provider calls, independent audit, licensing and marketplace approval remain open.
- RC14 exact archive requires a new nine-environment CI run. No public or private repository writes in this session and no billable API calls.

## RC15 evidence

- RC14 run 49797989743, commit 99c76e485b1897670e656a06a799dce6a18d16b1: all nine platform/runtime jobs and acceptance succeeded (383 regressions and 6,000 synthetic HTTP calls per environment). Applies only to RC14.
- RC14 digest and 383 baseline tests verified locally. RC15 rejects unexpected empty directories and bounds total inventory entries to 400 and files to 200, traversed using streaming directory iteration. Manifest checks remain unsigned; trusted stable filesystem required.
- Added opt-in non-overwriting project installation for Claude Code, Codex and Cursor, with rollback of a newly created skill directory on failure. Parent folders may remain. Actual agent discovery/invocation, live providers, independent security review, owner licensing and marketplace acceptance remain open.
- Added 19 regression cases (402 total), including full package installation in three disposable projects. Previous test files unchanged. RC15 needs its own nine-environment CI run. No billable API calls or repository writes.

## RC16 development evidence (not a release acceptance)

- RC15 archive SHA-256 verified. Preserved all 402 prior tests byte-for-byte. Added 14 focused batch smoke cases (416 tests in the package); only the 14 focused cases are run for this development iteration, as requested. Full regression, retention, nine-environment matrix and commercial acceptance deferred to final candidate.
- Batch default is offline planning. All selected configurations, individual cloud permissions and estimates, aggregate permissions, call limits and total estimate validated before dispatch. One model per provider, sequential calls, no automatic retries. Tests use injected synthetic responses, including seven distinct providers. No live API calls or agent execution. Exact decimal comparison of canonical single-plan estimates does not remove underlying pricing/token uncertainty.
- No repository writes, publication, independent security audit or license approval. RC14 matrix evidence remains valid for RC14 only. Final candidate must be tested separately.

## RC17 development evidence (not a release acceptance)

- RC16 ZIP SHA-256 and its extracted manifest verified. All 416 previous tests retained byte-for-byte; 17 new tests, 433 total inventory. Ran 144 affected regression cases (including all 17 new cases) successfully on Linux Node 22.16.0; full matrix and retention deferred at owner request.
- Shared provider-specific completion/truncation rules across race diagnostics, review, benchmark and reference evaluation. Historical reports with foreign-protocol completion codes now count as incomplete, not completed/check-passed. Historical snapshots remain readable; recompute summaries from the raw snapshot, as previously exported aggregate counts cannot be retroactively corrected. No claims of authenticated historical observations or general quality.
- No live API requests, agent host execution, independent security review, repository writes, license decision or marketplace approval. RC14 full matrix evidence applies only to RC14. Final candidate needs full tests on all nine environments.

## RC18 development evidence (not final release acceptance)
- RC17 ZIP digest and extracted manifest verified. Added 15 regression tests (448 total inventory). One prior test assertion in release.test.mjs intentionally changed from binary floating-point sum to explicit correct decimal subtotal and total; all other previous tests remain byte-identical.
- Exact aggregation of canonical Number estimates prevents false rejection at decimal budget boundaries and false acceptance when the floating-point sum rounds down. Applied to race, combined review and batch acceptance. No change to the provider rate or token estimation method; displayed numbers may still round.
- Targeted test run: 179 tests, Linux Node.js 22.16.0, all passing, zero skipped, cancelled or todo. Final complete suite, nine-environment CI and memory gate deferred at owner's request. No live calls, independent audit, host execution, commercial approval or GitHub changes.

## RC19 development evidence (not final release acceptance)

- RC18 archive digest verified. Extracted prior manifest verified before packaging; all 448 previous test cases retained with unchanged test files. Added 16 regression cases (464 total inventory).
- Shared exact-credential scanner now checks standalone JSON in original race prompts and individual judge question/candidate texts before dispatch, as well as candidate responses. Includes escaped property names, overwritten duplicate values, nested arrays and root strings. Existing literal-match behavior retained. Tests explicitly assert zero transport calls on rejected inputs for local/cloud races and advisory judge. Narrow detection only; does not identify arbitrary encodings, JSON fragments in prose or all private data.
- Focused run on Linux Node.js 22.16.0: 135/135 passed, zero failures, skipped, cancelled or todo. Complete regression, memory and nine-environment matrix remain deferred to final candidate per owner. No live API calls, host execution, GitHub changes, independent audit, licensing or marketplace approval.

## RC20 development evidence (not final release acceptance)

- RC19 archive SHA-256 and extracted inventory verified. The archive was used as the baseline because its separate working directory had a modified SKILL.md. Preserved all 464 prior regression cases byte-for-byte. Added 20 tests (484 total inventory).
- Observed cost accounting now rejects malformed, contradictory or unsupported nonzero usage details in recognized OpenAI-compatible, Gemini and Anthropic fields. Known text-only modality counts, bounded reasoning counts and zero-only extra categories can preserve the estimate. The answer remains eligible independently of cost availability. This policy is conservative, not a comprehensive current-provider billing schema or an invoice guarantee.
- Linux Node.js 22.16.0: 150 affected tests passed, no failures, skipped, cancelled or todo. Full regression, retention and nine-environment matrix deferred at owner's request. No live calls, host execution, independent audit, licensing, marketplace approval or repository writes.

## RC21 development evidence (not final release acceptance)

- RC20 archive SHA-256 verified; all 484 previous test cases retained without changes.
- Added 18 tests for strict candidate JSON, nested and escaped duplicates, valid distinct keys, deep nesting, fallback, parallel selection and review eligibility. Focused related suite: 151/151 passed on Linux Node.js 22.16.0; zero failed, skipped or cancelled. Total test inventory: 502; full suite and cross-platform matrix deferred at owner request.
- Existing judge duplicate-key diagnostic preserved. JSON checks are not schema or truth validation; unchecked text is unaffected. Historical JSON check results may reflect earlier, looser semantics.
- No live providers, host execution, independent security audit, license approval or commercial submission. No GitHub writes.


## RC22 development evidence
- Verified RC21 archive digest. Reject explicit null limits before dispatch across race, policy, judge, single/batch acceptance and reference validation. Missing fields retain documented defaults.
- Added 18 tests; all prior 502 tests byte-identical. Related suite: 180/180 passed, zero failures/skips/cancellations. Total inventory 520. Full matrix deferred at owner request.
- No live inference, real agent invocation, independent audit, billing guarantee or commercial approval.

## RC23 development evidence

- Reject unscoped custom endpoint performance observations and silently ignored capabilities in observed-performance routing. No change to ordinary custom endpoint use or cloud authorization.
- Added 10 regression cases; all previous 520 tests byte-identical. Targeted suite 96/96 passed on Linux Node.js 22.16.0. Inventory: 530 tests; full regression, platform matrix, live API/host execution and independent security audit deferred or outstanding.

### RC24 development scope
- Added aggregate expanded-payload limit and bounded portable relative paths. Checks occur after extraction, before payload hashing/installation. No extractor protection or independent audit claim.
- Eight new focused regression cases, including exact aggregate limit and one-byte overflow. Expected inventory: 538 tests. Full nine-environment matrix deferred until final candidate.

## RC26 focused verification

Added a nine-environment offline report consistency validator, with 15 new tests. Full CI intentionally deferred. No live provider or host execution, independent audit or commercial approval. Pinned versions are the previous verified matrix, not a claim about current releases.

## RC28 development evidence (not final acceptance)

Response-body accumulation uses geometric growth capped at 2,000,000 bytes instead of retaining an array of chunks followed by concatenation. The zero-filled backing buffer avoids uninitialized bytes; the returned view includes only received bytes. UTF-8, strict JSON, size limits and nonblocking cancellation remain enforced. Twelve new regressions cover fragmented Unicode, 100,000 single-byte fragments, the exact size boundary, malformed chunks, empty bodies, cancellation and reader lock release. This is a bounded accumulator improvement, not an end-to-end memory benchmark or an independent security audit. The full nine-environment matrix is deferred to the final candidate by owner preference.

## RC29 development evidence (not final acceptance)

Installed-copy CLI smoke is a separate gate from actual agent execution. The source and installed manifests must match. Three subprocess plans run using the installed code, with a credential-free environment, no shell, bounded time/output and a local fixture model. Tampered and different self-consistent manifests are rejected. Node.js 22.16.0 / Linux focused suite: 78 tests, all passed; 8 new tests, release inventory 600. The full nine-environment matrix remains deferred. Actual host discovery, live providers, independent audit and commercial approval remain open.

## RC30 local transport

Dedicated direct HTTP agent, fixed numeric loopback address, refusal of alternate URLs, redirects, invalid headers and non-identity response encoding. Retains timeout and HTTP status handling. 14 new tests, 614-test inventory. This does not verify the local listener’s identity or upstream behavior. No live model inference or external API charges. Final cross-platform matrix deferred.

### Built-in cloud transport (RC31)

OpenAI, Anthropic, Gemini, DeepSeek and Groq now use a dedicated direct HTTPS agent and exact provider-specific endpoints. TLS certificate and hostname verification remain enabled; TLS 1.2 or newer is required. Redirects and non-identity content encodings are rejected, with security rejection reported to the optional circuit breaker. Normal HTTP errors retain status and bounded Retry-After diagnostics. No automatic proxy, connection reuse across requests, or fallback to a different network route is provided. Networks requiring an explicit corporate proxy may no longer work; do not circumvent network policy. System DNS, CA trust, routing and egress controls still apply; unlike custom endpoints, built-in DNS addresses are not pinned or filtered. No live provider TLS handshake or inference was verified in this release. Injected test transports bypass production connection establishment. Cloud approval and budget checks remain unchanged.

19 new regression tests; 633-test inventory. Focused checks only; full nine-environment matrix deferred.

### Explicit byte-counted transport backpressure (RC32)

Built-in cloud, local Ollama and custom HTTPS transports share an explicit 16,384-byte Web-stream queue backpressure threshold instead of relying on the upstream high-water mark or runtime defaults. The 2,000,000-byte application body limit is unchanged. Cancellation destroys the source; read errors propagate. The queue threshold is not a hard limit on single chunks, socket buffers, parser allocations or total process RSS. No live API, cross-platform or performance improvement is asserted.

12 new regression tests; 645-test inventory. Focused checks only; full nine-environment matrix deferred.

### Custom HTTPS transport policy (RC33)

The custom transport rechecks the original URL against the same canonical endpoint rules as operator configuration, before DNS resolution. Normalization must not silently admit explicit ports, dot segments, whitespace, empty query/fragment suffixes, uppercase host/scheme, IP literals or reserved hostnames. The transport explicitly requires TLS 1.2 or newer, retains normal certificate/hostname verification and pins a validated public IPv4 address. This does not authenticate the endpoint owner or establish network isolation. Controlled transport tests only; no live TLS handshake or provider calls.

14 new regression tests; 659-test inventory. 94 focused tests passed on Linux Node.js 22.16.0. Full matrix deferred.


## RC34 development evidence

- Observed aggregate cost now sums canonical finite per-target estimates using the same decimal arithmetic as planned totals. The per-target arithmetic and approximate pricing assumptions are unchanged; missing or unsupported accounting and failed attempts keep observed cost unknown. Unattempted calls are excluded. Not an invoice or spending cap.
- Judge snapshots the environment before preflight and dispatch, retaining the original configured credential set for the decoded verdict check even if the caller changes its environment during the asynchronous operation. Not a general secret scanner.
- Ten new tests. Four reproduced failures on the clean RC33 baseline (two cost totals and two credential changes), and all ten passed after the fixes. Previous tests preserved byte-for-byte; release inventory 669. Focused related suite: 195/195 passed on Linux Node.js 22.16.0. Full nine-environment matrix deferred by owner request. No live inference, real agent execution, independent audit, licensing approval or repository writes.

## RC35 — exact cost arithmetic before presentation

- Token counts multiply canonical decimal rates with integer decimal arithmetic. Division by one million adjusts the decimal scale, without intermediate binary rounding. Race, single judge, combined review and batch acceptance compare the full exact amount to the declared budget. Observed estimates use the same arithmetic. Public JSON numbers remain rounded and can display zero for an extremely small positive amount; the budget comparison does not use that displayed value. Unknown or unsupported usage remains unknown. This is not exact billing, and input numbers have already been parsed as JavaScript Numbers.
- Eleven new regression tests; eight fail on RC34 and all eleven pass on RC35. Targeted related suite: 152/152 passed on Linux Node.js 22.16.0. Previous 669 tests preserved; release inventory 680. Full platform matrix deferred. No live provider call, agent application run, repository write, independent audit or marketplace approval.


### Exact decimal input boundary (RC37)

User-supplied JSON read from stdin by planning, execution, evaluation, history and evidence tools now rejects non-finite numbers and decimal literals whose mathematical decimal value differs from the canonical JavaScript Number representation. For example, `1e-400`, `4e-324` and `9007199254740993` are rejected; `1.2300`, `123e-2` and `5e-324` are accepted. This prevents silent rounding before budget, routing, integer-limit and metrics validation. Values passed directly through the JavaScript API are already parsed Numbers; original literal precision cannot be recovered. Model response parsing and syntax-only JSON checks are unchanged. This is decimal round-trip validation, not a guarantee of exact binary floating-point representation or verified billing.

15 new tests, 706-test release inventory. 11 new regressions failed on RC36; all 15 passed after correction. Full nine-environment matrix remains deferred.

### Bounded CLI input storage (RC38)
Shared input reader across all eleven JSON stdin commands. Existing byte limits, strict decoding and error contracts retained. Fourteen new regressions cover fragmented and reused buffers, overflow/cleanup, source failures, UTF-8 and CLI error contracts. Inventory: 720 tests. Full matrix deferred.

### RC39

- History writer rejects nonportable destination filenames, Windows UNC/device namespaces and drive-relative paths, and sparse prior-run arrays before creating output. Ordinary Unicode names and spaces remain supported. Lexical Windows path tests are not native Windows filesystem evidence. Existing files are still protected by exclusive creation; trusted parent directories and nontransactional writes remain explicit limitations.

## RC64 — upgrade slot safety and diagnostics

- Two failures reproduced on RC63: Linux rename overwrote an empty backup or staged directory. RC64 checks vacancy before every rename; this is not atomic against concurrent writers.
- New read-only diagnostic compares active, backup and staged package inventories with separately retained previous and next releases, including invalid and unrelated states. No automatic restore, deletion or network.
- 16 new tests; declared inventory 989. No live provider, actual agent-host invocation, independent security audit, marketplace or full nine-environment matrix evidence.

- RC63 reproduced eight IDNA test failures on Node 24.24.0: the runtime can preserve malformed ACE labels. RC64 requires each ACE label to decode to a non-ASCII value and round-trip to the original canonical label. RC55 tests retain all application assertions but no longer assume the runtime URL parser throws. Two additional cross-label regressions. Runtime-dependent Unicode handling remains; no live network validation.

## RC65 — standalone offline host lifecycle diagnostic

Two new regression cases; inventory 991. The diagnostic checks eleven lifecycle observations for each of the three host layouts using temporary projects and a synthetic prior release. It never invokes an agent application or provider API. Full nine-environment matrix, live acceptance and independent audit remain open.

## RC66 — Complete-response comparison

Only protocol-complete responses contribute to lexical similarity and exact matches. Incomplete rows remain visible with their original candidate IDs and empty comparison arrays. Comparison availability requires two complete responses. Agreement is not factual verification. Three regression cases added; expected inventory 997.

## RC68
Judge candidate, judge identity, rate and verdict schemas require own fields. Two regression tests added; expected inventory 999.

RC71: Recovery input snapshots reject array accessors and hidden or symbol metadata; three regression cases added.

RC72: metric arrays reject extra own properties, including hidden and symbol keys, without invoking getters. Three regression cases added; focused history and benchmark tests passed.

RC73: Retention assessment snapshots measurement inputs before reading fields; accessors, inherited records and hidden array properties are rejected. Thresholds unchanged.

RC74: Explicit snapshot writes reject missing state before creating a file.

RC75: History snapshots use a synced temporary file and exclusive hard-link publication. Requires hard-link support and a user-controlled parent directory. Crash-orphaned temporary files may remain; directory durability is not guaranteed.
