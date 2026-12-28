# Buyer data handling and support — candidate documentation

This describes the packaged implementation, not a published privacy policy, commercial license, service-level agreement or marketplace approval.

## Data flow and boundaries

| Operation | Data and destination |
|---|---|
| Offline plans, doctor and support report | Local processing only. The support report checks package files and configuration shape; it does not read prompt history, print configured key values/model identifiers/endpoint URLs, or contact providers. |
| Cloud race | Approved prompt and selected parameters are sent to each approved provider; its own configured credential is used for authentication. Requests may incur charges even if they fail or time out. |
| Local Ollama | Selected prompt and settings go to the loopback service. That service and its installed model are separately controlled; verify their behavior. |
| Custom HTTPS | Approved prompt and settings go to the explicitly configured endpoint, with a separate credential. Verify operator, retention and terms before consent. |
| Optional judge | Original prompt and selected candidate responses go to the separately approved judge. This can include data from other providers; consent for the race alone does not cover it. |
| Optional history | Explicitly exported operational metrics (including provider/model identifiers); not prompt/response text. The buyer chooses the path and retention. |
| Optional trace export (RC87) | Only with explicit opt-in. Built from an allowlist of operational fields; the prompt is never included; response text is a SHA-256 digest and character count unless text is separately opted in, and text containing a configured provider key is withheld. Written only to a caller-chosen `.json` path that must not already exist. |
| Optional isolated test execution (RC87) | Runs caller-supplied candidate code only with explicit authorization, in a Node child with the permission model (no file writes, no child processes, reads limited to its own directory, no parent environment variables except the Windows system variables that Node.js always passes on, time and memory limits). Network is not restricted on Node versions without `--allow-net`, and a hostile candidate can affect its own verdict; it is not an operating-system sandbox. |
| Privacy policy (RC87) | Local-only and allowlist modes are enforced before any request, including fallback, retry and judge calls. Data-handling attestations are supplied by the operator and are not verified by SumAI. |
| Host agent | Host-specific logging, permissions, account quotas and retention may apply independently of SumAI. |

No built-in seller telemetry, seller backend or automatic history export is included. Do not put credentials or private material into prompts, model IDs, file names or support messages. Exact-key detection is limited, not a general data-loss-prevention mechanism. The buyer should verify provider/host terms and only approve data transfers they are authorized to make. No guarantee of zero provider retention, cancellation of remote compute, or hard invoice limit.

## Local diagnostic and support procedure

After checking the archive digest via a trusted channel and reviewing the code, run `node scripts/support-report.mjs` in the extracted package. This read-only command combines the unsigned package-integrity check and doctor configuration statuses. It distinguishes Node runtime support from matching a pinned matrix environment. It does not run regression, memory, live-provider or actual host checks. A configured status does not mean the credential is valid or the model available. `legacyTargetId` reports whether a default provider-name target ID is blocked by the configured exact-key policy. `legacyReady` is a local configuration check, not approval of a specific prompt, explicit target ID, or budget. Choose an explicit safe target ID if the default ID is blocked; never weaken the credential policy.

Review the JSON before sharing; platform, runtime, release digest and which providers are configured are included. Save outside the package if needed. If the integrity check fails, do not attempt to repair the manifest or use the altered package; obtain a fresh trusted copy. For an issue, provide the diagnostic, non-sensitive error category, exact reproduction steps with a synthetic prompt, whether the operation was a plan/fixture/live call, and the host version if relevant. Do not include raw API responses or logs containing private data. Redact paths and account information. For unexpected charges consult the provider's usage records before attempting another call. A report is not proof of actual execution or publisher identity.

## Seller decisions still required

The owner must establish a support channel, response expectations, compatibility and update policy, applicable license, refunds and incident reporting process. Do not advertise a response-time guarantee or approved terms until these have been decided and checked. Current marketplace terms, third-party rights and applicable legal obligations must be reviewed before publication. No automatic submission or sale is authorized by this document.

RC55: custom endpoint configuration, offline planning, and transport share canonical URL validation, including valid ASCII IDNA labels. Malformed Punycode is rejected before DNS or dispatch. This is a syntax check, not endpoint ownership or availability verification.

RC56: direct `node scripts/test-all.mjs` execution uses the same minimal child environment allowlist as preflight. Provider keys, arbitrary environment secrets, proxy settings and NODE_OPTIONS are not forwarded to test children. This does not undo startup options already applied to the parent Node process or sandbox trusted test code; use a trusted runtime and directory.
