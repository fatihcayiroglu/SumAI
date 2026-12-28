# Project-scoped agent installation and acceptance

Use a disposable trusted project (including trusted parent directories), not a shared or concurrently modified workspace. Verify the release archive against a separately trusted digest before extraction. Extract to a fresh directory, run `node scripts/preflight.mjs`, and do not override the host's sandbox or permission settings. The skill directory must be named `sumai-agent` and include the complete extracted package, not just SKILL.md. Do not overwrite an existing skill or commit this commercial candidate to a public repository.

| Host selector | Project-relative destination | Host invocation to try |
| --- | --- | --- |
| claude-code | `.claude/skills/sumai-agent` | `/sumai-agent` |
| codex | `.agents/skills/sumai-agent` | `$sumai-agent` or skill picker |
| cursor | `.cursor/skills/sumai-agent` | Select the skill in Agent chat, where supported |

Run `node scripts/host-layout.mjs --plan HOST` from the extracted trusted package. Manually copy the entire package to the planned destination, preserving exact names. Then run `node scripts/host-layout.mjs --check HOST ABSOLUTE_PROJECT_PATH` from the trusted source package. The CLI verifier only reads files and requires the exact manifest digest and file count of the trusted source package. The lower-level JavaScript `checkLayout` function validates a self-consistent layout only; use `checkInstalledRelease` to require a source match. It rejects missing directories, symbolic links along the selected relative path, malformed entry metadata and manifest mismatches. It assumes the project root and its ancestors are stable and trusted; it is not a sandbox or an authentication mechanism. An extracted directory with unrelated extra files is not a valid exact package.

## Actual host acceptance (not yet run)

1. Record OS, host version, Node version and package SHA-256. Start the host in the disposable project with normal permissions; check whether it discovers the skill.
2. Invoke the skill and request a local-only plan for a fixture model; require `planned_not_run`/`planned`, zero cloud calls and no inferred answer. The agent may use its own service to interpret this prompt; account quota and privacy apply.
3. Verify stdin, working directory, error handling and approval prompts. Refuse cloud consent and verify no SumAI provider call is made. Do not expose environment keys or workspace contents.
4. With explicit approval for a genuinely installed local model, optionally execute the single-target local acceptance check. A cloud acceptance requires separate provider, model, prompt, rates and budget approval; never claim success from a plan.
5. Record actual observed outputs, permission behavior, and any host-specific limitations. A fixture layout check is not evidence of host execution.

Documentation references (checked 2026-12-16): Claude Code https://code.claude.com/docs/en/skills ; Codex https://developers.openai.com/api/reference/cli and https://learn.chatgpt.com/docs/build-skills ; Cursor skill support https://cursor.com/changelog/2-4 and project path discussion https://forum.cursor.com/t/cursor-folders-in-multi-root-workspaces/158433 . Cursor path/discovery remains subject to the installed version; no host binary tested here.

## Installed command acceptance (RC29)

After installing from the trusted extracted release, run `node scripts/host-smoke.mjs HOST ABSOLUTE_PROJECT_PATH` from that original package. It checks the installed manifest against the source and executes the installed quickstart, race plan and acceptance plan with a credential-free environment, a bounded subprocess timeout and no shell. It uses a fixture model identifier solely for offline plans. Successful output is `installed_cli_smoke_pass`, with `hostExecution: not_run` and `liveProviders: not_run`. This is not actual agent discovery or invocation. Do not execute untrusted source or installed code, and keep both directory trees stable while checking.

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


### Offline installation lifecycle diagnostic (RC65)

Run `node scripts/host-lifecycle.mjs` from the trusted extracted release. It creates temporary projects for Claude Code, Codex and Cursor layouts and a minimal synthetic previous release. For each layout it verifies installation, staged upgrade, backup and staged slots, installed offline CLI planning, removal, restoration planning and execution, final removal, and preservation of a sibling and backup. It deletes its own temporary fixture on exit and accepts no project path or other arguments. Save the JSON report outside the package. This does not run actual agent applications, contact providers, simulate a crash, or establish cross-platform or publisher acceptance.
