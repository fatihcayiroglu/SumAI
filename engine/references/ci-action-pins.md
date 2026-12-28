# CI action provenance — RC52

The inactive templates pin the following official action releases. These are intentionally selected versions, not a claim that they are the latest or free of vulnerabilities. Review release notes and pinned code before use.

| Action | Release | Commit | Official release |
|---|---|---|---|
| `actions/checkout` | `v6.0.3` | `df4cb1c069e1874edd31b4311f1884172cec0e10` | https://github.com/actions/checkout/releases/tag/v6.0.3 |
| `actions/setup-node` | `v7.0.0` | `820762786026740c76f36085b0efc47a31fe5020` | https://github.com/actions/setup-node/releases/tag/v7.0.0 |
| `actions/upload-artifact` | `v7.0.0` | `bbbca2ddaa5d8feaa63e36b76fdaad77386f024f` | https://github.com/actions/upload-artifact/releases/tag/v7.0.0 |
| `actions/download-artifact` | `v8.0.1` | `3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c` | https://github.com/actions/download-artifact/releases/tag/v8.0.1 |

Both templates disable persisted checkout credentials and automatic package manager caching. The final workflow rejects re-run attempts in both jobs, and is manual-only and private-only. Start a new dispatch for a fresh artifact set. These controls are not a substitute for reviewing runner images, transitive action dependencies, trusted repository settings, package bytes, and CI logs. No workflow was executed for this change.
