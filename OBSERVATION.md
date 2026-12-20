# Local metadata observation

`forge-activations observe` reads explicitly selected local metadata feeds on Linux. It records what each source reports and can link observations when the operator confirms a shared request-ID namespace. The capture proxy and hosted event commands remain separate. Observation requires no provider credentials, proxy, network connection, or inference call.

## Source compatibility

| Source | Supported Patch 1 input | Workstation qualification |
| --- | --- | --- |
| Claude Code | Operator-provided `claude_code.metadata/1` JSON Lines feed | The workstation reports Claude Code 2.1.341. Native transcript paths and schema were outside this run's authorization. |
| FreeLLMAPI | Operator-provided `freellmapi.metadata/1` JSON Lines feed | The gateway version, supported analytics endpoint, authentication, pagination and row mapping remain unverified. Direct gateway access is unavailable in this patch. |

Both feed contracts are fixture-tested. They are local interfaces defined by Forge. Qualification requires approved source identifiers and a verified metadata-only export or adapter mapping for each deployment. Feed preparation is outside this collector. Use only an existing authorized metadata producer. Leave inaccessible sources unavailable. An upstream authorization error can be represented by taking its feed offline. A stale local file cannot establish upstream health or authorization.

Each feed uses UTF-8 JSON Lines with a timezone-qualified RFC 3339 `timestamp` and up to six digits of fractional precision. A Claude row requires `schema`, `uuid`, `sessionId`, `timestamp` and `type` (`user`, `assistant`, `tool_request` or `tool_result`). Optional fields include `requestId`, `displayed_model`, `configured_model`, `requested_model` and `status`. A gateway row requires `schema`, `record_id`, `session_id`, `timestamp` and `type` (`request` or `response`). Optional fields include `request_id`, `requested_model`, `served_model`, `provider` and `status`. Status accepts `ok`, `error` or `denied`. Both feeds must use the selected session namespace. Native tool arguments, tool results and request or response bodies belong outside these feeds.

Use vetted, non-secret identifiers and model labels. The collector accepts narrow ASCII identifiers of up to 96 characters and suppresses common credential markers. That filter cannot identify all opaque secrets. The operator and metadata producer must keep credentials and private text out of allowlisted fields.

## Setup and first run

The existing package requires Python 3.11 or later. In an approved, separately provisioned environment, install the repository with `python -m pip install .` and confirm the command with `forge-activations observe --help`. Review qualification used the existing Forge venv with this checkout's `src` on `PYTHONPATH`.

Create a private local parent directory. Select just the authorized feed files and create a JSON configuration within that directory. Example:

```json
{
  "deployment": "lab",
  "session": "lab-session",
  "state": "/home/operator/observation/state",
  "shared_request_ids": false,
  "sources": [
    {
      "kind": "claude_code",
      "id": "lab-harness",
      "path": "/home/operator/observation/harness-metadata.jsonl",
      "backfill": false
    },
    {
      "kind": "freellmapi",
      "id": "lab-gateway",
      "path": "/home/operator/observation/gateway-metadata.jsonl",
      "backfill": false
    }
  ]
}
```

```sh
forge-activations observe --config /home/operator/observation/config.json --validate
forge-activations observe --config /home/operator/observation/config.json --output /home/operator/observation/run-001 --follow --duration 30
forge-activations observe --verify /home/operator/observation/run-001
```

Validation checks configuration shape without opening feeds. By default the first collection starts at each file's current end. Set `backfill` to true only for explicit historical consent. For a local exercise, append one synthetic assistant row and one gateway response row after the foreground command prints `Observation ready` and confirms both sources are active. Use the same session and timestamps within two seconds, with different request IDs. The output should show separate observations with temporal candidates. For a bounded drain, use `--once` and a fresh output directory. Follow runs in the foreground. Ctrl-C ends collection and seals an incomplete export if it interrupts the collection loop.

## Evidence and operation

- Read `coverage.jsonl` for starting and ending boundaries, unavailable sources, skipped fragments, gaps and limits. A sealed window may contain gaps or no observations. Rotation/replacement and detectable truncation start a new generation with a gap receipt. Keep rotated files separately if recovery of their unread tails is required. The reader checks file identity, size and a short checkpoint fingerprint. A rewrite that restores those signals between polls can escape detection. Feeds should be append-only or rotate using rename and replacement.
- Read `observations.jsonl` in ingestion order. Compare source timestamps separately. Displayed, configured, requested and reported served model fields retain their separate meanings. Model coverage records missing, withheld and unsupported fields. Tool reporting carries no independent execution verdict.
- Enable `shared_request_ids` only when both feeds carry the same verified request-ID semantics within the configured deployment/session. A one-to-one compatible ID within the export supports `exact_link`. Competing matches are `ambiguous`. Time proximity alone supports `candidate` or `ambiguous`. Correlation is scoped to each export and does not authenticate the upstream model claim.
- Use the same state for repeated runs and a distinct output directory each time. The cursor, duplicate records and pending exports commit together. After an interrupted export with committed pending rows, the next run seals those rows as incomplete. Run again to continue reading. An interruption after sealing and before cleanup can replay the same observation IDs. `--verify` checks the finalized manifest and the three artifact hashes/counts. Manifest digests provide integrity checks. Keep a trusted manifest copy for comparison if replacement of a whole bundle is in scope.
- Defaults cover 16 KiB per line, 1,000 record/receipt work items per window, 32 reads per source batch, an 8 MiB SQLite page budget, one day of duplicate history and a 60-second duration ceiling. Override with the `limits` keys `record_bytes`, `events`, `batch`, `state_bytes`, `retention_seconds` and `duration_seconds`. Boundary receipts can accompany a batch. Follow waits at least 250 ms between polling rounds unless the remaining duration is shorter. Once throttles rounds with backlog. An oversized record advances in bounded fragments with receipts. An ordinary partial line waits for completion. A database-full batch rolls back and emits an incomplete state-limit export. Raise the state limit within the supported ceiling, or remove expired state under the operator's retention policy. The rollback journal can temporarily add disk use above the SQLite page budget.
- State and evidence require owner-only directories and files. A single local writer holds the state lock. Deduplication expires on a subsequent run. Review and remove old sealed exports and any abandoned output directories under local retention policy. To roll back observation, stop the foreground command and remove its dedicated state/evidence as authorized. A new state directory starts with a new cursor. Keep the existing harness and gateway running throughout.
