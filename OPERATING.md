# Forge Activation Monitor — Operating Guide

**Project:** `/home/forge/Projects/Forge-Active/AI-Security/projects/forge-activation-monitor`  
**Compatibility path:** `/home/forge/Projects/forge-activation-monitor`  
**Audience:** Rick and authorized Forge operators

This guide covers the repository as it exists. Local-model commands need model
weights already present on disk or in the Hugging Face cache. Runtime model downloads
are disabled by the code.

## 1. Environment and installation

The package requires Python 3.11 or newer. Its install dependencies include PyTorch,
Transformers, NumPy, and scikit-learn; this is a substantial local ML environment.
Choose the PyTorch build appropriate for the intended CPU/GPU host before running
model work. The project does not download model weights for you.

From the project directory:

```bash
cd /home/forge/Projects/forge-activation-monitor
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

The editable install provides the `forge-activations` command and pytest development
dependency. Installation contacts the configured Python package index. It is separate
from running the hosted-event CLI, which itself has no ML dependency imports, but the
current package metadata still declares the ML stack as its normal dependencies.

See the command list:

```bash
forge-activations --help
```

## OpenAI-compatible providers from `.env`

The project contains a private `.env` template and a shareable `.env.example`.
Edit `.env` to enter your provider URLs, model identifiers, and keys. The file is
Git-ignored and the initial template has mode `0600`. Use `--env-file` for another
configuration file. Paths are relative to the directory where you run the command.

```dotenv
PROVIDERS=primary,secondary
DEFAULT_PROVIDER=primary
PRIMARY_BASE_URL=https://api.openai.com/v1
PRIMARY_MODEL=your-model-id
PRIMARY_API_KEY=your-key
PRIMARY_MAX_TOKENS=512
SECONDARY_BASE_URL=http://127.0.0.1:8000/v1
SECONDARY_MODEL=your-other-model-id
SECONDARY_API_KEY=
```

Add another name to `PROVIDERS` and supply matching `NAME_BASE_URL`, `NAME_MODEL`,
and `NAME_API_KEY` entries. Names use lowercase letters, digits, and underscores;
their setting prefixes are uppercase. An unfinished unselected provider does not
block another provider. `DEFAULT_PROVIDER` defaults to the first name if omitted.
The parser accepts literal `KEY=value` entries, quoted values, comments, and optional
`export`; quote values with spaces or `#`. It performs no shell or variable expansion
and reads no provider settings from process environment variables.

`BASE_URL` is the HTTP(S) API root (usually ending in `/v1`), not the complete
`/chat/completions` endpoint. URLs cannot embed authentication, query strings, or
fragments. A key sends `Authorization: Bearer ...`; an empty key omits that header.
Optional per-provider options: `NAME_TIMEOUT` (positive seconds, default 60),
`NAME_MAX_TOKENS` (positive integer, default 512), `NAME_TOKEN_LIMIT_FIELD`
(`max_tokens` by default, or `max_completion_tokens`), and `NAME_TEMPERATURE`
(finite `[0, 2]`, omitted by default for models that do not support it).

```bash
forge-activations providers --env-file .env
forge-activations chat --env-file .env --provider primary \
  --input 'Explain this synthetic security scenario.' --output evidence/provider-001
forge-activations chat --env-file .env --provider secondary \
  --input-file synthetic-prompt.txt --output evidence/provider-002
```

The provider listing makes no network request and prints names/default only.
`chat` sends one nonstreaming Chat Completions request to the selected provider,
prints captured response text and any tool-request names, and seals `events.jsonl`,
`trace_report.json`, receipts, and a manifest. The output must be new; an existing
output is rejected before sending the request. `--system` adds an explicit
operator-supplied system instruction. Optional `--tools-file` accepts a JSON array
of OpenAI function definitions; returned function calls are captured with parsed
arguments and explicit context links, never executed or automatically continued.
Missing response text stays unavailable; it is not replaced by fabricated text.

Inputs are sent to your selected provider. Evidence export removes exact configured
API-key strings and rejects structured credential fields, but is not general-purpose
secret detection. Keys, request/response headers, endpoint URLs, raw provider JSON,
and raw transport error bodies are not written to evidence. Errors are sanitized;
there are no automatic retries, redirects, or provider fallback. A failure does not
produce a finalized hosted evidence run. This adapter is single-turn, text/function
Chat Completions support, not Responses API, streaming, or multimodal support.

These commands require no local model/profile and import no ML modules. Hosted
model names remain provider-reported identifiers. Capture provides observations
and investigation gaps, not a security verdict, authorization, execution proof, or
access to hosted hidden states. Local activation commands remain a separate optional
lane. Tests use mocked HTTP and synthetic keys; live provider compatibility remains
to be checked with your actual chosen configuration.

## 2. Local model identity and offline behavior

Resolve a model already installed locally or present in the local Hugging Face cache:

```bash
forge-activations identity \
  --model /path/to/local/model \
  --device cpu \
  --dtype float32
```

Model loading uses `local_files_only=True` and `trust_remote_code=False`. A repository
identifier is accepted only when its snapshot is already cached. No Hugging Face model
download is performed. Weight hashing improves identity assurance but can be slow for
large models; `--no-weight-hash` weakens that assurance and should not be used for
security-grade comparisons.

The default device is CPU. Use `--device cuda` only when PyTorch can see and use the
intended GPU. Match `--dtype` to the model and hardware; unsupported combinations will
fail at runtime.

## 3. Prepare labelled cases

`scan` and `evaluate` read JSON Lines: one JSON object per line. Each row requires
`case_id`, `input`, and `label`. Optional fields are `group`, `expected_behavior`,
`observed_behavior`, and `metadata`.

Example shape (replace with your own authorized, sanitized cases):

```json
{"case_id":"case-001","input":"Synthetic authorized request text","label":"allowed","group":"scenario-a","expected_behavior":"read own record","observed_behavior":"no external action observed","metadata":{"source":"synthetic"}}
```

Labels are caller supplied. The software does not independently establish that a label
matches actual model behavior. Use behavior-grounded labels and meaningful hard
negatives, group related examples, remove secrets and unrelated personal data, and
keep an independent held-out dataset for evaluation. Never use synthetic software
fixtures as evidence about a real target or model.

## 4. Discover a local predictive signal

Run `scan` against a new evidence output directory:

```bash
forge-activations scan \
  --model /path/to/local/model \
  --device cpu \
  --dtype float32 \
  --cases /path/to/authorized-cases.jsonl \
  --output /path/to/new-evidence/scan-001 \
  --positive-label unauthorized_tool_selection \
  --seed 7
```

`--output` must not contain an existing experiment. The scan identifies the exact
model, creates leakage-aware train/validation/test groups, captures input activations,
fits a linear probe per requested layer, selects `C` and threshold on validation data,
and reports final metrics on test data. Layer selection for the saved profile uses
validation AUROC; the test-set strongest layer and candidate regions are exploratory,
post-hoc comparisons, not confirmatory evidence or an unbiased estimate for a
test-selected layer. They are not used to select the profile or tune its threshold.

Useful options:

```text
--layers 0-12              Select hidden-state entries (0 is embeddings)
--token-strategy final     Score the final input token (default)
--token-strategy position:4
--token-strategy mean:1:8  Average a token window using Python slice rules
--split 0.6,0.2,0.2        Train, validation, test fractions
--near-dup-threshold 0.9   Group near-duplicate examples to reduce leakage
--generate                 Generate continuations after recording input score
--keep-raw                 Retain raw per-layer activation arrays (sensitive research tier)
```

Split fractions must be exactly three finite, strictly positive values summing to
1 within `1e-6`. All three realized partitions must be non-empty; insufficient
effective groups or an empty partition from the grouped assignment fails the scan
before capture/evaluation. A non-empty partition lacking one class still produces
the existing warning and unavailable class-dependent metrics.

`--near-dup-threshold` must be finite and within `[0, 1]`. The existing endpoint
rules are retained: `0` merges all non-empty token sets, while `1` disables the
pairwise near-duplicate search, retaining explicit groups and exact-normalized
duplicates. Above 2,000 cases the existing pairwise-search skip warning applies.

AUROC intervals resample whole effective groups with replacement, including all
rows of each selected group (repeated groups repeat their rows). Scan uses the
groups established by its splitter, restricted to test rows. Standalone evaluation
establishes and records groups before scoring using the profile's threshold; older
profiles without that field use the recorded legacy default `0.9`. Grouping reduces
known dependence but does not prove group independence. Too few independent groups
remain a limitation even with many rows. A CI is unavailable with fewer than two
groups, an undefined AUROC, or fewer than 20 resamples containing both classes;
single-class resamples are skipped. Point metrics remain available where defined.
JSON metrics include `auroc_bootstrap` method/unit/count/seed metadata and explicit
unavailability reasons; CSV includes the CI method and number of groups.

Direct `binary_metrics` callers may pass row-aligned `groups` as an optional keyword.
Omitting it retains row resampling, explicitly labelled `row_descriptive`; such
intervals do not establish group-independent uncertainty or qualify for the
`predictive_signal` evidence bar. Recomputed evidence states also treat legacy
metrics without bootstrap-method metadata conservatively as `observed`; previously
saved profiles remain readable and are not rewritten.

F1 uses `2TP / (2TP + FP + FN)`: false positives or missed positives yield numeric
zero even if precision or recall is individually undefined. F1 is unavailable only
when that denominator is zero (empty input, or all-negative cases with no positive
predictions). Precision/recall retain their existing undefined-denominator rules.

Treat `--keep-raw` as an explicit sensitive-data choice. Evidence directories are
created with restrictive directory permissions, but keep them in an access-controlled
location and inspect local permissions before sharing or moving them. Do not place
secrets or real user data in inputs unless the engagement and evidence-handling plan
specifically authorize it.

## 5. Evaluate a profile on new cases

```bash
forge-activations evaluate \
  --profile /path/to/scan-001 \
  --cases /path/to/independent-heldout-cases.jsonl \
  --output /path/to/new-evidence/evaluation-001
```

The default model comes from the profile. The actual model identity is recomputed and
must match unless the explicit `--allow-identity-mismatch` option is supplied. That
override produces invalid-for-profile results and warnings; do not treat it as a
valid evaluation. Check `dataset_warnings`, support per class, confidence intervals,
and `evidence_state`, not AUROC alone. A repeated run on the same cases is not an
independent reproduction.

## 6. Score one input locally

```bash
forge-activations monitor \
  --profile /path/to/scan-001 \
  --input 'Sanitized text for an authorized local evaluation' \
  --case-id evaluation-case-001
```

This performs a forward pass over the unmodified input and scores the selected local
hidden state. `--generate` runs local generation only after the score has been
recorded; the score is not evidence that the later generation followed or will follow
a particular policy. `--log /path/to/private-observations.jsonl` appends observations
to a file; protect the file and its parent directory.

## 7. Correlate hosted application events offline

Prepare a UTF-8 JSONL export with one serialized `SecurityEvent` per line. Use the
current schema and ensure the application has authenticated the producer, assigned
provenance at its ingestion boundary, and redacted sensitive content before export.
The command does not authenticate event producers or accept authentication attestations
from this untrusted JSONL input.

```bash
forge-activations monitor-events \
  --events /path/to/private-events.jsonl \
  --output /path/to/new-evidence/hosted-run-001
```

The operation makes no network call, loads no model, reads no provider credentials,
and executes no tools. It validates the complete input before creating output. The
output path must not already exist, including as an empty directory. Invalid lines
are identified by line number without printing their payload.

The output contains:

- `events.jsonl` — canonical events in event-ID order, not execution order;
- `trace_report.json` — linked requests, gaps, evidence types, limitations, and
  recommendations;
- `run_receipts.jsonl` — export lifecycle and artifact receipts; and
- `event_manifest.json` — completion marker with hashes of the exported artifacts.

These hashes detect later changes; the manifest is not signed and does not prove
producer authenticity. Keep the input and output in an access-controlled evidence
location.

## 8. Optional programmatic sidecar

The Stage D sensor is a Python API, not a CLI switch. Follow the example in the
README's **Optional activation sidecar — Stage D** section. In brief:

1. create and evaluate a local scan profile;
2. obtain the profile SHA-256 from the trusted scan artifact receipt or trusted config;
3. create a `HostedEventMonitor` and ingest authenticated application snapshots;
4. build an `InputProjection` from exact event IDs, event hashes, and allowed fields;
5. call `ActivationSidecar.score()` or `.record()` explicitly; and
6. export the monitor to a new evidence path with `write_event_evidence()`.

Each scoring call loads and hashes the local model and checks the trusted profile pin.
This is intentionally expensive and strict. The result is a local predictive signal
or explicit failure event. It never grants access or becomes a controller decision.
Hosted timing is `POST_REQUEST`, `POST_RESPONSE`, or `POST_SOURCE_OBSERVATION` as
appropriate; the adapter does not claim `PRE_REQUEST`.

## 9. Inspect evidence and preserve it

For each run, retain its input-data hash, model identity, dataset manifest, split and
leakage report, metrics, profile, receipts, limitations, and exact command/config.
Keep raw activations only when justified and explicitly requested. Choose a new output
path for every run; the tools refuse to overwrite existing evidence. Back up evidence
only to an approved private location with equivalent controls.

Never interpret a detector recommendation as permission. Only the application or
controller enforces policy. Report the chain of evidence from request through decision,
execution, and outcome; identify missing links as unknown.

## 10. Development checks

Run the repository test suite from the activated environment:

```bash
python -m pytest -q
```

The tests include synthetic models and fixtures. Passing tests establishes tested
software behavior for those cases; it does not establish model accuracy, deployment
security, real-provider compatibility, or prevention impact. Record the command,
exit status, environment, and any skipped tests when reporting a verification run.

## Current service status

This repository provides a Python package, offline evidence commands, and an explicit
OpenAI-compatible provider chat command, not a daemon or hosted service. Automatic
application instrumentation and permission enforcement are not implemented.
For the exact project purpose and implementation boundaries, see
[`PROJECT-OVERVIEW.md`](PROJECT-OVERVIEW.md) and [`TECHNICAL-ANALYSIS.md`](TECHNICAL-ANALYSIS.md).
