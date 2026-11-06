# Forge Activation Monitor — Technical Analysis

**Review type:** static architecture and source review  
**Scope:** current repository source, tests, `README.md`, `pyproject.toml`, and required project continuity  
**Review date:** 2026-10-07  
**Execution:** no tests, model inference, provider calls, or live target activity were performed for this document.

**Subsequent implementation note — 2026-10-07:** this static review predates the
bounded correctness repairs and Rick's separately requested `.env`-configured
OpenAI-compatible Chat Completions adapter. The new `chat` command connects a named
provider and captures one turn into hosted events; `monitor-events` remains offline.
See the current README/Operating Guide and dated continuity receipts for verification.
The analysis below retains its original review scope; no live provider compatibility
is established by the mocked adapter tests.

## Executive view

The repository contains two related but technically separate products:

1. an offline hosted-event evidence contract and correlator that can analyze
   application-exported events; and
2. a local, exact-model-bound activation research pipeline with an optional adapter
   that scores selected event text using a locally loaded model.

The strongest engineering choice is its evidence discipline: strict event schemas,
explicit provenance, model/profile hashes, grouped data splitting, versioned evidence,
and clear separation between predictive signals, controller decisions, execution,
and causal claims. These choices make it useful as a research and integration library.

It is not currently a live hosted-model monitor, prevention mechanism, production
service, or validated detector. The event pipeline depends on applications to capture,
authenticate, redact, and submit events. The local probe requires labelled behavior
data and can learn lexical or dataset artifacts. Stage E is a research proposal and
requires separate implementation authorization.

## Architecture

```text
Application's authenticated capture boundary (not included)
        | provider-neutral SecurityEvent JSONL
        v
events.py + provenance.py  -> strict schema, trust labels, content hashes
        |
        v
event_monitor.py           -> explicit graph links, evidence gaps, validation state
        |
        +------------------- event_evidence.py -> hash-sealed offline export
        |
        +------------------- sidecar.py (optional explicit call)
                              | selected event projection + trusted profile pin
                              v
                       local HF model + linear probe
                              |
                              v
                       predictive signal or failure event
```

Separately, `pipeline.py` loads a local model, captures activations for labelled cases,
trains per-layer probes, selects configuration on validation data, measures on the
test split, and saves a profile. `monitor.py` reuses that profile for a single input.

## Implemented components

### Event contract and provenance

`events.py` defines schema versions 1.0 through 1.2, typed payloads, required
capture-limitations, strict JSON handling, canonical serialization and event hashes.
It rejects unknown schema fields and enum values, duplicate JSON keys, non-finite
numbers, and structurally named credential/transport fields. Content hashes bind the
exact retained text. The event collection validator checks duplicate IDs and explicit
reference type/binding constraints.

`provenance.py` models trust levels and ingestion sources. Trusted authority requires
application/controller ingestion and an explicit authority source. The provenance
value remains an assertion; this library does not authenticate the producer.

### Hosted-event monitor and evidence export

`event_monitor.py` snapshots events, rejects all repeated IDs, resolves only explicit
references, keeps known session conflicts unresolved, records missing links and capture
gaps, and distinguishes observations from predictive scores and verified policy
receipts. `EventAttestation` and `BehaviorValidation` represent application-provided
verification receipts; they are not cryptographic signatures, and authenticity depends
on the application boundary that creates them.

`event_evidence.py` validates a full JSONL batch before output creation and writes a
new evidence directory containing the canonical event stream, trace report, lifecycle
receipts, and manifest. Hashes provide integrity checking against later modification,
not proof of source authenticity. The monitor is in-memory, append-only, single-writer,
and intended for batches or small traces; it is not an unbounded stream processor.

### Local white-box research

`runtime.py` loads only local Hugging Face snapshots, uses `trust_remote_code=False`,
and establishes a model identity from architecture/configuration, artifact hashes,
tokenizer details, quantization and dtype. `capture.py` performs inference-only forward
passes on the unmodified input. `split.py` groups related and near-duplicate cases to
reduce leakage. `probes.py` fits standardized L2 logistic-regression probes on training
cases, selects regularization and threshold on validation cases, and leaves the test
split for final metrics. Profiles use JSON rather than pickle and verify the probe
artifact hash.

`pipeline.py` writes model, dataset, split, metrics, profile, and receipt artifacts. Raw
activation arrays are temporary by default; `--keep-raw` is an explicit opt-in.
`evaluate` checks model identity and reports overlap with cases used in profile fitting
or selection. `monitor` records the score before optional local generation.

### Optional activation sidecar

`sidecar.py` is imported explicitly and loads the white-box ML stack only when a
scoring operation is requested. A projection specifies event IDs, hashes, selected
fields, order, and separator. The adapter checks projection boundaries, profile hash,
probe hash, full local weight hashing, and exact model identity. It emits success or
failure evidence and does not retain activation arrays, call a provider, or make a
policy recommendation.

## Security and scientific strengths

- Security-relevant claims distinguish observation, prediction, correlation, validated
  policy evidence, execution reports, and unavailable causal evidence.
- Model identity mismatch fails closed by default; the explicit override marks results
  invalid for the profile.
- Profile and probe artifacts are hash-bound, and JSON probe loading avoids pickle
  code execution.
- Event references must be explicit. Timestamp proximity, matching text, and session
  labels do not invent causal links.
- Missing capture, validation, execution, or results are reported as gaps rather than
  silently filled in.
- Hosted event analysis can run without importing the local ML stack and makes no
  provider request.
- New experiment paths are exclusive, and evidence output directories are private by
  default at creation.
- The test tree covers schema behavior, synthetic traces, identity mismatch, event
  references, sidecar failures, and the original activation workflow. This analysis
  does not claim a current test run.

## Material limitations and risks

### No application instrumentation or producer authentication

The CLI accepts event JSONL from its caller. It does not connect to provider APIs,
validate provider signatures, authenticate an application, or prove that reported
provenance reflects reality. An application integration must establish those controls
before creating attestations. A trusted-looking field in imported JSON is not a trust
boundary.

### No permission enforcement

Monitor and detector recommendations are advisory records. No component in this
repository gates a tool, memory write, delegation, or external action. An application
must enforce decisions at its own controller/executor boundary and report separately
what ran and what result was observed.

### Predictive probe validity is task- and dataset-dependent

Labels are supplied by the case file. A probe can exploit lexical markers, templates,
group leakage, or other dataset artifacts. The embedding-layer checks and grouped split
reduce some risks but cannot establish semantic or mechanistic interpretation. Small
or unrepresentative test sets can produce unstable metrics. A single run does not
establish independent reproducibility, calibration, distribution-shift performance,
or useful security benefit at an operational false-positive rate.

### Sidecar timing and transfer are limited

Local `PRE_BEHAVIOR` means the sidecar captures its own local model's input-only hidden
state before any local generation. It does not mean the score ran before a hosted
request or that the local model represents the hosted model. For tool requests the
adapter scores after observing the request (`POST_REQUEST`); it does not establish a
pre-authorization signal. Transfer of a profile to hosted behavior is unproven.

### Operational scaling and resource controls

The hosted monitor is in-memory and single-writer. The sidecar loads and hashes the
local model on every call, which is expensive. No service lifecycle, queue, timeout,
concurrency policy, bounded streaming retention, or resource isolation is included.
Large model scans may need substantial RAM, VRAM, disk, time, and energy.

### Data handling and file metadata

Structural credential-key filtering does not find secrets embedded in free text.
Applications must redact before event construction. The routine output directory is
created with mode `0700`, and most finalized evidence files are explicitly `0600`; the
general `EvidenceDir.append_jsonl()` helper does not explicitly chmod files it creates,
so their exact mode also depends on the host umask. Keep evidence in a private parent
directory and inspect permissions before transfer. Raw activation capture can contain
information about the supplied text and should be treated as sensitive research data.

### Model identity coverage

The identity helper hashes regular files at the model directory's top level, not
recursively. Confirm the selected local model layout is fully represented by those
files before relying on the identity hash for a nested/sharded or custom artifact
layout. The current loader disables remote custom model code, which is a useful safety
boundary but limits architecture compatibility.

## Engineering assessment

This is a coherent research instrument and evidence-format prototype with a
conservative trust model. Its strongest near-term value is to make a real AI-security
case easier to reconstruct and review—not to automatically block attacks. The hosted
event path is closer to useful integration infrastructure than the activation probe,
because it preserves request, decision, execution, and outcome distinctions without
requiring hidden-state access.

The optional activation sensor should earn inclusion by improving investigation or
detection over simpler baselines at a matched false-positive rate, latency, and cost.
Until that is shown on independently labelled and shifted cases, treat it as an
experimental signal source.

## Recommended evidence gates before any Stage E implementation

These gates are analysis recommendations, not approved implementation work:

1. Use the monitor in a controlled, authorized lab and verify real event capture,
   provenance assignment, controller decision, execution result, and outcome.
2. Compare the sidecar with structured policy/event checks and simple text baselines
   on the same labelled cases, with matched false-positive rate, latency, and cost.
3. Use held-out behavior families, independent repeats, hard negatives, and distribution
   shift. Report uncertainty and operational thresholds rather than a single AUROC.
4. Test that recommendations never affect authorization and that sidecar failure leaves
   the host's normal policy path unchanged.
5. Only consider causal interventions after repeated predictive results and independent
   behavioral outcomes justify them.

The project continuity sets the immediate order as guided labs and real model tests,
then observed gaps and needed adjustments, then a research review, then a separate
Stage E implementation decision. Do not skip directly from this document to a feature
build.

## Source map

- [Project Overview](PROJECT-OVERVIEW.md)
- [Operating Guide](OPERATING.md)
- [Detailed project README](README.md)
- [Project continuity and historical milestones](.forge-agent/memory.md)
