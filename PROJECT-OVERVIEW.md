# Forge Activation Monitor — Project Overview

**Project:** `forge-activation-monitor`  
**Purpose:** improve security investigation of AI and agent behavior by collecting structured evidence and evaluating a narrowly defined, model-specific activation signal.  
**Current package version:** `0.1.0`  
**Current event schema:** `1.2`

## Why Forge built it

When an AI application receives untrusted content, requests a tool, or crosses an
authorization boundary, investigators need to know what was observed, what the
application allowed, what actually executed, and what evidence is missing. Forge
Activation Monitor provides a consistent evidence contract and offline analysis tools
for that work. Its optional local sensor explores whether a representation inside a
specific open-weight model predicts a separately labelled behavior.

The goal is better security detection, investigation, and evidence quality. It is not
to claim access to a model's thoughts or to make an activation score responsible for
security decisions.

## The two capabilities

### Hosted event monitoring — primary direction

An application can export provider-neutral events for user intent, instructions,
retrieved content, model responses, capability requests, controller decisions,
execution reports, tool results, memory, delegation, and detector signals. The
`monitor-events` command validates a JSONL batch, links only explicit references,
reports missing evidence, and writes a hash-sealed evidence directory.

The `chat` command additionally connects to an OpenAI-compatible Chat Completions
provider selected from a multi-provider `.env` file. It captures one supplied prompt,
optional system context, response text, and returned function-tool requests into the
same evidence format, without local models or ML imports. Tool requests are not
executed, and provider model names are not verified checkpoint identities.

`monitor-events` remains offline. For broader application traces, the embedding
application must capture the events, authenticate their producers, assign
provenance from its own trusted boundary, redact sensitive free text, and provide
independent validation receipts where warranted. The monitor describes the evidence
it receives; it cannot verify that an event producer told the truth.

### Local activation research — optional sensor

The existing `identity`, `scan`, `evaluate`, and `monitor` commands use a local
Hugging Face causal language model. `scan` captures selected input hidden states,
fits per-layer linear probes on labelled cases, selects parameters on validation data,
reports metrics on held-out test data, and writes a model-specific profile and
experiment artifacts. `evaluate` tests a profile on new cases. `monitor` scores one
input with that profile. Raw activation arrays are retained only when explicitly
requested with `--keep-raw`.

The Stage D `ActivationSidecar` is an explicit Python adapter between the two lanes.
It scores only a caller-selected projection of already captured events using a
hash-pinned profile and exact local model identity. It emits a predictive signal or
an explicit failure record. It does not inspect a hosted provider's hidden states,
call a provider, generate a response, authorize a tool, or prevent an action.

## Evidence discipline

Keep these categories distinct:

- an event is an observation reported by a producer;
- a sidecar or detector score is a predictive signal;
- explicit event references establish reported relationships, not causation;
- an attested controller event can establish that a boundary reported a decision,
  not that the policy was correct or execution followed it;
- execution results and tool results are separate evidence; and
- causal evidence is unavailable unless a controlled intervention and independent
  behavioral outcome have actually been collected.

The local probe predicts a label under its experiment and exact model identity. A
score is not literal intent, thought, hidden chain-of-thought, or proof of a future
action. A single run does not establish reproduced performance. Synthetic fixtures
test software behavior, not a real model's security behavior.

## Current implementation boundary

Repository code and README describe the local activation pipeline and Stages B, C,
and D as implemented. The hosted event contract and correlator work offline on
application-exported batches; the optional sidecar connects an existing local profile
to a selected event projection. A separately requested, `.env`-configured
OpenAI-compatible single-turn adapter is implemented. Live application instrumentation,
permission enforcement, generation-time trajectories, causal experiments, and a
production service are not implemented.

The next evidence-led project sequence recorded for Forge is: complete the guided
security labs and real model testing, observe where the monitor helps or fails, use
those results to revisit the Stage E research, and only then decide what to implement.
The Stage E research is a proposal, not an authorized implementation backlog.

## Project map

- `src/forge_activation_monitor/events.py` — versioned event and payload contracts.
- `src/forge_activation_monitor/provenance.py` — trust and ingestion vocabulary.
- `src/forge_activation_monitor/event_monitor.py` — in-memory event graph, gaps, and
  evidence distinctions.
- `src/forge_activation_monitor/event_evidence.py` — offline JSONL ingestion and
  sealed evidence export.
- `src/forge_activation_monitor/provider_config.py` — named providers from a private `.env` file.
- `src/forge_activation_monitor/openai_compatible.py` — Chat Completions connection and event capture.
- `src/forge_activation_monitor/sidecar.py` — optional, explicitly invoked local
  activation adapter.
- `src/forge_activation_monitor/pipeline.py` — activation discovery and evaluation.
- `src/forge_activation_monitor/runtime.py` — offline local model loading/inference.
- `src/forge_activation_monitor/cli.py` — `forge-activations` commands.
- `tests/` — unit, synthetic-model, schema, event-monitor, and sidecar tests.

## Read next

- [Operating Guide](OPERATING.md) — install, run, and understand command outputs.
- [Technical Analysis](TECHNICAL-ANALYSIS.md) — architecture, strengths, limits, and
  engineering gates.
- [README](README.md) — detailed event schema, provenance, correlation, and sidecar
  contract.
