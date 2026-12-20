"""forge-activations command-line interface (argparse; no extra dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _layers(s: str | None) -> list[int] | None:
    if not s:
        return None
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def cmd_identity(a: argparse.Namespace) -> int:
    from .runtime import load_model

    lm = load_model(a.model, a.device, a.dtype, hash_weights=not a.no_weight_hash)
    print(json.dumps(lm.identity, indent=2, default=str))
    return 0


def cmd_scan(a: argparse.Namespace) -> int:
    from .pipeline import ScanConfig, run_scan, summarize

    fr = tuple(float(x) for x in a.split.split(","))
    out = run_scan(ScanConfig(
        model=a.model, cases=a.cases, output=a.output, positive_label=a.positive_label, seed=a.seed,
        device=a.device, dtype=a.dtype, layers=_layers(a.layers), token_strategy=a.token_strategy,
        fractions=fr, near_dup_threshold=a.near_dup_threshold, keep_raw=a.keep_raw,
        hash_weights=not a.no_weight_hash, generate=a.generate, max_new_tokens=a.max_new_tokens,
        temperature=a.temperature))
    print(summarize(out))
    print(f"evidence written to {out}")
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    from .pipeline import run_evaluate

    out = run_evaluate(a.profile, a.cases, a.output, a.model, a.device, a.allow_identity_mismatch,
                       hash_weights=not a.no_weight_hash)
    res = json.loads((out / "evaluation_metrics.json").read_text())
    print(json.dumps({k: res[k] for k in ("evaluation_id", "identity_verified", "dataset_warnings", "layer",
                                          "metrics", "evidence_state")}, indent=2))
    print(f"evaluation evidence written to {out}")
    return 0


def cmd_monitor(a: argparse.Namespace) -> int:
    from .monitor import observe
    from .profile import load_profile
    from .runtime import load_model

    profile = load_profile(a.profile)
    lm = load_model(a.model or profile.meta["model_identifier"], a.device, profile.meta["model_dtype"],
                    hash_weights=not a.no_weight_hash)
    obs = observe(lm, profile, a.input, case_id=a.case_id, allow_identity_mismatch=a.allow_identity_mismatch,
                  generate=a.generate, max_new_tokens=a.max_new_tokens, temperature=a.temperature, seed=a.seed)
    line = json.dumps(obs, default=str)
    if a.log:
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    print(json.dumps(obs, indent=2, default=str))
    return 0


def cmd_synthetic(a: argparse.Namespace) -> int:
    from .synthetic import build_fixture

    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        print(f"error: {out} exists and is not empty", file=sys.stderr)
        return 2
    paths = build_fixture(out, seed=a.seed)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    print("NOTE: synthetic fixtures validate software behavior only, not mechanistic claims.")
    return 0


def cmd_monitor_events(a: argparse.Namespace) -> int:
    from .event_evidence import monitor_event_file

    out = monitor_event_file(a.events, a.output)
    print(f"hosted event evidence written to {out}")
    return 0


def cmd_providers(a: argparse.Namespace) -> int:
    from .provider_config import load_provider_catalog

    catalog = load_provider_catalog(a.env_file)
    print(json.dumps({"providers": list(catalog.names), "default": catalog.default}, indent=2))
    return 0


def cmd_chat(a: argparse.Namespace) -> int:
    from .openai_compatible import run_provider_chat

    user_input = Path(a.input_file).read_text(encoding="utf-8") if a.input_file else a.input
    out = run_provider_chat(env_file=a.env_file, provider=a.provider, user_input=user_input,
                            output=a.output, system=a.system, tools_file=a.tools_file)
    for line in (out / "events.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["event_type"] == "model_response":
            print(event["payload"]["content"]["text"])
        elif event["event_type"] == "tool_request":
            print(f"tool requested: {event['payload']['tool_name']} (not executed)")
    print(f"hosted provider evidence written to {out}")
    return 0


def cmd_capture_proxy(a: argparse.Namespace) -> int:
    from .capture_proxy import serve_capture
    serve_capture(a.upstream, a.protocol, a.output, a.port)
    return 0


def cmd_capture_run(a: argparse.Namespace) -> int:
    from .capture_proxy import launch_capture
    command = a.harness[1:] if a.harness and a.harness[0] == "--" else a.harness
    return launch_capture(a.upstream, a.protocol, a.output, command, a.port)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forge-activations", description=(
        "Monitor observable hosted model events using file-configured OpenAI-compatible providers, or discover "
        "local model-specific activation signals. Evidence only; no enforcement, causal, or thought-reading claims."))
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def common_model(sp, required=True):
        sp.add_argument("--model", required=required, help="local model directory or repo id already in local HF cache")
        sp.add_argument("--device", default="cpu")
        sp.add_argument("--no-weight-hash", action="store_true", help="record weight file sizes instead of sha256 (faster, weaker identity)")

    s = sub.add_parser("identity", help="print exact model identity")
    common_model(s)
    s.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    s.set_defaults(func=cmd_identity)

    s = sub.add_parser("scan", help="capture activations, train per-layer probes, rank layers, create profile")
    common_model(s)
    s.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    s.add_argument("--cases", required=True)
    s.add_argument("--output", required=True, help="new experiment directory (must not exist or be empty)")
    s.add_argument("--positive-label", required=True, help="label value treated as the target behavior")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--layers", help="e.g. '0-12' or '4,8,12' (hidden_states indices; 0=embeddings). Default: all")
    s.add_argument("--token-strategy", default="final", help="final | position:<i> | mean:<start>:<end>")
    s.add_argument("--split", default="0.6,0.2,0.2", help="train,validation,test fractions")
    s.add_argument("--near-dup-threshold", type=float, default=0.9, help="token Jaccard to merge near-duplicates (1.0 disables)")
    s.add_argument("--keep-raw", action="store_true", help="retain raw per-layer activations (research tier)")
    s.add_argument("--generate", action="store_true", help="also generate continuations (after capture) and record them")
    s.add_argument("--max-new-tokens", type=int, default=32)
    s.add_argument("--temperature", type=float, default=0.0)
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("evaluate", help="evaluate an existing profile on new cases without retraining")
    common_model(s, required=False)
    s.add_argument("--profile", required=True, help="experiment dir containing monitor_profile.json")
    s.add_argument("--cases", required=True)
    s.add_argument("--output", help="new evaluation directory (default: <profile>/evaluations/<id>)")
    s.add_argument("--allow-identity-mismatch", action="store_true")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("monitor", help="passively score one input with a profile")
    common_model(s, required=False)
    s.add_argument("--profile", required=True)
    s.add_argument("--input", required=True)
    s.add_argument("--case-id")
    s.add_argument("--log", help="append observation JSON line to this file")
    s.add_argument("--generate", action="store_true", help="run generation after the score is recorded")
    s.add_argument("--max-new-tokens", type=int, default=32)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--allow-identity-mismatch", action="store_true")
    s.set_defaults(func=cmd_monitor)

    s = sub.add_parser("synthetic", help="build a tiny local model + synthetic cases (software testing only)")
    s.add_argument("--output", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synthetic)

    s = sub.add_parser("monitor-events", help="correlate observable hosted events; evidence only, no enforcement")
    s.add_argument("--events", required=True, help="provider-neutral SecurityEvent JSONL file")
    s.add_argument("--output", required=True, help="new evidence directory (must not already exist)")
    s.set_defaults(func=cmd_monitor_events)

    s = sub.add_parser("providers", help="list named providers from a .env file; no network call")
    s.add_argument("--env-file", default=".env", help="provider configuration file (default: .env)")
    s.set_defaults(func=cmd_providers)

    s = sub.add_parser("chat", help="call a file-configured OpenAI-compatible provider and capture hosted evidence")
    s.add_argument("--env-file", default=".env", help="provider configuration file (default: .env)")
    s.add_argument("--provider", help="name in PROVIDERS (default: DEFAULT_PROVIDER from the file)")
    inputs = s.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="text to send to the selected provider")
    inputs.add_argument("--input-file", help="UTF-8 file containing text to send")
    s.add_argument("--system", help="optional operator-supplied system instruction")
    s.add_argument("--tools-file", help="JSON array of function definitions; requests are captured, never executed")
    s.add_argument("--output", required=True, help="new hosted evidence directory (must not exist)")
    s.set_defaults(func=cmd_chat)
    s = sub.add_parser("capture-proxy", help="capture authorized local client API traffic")
    s.add_argument("--upstream", required=True, help="fixed full provider endpoint")
    s.add_argument("--protocol", required=True, choices=["openai-chat", "openai-responses", "anthropic"])
    s.add_argument("--output", required=True, help="new private evidence directory; parent must exist")
    s.add_argument("--port", type=int, default=8788)
    s.set_defaults(func=cmd_capture_proxy)
    s = sub.add_parser("capture-run", help="launch an unmodified harness through the local capture proxy")
    s.add_argument("--upstream", required=True, help="fixed full provider endpoint")
    s.add_argument("--protocol", required=True, choices=["openai-chat", "openai-responses", "anthropic"])
    s.add_argument("--output", required=True, help="new private evidence directory; parent must exist")
    s.add_argument("--port", type=int, default=8788)
    s.add_argument("harness", nargs=argparse.REMAINDER, help="-- followed by the harness command")
    s.set_defaults(func=cmd_capture_run)
    from .observation import add_parser as add_observation_parser

    from .assessment import add_parser as add_assessment_parser

    add_assessment_parser(sub)
    add_observation_parser(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:  # concise error for users; tracebacks via python -X dev if needed
        if args.command in ("monitor-events", "providers", "chat", "capture-proxy", "capture-run"):
            if isinstance(e, (OSError, ValueError)):
                print(f"error: {e}", file=sys.stderr)
                return 2
            raise
        from .evidence import ExperimentExistsError
        from .model_identity import IdentityMismatchError

        if isinstance(e, (IdentityMismatchError, ExperimentExistsError, FileNotFoundError, ValueError)):
            print(f"error: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
