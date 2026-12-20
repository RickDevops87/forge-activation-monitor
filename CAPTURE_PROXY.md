# Forge capture proxy — unmodified harness launch

This opt-in local proxy records observable model API traffic from an authorized
harness without modifying its source, tool hooks, prompts, or instructions.
It does not independently establish local tool execution or access hidden states
of hosted models.

## Launch once

Use a private directory and an approved upstream API/gateway. Load a real upstream
credential from your approved local secret source as FORGE_CAPTURE_UPSTREAM_KEY,
if needed. Never put keys in CLI arguments, source, chat, or evidence.

```bash
mkdir -p evidence
forge-activations capture-run --protocol anthropic \
  --upstream https://api.anthropic.com/v1/messages \
  --output evidence/claude-capture-001 -- claude
```

This starts a loopback proxy and launches the original harness command in the
foreground, using the same terminal. The launcher configures ANTHROPIC_BASE_URL
and a generated local API key for the child; the proxy injects the configured
upstream credential and does not record any HTTP headers. Do not use this with
an unsupported subscription login or authentication mechanism; verify that the
harness actually honors the environment and that provider terms allow the setup.
For OpenAI-style clients use `--protocol openai-chat` or
`--protocol openai-responses` with the corresponding fixed full upstream endpoint.
The launcher configures OPENAI_BASE_URL and OPENAI_API_KEY in those modes.
It does not reinterpret shell syntax; supply executable and arguments after --.
No shell or source modifications. The child still has its ordinary host permissions.

For manually launched clients the standalone `capture-proxy` command remains
available. Configure FORGE_CAPTURE_CLIENT_KEY with a distinct 32+ character
local key, use that key for requests at the proxy, and keep the upstream key
only in the proxy environment.

## What gets captured

- JSON request body: messages, context, tool definitions, tool results supplied
  back to the model, and other provider-visible content.
- JSON response or decoded SSE data: model responses, exposed reasoning content
  if actually returned by the provider, tool request names/IDs/arguments, usage
  and errors where present.
- Session ID, exchange ID, timestamps, status and transport outcome.
- Launcher process PID and exit code; a single session groups all exchanges
  from the harness launch.

Model-reported tool calls and next-request tool results reconstruct the observable
harness loop. These are claims or reported results, not independent proof of
local subprocess execution, file changes, network effects or authorization.
An API proxy cannot see local actions that never reach the provider boundary.
No assertion is made that a model or harness cannot perceive endpoint/configuration
changes. Do not use the proxy for unauthorized surveillance.

## Security and operational limitations

Fixed upstream route, explicit local authentication, loopback-only listener,
no redirects, no automatic fallback, no TLS interception, no header logging.
Unsupported routes return errors. OpenAI chat, Responses and Anthropic Messages
POST endpoints only; no WebSocket, multipart, compressed responses or protocol
translation. The child must honor standard endpoint settings. Capture files
are private (0600 in a new 0700 directory), one exchange per file, hashed records.
Configured credential values and common sensitive fields are removed; arbitrary
secrets or unusual encodings and fragmented credentials may not be recognized.
Use synthetic data to qualify, treat all results as confidential and review exports.
Capture beyond the 8 MiB limit or an unsupported body format is omitted rather
than silently truncated. Transport failure is recorded; transport completion is
not proof of semantic completion. Hard termination can lose unfinished captures.
Observe the terminal for evidence write errors. No external telemetry.

## Test

```bash
PYTHONPATH=src python tests/test_capture_proxy.py -v
```

The tests use owned local mock upstreams, not real provider accounts. They cover
JSON and SSE forwarding, credential filtering, route and auth restrictions,
tool-result visibility in subsequent requests, and an unmodified subprocess
launched with standard environment settings. Live SDK/harness qualification and
commercial release approval remain required.
