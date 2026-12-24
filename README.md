<!--
  claude-relay: Claude Code API server. A self-hosted OpenAI-compatible and Anthropic-compatible API server for Claude Code.
  Use an Anthropic API key, AWS Bedrock or Google Vertex AI (or your own Claude subscription login, for personal use) from any OpenAI SDK or Anthropic SDK client.
  Python, FastAPI, Claude Agent SDK. MIT licensed.
-->

# claude-relay: Claude Code API server

<p>
  <a href="https://github.com/anandhakrishnanaji/claude-relay/actions/workflows/ci.yml"><img src="https://github.com/anandhakrishnanaji/claude-relay/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.10 to 3.13" />
  <img src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic%20compatible-8A2BE2" alt="OpenAI and Anthropic compatible API" />
</p>

**claude-relay is a self-hosted Claude Code API server. It exposes Claude Code through the OpenAI Chat Completions API (`/v1/chat/completions`) and the Anthropic Messages API (`/v1/messages`).** Point any OpenAI or Anthropic client library at it by changing the base URL, and your requests run through Claude Code using an Anthropic API key, Bedrock or Vertex, or, for your own personal use, your Claude subscription login (see [Terms Compliance](#terms-compliance)).

![claude-relay demo: start the server, stream a curl request, call it from the OpenAI SDK](docs/demo.gif)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Hello, Claude"}],
)
print(reply.choices[0].message.content)
```

**Run it:**

```bash
export ANTHROPIC_API_KEY=...   # or, for personal use: claude auth login
uvx claude-relay-server    # serves http://localhost:8000/v1
```

See [INSTALL.md](./INSTALL.md) for pipx/pip, an always-on service and Docker.

## Highlights

- **Two APIs, one server.** OpenAI-compatible `/v1/chat/completions` and Anthropic-compatible `/v1/messages`. Both support streaming (SSE).
- **Honours system prompts.** Your system message replaces Claude Code's own prompt on every endpoint, and `/v1/messages` also accepts `system` as a list of text blocks, as the Anthropic SDK sends it.
- **Tools off by default.** Both endpoints run a single turn without tools, so untrusted text in a prompt can't run commands. To give Claude its Bash/Read/Write tools, the server must set `ALLOW_TOOLS=true` and the request must send `"enable_tools": true`.
- **Isolated from host settings.** Requests don't load the host's `~/.claude/CLAUDE.md`, settings, skills or plugins. Set `CLAUDE_SETTING_SOURCES=user,project,local` to opt back in.
- **Flexible auth.** `ANTHROPIC_API_KEY`, AWS Bedrock, Google Vertex AI or Claude CLI login (subscription, personal use only; see [Terms Compliance](#terms-compliance)), auto-detected.
- **Ships deploy tooling.** `scripts/install-service.sh` sets up an always-on systemd user service, and the `Dockerfile` builds a non-root production image. See [Always-on local service](#always-on-local-service-linux-systemd) and [Docker](#docker).

## What is claude-relay for?

claude-relay is for developers who want to call Claude Code from tools and code written against the OpenAI or Anthropic APIs. Typical uses:

- **Testing your own app locally during development.** Point an app built on the OpenAI or Anthropic SDK at `http://localhost:8000/v1` and run it against a real model on your own machine. This is the personal use that subscription login fits (see [Terms Compliance](#terms-compliance)).
- Using an existing **OpenAI Python or JavaScript SDK** app with Claude, with only a base-URL change.
- Connecting **chat UIs, editors and agent frameworks** that accept a custom OpenAI-compatible endpoint.
- Scripting Claude Code over **plain HTTP/curl** instead of the CLI.

It runs on the official [Claude Agent SDK](https://pypi.org/project/claude-agent-sdk/), which bundles the Claude Code CLI, so no separate Node.js install is needed.

## Version

**Current Version:** 4.1.0
- **Security fix, please upgrade:** `@/path` text in a prompt was expanded into that file's contents, so any API caller could read files the server user can read. Prompts are now sent verbatim.
- **Token-by-token streaming** on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. Before, the reply arrived in one chunk.
- **`MAX_CONCURRENT_RUNS`** (default 4) caps CLI processes. Extra requests queue for up to 60 s, then get a 503 with `Retry-After`.
- **`REJECT_UNSUPPORTED_PARAMS=true`** returns a 400 for `tools` and JSON mode instead of logging a warning.
- **`claude-relay doctor`** checks the login and settings.

**4.0.0:**
- **Safer defaults:** CORS allows no origins (`CORS_ORIGINS=[]`), and a `Host` allow-list (`ALLOWED_HOSTS`) blocks DNS rebinding. Claude Code tools need `ALLOW_TOOLS=true` on the server as well as `"enable_tools": true` in the request.
- **Real model names:** responses report the model that actually answered. The default is `sonnet`, and non-Claude names like `gpt-4o` get a 400 unless `MODEL_ALIASES` maps them.
- **New `/v1/responses` endpoint** (OpenAI Responses API, text only, with streaming). `/v1/messages` streams for real and returns Anthropic-style errors.
- **Effort, thinking and fallback:** `reasoning_effort` / `X-Claude-Effort`, a working thinking budget, and `FALLBACK_MODEL` / `X-Claude-Fallback-Model`.
- **Accurate responses:** real token usage and stop reasons, no output filtering, a 401 `claude_cli_not_authenticated` when the Claude Code login is missing, and an `error` event when a stream fails.
- **Sessions:** capped by `MAX_SESSIONS`, `MAX_SESSION_MESSAGES` and `SESSION_TTL_MINUTES`; the session endpoints need the API key when one is set.
- **Removed:** MCP support, `/v1/compatibility`, `/v1/debug/request`, `FAST_MODEL`, and the `X-Claude-Allowed-Tools` / `X-Claude-Permission-Mode` headers.

**Upgrading from 3.x:** if clients reach the server by any name other than localhost (a LAN IP, a container name, a Tailscale name), add it to `ALLOWED_HOSTS`. Add `MODEL_ALIASES` for clients that send `gpt-*` model names, `ALLOW_TOOLS=true` if they send `enable_tools`, and `CORS_ORIGINS` for browser clients. `MAX_TIMEOUT` is in milliseconds.

**3.0.0:**
- **Published on PyPI** as `claude-relay-server`: run it with `uvx claude-relay-server`, or install the `claude-relay` command with `uv tool install` / `pipx install`
- **New `claude-relay` command** with `--host`, `--port`, `--api-key`, `--generate-api-key` and `--env-file`
- **Binds to `127.0.0.1` by default**, and warns if you expose it without an API key
- **No startup prompt**: the interactive "Enable API key protection?" question is gone, so it runs cleanly from scripts and services
- **Docker image** at `ghcr.io/anandhakrishnanaji/claude-relay`

**Upgrading from 2.x:** the Python package moved from `src` to `claude_relay`. Replace `uvicorn src.main:app` with `claude-relay` (or `uvicorn claude_relay.main:app`). If you used the systemd service, rerun `./scripts/install-service.sh`. If you relied on the server listening on all interfaces, pass `--host 0.0.0.0` and set an API key.

**2.3.0:**
- **Live `/v1/models` discovery:** When `ANTHROPIC_API_KEY` is set, the wrapper fetches Anthropic's live model list (cached) instead of serving the static fallback
- **Dynamic default Sonnet:** `DEFAULT_MODEL` resolves to the latest Sonnet at startup when `ANTHROPIC_API_KEY` is configured; falls back to `claude-sonnet-4-6` otherwise
- **Operator overrides:** New `CLAUDE_MODELS_OVERRIDE` and `MODEL_LIST_*` env vars
- **Updated catalog:** Claude 4.6 family added to the static fallback list

## Features

### 🔥 **Core API Compatibility**
- OpenAI-compatible `/v1/chat/completions` endpoint
- Anthropic-compatible `/v1/messages` endpoint
- OpenAI Responses API `/v1/responses` (text only, stateless)
- Support for both streaming and non-streaming responses
- Compatible with OpenAI Python SDK and all OpenAI client libraries
- Automatic model validation and selection

### 🛠 **Claude Agent SDK Integration**
- **Official Claude Agent SDK** integration
- **Accurate token counting** - input/output tokens from SDK
- **Session management** - proper session IDs and continuity
- **Enhanced error handling** with detailed authentication diagnostics
- **Modern SDK features** - Latest capabilities and improvements

### 🔐 **Multi-Provider Authentication**
- **Automatic detection** of authentication method
- **Direct API key** - `ANTHROPIC_API_KEY` environment variable
- **AWS Bedrock** - enterprise authentication with AWS credentials
- **Google Vertex AI** - GCP authentication support
- **Claude CLI auth** - works with existing `claude auth` setup (personal use only, see [Terms Compliance](#terms-compliance))

### ⚡ **Advanced Features**
- **System prompt support** via SDK options
- **Optional tool usage** - Enable Claude Code tools (Read, Write, Bash, etc.) when needed
- **Fast default mode** - Tools disabled by default for OpenAI API compatibility
- **Optional API key protection** - `--api-key` or `--generate-api-key`
- **Comprehensive logging** and debugging capabilities

### 🌐 **Interactive Landing Page**
- **API Explorer** at root URL (`http://localhost:8000/`)
- **Live endpoint testing** - Expandable accordions fetch real-time data
- **Light/dark theme toggle** - Persists preference in localStorage
- **Copy-to-clipboard** - One-click copy for Quick Start commands
- **Version badge** and GitHub link

## Quick Start

You need Python 3.10+ (uv fetches it for you) and credentials for Claude:

- an Anthropic API key in `ANTHROPIC_API_KEY`, or
- AWS Bedrock / Google Vertex AI (see [Configuration](#configuration)), or
- for your own personal use, a Claude subscription: install the [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) and run `claude auth login` (see [Terms Compliance](#terms-compliance)).

```bash
uvx claude-relay-server
```

That downloads and starts the server on `http://localhost:8000`. Point your client at `http://localhost:8000/v1` (OpenAI) or `http://localhost:8000` (Anthropic) and stop it with Ctrl+C when you're done.

> **Note:** The Claude Code CLI is bundled with the Claude Agent SDK, so Node.js is only needed if you want the standalone CLI for `claude auth login`.

## Installation

To keep the `claude-relay` command installed instead of using `uvx`:

```bash
uv tool install claude-relay-server   # or: pipx install claude-relay-server
claude-relay                          # start it
uv tool upgrade claude-relay-server   # later, to update
```

`pip install claude-relay-server` into a virtualenv works too.

**From source** (to work on claude-relay itself):

```bash
git clone https://github.com/anandhakrishnanaji/claude-relay
cd claude-relay
uv venv .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/uvicorn claude_relay.main:app --reload --port 8000   # auto-reloads on code changes
```

## Configuration

Settings come from command-line flags, then environment variables, then a `.env` file in the directory you run `claude-relay` from (or the file given with `--env-file`). See [.env.example](./.env.example) for every option. The common ones:

```env
# Explicit authentication method (optional)
# Options: cli, api_key, bedrock, vertex
# If not set, auto-detects based on available credentials
# CLAUDE_AUTH_METHOD=cli

# Optional API key clients must send as "Authorization: Bearer <key>"
# API_KEY=your-optional-api-key

# Interface and port (same as --host / --port)
CLAUDE_WRAPPER_HOST=127.0.0.1
PORT=8000

# Timeout in milliseconds
MAX_TIMEOUT=600000

# Browser origins allowed to call the API (JSON list; default: none)
CORS_ORIGINS=[]

# Host header allow-list (default: localhost,127.0.0.1,::1,[::1],*.localhost)
# ALLOWED_HOSTS=localhost,127.0.0.1

# Honour "enable_tools": true in requests (default: false, such requests get a 403)
# ALLOW_TOOLS=true

# Working directory for Claude Code (optional)
# If not set, uses an isolated temporary directory for security
# CLAUDE_CWD=/path/to/your/workspace
```

### 📁 **Working Directory Configuration**

By default, Claude Code runs in an **isolated temporary directory** to prevent it from accessing the wrapper's source code. This enhances security by ensuring Claude Code only has access to the workspace you intend.

**Configuration Options:**

1. **Default (Recommended)**: Automatically creates a temporary isolated workspace
   ```bash
   # No configuration needed - secure by default
   claude-relay
   ```

2. **Custom Directory**: Set a specific workspace directory
   ```bash
   export CLAUDE_CWD=/path/to/your/project
   claude-relay
   ```

3. **Via .env file**: Add to your `.env` file
   ```env
   CLAUDE_CWD=/home/user/my-workspace
   ```

**Important Notes:**
- The temporary directory is automatically cleaned up when the server stops
- This prevents Claude Code from accidentally modifying the wrapper's own code
- Runs on macOS and Linux; Windows is untested

### 🔐 **API Security Configuration**

By default the server listens on `127.0.0.1` with no API key, which is what you want for local development: only programs on your machine can reach it.

To require a key, pass one or let claude-relay generate one:

```bash
claude-relay --api-key my-secret          # or set API_KEY in the environment / .env
claude-relay --generate-api-key           # prints a random key for this run
```

Clients then send `Authorization: Bearer <key>` (with the OpenAI SDK, pass it as `api_key`).

If you listen on another interface (`--host 0.0.0.0`), set an API key. claude-relay warns at startup if you don't, because anyone who can reach the port can use your Claude account.

### 🛡️ **Rate Limiting**

Built-in rate limiting protects against abuse and ensures fair usage:

- **Chat Completions** (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`): 10 requests/minute
- **Auth Status** (`/v1/auth/status`): 10 requests/minute
- **Health Check** (`/health`): 30 requests/minute

Rate limits are applied per IP address using a fixed window algorithm. The IP is the TCP peer: `X-Forwarded-For` is ignored unless the proxy's address is in `FORWARDED_ALLOW_IPS` (for example `FORWARDED_ALLOW_IPS=127.0.0.1` behind a local nginx). Behind such a proxy without it, all clients share one limit. When exceeded, the API returns HTTP 429 with a structured error response:

```json
{
  "error": {
    "message": "Rate limit exceeded. Try again in 60 seconds.",
    "type": "rate_limit_exceeded",
    "code": "too_many_requests",
    "retry_after": 60
  }
}
```

Configure rate limiting through environment variables:

```bash
RATE_LIMIT_ENABLED=true
RATE_LIMIT_CHAT_PER_MINUTE=10
RATE_LIMIT_AUTH_PER_MINUTE=10
RATE_LIMIT_HEALTH_PER_MINUTE=30
```

## Running the Server

```bash
claude-relay                              # http://localhost:8000
claude-relay --port 9000                  # another port
claude-relay --host 0.0.0.0 --api-key KEY # reachable from your network
claude-relay --env-file ~/claude-relay.env
claude-relay --debug                      # verbose logging
claude-relay --help
```

`python -m claude_relay` runs the same command. If the port is taken, claude-relay exits with an error instead of silently picking another port, so your clients' base URL stays correct.

To check your Claude credentials before starting:

```bash
claude --version
claude --print --model claude-haiku-4-5-20251001 "Hello"
```

### Always-on local service (Linux, systemd)

Run the wrapper in the background at a fixed URL, starting at boot and restarting on crashes. It uses your Claude subscription login, so no `ANTHROPIC_API_KEY` is needed.

**Requirements:** [uv](https://docs.astral.sh/uv/) and a logged-in Claude CLI (`claude auth login`).

```bash
./scripts/install-service.sh
```

The script:
- creates `.venv` (Python 3.12) and installs the project
- writes `.env` if it doesn't exist (CLI auth, `127.0.0.1:8787`, rate limiting off)
- installs and starts the `claude-wrapper` systemd user service
- enables linger so the service keeps running after you log out
- waits for `/health` and prints the URL

Your fixed URL is **`http://claude.localhost:8787/v1`**. Any `*.localhost` name resolves to your own machine, so no DNS or `/etc/hosts` setup is needed.

```python
from openai import OpenAI
client = OpenAI(base_url="http://claude.localhost:8787/v1", api_key="not-needed")
```

The service listens on `127.0.0.1` only, so other devices can't reach it. To expose it on your network, set `HOST=0.0.0.0` and add an `API_KEY` to `.env` so nobody else can use your subscription.

**Managing the service:**
```bash
systemctl --user status claude-wrapper     # check it
systemctl --user restart claude-wrapper    # after git pull or editing .env
journalctl --user -u claude-wrapper -f     # live logs
PORT=9000 ./scripts/install-service.sh     # reinstall on another port (delete .env first)
./scripts/install-service.sh --uninstall   # remove the service
```

After a `git pull` that changes dependencies, rerun `./scripts/install-service.sh`. If your Claude login expires, run `claude auth login` and restart the service.

## Docker

Each release publishes a multi-arch image (amd64, arm64) to GHCR. It runs as a non-root user (uid 1000), which the Claude CLI requires when tools are enabled.

```bash
docker run -d --name claude-relay --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -v ~/.claude:/home/app/.claude \
  -e CLAUDE_CONFIG_DIR=/home/app/.claude \
  ghcr.io/anandhakrishnanaji/claude-relay:latest
```

- The `~/.claude` mount is read-write so the CLI can refresh its login token. To use an API key instead, drop the mount and pass `-e ANTHROPIC_API_KEY=...`.
- If your uid isn't 1000, build the image yourself: `docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t claude-relay .`
- To give Claude a workspace, add `-v /path/to/project:/workspace -e CLAUDE_CWD=/workspace`.
- `-p 127.0.0.1:8000:8000` keeps it local. If you publish the port more widely, add `-e API_KEY=...`.

The image is built from the `Dockerfile` in the repo root, with the dependency versions pinned in `poetry.lock`. The included `docker-compose.yml` builds the same image. [`examples/docker-compose.open-webui.yml`](examples/docker-compose.open-webui.yml) runs it together with Open WebUI.

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `CLAUDE_WRAPPER_HOST` | Interface to bind (`--host`) | `127.0.0.1` (`0.0.0.0` in the Docker image) |
| `PORT` | Server port (`--port`) | `8000` |
| `API_KEY` | Key clients must send as a bearer token (`--api-key`) | - |
| `MAX_TIMEOUT` | Request timeout in milliseconds (600000 = 10 minutes) | `600000` |
| `CLAUDE_CWD` | Working directory | temp dir |
| `CLAUDE_SETTING_SOURCES` | Comma-separated filesystem settings the CLI loads per request (`user`, `project`, `local`). Empty isolates requests from the host's `~/.claude/CLAUDE.md`, settings, skills and plugins. | empty |
| `CORS_ORIGINS` | JSON list of browser origins allowed to call the API. `["*"]` allows any origin, without credentials; only use it with `API_KEY` set. | `[]` (none) |
| `ALLOWED_HOSTS` | Comma-separated `Host` header allow-list; wildcards like `*.example.com` are allowed. Protects against DNS rebinding. Add every name clients use (LAN IP, container name, ...). `*` disables the check. | `localhost,127.0.0.1,::1,[::1],*.localhost` |
| `FORWARDED_ALLOW_IPS` | Comma-separated proxy IPs whose `X-Forwarded-For` is trusted for the client IP (rate limits, logs). Read by `claude-relay`; plain `uvicorn` trusts `127.0.0.1` by default. | empty (none) |
| `MAX_SESSIONS` | Most sessions kept in memory at once. Creating one more evicts the least recently used. | `1000` |
| `SESSION_TTL_MINUTES` | Minutes of inactivity before a session expires. | `60` |
| `MAX_SESSION_MESSAGES` | Most messages a session keeps; the oldest non-system messages are dropped first. | `200` |
| `MAX_CONCURRENT_RUNS` | Most Claude Code runs (one CLI process each) at once. Further requests wait up to 60 seconds for a slot, then get a 503 with `Retry-After`. | `4` |
| `REJECT_UNSUPPORTED_PARAMS` | Return a 400 for requests using `tools`, `functions`, a forced `tool_choice` or a non-text `response_format` (Anthropic: `tools`, a forced `tool_choice`) instead of answering in plain text with a logged warning. | `false` |
| `ALLOW_TOOLS` | Honour `"enable_tools": true` in requests. Tools run Bash/Write/Edit with permissions bypassed. When off, such requests get a 403. | `false` |
| `CLAUDE_AUTH_METHOD` | Auth method: `cli`, `api_key`, `bedrock`, `vertex` | auto-detect |
| `ANTHROPIC_API_KEY` | Direct Anthropic API key. Optional — also unlocks live `/v1/models` discovery and dynamic latest-Sonnet default. Not required when using Bedrock, Vertex, or Claude CLI subscription auth. | - |
| `DEFAULT_MODEL` | Override the default model. When unset and `ANTHROPIC_API_KEY` is configured, the wrapper resolves the latest Sonnet at startup; otherwise it uses the `sonnet` alias, which Claude Code maps to its latest Sonnet. | auto |
| `MODEL_ALIASES` | Comma-separated `name=model` pairs applied to the request's `model` on both endpoints, for clients that hard-code other names, e.g. `gpt-4o=sonnet,gpt-4o-mini=haiku`. | - |
| `FALLBACK_MODEL` | Model Claude Code switches to when the requested one is overloaded or unavailable. Ignored when it equals the request's model. Per request: `X-Claude-Fallback-Model` header. | - |
| `CLAUDE_MODELS_OVERRIDE` | Comma-separated model IDs to advertise via `/v1/models`. Takes precedence over both live and static lists. | - |
| `MODEL_LIST_CACHE_TTL_SECONDS` | Cache TTL for live `/v1/models` results. | `3600` |
| `MODEL_LIST_ERROR_TTL_SECONDS` | Short cache TTL applied when the live fetch fails, so transient outages don't suppress live discovery for the full hour. | `60` |
| `MODEL_LIST_REQUEST_TIMEOUT_SECONDS` | HTTP timeout for the live model fetch. | `5` |

### Management

```bash
docker logs -f claude-relay        # View logs
docker stop claude-relay           # Stop
docker start claude-relay          # Start
docker rm claude-relay             # Remove
```

### Test

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

## Usage Examples

### Using curl

```bash
# Basic chat completion (no auth)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-6",
    "messages": [
      {"role": "user", "content": "What is 2 + 2?"}
    ]
  }'

# With API key protection (when enabled)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-generated-api-key" \
  -d '{
    "model": "claude-sonnet-4-6",
    "messages": [
      {"role": "user", "content": "Write a Python hello world script"}
    ],
    "stream": true
  }'
```

### Using OpenAI Python SDK

```python
from openai import OpenAI

# Configure client (automatically detects auth requirements)
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="your-api-key-if-required"  # Only needed if protection enabled
)

# Alternative: Let examples auto-detect authentication
# The wrapper's example files automatically check server auth status

# Basic chat completion
response = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What files are in the current directory?"}
    ]
)

print(response.choices[0].message.content)
# Output: Fast response without tool usage (default behaviour)

# Enable tools when you need them (e.g., to read files)
response = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[
        {"role": "user", "content": "What files are in the current directory?"}
    ],
    extra_body={"enable_tools": True}  # Enable tools (server needs ALLOW_TOOLS=true)
)
print(response.choices[0].message.content)
# Output: Claude will actually read your directory and list the files!

# Check real costs and tokens
print(f"Cost: ${response.usage.total_tokens * 0.000003:.6f}")  # Real cost tracking
print(f"Tokens: {response.usage.total_tokens} ({response.usage.prompt_tokens} + {response.usage.completion_tokens})")

# Streaming
stream = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[
        {"role": "user", "content": "Explain quantum computing"}
    ],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")

# Responses API (text only)
response = client.responses.create(
    model="claude-sonnet-4-6",
    instructions="Be brief.",
    input="Explain quantum computing",
)
print(response.output_text)

for event in client.responses.create(model="claude-sonnet-4-6", input="Hi", stream=True):
    if event.type == "response.output_text.delta":
        print(event.delta, end="")
```

`/v1/responses` takes `input` as a string or a list of messages (text parts only; images and files are dropped), `instructions` as the system prompt, and `stream`. It is stateless and text only: requests with `tools`, `tool_choice: "required"`, `previous_response_id` or `conversation` get HTTP 400, so send the whole conversation in `input` each time. `max_output_tokens`, `temperature`, `top_p` and `reasoning` are accepted but not applied.

## Connecting clients

Any client with a custom OpenAI base URL works. Use `sonnet`, `opus` or `haiku` as the model name (or map the client's names with `MODEL_ALIASES`), and the API key if the server has one (any non-empty string otherwise).

| Client | Setting |
|---|---|
| **Open WebUI** | Admin Settings → Connections → OpenAI: URL `http://<host>:8000/v1`. In Docker, use the relay's service name and add it to `ALLOWED_HOSTS`; see [`examples/docker-compose.open-webui.yml`](examples/docker-compose.open-webui.yml). Set the task model (titles, tags, follow-ups) to `haiku` so background requests use the cheap model. |
| **Continue** | In `config.yaml`, a model with `provider: openai`, `model: sonnet`, `apiBase: http://localhost:8000/v1`. |
| **Aider** | `OPENAI_API_BASE=http://localhost:8000/v1 OPENAI_API_KEY=<key> aider --model openai/sonnet` |
| **LangChain** | `ChatOpenAI(base_url="http://localhost:8000/v1", api_key="<key>", model="sonnet")`, or `ChatAnthropic(base_url="http://localhost:8000", ...)`. Tool-calling agents need function calling, which isn't supported yet. |
| **n8n** | An OpenAI credential with Base URL `http://<host>:8000/v1`. From the n8n container, use an address it can reach and add that name to `ALLOWED_HOSTS`. |

Cursor sends custom base URLs through its own servers, so it can't reach a server on `localhost`.

## Supported Models

The wrapper exposes Claude's full model catalog. When `ANTHROPIC_API_KEY` is set, `/v1/models` returns Anthropic's live list (cached for 1 hour) and the wrapper picks the latest Sonnet as `DEFAULT_MODEL` at startup. When the key is absent — for example, when running with Bedrock, Vertex, or Claude CLI subscription auth — the static list below is served and the `sonnet` alias is the default. Operators who want a curated list regardless of auth can set `CLAUDE_MODELS_OVERRIDE`.

Responses report the model that actually ran (e.g. `claude-haiku-5-5` for a request for `haiku`).

**Effort and thinking:** on `/v1/chat/completions`, OpenAI `reasoning_effort` maps to Claude's effort level (`none`/`minimal` -> `low`, `low`, `medium`, `high`, `xhigh`). The `X-Claude-Effort` header (`low`, `medium`, `high`, `xhigh`, `max`) overrides it, and `X-Claude-Max-Thinking-Tokens` sets a thinking budget (`0` turns thinking off). `/v1/messages` accepts Anthropic's `thinking` and `output_config.effort`. `max_tokens` is ignored: Claude Code has no per-request output cap.

Model names are checked before Claude Code runs. Names that are not Claude models (no `claude` in the name and not an alias, e.g. `gpt-4o`) get a 400 unless `MODEL_ALIASES` maps them. Other `claude-*` names are passed through, so new models work before this list is updated; if Claude Code does not know one, the request fails with a 400 (`model_not_found` on `/v1/chat/completions`, `invalid_request_error` on `/v1/messages`). Bedrock ARNs without `claude` in them need a `MODEL_ALIASES` entry. Every error on `/v1/messages` (including 401, 403, 422, 429 and 5xx) uses the Anthropic shape `{"type": "error", "error": {"type": ..., "message": ...}}`; mid-stream failures arrive as an `error` event.

### Aliases
`sonnet`, `opus`, `haiku`, `fable`, `best`, `opusplan`, `sonnet[1m]`, `opus[1m]` and `fable[1m]`. Claude Code resolves them to its current model of that family, and `/v1/models` lists them (unless `CLAUDE_MODELS_OVERRIDE` is set).

### Claude 5.x
- `claude-opus-5-5`, `claude-opus-5`
- `claude-sonnet-5-5`, `claude-sonnet-5`
- `claude-haiku-5-5`
- `claude-fable-5-1`, `claude-fable-5`

### Claude 4.x
- `claude-opus-4-8`, `claude-opus-4-7`, `claude-opus-4-6`, `claude-opus-4-5-20251101`, `claude-opus-4-1-20250805`
- `claude-sonnet-4-6`, `claude-sonnet-4-5-20250929`
- `claude-haiku-4-5-20251001`

**Note:** Claude 3.x models are not supported by the Claude Agent SDK. The model parameter is passed to Claude Code via the SDK's model selection.

## Session Continuity 🆕

The wrapper now supports **session continuity**, allowing you to maintain conversation context across multiple requests. This is a powerful feature that goes beyond the standard OpenAI API.

### How It Works

- **Stateless Mode** (default): Each request is independent, just like the standard OpenAI API
- **Session Mode**: Include a `session_id` to maintain conversation history across requests

### Using Sessions with OpenAI SDK

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"
)

# Start a conversation with session continuity
response1 = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[
        {"role": "user", "content": "Hello! My name is Alice and I'm learning Python."}
    ],
    extra_body={"session_id": "my-learning-session"}
)

# Continue the conversation - Claude remembers the context
response2 = client.chat.completions.create(
    model="claude-sonnet-4-6",
    messages=[
        {"role": "user", "content": "What's my name and what am I learning?"}
    ],
    extra_body={"session_id": "my-learning-session"}  # Same session ID
)
# Claude will remember: "Your name is Alice and you're learning Python."
```

### Using Sessions with curl

```bash
# First message (add -H "Authorization: Bearer your-key" if auth enabled)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-6",
    "messages": [{"role": "user", "content": "My favourite color is blue."}],
    "session_id": "my-session"
  }'

# Follow-up message - context is maintained
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-6",
    "messages": [{"role": "user", "content": "What's my favourite color?"}],
    "session_id": "my-session"
  }'
```

### Session Management

The wrapper provides endpoints to manage active sessions:

- `GET /v1/sessions` - List all active sessions
- `GET /v1/sessions/{session_id}` - Get session details
- `DELETE /v1/sessions/{session_id}` - Delete a session
- `GET /v1/sessions/stats` - Get session statistics

```bash
# List active sessions
curl http://localhost:8000/v1/sessions

# Get session details
curl http://localhost:8000/v1/sessions/my-session

# Delete a session
curl -X DELETE http://localhost:8000/v1/sessions/my-session
```

### Session Features

- **Automatic Expiration**: Sessions expire after `SESSION_TTL_MINUTES` (default 60) of inactivity
- **Bounded History**: A session keeps at most `MAX_SESSION_MESSAGES` (default 200) messages, dropping the oldest first; a new system message replaces the stored one
- **Streaming Support**: Session continuity works with both streaming and non-streaming requests
- **Memory Persistence**: Full conversation history is maintained within the session
- **Efficient Storage**: Only active sessions are kept in memory

### Examples

See `examples/session_continuity.py` for comprehensive Python examples and `examples/session_curl_example.sh` for curl examples.

## API Endpoints

### Core Endpoints
- `GET /` - Interactive landing page with API explorer
- `POST /v1/chat/completions` - OpenAI-compatible chat completions (supports `session_id`)
- `POST /v1/messages` - Anthropic-compatible messages endpoint
- `POST /v1/responses` - OpenAI Responses API (text only, stateless, supports streaming)
- `GET /v1/models` - List available models
- `GET /v1/auth/status` - Check authentication status and configuration
- `GET /version` - Get API version
- `GET /health` - Health check endpoint

### Session Management Endpoints 🆕
- `GET /v1/sessions` - List all active sessions
- `GET /v1/sessions/{session_id}` - Get detailed session information
- `DELETE /v1/sessions/{session_id}` - Delete a specific session
- `GET /v1/sessions/stats` - Get session manager statistics

## Limitations

- **No OpenAI function calling or JSON mode.** Requests with `tools`, `functions`, a forced `tool_choice` or a non-text `response_format` are answered in plain text and the server logs a warning. Set `REJECT_UNSUPPORTED_PARAMS=true` to return a 400 instead.
- **Sampling parameters** (`temperature`, `top_p`, `max_tokens`, penalties, `logit_bias`) are accepted but Claude Code doesn't apply them exactly.
- **Images in messages** are converted to text placeholders.
- **Multiple responses** (`n > 1`) are not supported.
- **Sessions** live in memory and are lost when the server restarts.

## Troubleshooting

Start with `claude-relay doctor`. It prints the settings that decide which requests succeed (allowed hosts, model aliases, tools, CORS) and checks the Claude Code login without making a model call. It exits non-zero when the login is missing.

1. **400 Invalid host header**: the client reaches the server by a name that isn't in `ALLOWED_HOSTS` (a LAN IP, a container name, a Tailscale name). Add it, e.g. `ALLOWED_HOSTS=localhost,127.0.0.1,claude-wrapper,*.ts.net`.

2. **400 for a `gpt-*` model**: map the name with `MODEL_ALIASES`, e.g. `gpt-4o=sonnet,gpt-4o-mini=haiku`.

3. **Claude CLI not found**: claude-relay runs the CLI bundled with `claude-agent-sdk`, or `claude` on `PATH` if the SDK has none. Reinstall claude-relay, or check `which claude`.

4. **Authentication errors**:
   ```bash
   # Shows whether the CLI is logged in (no model call); claude-relay runs this at startup
   claude auth status
   # If it says "loggedIn": false, run: claude auth login
   ```

5. **Timeout errors**:
   - Increase `MAX_TIMEOUT` in `.env`
   - Note: Claude Code can take time for complex requests

## Testing

The test suite runs in-process with the Claude Agent SDK mocked, so it needs no running server and makes no Claude calls:

```bash
poetry install --with dev
poetry run pytest tests/
poetry run black --check claude_relay tests
```

To try a running server by hand, use the scripts in [examples/](./examples/), or:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/auth/status | python -m json.tool
```

## FAQ

### Can I use my Claude Pro or Max subscription with the OpenAI SDK?
For your own personal use on your own machine, yes: run `claude auth login` on the host, start claude-relay, and point the OpenAI SDK's `base_url` at `http://<host>:8000/v1`. Don't let other people or apps use it through your subscription; Anthropic [doesn't allow](https://code.claude.com/docs/en/legal-and-compliance#authentication-and-credential-use) routing other users' requests through Pro/Max credentials. Read [Terms Compliance](#terms-compliance) first.

### Does it support streaming?
Yes, on all three: pass `"stream": true` to get server-sent events. `/v1/messages` streams Anthropic events (`message_start` ... `message_stop`), so `client.messages.stream(...)` in the Anthropic SDK works. Text arrives token by token as Claude writes it.

### Does it support OpenAI function calling?
Not yet. OpenAI-style `tools` are not mapped: Claude answers in plain text and the server logs a warning (or returns a 400 with `REJECT_UNSUPPORTED_PARAMS=true`). Claude Code's own tools (Bash, Read, Write and others) can be turned on per request with `"enable_tools": true` once the server sets `ALLOW_TOOLS=true`.

### Which models can I use?
Any model Claude Code accepts, such as `sonnet`, `claude-opus-5-5` and `claude-haiku-4-5-20251001`. Map other names (e.g. `gpt-4o`) with `MODEL_ALIASES`. With `ANTHROPIC_API_KEY` set, `/v1/models` returns Anthropic's live list. See [Supported Models](#supported-models).

### Is it safe to expose on a network?
Set `API_KEY` so clients must send a bearer token, keep tools off unless you need them, and keep it on a private network. See [API Security Configuration](#-api-security-configuration).

### How is this different from calling the Anthropic API directly?
Requests go through Claude Code, so you get Claude Code's agent loop and can optionally give Claude its coding tools. If you already have an API key and don't need Claude Code, the Anthropic API is simpler.

## Terms Compliance

This wrapper is designed to be compliant with [Anthropic's Terms of Service](https://www.anthropic.com/legal).

### Requirements for Users

> **Important:** You must have your own valid Claude subscription or API access to use this wrapper.

- **Claude Pro or Max subscription** - For CLI authentication (`claude auth login`)
- **Anthropic API key** - Available at [platform.claude.com](https://platform.claude.com)
- **AWS Bedrock or Google Vertex AI** - For enterprise cloud authentication

This wrapper does not provide Claude access - it provides an OpenAI-compatible interface to Claude services you already have access to.

### How This Wrapper Works

- **Uses the official Claude Agent SDK** - The same SDK Anthropic provides for developers
- **Each user authenticates individually** - No credential sharing or pooling
- **Format translation only** - Converts OpenAI-format requests to Claude SDK calls
- **No reselling** - Users access Claude through their own subscriptions/API keys

### Personal vs Commercial Use

| Use Case | Recommended Authentication | Notes |
|----------|---------------------------|-------|
| Personal projects | API Key, or CLI Auth (Pro/Max) | Subscription: only you, on your own machine |
| Business/Commercial | API Key, Bedrock, or Vertex AI | Use [platform.claude.com](https://platform.claude.com) |
| High-scale applications | Bedrock or Vertex AI | Enterprise authentication recommended |

**Note on Consumer Plans:** Anthropic's [Agent SDK docs](https://code.claude.com/docs/en/agent-sdk/overview) say: "Unless previously approved, Anthropic does not allow third party developers to offer claude.ai login or rate limits for their products, including agents built on the Claude Agent SDK." Its [Claude Code legal page](https://code.claude.com/docs/en/legal-and-compliance#authentication-and-credential-use) adds that developers may not "route requests through Free, Pro, or Max plan credentials on behalf of their users", that it does not prevent "an end user from signing in to the unmodified Claude Code binary with their own Claude subscription", and that Pro/Max limits "assume ordinary, individual usage of Claude Code and the Agent SDK". claude-relay runs the unmodified Claude Code binary and never sees your login, but Anthropic hasn't said whether a self-hosted API in front of it counts as ordinary, individual use. If you use a subscription, use it only for yourself; for anything shared, automated at scale, or commercial, use an API key, Bedrock or Vertex.

### Authentication Methods

| Method | Terms | Compliance |
|--------|-------|------------|
| `ANTHROPIC_API_KEY` | Commercial Terms | Explicitly allowed for programmatic access |
| AWS Bedrock | Commercial Terms | Explicitly allowed for programmatic access |
| Google Vertex AI | Commercial Terms | Explicitly allowed for programmatic access |
| CLI Auth (Pro/Max) | Consumer Terms | Your own personal use only; not explicitly addressed by Anthropic ([source](https://code.claude.com/docs/en/legal-and-compliance#authentication-and-credential-use)) |

### CLI Authentication Note

With CLI auth, you sign in through Anthropic's own flow (`claude auth login`) and the wrapper runs the unmodified Claude Code binary bundled with the Agent SDK; the CLI handles your credentials, and the wrapper never stores or forwards them. That doesn't make it the same as using Claude Code interactively: the Consumer Terms bar automated access "except when you are accessing our Services via an Anthropic API Key or where we otherwise explicitly permit it", so treat subscription use as personal and at your own risk.

### What This Wrapper Does NOT Do

- Does not share or pool credentials between users
- Does not include or expose API keys or credentials
- Does not resell API access
- Does not train competing AI models
- Does not scrape or harvest data
- Does not bypass authentication or rate limits

### User Responsibilities

By using this wrapper, you agree to:
- Comply with [Anthropic's Terms of Service](https://www.anthropic.com/legal/consumer-terms)
- Comply with [Anthropic's Usage Policy](https://www.anthropic.com/legal/aup)
- Use your own valid Claude subscription or API access
- Not share your credentials with others
- Use commercial API access for business applications

### Disclaimer

This is an independent open-source project, not affiliated with or endorsed by Anthropic. Users are responsible for ensuring their own usage complies with Anthropic's terms. Anthropic reserves the right to modify their Terms of Service at any time.

When in doubt, use `ANTHROPIC_API_KEY` authentication which is explicitly permitted for programmatic access under the Commercial Terms.

For Anthropic's official terms, see:
- [Usage Policy](https://www.anthropic.com/legal/aup)
- [Consumer Terms](https://www.anthropic.com/legal/consumer-terms)
- [Commercial Terms](https://www.anthropic.com/legal/commercial-terms)

## Licence

MIT Licence

## Contributing

Contributions are welcome! Please open an issue or submit a pull request. Maintainers: see [RELEASING.md](./RELEASING.md) for how to cut a release.
