# SimpleAI Backend

OpenAI-compatible API gateway that proxies requests to Ollama with OIDC authentication and audit logging.

## Features

- OpenAI-compatible `/v1/chat/completions` endpoint
- Language detection via `/v1/detect-language` endpoint (FastText ML model, 176 languages)
- OIDC JWT authentication via JWKS
- **Gateway mode**: Route requests to a fleet of inference runners
- **Model classification**: Big/fast model tiers with permission-based access
- **Wake-on-demand**: Auto-wake offline runners when no runners available
- Full audit logging to SQLite

## Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `SIMPLEAI__HOST` | Server host | `0.0.0.0` |
| `SIMPLEAI__PORT` | Server port | `8080` |
| `SIMPLEAI__OLLAMA__BASE_URL` | Ollama API URL | `http://localhost:11434` |
| `SIMPLEAI__OLLAMA__MODEL` | Default model for model:specific users | `llama3.2` |
| `SIMPLEAI__OIDC__ISSUER` | OIDC issuer URL | Required |
| `SIMPLEAI__OIDC__AUDIENCE` | OIDC audience/client ID | Required |
| `SIMPLEAI__DATABASE__URL` | Audit database (request logs and metrics) | `sqlite:./data/audit.db` |
| `SIMPLEAI__DATABASE__ACCOUNTS_URL` | Accounts database (users, API keys, runners): the file to back up | `accounts.db` beside the audit database |
| `SIMPLEAI__LOGGING__LEVEL` | Log level | `info` |
| `SIMPLEAI__CORS__ORIGINS` | CORS allowed origins | `*` |
| `SIMPLEAI__LANGUAGE__MODEL_PATH` | FastText model path | `/data/lid.176.ftz` |
| `SIMPLEAI__GATEWAY__ENABLED` | Enable gateway mode | `false` |
| `SIMPLEAI__GATEWAY__AUTH_TOKEN` | Token for runner authentication | Required if gateway enabled |
| `SIMPLEAI__GATEWAY__AUTO_WAKE_ENABLED` | Enable wake-on-demand | `false` |
| `SIMPLEAI__GATEWAY__WAKE_TIMEOUT_SECS` | Wake timeout | `90` |

## Running Locally

```bash
export SIMPLEAI__OIDC__ISSUER=https://auth.example.com
export SIMPLEAI__OIDC__AUDIENCE=simple-ai
export SIMPLEAI__OLLAMA__BASE_URL=http://localhost:11434

cargo run
```

## Docker

```bash
docker build -t simple-ai-backend .

docker run -p 8080:8080 \
  -e SIMPLEAI__OIDC__ISSUER=https://auth.example.com \
  -e SIMPLEAI__OIDC__AUDIENCE=simple-ai \
  -e SIMPLEAI__OLLAMA__BASE_URL=http://ollama:11434 \
  -v ./data:/data \
  simple-ai-backend
```

## API

### POST /v1/chat/completions

OpenAI-compatible chat completion endpoint.

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "Hello!"}
  ],
  "model": "gpt-oss:20b"
}
```

**Response:**
```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "gpt-oss:20b",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Hi there!"
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15
  }
}
```

### POST /v1/detect-language

Detect the language of a text. Requires authentication.

**Request:**
```json
{
  "text": "Ciao, come stai?"
}
```

**Response:**
```json
{
  "code": "it",
  "confidence": 0.99
}
```

Language codes are ISO 639-1 (e.g., `en`, `it`, `fr`, `de`, `es`).

### GET /health

Health check endpoint (no authentication required).

### GET /metrics

Prometheus-compatible metrics endpoint (no authentication required).

## Gateway Mode

When `gateway.enabled = true`, the backend routes requests to connected inference runners instead of a single Ollama instance. Runners connect via WebSocket at `/ws/runners`.

### Model Classification

Models are classified into tiers in `config.toml`:

```toml
[models]
big = ["llama3:70b", "qwen2:72b"]
fast = ["llama3:8b", "mistral:7b"]
```

### Permission Roles

Access is controlled via JWT roles or roles assigned to individual API keys in
the admin dashboard:

| Role | Can Request |
|------|-------------|
| `model:specific` | Any model by exact ID (e.g., `"model": "llama3:70b"`) |
| (default) | Only classes (e.g., `"model": "class:fast"` or `"model": "class:big"`) |

Users without `model:specific` role default to `class:fast` if no model is specified.
Existing and newly created API keys are class-only by default. Administrators
can grant or revoke `model:specific` independently for each active key.

When creating a key, choose its storage: **hashed only** (default; only the hash
is stored and the key is shown once) or **retrievable** (the plaintext is stored
too, so the key can be shown again, and is in every backup of `accounts.db`). See [API key storage](../docs/accounts-database.md#api-key-storage).

### Data files

`audit.db` (`SIMPLEAI__DATABASE__URL`) holds request/response logs and metrics.
`accounts.db` (`SIMPLEAI__DATABASE__ACCOUNTS_URL`, default beside `audit.db`)
holds users, API keys and runners and is the file to back up. Upgrading from a
single `audit.db` copies those tables over once on start, leaving the old ones in
place. See [accounts database](../docs/accounts-database.md).

### Wake-on-Demand

When `gateway.auto_wake_enabled = true` and no runners are available:

1. Backend finds an offline runner matching the request (by model or class)
2. Sends Wake-on-LAN packet (via bouncer or idle-manager if configured)
3. Waits up to `wake_timeout_secs` for the runner to connect
4. Retries the request once connected

### Personal Android gateway

Users sign in inside SimpleAI Android, then approve any installed apps they wish
to use it. Calling apps do not need OAuth clients or accounts. The gateway uses
its own access token and reports caller package names as statistical metadata.
`X-SimpleAI-Source-App` is stored in request history and never grants permissions.

Configure `[oidc].android_client_id` with the gateway’s public OAuth client ID.
Register `com.lelloman.simpleai:/oauth2redirect` with that client and enable
public authorization code + PKCE and refresh tokens. The backend publishes only
its issuer and this public client ID at `/.well-known/simple-ai`, and trusts the
gateway audience alongside its primary audience. Do not add individual calling
apps such as Pezzottify to `additional_audiences` for this integration.

### Temporary LAN-local access

In the admin dashboard, use **Temporary LAN-local access** to enter your private
LAN CIDR (for example `192.168.1.0/24`), select a timeout, and enable access.
Use `/32` for a single IPv4 device or `/128` for a single IPv6 device. IPv6 unique
local networks are supported too. You can renew or disable access at any time;
the maximum duration is 24 hours and restarting the server disables it.

During this window, tokenless inference requests from the selected network use
the shared `lan-local` user, with permission to select specific models and existing
request tracking, but no admin privileges. Disabling that user also blocks this access. Any supplied Authorization
header goes through normal authentication, including rejection of invalid tokens.
Admin APIs always require an authenticated administrator. Expiry prevents new
requests; work already accepted can finish.

Connect directly to the server's LAN IP and port. The network check uses the TCP
peer address. Requests with `Forwarded`, `X-Forwarded-For`, or `X-Real-IP` headers
are ineligible. Do not route external traffic through a proxy that hides its
origin behind an allowed LAN address without forwarding headers.

The admin API exposes `GET /admin/api/lan-local` and `PUT /admin/api/lan-local`.
To enable, send `{"enabled":true,"network":"192.168.1.0/24","duration_seconds":3600}`;
to disable, send `{"enabled":false}`. Status includes `enabled`, `network`,
`expires_at`, and `remaining_seconds`. This setting is local to each server process.

### Request history

The dashboard's **Requests** page shows router activity and the request queue in a
left column and persisted audit history in a right column. Live traffic marks
updates as available without changing the rows you are reading. **Refresh** starts
a new history snapshot; Previous/Next retain that snapshot and the applied filters.
Filter by model, origin (source app, client IP, API key name, or user agent), and a
local-time date range. **Peek** expands a row inline with the recorded prompt
messages and response text (streamed output is reassembled from its deltas, reasoning
and system prompts are collapsed); the raw request and response bodies are available
underneath.

The admin-only API supports `GET /admin/api/requests` with `model`, `origin`,
`since`, `until`, `status=failed` (status 400 and above), `page`, `per_page`, and `snapshot`. Time bounds are inclusive
RFC 3339 timestamps. The returned snapshot excludes later inserts during pagination.
`GET /admin/api/requests/{id}` returns recorded bodies on demand.
`GET /admin/api/summary?hours=24` (1–720) powers the dashboard: request, completion and
failure counts, token totals, p50/p95 latency of successful requests, the five busiest
models and origins (app, API key, user, or IP), and the six most recent failures.

New chat and Responses API streams retain their client-visible SSE output, including
partial output when a client disconnects. History capture is capped at 4 MiB per
stream and explicitly marks truncation or interruption; delivery is unaffected.
Older streamed responses containing only `[stream]` have no recoverable output.
The existing audit database retains this history across backend restarts.

### Dashboard preview with mock data

To work on `static/admin.html` without a backend, login, or runners:

```bash
node backend/dev/mock-dashboard.mjs   # http://localhost:8787/admin-ui
```

It serves the real `admin.html` with a fake login token and a fake `/admin/ws`
feed (router events, queue changes, new requests every few seconds), plus in-memory
mocks for the admin and `/v1` APIs the dashboard calls. The page reloads itself when
`admin.html` changes. Mock state resets when the server restarts.

### Pressure

Pressure is an advisory green / orange / red level that polite clients can use to
defer work. Nothing is ever rejected because of it.

- **Lanes:** each host is split into lanes. Engines sharing a `resource_group` (one
  GPU) form one lane, because they take turns on that device; every other engine is
  its own lane.
- **Levels:** a lane is green when nothing waits, orange when requests wait longer
  than `grace_ms` (beyond the loaded model's slots, or for a model load or wake), and
  red when waiting exceeds `red_after_secs` or the lane recently failed requests
  (status 500 and above). Levels rise immediately and fall one step per
  `cooldown_secs`.
- **Hosts and groups:** a host's level is its worst lane. A feature group's level is
  the best lane able to serve it, since the router uses whichever host has room.
  Groups are configured under `[pressure.groups]`.

Every `/v1` response carries `X-SimpleAI-Pressure` (the level of the request's
feature group, or the worst host when the endpoint has no group) and
`X-SimpleAI-Pressure-Group`. Both are exposed to browser clients via CORS.
`GET /v1/pressure` returns the server level and each group's `level`, `available`,
`cold` (every serving host asleep) and advisory `retry_after_secs`. The admin
dashboard shows per-host levels and receives changes over its WebSocket.

### Deferred dispatch (`X-Simple-AI-Max-Wait`)

Callers that can wait send `X-Simple-AI-Max-Wait: <seconds>` (up to 600 by
default). The gateway holds the request, grouped by model, until the model is
loaded, enough requests for it are waiting to justify loading it, or the wait is
nearly over, so interleaved work for different models causes fewer model swaps.
Responses echo `X-Simple-AI-Max-Wait-Applied`. Requests without the header are
unchanged. Off by default (`[deferred] enabled`); see
[docs/deferred-dispatch.md](../docs/deferred-dispatch.md).

### Async jobs (`/v1/jobs`)

Submit a file plus a list of tasks (`ocr`, `embeddings`, `chat.completions`)
with `POST /v1/jobs`, get a job ID back immediately, and poll
`GET /v1/jobs/{id}` for results, or follow the job's session as an event stream
(`/v1/sessions/{id}/events` long-polling or `/v1/sessions/{id}/ws`) with the
session token returned on the first submission. Tasks wait in the deferred queue so work for
the same model runs together. Inputs are stored once and deleted when done;
results are kept in a 2 GiB output area for up to 7 days. Off by default
(`[jobs] enabled`); see [docs/async-jobs.md](../docs/async-jobs.md).
