# SimpleAI

A distributed AI inference system providing OpenAI-compatible APIs, on-device capabilities, and multi-engine inference support.

## Overview

SimpleAI is a modular AI platform consisting of:

- **Backend** - Rust-based API gateway with OpenAI-compatible endpoints, OIDC authentication, and multi-runner orchestration
- **Inference Runner** - Standalone LLM runner that connects to the gateway via WebSocket, supporting Ollama and llama.cpp engines
- **Android** - Android service providing AI capabilities (NLU, translation, cloud/local LLM) to other apps via AIDL
- **simple-ai-common** - Shared protocol definitions for gateway-runner communication

## License

Apache 2.0

---

## Architecture

```
                                    ┌─────────────────────────────────────┐
                                    │         Client Applications          │
                                    │  (HTTP clients, Android apps, etc.)  │
                                    └─────────────────┬───────────────────┘
                                                      │ OpenAI-compatible API
                                                      │ (OIDC authenticated)
┌─────────────────────────────────────────────────────▼─────────────────────────────┐
│                            SimpleAI Backend                                       │
│  ┌─────────────────┐  ┌──────────────────┐  ┌──────────────────────────────────┐ │
│  │   OIDC/JWKS     │  │   Audit Logger   │  │      Language Detection           │ │
│  │  Authentication │  │    (SQLite)      │  │       (FastText 176 langs)       │ │
│  └─────────────────┘  └──────────────────┘  └──────────────────────────────────┘ │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │                     OpenAI-Compatible API Layer                               │ │
│  │   /v1/chat/completions  |  /v1/detect-language  |  /health  |  /metrics      │ │
│  └──────────────────────────────────────────────────────────────────────────────┘ │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │                        Runner Registry & Load Balancer                        │ │
│  │                   (WebSocket connections to runners)                          │ │
│  └──────────────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────────────┘
                                 │ WebSocket (protocol messages)
                                 │ (registration, heartbeat, commands)
                                 ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│                        Inference Runners (Horizontal Scale)                       │
│  ┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐    │
│  │   Runner 1 (GPU)     │  │   Runner 2 (CPU)     │  │   Runner N (...)      │    │
│  │  ┌────────────────┐  │  │  ┌────────────────┐  │  │  ┌────────────────┐  │    │
│  │  │ Ollama Engine  │  │  │  │llama.cpp Engine│  │  │  │     ...        │  │    │
│  │  └────────────────┘  │  │  └────────────────┘  │  │  └────────────────┘  │    │
│  └──────────────────────┘  └──────────────────────┘  └──────────────────────┘    │
└────────────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────────────┐
│                            Android App (Optional)                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │Voice Commands│  │ Translation  │  │  Cloud AI    │  │      Local AI        │  │
│  │  (ONNX NLU   │  │  (ML Kit)    │  │  (Proxy)     │  │   (llama.cpp)        │  │
│  │   + LoRA)    │  │              │  │              │  │                      │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────────────┘  │
│                                                                                  │
│  AIDL Interface (ISimpleAI) - Provides capabilities to other Android apps          │
└────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Components

### Backend

Rust-based API gateway that provides OpenAI-compatible endpoints with authentication and orchestration.

**Key Features:**
- OpenAI-compatible `/v1/chat/completions` endpoint
- Batched zero-shot NLI through `/v1/classifications`
- [PyTorch Qwen3 embeddings and operator qualification](docs/small-embedders.md) through `/v1/embeddings`
- [W8A8 site summary API and operator rollout](docs/summaries.md) through `/v1/summaries`
- [Batched tagging with JSON-schema output](docs/tagging.md) through chat `class:tag`
- Batched MADLAD translation through `/v1/translations` ([API and rollout](docs/translations.md))
- [Image embeddings and face analysis](docs/vision.md) through `/v1/images/embeddings` and `/v1/faces`
- [Async jobs](docs/async-jobs.md) and [deferred dispatch](docs/deferred-dispatch.md) to group work per model
- OIDC JWT authentication via JWKS
- Language detection (176 languages via FastText)
- Full audit logging to SQLite, with users, API keys and runners in a separate
  [accounts database](docs/accounts-database.md) for backups
- Multi-runner orchestration via WebSocket
- Prometheus metrics endpoint

**Tech Stack:** Rust, simple-server, Tokio, Reqwest, SQLite

See [backend/README.md](backend/README.md) for details.

---

### Inference Runner

Standalone LLM runner that abstracts local inference engines and connects to the gateway.

**Key Features:**
- OpenAI-compatible HTTP API (`/v1/chat/completions`)
- WebSocket gateway client for registration and control
- Support for multiple inference engines:
  - **Ollama** - HTTP-based inference server
  - **llama.cpp** - Direct process management (in development)
- Dynamic model loading/unloading via gateway commands
- Health reporting and capability discovery

**Tech Stack:** Rust, simple-server, Tokio, WebSocket

See [inference-runner/PHASE4.md](inference-runner/PHASE4.md) for architecture details.

---

### Android

Android service providing AI capabilities to other apps via AIDL.

**Capabilities:**

| Capability | Description | Download Size |
|------------|-------------|---------------|
| Voice Commands | NLU intent classification + entity extraction | 533.6 MB (XLM-RoBERTa int8; working copy also required) |
| Translation | On-device translation via ML Kit | ~30 MB per language |
| Cloud AI | Proxy to cloud LLM endpoint | None (requires auth) |
| Local AI | On-device LLM inference | 1.28 GB (Qwen3 1.7B Q4_K_M) |

**Tech Stack:** Kotlin, Jetpack Compose, llama.cpp, ONNX Runtime, ML Kit

See [android/README.md](android/README.md) for API reference and integration guide.

---

### simple-ai-common

Shared protocol definitions and types for gateway-runner communication.

**Contents:**
- Chat message types (OpenAI-compatible)
- Capability descriptors
- WebSocket protocol messages (`RunnerToGateway`, `GatewayToRunner`)
- Runner status and health reporting types

---

## Quick Start

### Prerequisites

- **Rust** 1.70+ (for backend and inference-runner)
- **Android Studio** or SDK (for Android app)
- **Ollama** running locally or accessible via network
- **OIDC Provider** (e.g., Auth0, Keycloak) for authentication

### Running the Full Stack

#### 1. Start Ollama

```bash
ollama serve
ollama pull llama2
```

#### 2. Start the Backend

```bash
cd backend

export SIMPLEAI__OIDC__ISSUER="https://your-auth-provider.com"
export SIMPLEAI__OIDC__AUDIENCE="simple-ai"
export SIMPLEAI__OLLAMA__BASE_URL="http://localhost:11434"

cargo run
```

The backend will be available at `http://localhost:8080`

#### 3. Start an Inference Runner

```bash
cd inference-runner

# Configure gateway connection
export GATEWAY_URL="ws://localhost:8080/ws/runners"
export RUNNER_ID="runner-1"
export RUNNER_AUTH_TOKEN="your-secret-token"

# Configure engine
export ENGINE_TYPE="ollama"
export OLLAMA_BASE_URL="http://localhost:11434"

cargo run
```

#### 4. Test the API

```bash
# Health check
curl http://localhost:8080/health

# Chat completion (with auth token from your OIDC provider)
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello!"}],
    "model": "llama2"
  }'
```

---

## Configuration

### Backend Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `SIMPLEAI__HOST` | Server host | `0.0.0.0` |
| `SIMPLEAI__PORT` | Server port | `8080` |
| `SIMPLEAI__OLLAMA__BASE_URL` | Ollama API URL | `http://localhost:11434` |
| `SIMPLEAI__OIDC__ISSUER` | OIDC issuer URL | Required |
| `SIMPLEAI__OIDC__AUDIENCE` | OIDC audience/client ID | Required |
| `SIMPLEAI__DATABASE__URL` | Audit database (request logs and metrics) | `sqlite:./data/audit.db` |
| `SIMPLEAI__DATABASE__ACCOUNTS_URL` | Accounts database (users, API keys, runners): the file to back up | `accounts.db` beside the audit database |
| `SIMPLEAI__CORS__ORIGINS` | CORS allowed origins | `*` |
| `SIMPLEAI__LANGUAGE__MODEL_PATH` | FastText model path | `/data/lid.176.ftz` |

Back up `accounts.db` (users, API keys, runners); `audit.db` holds only logs and
metrics. See [accounts database](docs/accounts-database.md).

### Inference Runner Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `GATEWAY_URL` | Gateway WebSocket URL | Required |
| `RUNNER_ID` | Unique runner identifier | Required |
| `RUNNER_AUTH_TOKEN` | Authentication token | Required |
| `ENGINE_TYPE` | `ollama` or `llamacpp` | `ollama` |
| `OLLAMA_BASE_URL` | Ollama API URL | `http://localhost:11434` |
| `RUNNER_HOST` | Runner HTTP host | `0.0.0.0` |
| `RUNNER_PORT` | Runner HTTP port | `8081` |

### Android Setup

1. Follow the JDK/SDK/NDK/Rust setup in [android/README.md](android/README.md), then build and install the app:
   ```bash
   cd android
   ./gradlew assembleDebug
   ./gradlew installDebug
   ```

2. Open SimpleAI to download required capabilities and approve your client under Connected apps

3. Integrate with your app using the AIDL interface (see [android/README.md](android/README.md))

### Local Model Evaluation

For Qwen3.6 candidate setup and 24GB VRAM test commands, see [docs/qwen36-local-eval.md](docs/qwen36-local-eval.md).

Shared-GPU queue cancellation and swap policy: [engine swaps](docs/engine-swaps.md).

### Load-driven runner wake-up

Streaming chat proxy requests have a 30-second connection timeout and no total
generation deadline; long streams can exceed five minutes. Non-streaming chat
requests retain a 300-second total timeout. Clients may impose their own limits.
For streams whose HTTP headers have already been sent, audit status 502 records
an upstream transport failure, 504 an upstream timeout, and 499 a downstream
body closed before completion. The caller sees a broken stream for transport
failures; the audit status cannot replace the HTTP headers already sent.

With `gateway.auto_wake_enabled = true`, the scheduler monitors active work for
each requested model, including aliases such as `code:smart` and streaming
requests. When all runners serving that model are at their advertised batch
capacity for three consecutive one-second checks, it wakes one compatible
offline runner and loads the model in the background. Existing requests continue
without waiting for the extra machine. It reassesses demand after preparation
before waking another runner.

Concurrent requests share preparation for the same target. A failed preparation
has a 60-second retry cooldown. Short bursts and spare serving capacity do not
trigger a wake. Router telemetry reports `capacity_wake_started`,
`capacity_wake_ready`, and `capacity_wake_failed`. Capacity uses the gateway's
runner-wide active request count and the serving model's batch capacity.

### Multilingual information extraction

`POST /v1/extractions` provides GLiNER2.5 entities, classification, relations, and records via `class:information_extraction`. See [API and runner setup](docs/information-extraction.md) and [CPU/CUDA measurements](docs/evals/gliner25/README.md).

### Zero-shot text classification

For the separate JEV-9B semantic decision service, including batched predicates
and categorical choices, see [local semantic scoring](docs/semantic-scoring.md).
It replaces the Qwen/SGLang experiment; its [original RTX 3090 measurements](docs/evals/semantic-rtx3090/README.md) are retained as historical results.

Classification is a first-class routed capability. A request supplies stable label IDs and
natural-language hypotheses; the response returns independent entailment, neutral, and
contradiction probabilities for every input/label pair.

```bash
curl "$SIMPLE_AI_URL/v1/classifications" \
  -H "Authorization: Bearer $SIMPLE_AI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "class:text_classification",
    "input": ["Torrent: archive; files: users.sql, userpass.txt"],
    "labels": [
      {"label": "credentials", "hypothesis": "This torrent contains stolen credentials or user-password records."},
      {"label": "false_positive", "hypothesis": "This torrent is ordinary media, games, or software where leak-related words are incidental."}
    ]
  }'
```

The runner manages Hugging Face NLI providers as loadable models. See
`inference-runner/config.example.toml` and `scripts/classification-requirements.txt`.

---

## Development

### Project Structure

```
simple-ai/
├── backend/               # Rust API gateway
│   ├── src/
│   │   ├── main.rs        # Entry point
│   │   ├── api/           # HTTP handlers
│   │   ├── auth/          # OIDC/JWKS
│   │   ├── db/            # Audit logging
│   │   └── gateway/       # Runner orchestration
│   └── Cargo.toml
├── inference-runner/      # Standalone LLM runner
│   ├── src/
│   │   ├── main.rs
│   │   ├── gateway/       # WebSocket client
│   │   ├── engines/       # Engine abstractions
│   │   └── api/           # HTTP endpoints
│   └── Cargo.toml
├── simple-ai-common/      # Shared types
│   ├── src/
│   │   ├── protocol.rs    # Gateway-runner protocol
│   │   ├── chat.rs        # Chat types
│   │   └── capability.rs  # Capability types
│   └── Cargo.toml
├── android/               # Android app
│   ├── app/
│   │   ├── src/main/
│   │   │   ├── aidl/      # AIDL interface
│   │   │   ├── java/      # Kotlin source
│   │   │   └── res/       # Resources
│   ├── build.gradle.kts
│   └── README.md
├── scripts/               # Utility scripts
├── PLAN.md                # Project roadmap
└── Cargo.toml             # Workspace config
```

### Building

```bash
# Build all Rust components
cargo build --release

# Build specific component
cargo build -p backend
cargo build -p inference-runner

# Build Android app
cd android && ./gradlew assembleDebug
```

### Testing

```bash
# Run all tests
cargo test

# Run backend tests
cargo test -p backend

# Run Android tests
cd android && ./gradlew test
```

---

## Deployment

### Docker

#### Backend

The workspace uses `lelloman-simple-server` 0.1.0 from crates.io, pinned in
`Cargo.lock`. Builds require no sibling source checkout or named Docker context.

```bash
docker build -f backend/Dockerfile -t simple-ai-backend .
docker run -p 8080:8080 \
  -e SIMPLEAI__OIDC__ISSUER=https://auth.example.com \
  -e SIMPLEAI__OIDC__AUDIENCE=simple-ai \
  -e SIMPLEAI__OLLAMA__BASE_URL=http://ollama:11434 \
  -v ./data:/data \
  simple-ai-backend
```

#### Inference Runner

The runner is built from the workspace and uses `config.toml` (see
`inference-runner/config.example.toml`):

```bash
cargo build --locked --release -p inference-runner
./target/release/simple-ai-runner
```

### Production Considerations

- **Authentication**: Use a secure OIDC provider with proper key rotation
- **Database**: Configure PostgreSQL instead of SQLite for production
- **Load Balancing**: Deploy multiple runners behind the gateway
- **Monitoring**: Enable Prometheus metrics scraping
- **Logging**: Configure centralized log aggregation
- **Rate Limiting**: Implement per-user rate limits on the gateway
- **Circuit Breaker**: Enable circuit breaker for Ollama proxy calls

---

See [model revision and runner response metadata](docs/model-revisions.md).

## API Endpoints

### Backend API

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/health` | GET | No | Health check |
| `/metrics` | GET | No | Prometheus metrics |
| `/v1/chat/completions` | POST | Yes | OpenAI-compatible chat |
| `/v1/audio/speech` | POST | Yes | OpenAI-compatible text-to-speech |
| `/v1/audio/voices` | GET | Yes | List available text-to-speech voices |
| `/v1/detect-language` | POST | Yes | Language detection |
| `/v1/translations` | POST | Yes | Batched translation (`class:translate`) |
| `/v1/images/embeddings` | POST | Yes | Image embedding ([vision](docs/vision.md)) |
| `/v1/images/text-embeddings` | POST | Yes | Text embeddings in an image model's space |
| `/v1/faces` | POST | Yes | Face detection and identity embeddings |
| `/v1/jobs` | POST | Yes | Async jobs ([docs](docs/async-jobs.md)) |
| `/ws/runners` | WebSocket | Token | Runner registration |
| `/admin/runners` | GET | Yes | List connected runners |

### Inference Runner API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Runner health |
| `/v1/chat/completions` | POST | Chat completion |
| `/v1/audio/speech` | POST | Text-to-speech |
| `/v1/translations` | POST | Batched translation |
| `/v1/images/embeddings`, `/v1/images/text-embeddings`, `/v1/faces` | POST | Vision engine |

---

## Roadmap

See [PLAN.md](PLAN.md) for the full project roadmap including:

- **P0** - Critical: Rate limiting, circuit breaker, security audit
- **P1** - High Priority: Request queuing, load balancing, dark mode
- **P2** - Medium Priority: Distributed tracing, CI/CD improvements
- **P3** - Future: Admin panel, model hub, advanced analytics

---

## Contributing

Contributions are welcome! Please:

1. Check existing issues and [PLAN.md](PLAN.md)
2. Follow the existing code style
3. Add tests for new features
4. Update documentation as needed

---

## Support

- **Issues**: Report bugs on GitHub
- **Documentation**: See component-specific READMEs
- **Android API**: See [android/README.md](android/README.md)

Shared signal handling and shutdown scope: [Step 02 lifecycle](docs/step-02-lifecycle.md).

Semantic decisions: [JEV-9B gateway API and deployment](docs/decisions.md).

## Request attribution

New inference audit records include the verified authentication method, API-key
ID and name (when applicable), socket peer, client IP, user agent, and a proxy
request ID. Tokens, token hashes, cookies and authorization headers are not added
to attribution. Historical records keep null attribution; they cannot be
retroactively assigned to a credential. The admin request list exposes the new
fields. User agents remain caller-supplied information, not authenticated app
identities.

Configure top-level `trusted_proxies` with exact proxy IPs/CIDRs, default `[]`.
Only those socket peers may supply forwarded client addresses. The backend walks
forwarded chains from right to left and ignores claimed addresses from direct
untrusted peers. In production the VPS proxy overwrites request IDs, home Caddy
trusts only the VPS relay and canonicalizes X-Forwarded-For, and the backend trusts
only home Caddy. Update that exact address if the Caddy container IP changes.

The 2026-10-06 attribution image is built from deployed revision `9d29333` plus
the attribution patch, excluding pending routing/runner changes. Audit/database
and proxy configuration backups were retained before deployment. The homelab
monitoring repository contains the credential-origin and host-security alert
collectors; alerts use the existing Alertmanager Telegram route.

Managed classification, audio embedding, TTS and extraction providers start with
`HF_HUB_OFFLINE=1`. Download their models into the service account's Hugging Face
cache (or configure the provider's existing local model path) before loading them.
Startup logs identify the engine/model and readiness or failure; an early exit
fails immediately with its exit status and the last 8 KiB of stderr.

The audio embedding provider (`simple-ai-audio-provider.py`, MusicFM MSD and MIT
AST AudioSet) needs a Python 3.12 environment, the MusicFM source and its MSD
checkpoint. Build them on each audio runner with `bash scripts/setup-audio.sh`,
keeping `audio-requirements.txt` beside the script. The default install directory
`~/rustentia_musicfm` matches the runner configs and the provider's
`--musicfm-root` default. The script pins the MusicFM commit, verifies the
checkpoint checksums and installs the pinned packages; it is safe to rerun.
