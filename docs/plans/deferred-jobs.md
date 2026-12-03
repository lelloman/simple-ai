# Deferred work: `max_wait` for sync requests and an async jobs API

## Problem

Host capacity is enough overall, but interleaved requests for different models
on the same resource group force repeated load/unload cycles. Reference case:
ScT stores a file and runs OCR, image embedding and face recognition on it.
Processed file by file, the GPU sees

```
file1: OCR → img-embed → face   file2: OCR → img-embed → face   ...
```

i.e. up to three swaps per file. The tasks are independent, so the same work
can run as

```
OCR(file1..N) → img-embed(file1..N) → face(file1..N)
```

with three swaps per batch. The engine-swap queue (`docs/engine-swaps.md`)
already groups requests that are waiting at the same time, but it only sees the
present: waiting lives in the HTTP caller's future, bounded by the 300 s
deadline, and nothing tells it that a request could wait longer.

## Goal

Let callers state how long work may wait, and let SimpleAI use that slack to
group work by model. Two front doors, one scheduler:

1. **Sync + `max_wait`**: the existing endpoints with a new optional header.
   The connection stays open; the response is just allowed to arrive later.
2. **Async jobs**: a new API. Submit input(s) plus tasks, get a job ID, fetch
   results later. Durable across backend restarts.

## Compatibility guarantees

Nothing changes for current users.

- No existing request or response body, header, status code, timeout or route
  changes. A request without `X-Simple-AI-Max-Wait` takes exactly today's path.
- No runner protocol change in phases 1–3. The deferred scheduler lives in the
  gateway and dispatches through the existing `RequestScheduler` entry points,
  so routing, wake-on-LAN, affinity, circuit breakers and the runner engine-swap
  queue behave as today.
- Everything new is behind config, off by default (`[deferred] enabled = false`).
- Older runners need nothing: they keep honouring `X-Simple-AI-Deadline`.

## Concepts

- **Task**: one inference call (e.g. OCR of one image, one embeddings request).
  Every task resolves to a *model key* (engine + resolved model, as the router
  resolves class selectors) and carries a **deadline**.
- **Deadline**: `now` for interactive traffic (today's behaviour, never queued
  by this feature); `arrival + max_wait` for sync deferred; job-defined for
  async.
- **Model queue**: deferred tasks pending for one model key.

## Part 1: sync `max_wait`

### API

Optional header on the existing inference endpoints:

```
X-Simple-AI-Max-Wait: 300        # seconds, integer
```

- Absent or `0`: today's behaviour.
- Capped by config (`deferred.max_sync_wait_secs`, default 600). Larger values
  are clamped, not rejected, and the applied value is echoed in the response
  header `X-Simple-AI-Max-Wait-Applied`. Longer waits belong in the async API;
  idle timeouts in reverse proxies and HTTP clients make very long open
  connections fragile anyway.
- Streaming works: the wait happens before the first byte, then the response
  streams normally.
- Disconnecting cancels, exactly as today. Sync tasks are never persisted.

### Behaviour

The request enters the model queue instead of dispatching immediately and is
released when one of these holds:

1. its model is resident on an eligible runner with spare capacity;
2. the queue for its model justifies a swap (see Scheduling policy);
3. its deadline minus the estimated cold-start time for its model has arrived.

When released it goes through the normal dispatch path. The gateway proxy
timeout and the `X-Simple-AI-Deadline` sent to the runner become
`time released + today's budget`, so waiting in the deferred queue never eats
into inference time.

Batching gain for a single sequential agent is small (one task in flight per
model). The gain comes from sharing queues with other callers and with async
work for the same model.

## Part 2: async jobs API

### Model

- A **job** is one input (zero or more blobs plus parameters) and a list of
  tasks over it. ScT submits one job per stored file.
- A **session** groups jobs and is how results are delivered. Submitting
  without a session creates one and returns its **session token**; later
  submissions can join the same session (e.g. one session per ScT import, or
  one long-lived session per ScT instance). The client reads results from the
  session by HTTP polling or over a WebSocket.

```
POST /v1/jobs            (multipart)
  X-Simple-AI-Session: <token>       # optional: add to an existing session
  file=<image bytes>
  spec={
    "deadline_secs": 900,
    "tasks": [
      {"id": "ocr",   "type": "ocr",             "options": {...}},
      {"id": "embed", "type": "image_embedding", "model": "class:..."},
      {"id": "faces", "type": "face_detection"}
    ],
    "metadata": {"sct_file_id": "..."}       # opaque, echoed back
  }
→ 202 {"job_id": "job_...", "session_id": "ses_...",
       "session_token": "...",               # only when the session was created
       "status": "queued", "tasks": [...]}
```

Task `type`s map to existing capabilities and reuse their request bodies:
`chat.completions` (non-streaming), `embeddings`, `ocr`, `classifications`,
`extractions`, `translations`, `summaries`, `audio.embeddings`. New
capabilities (image embedding, face detection/recognition) become task types
once their sync endpoints exist; those are separate work and are not part of
this plan.

Job status: `queued`, `running`, `completed`, `partially_failed`, `failed`,
`cancelled`, `expired`. Each task has its own status, result and error, so a
failed face task does not hide a good OCR result. A task whose result was
removed from the output area reports `evicted`.

### Sessions and result delivery

Every state change in a session appends an **event** with a per-session,
monotonically increasing sequence number:

| Event | Payload |
|---|---|
| `task_completed` | job ID, task ID, job metadata, result |
| `task_failed` | job ID, task ID, error, whether it will be retried |
| `job_finished` | job ID, final status |
| `result_evicted` | job ID, task IDs whose results left the output area |

Clients consume events with a cursor, so delivery is the same over both
transports and resumes after a disconnect without losing anything still in the
output area:

```
GET    /v1/sessions/{id}/events?after=<seq>&wait=<secs>   HTTP poll; optional long-poll up to 30 s
GET    /v1/sessions/{id}/ws?after=<seq>                   WebSocket: backlog after <seq>, then live events
GET    /v1/sessions/{id}                                  session summary: jobs by status, last seq
GET    /v1/jobs/{id}                                      one job with per-task status/result/error
DELETE /v1/jobs/{id}                                      cancel pending tasks, delete job + results
DELETE /v1/sessions/{id}                                  cancel and delete everything in the session
```

Result payloads are included in events up to `deferred.inline_result_bytes`
(default 64 KiB); larger results are referenced and fetched with
`GET /v1/jobs/{id}/tasks/{task_id}/result`. No acknowledgement is needed:
the client stores its last cursor, and results stay until the output area
evicts them.

**Session token.** 256-bit random, stored only as a hash. It grants read and
cancel on that one session and nothing else, so a component that only consumes
results (a worker, a browser) does not need the user's API key. It is sent as
`X-Simple-AI-Session` (HTTP) or as the first WebSocket message (not in the URL,
to keep it out of access logs). The owning user's normal credentials also work.
Submitting into a session requires both the token and the owner's inference
credentials, so the token alone cannot spend the owner's capacity. A session
ends when it has no pending tasks and all its results have been evicted, or
when deleted.

### Storage

A job store separate from the audit database (`deferred.database_url`, default
`sqlite:./data/jobs.db`) and two disk areas with different rules:

**Input area** (`deferred.input_dir`): pending blobs, content-addressed
(sha256), so one upload feeds all of a job's tasks and identical files are
stored once. A blob is deleted as soon as no unfinished task references it.
Bounded by backpressure, never by eviction (accepted work is never dropped):

- Per-user limits on queued bytes and queued tasks
  (`deferred.user_max_queued_bytes`, `deferred.user_max_queued_tasks`):
  `429` with `Retry-After` when exceeded.
- Global cap `deferred.input_max_bytes`: `503` with `Retry-After` when reached.
- Upload size limit per job (`deferred.max_job_bytes`, default 25 MiB like OCR).

**Output area** (`deferred.output_dir`): a reserved amount of disk,
`deferred.output_reserve_bytes`, holding results as a FIFO by completion time.
A result is removed when either

- the area exceeds its reservation: oldest results go first until it fits, or
- it is older than `deferred.output_max_age_secs` (default 7 days).

Eviction runs after every write and on a periodic sweep, emits
`result_evicted` events, and deletes job/task/event rows once nothing in them
is still pending or stored. Clients are expected to consume results well
within those bounds; the output area is a delivery buffer, not long-term
storage. Results are KBs each (an embedding is ~3 KB, OCR text a few KB), so a
few GB hold a very large backlog.

Inputs by URL (SimpleAI fetches at execution time) are deferred: they remove
input storage but need reachability, URL lifetime longer than the queue wait,
and SSRF protection. Revisit if the input area becomes the constraint.

### Execution and durability

- An executor takes released tasks and calls the same `RequestScheduler`
  methods the HTTP routes use, so routing and wake behaviour are shared.
- On restart, tasks in `running` return to `queued` (at-least-once execution;
  all supported task types are side-effect free). Event sequence numbers are
  persisted, so cursors stay valid across restarts.
- Failures retry with backoff up to `deferred.max_attempts` (default 3). Client
  errors (4xx from validation) fail immediately without retry.
- Tasks past their deadline still run (a late result beats none); the job
  reports `deadline_missed: true`. Separately, jobs never picked up within
  `deferred.max_queue_age_secs` expire.
- Each executed task is audited like a normal request, with `source = job` and
  the job ID.

## Scheduling policy

One loop over all model queues (sync and async tasks together):

1. **Interactive traffic is untouched** and always wins: it never enters these
   queues and deferred dispatch must leave it room (below).
2. **Resident model**: if a queue's model is loaded on an eligible runner,
   dispatch its tasks in chunks of up to `deferred.chunk_size`, keeping
   in-flight deferred work below the runner's reported batch capacity minus
   `deferred.interactive_headroom`. Chunking means an interactive request
   competing for another model waits at most one chunk, not the whole backlog.
3. **Cold model**: trigger a swap only when the queue has at least
   `deferred.min_swap_tasks` tasks, or its oldest task has waited
   `deferred.max_accumulate_secs`, or its earliest deadline is within the
   estimated cold-start time. Among candidates, prefer the earliest deadline,
   then the largest queue.
4. **Draining**: once a model is chosen, drain its queue (including tasks
   arriving meanwhile) until empty or until another queue's deadline forces a
   switch.
5. **Fairness**: within a model queue, tasks are taken round-robin by user, so
   one bulk import cannot starve other users' deferred work.
6. **Sleeping hosts**: deferred work alone wakes a host only under rule 3
   (enough work or a deadline). Otherwise it waits for a host that is already
   awake.

Cold-start estimates start from config per model class and are later learned
from observed load times (telemetry already records dispatch timings).

## Observability

- Admin dashboard: per model queue depth, oldest age, earliest deadline;
  input and output area usage; evictions; jobs by status. Reuses the batch-queue snapshot and SSE
  plumbing.
- Prometheus: queued tasks per model, wait time histogram (sync vs async),
  swaps triggered by deferred work, deadline misses, quota rejections, results
  evicted before being read (no session cursor past them).

## Configuration (new section, all optional)

```toml
[deferred]
enabled = false
max_sync_wait_secs = 600
database_url = "sqlite:./data/jobs.db"
input_dir = "./data/jobs/input"
input_max_bytes = 107374182400        # 100 GiB
max_job_bytes = 26214400              # 25 MiB
user_max_queued_bytes = 21474836480   # 20 GiB
user_max_queued_tasks = 100000
output_dir = "./data/jobs/output"
output_reserve_bytes = 2147483648     # 2 GiB
output_max_age_secs = 604800          # 7 days
inline_result_bytes = 65536
max_queue_age_secs = 86400
max_attempts = 3
chunk_size = 32
interactive_headroom = 1
min_swap_tasks = 64
max_accumulate_secs = 120
```

## Phases

1. **Gateway deferred queue + sync `max_wait`.** Done; see
   [../deferred-dispatch.md](../deferred-dispatch.md). Model queues,
   scheduling rules 1–4, header handling, chunked release. Differences from
   the design above: requests whose model cannot be planned on arrival are
   not deferred (today's wake/error path applies); for streaming responses the
   chunk slot is freed when the stream starts; `/v1/decisions` and `/v1/ocr`
   do not take the header yet; Prometheus metrics are not added yet (the queue
   exposes `stats()` for a later admin panel).
2. **Async jobs.** Done; see [../async-jobs.md](../async-jobs.md). Job
   store, input area, output area (2 GiB FIFO, 7 days), `POST`, `GET`, list
   and `DELETE /v1/jobs`, executor through the deferred queue, restart
   recovery, retries, quotas, expiry. Differences from the design above: the
   output area moved here from phase 3 because results need a home; task types
   are `ocr`, `embeddings` and `chat.completions` (others in phase 4); config
   lives in its own `[jobs]` section; deadlines may exceed the sync 600 s cap.
3. **Sessions.** Done; see [../async-jobs.md](../async-jobs.md). Session
   tokens (hash stored), event log with sequence numbers, HTTP poll and
   long-poll, WebSocket with cursor resume, round-robin claiming across users,
   admin panel, and the sleeping-host rule (requests for a model only a
   sleeping host offers wait as a group instead of waking the host at once).
   Difference: fairness is applied when tasks are taken from the store, not
   inside a deferred queue group.
4. **More task types.** Done for every existing endpoint: `translations`,
   `summaries`, `classifications`, `extractions` and `audio.embeddings` join
   `ocr`, `embeddings` and `chat.completions`. ScT's image embedding and
   face detection/recognition followed as a runner `vision` engine, sync
   endpoints (`/v1/images/embeddings`, `/v1/images/text-embeddings`,
   `/v1/faces`) and the `image.embeddings` and `faces` task types; see
   [../vision.md](../vision.md).
5. **Later, if needed.** Runner-side priority in the engine-swap queue, so the
   runner can tell deferred work from interactive work; inputs by URL;
   learned cold-start estimates.

## Decided

- Sync `max_wait` cap: 600 s.
- Results are delivered through sessions (token, HTTP poll or WebSocket), not
  webhooks.
- Results live in a reserved output area, evicted oldest-first beyond the
  reservation and after 7 days at most. Default reservation: 2 GiB.

## Open questions

- The output area is one FIFO shared by all users, so a large import can evict
  another user's unread results. Acceptable for now; a per-user share is the
  fix if it happens.
- Defaults for `min_swap_tasks` / `max_accumulate_secs` per model class: OCR
  and embeddings batch cheaply; large chat models swap expensively.
