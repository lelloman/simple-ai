# Async jobs: `/v1/jobs`

Phase 2 of [plans/deferred-jobs.md](plans/deferred-jobs.md). Submit an input
file and a list of tasks over it, get a job ID back at once, and fetch results
later. Tasks wait in the [deferred queue](deferred-dispatch.md) so work for one
model runs together: a stream of uploads that each need OCR and an embedding
becomes a batch of OCR, then a batch of embeddings, instead of a model swap per
file.

Off by default. Requires gateway mode; enable `[deferred]` too, or tasks run as
soon as they are claimed without grouping.

## Submitting

`POST /v1/jobs`, multipart, with the usual inference credentials:

- `spec`: JSON, required.
- `file`: the input, optional (needed by `ocr`, `audio.embeddings`,
  `image.embeddings` and `faces`). Stored once however many
  tasks use it.

```bash
curl "$SIMPLE_AI_URL/v1/jobs" \
  -H "Authorization: Bearer $API_KEY" \
  -F file=@photo.jpg \
  -F 'spec={
        "deadline_secs": 900,
        "metadata": {"sct_file_id": "f-123"},
        "tasks": [
          {"id": "ocr", "type": "ocr", "options": {"mode": "document"}},
          {"id": "embed", "type": "embeddings",
           "body": {"model": "class:embed-small", "input": "a caption"}}
        ]
      }'
```

Returns `202` with the job (see below). Every job belongs to a **session**: the
first submission creates one and the response carries `session_id` and a
`session_token` (shown only this once). Send the token as
`X-Simple-AI-Session: <token>` on later submissions to add jobs to the same
session, for example one session per import or per worker.

| Spec field | Meaning |
|---|---|
| `deadline_secs` | When results are wanted, from submission. Default 3600, at most `max_deadline_secs` (24 h). |
| `metadata` | Any JSON, echoed back unchanged. |
| `tasks[].id` | Optional; letters, digits, `_`, `.`, `-`, up to 64; unique in the job. Default `t0`, `t1`, … |
| `tasks[].type` | One of the types below. |
| `tasks[].body` | Request body, for the JSON types, as for the sync endpoint. |
| `tasks[].options` | Options, for the file types, as for the sync endpoint's `options` part. |

| Type | Sync endpoint | Takes |
|---|---|---|
| `ocr` | `/v1/ocr` | `file`, optional `options` |
| `audio.embeddings` | `/v1/audio/embeddings` | `file`, `options` |
| `image.embeddings` | `/v1/images/embeddings` | `file`, `options` |
| `faces` | `/v1/faces` | `file`, `options` |
| `embeddings` | `/v1/embeddings` | `body` |
| `chat.completions` | `/v1/chat/completions` | `body` |
| `translations` | `/v1/translations` | `body` |
| `summaries` | `/v1/summaries` | `body` |
| `classifications` | `/v1/classifications` | `body` |
| `extractions` | `/v1/extractions` | `body` |

Tasks are validated like their sync endpoints, including model permissions.
`chat.completions` does not accept `stream: true` or `prompt_cache_key`.
`embeddings` tasks may load their model when the deferred queue releases them
(as with `allow_engine_swap: true`): grouping work is the point of the queue.

Errors: `400` for an invalid spec; `429` with `Retry-After` when the user has
too much pending work (`user_max_queued_tasks`, `user_max_queued_bytes`);
`503` with `Retry-After` when the input area is full (`input_max_bytes`).
Accepted work is never dropped to make room.

## Results

Two ways to read results: per job, or as a session's event stream.

### Per job

```
GET    /v1/jobs/{id}                  the job, with results
GET    /v1/jobs?after=<cursor>&limit=<n>   your jobs, oldest first, without results
DELETE /v1/jobs/{id}                  cancel pending tasks; delete the job and its results
```

```json
{
  "id": "job_6f1c…",
  "object": "job",
  "status": "completed",
  "created_at": "2026-12-03T10:00:00.000Z",
  "deadline_at": "2026-12-03T10:15:00.000Z",
  "finished_at": "2026-12-03T10:02:31.512Z",
  "deadline_missed": false,
  "metadata": {"sct_file_id": "f-123"},
  "cursor": 42,
  "tasks": [
    {"id": "ocr", "type": "ocr", "status": "completed", "attempts": 1,
     "completed_at": "…", "result": {"text": "…", "pages": […], "metadata": {…}}},
    {"id": "embed", "type": "embeddings", "status": "completed", "attempts": 1,
     "completed_at": "…", "result": {"object": "list", "data": […], …}}
  ]
}
```

- Each task's `result` is exactly what the sync endpoint would have returned.
- Task status: `queued`, `running`, `completed`, `failed` (with `error`),
  `expired` (not started within `max_queue_age_secs`), or `evicted` (completed,
  but the result has left the output area).
- Job status: `queued`, `running`, `completed`, `partially_failed`, `failed`,
  `expired`.
- `deadline_missed` is true if a task finished after the deadline, or the
  deadline passed while work was still pending. Late tasks still run.
- Listing: pass the last job's `cursor` as `after` to get the next page;
  `next_after` is null on the last page.
- Jobs are visible only to the user who submitted them; others get `404`.
  `GET /v1/jobs/{id}` also accepts the job's session token instead of
  credentials.

### Session events

Each state change in a session is appended to its event log with a
sequence number (1, 2, 3, …). Keep the last number you processed and ask for
what comes after it; after a disconnect or restart, nothing still in the output
area is lost.

| Event (`type`) | Fields |
|---|---|
| `task_completed` | `job_id`, `task_id`, the job's `metadata`, and `result` when it is still stored and at most `inline_result_bytes` (64 KiB); otherwise fetch the job |
| `task_failed` | `job_id`, `task_id`, `error`, `will_retry` |
| `task_expired` | `job_id`, `task_id` |
| `job_finished` | `job_id`, `status` |
| `result_evicted` | `job_id`, `task_id` |
| `job_deleted` | `job_id` |

Every event also has `seq` and `created_at`.

```
GET    /v1/sessions/{id}/events?after=<seq>&limit=<n>&wait=<secs>
GET    /v1/sessions/{id}/ws?after=<seq>
GET    /v1/sessions/{id}
DELETE /v1/sessions/{id}
```

- **HTTP polling:** `events` returns `{"data": [...], "last_seq": n}`. With
  `wait` (up to 30 s) it holds the request until an event arrives, so a loop of
  `after=<last_seq>&wait=30` behaves like a stream.
- **WebSocket:** `ws` sends the backlog after `after`, then live events, each
  as `{"type": "event", "event": "task_completed", "seq": …, …}`. When the
  session is deleted it sends `{"type": "session_deleted"}` and closes. Server
  pings every 30 s.
- `GET /v1/sessions/{id}` returns the job count, task counts by status and
  `last_seq`. `DELETE` cancels and deletes every job in the session, then the
  session.

**Access.** Session endpoints accept either the session token in
`X-Simple-AI-Session`, or the owner's normal credentials. The token grants
reading and cancelling that one session and nothing else, so a component that
only consumes results does not need the API key. Adding jobs to a session
needs both the token and the owner's credentials. On the WebSocket, send the
token in the header on the upgrade request, or as the first message,
`{"type": "auth", "token": "<token>"}`, within 10 s. Tokens are never put in
URLs, so they stay out of access logs; only their hash is stored.

## Storage and retention

- **Input area** (`input_dir`): pending inputs, named by SHA-256 so identical
  files are stored once. A file is deleted when no pending task needs it.
- **Output area** (`output_dir`): results, at most `output_reserve_bytes`
  (2 GiB). Beyond that the oldest results are evicted, down to 90% of the
  reservation so eviction runs in batches, and any result is
  removed `output_max_age_secs` (7 days) after completion. Fetch results soon
  after jobs finish.
- Finished jobs are deleted `output_max_age_secs` after they finish.
- Job and task rows live in their own SQLite file (`database_path`).

## Execution

- Up to `max_running` tasks (256) are taken at once, taking turns between
  users (each user's tasks earliest deadline first), so one user's large import
  does not hold back other users.
  Each waits in the deferred queue, then runs through the same scheduler and
  router as the sync endpoint, and is recorded in the audit log with source
  `simple-ai-jobs`.
- Failures retry after 30 s, 60 s, … (up to 10 min) for `max_attempts` (3)
  attempts. Client errors (4xx from validation or the runner, except 408/429)
  fail at once.
- After a restart, tasks that were running are queued again: a task may run
  more than once, never zero times.
- Deleting a job while one of its tasks runs lets the task finish and discards
  its result.

## Configuration

```toml
[jobs]
enabled = false
database_path = "./data/jobs.db"
input_dir = "./data/jobs/input"
output_dir = "./data/jobs/output"
input_max_bytes = 107374182400      # 100 GiB
max_job_bytes = 26214400            # 25 MiB per upload
max_tasks_per_job = 16
user_max_queued_bytes = 21474836480 # 20 GiB
user_max_queued_tasks = 100000
output_reserve_bytes = 2147483648   # 2 GiB
output_max_age_secs = 604800        # 7 days
default_deadline_secs = 3600
max_deadline_secs = 86400
max_queue_age_secs = 86400
max_attempts = 3
max_running = 256
inline_result_bytes = 65536
```

In Docker, put `database_path`, `input_dir` and `output_dir` on a persistent
volume.

The admin dashboard's Requests page has a **Deferred work** panel: waiting
groups in the deferred queue, job tasks by status, and how full the input and
output areas are (`GET /admin/api/deferred`).

See [vision.md](vision.md) for the image embedding and face models.
