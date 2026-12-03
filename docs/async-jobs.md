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
- `file`: the input, optional (needed by `ocr`). Stored once however many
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

Returns `202` with the job (see below).

| Spec field | Meaning |
|---|---|
| `deadline_secs` | When results are wanted, from submission. Default 3600, at most `max_deadline_secs` (24 h). |
| `metadata` | Any JSON, echoed back unchanged. |
| `tasks[].id` | Optional; letters, digits, `_`, `.`, `-`, up to 64; unique in the job. Default `t0`, `t1`, … |
| `tasks[].type` | `ocr`, `embeddings` or `chat.completions`. |
| `tasks[].body` | Request body for `embeddings` / `chat.completions`, as for the sync endpoint. |
| `tasks[].options` | Options for `ocr`, as for `/v1/ocr`. |

Tasks are validated like their sync endpoints, including model permissions.
`chat.completions` does not accept `stream: true` or `prompt_cache_key`.
`embeddings` tasks may load their model when the deferred queue releases them
(as with `allow_engine_swap: true`): grouping work is the point of the queue.

Errors: `400` for an invalid spec; `429` with `Retry-After` when the user has
too much pending work (`user_max_queued_tasks`, `user_max_queued_bytes`);
`503` with `Retry-After` when the input area is full (`input_max_bytes`).
Accepted work is never dropped to make room.

## Results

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

- Up to `max_running` tasks (256) are taken at once, earliest deadline first.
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
```

In Docker, put `database_path`, `input_dir` and `output_dir` on a persistent
volume.

## Not yet

- Sessions with a token, polling by event cursor and a WebSocket (phase 3).
- Per-user fairness inside a model queue (phase 3).
- Other task types (translations, summaries, classifications, extractions,
  audio) and ScT's image embedding and face recognition (phase 4).
