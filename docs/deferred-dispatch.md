# Deferred dispatch: `X-Simple-AI-Max-Wait`

Phase 1 of [plans/deferred-jobs.md](plans/deferred-jobs.md). A caller that does
not need an answer right away says how long it can wait. The gateway uses that
slack to group requests by model, so interleaved work for different models on
one GPU causes fewer load/unload cycles.

Requests without the header behave exactly as before, unless the operator
sets a default wait for their API key or model class
([below](#defaults-set-by-the-operator)).

## Using it

```bash
curl "$SIMPLE_AI_URL/v1/embeddings" \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'X-Simple-AI-Max-Wait: 300' \
  -d '{"model": "class:embed-small", "input": "hello"}'
```

- The value is a whole number of seconds. Anything else returns `400`.
- Values above `max_sync_wait_secs` (default 600) are clamped. The response
  carries `X-Simple-AI-Max-Wait-Applied` with the wait actually used; it is `0`
  when deferral is disabled, and the request then runs immediately.
- The connection stays open while the request waits. Disconnecting cancels it,
  as for any request, and so does an administrator cancelling it.
- Time spent waiting does not reduce the inference timeout or the
  `X-Simple-AI-Deadline` sent to the runner: both start when the request is
  dispatched.
- Streaming chat works: the wait happens before the first byte.
- A deferred `/v1/embeddings` request may load its model once released, as if
  it had sent `allow_engine_swap: true`: the queue released it because the model
  is loaded or enough work is waiting to justify loading it.

Endpoints that honour the header: `/v1/chat/completions`, `/v1/responses`,
`/v1/embeddings`, `/v1/summaries`, `/v1/extractions`, `/v1/translations`,
`/v1/classifications`, `/v1/audio/embeddings`, `/v1/audio/speech`,
`/v1/images/embeddings`, `/v1/images/text-embeddings`, `/v1/faces`. Other
endpoints (`/v1/decisions`, `/v1/ocr`, …) ignore it and do not echo an applied
wait.

## Defaults set by the operator

Batching should not depend on every client being polite. The operator can give
requests that send no header a default wait, without any client change:

```toml
[deferred.key_default_wait_secs]   # by API key name, case-insensitive
ScT = 300

[deferred.class_default_wait_secs] # by model class
vision = 120
```

- The header always wins: `X-Simple-AI-Max-Wait: 0` opts a request out of any
  default, and any other value replaces it.
- Otherwise the API key's default applies, else the default of the request's
  model class (a class request like `class:vision`, or a model listed under
  that class in `[models]`). Keys and classes not listed run at once, as before.
- Defaults are clamped to `max_sync_wait_secs`, and ignored while deferral is
  disabled. Unknown class names are logged at startup and ignored.
- A request is released `cold_start_secs` before its deadline, so a default
  only holds a request for a cold model if it is longer than
  `cold_start_secs`, and never longer than the default minus it.
- Keep a key's default below that client's HTTP timeout: the connection stays
  open while it waits.
- `X-Simple-AI-Max-Wait-Applied` is echoed only for requests that sent the
  header.

Use a key default for bulk clients that send sync requests, and a class
default for classes whose callers are all batch work. Changing the class
default of a class interactive clients already use makes them slower.

## When a waiting request goes

Requests are grouped by resolved model (after class and alias resolution). A
request is released when any of these holds:

1. its model is loaded on an enabled, healthy runner;
2. its group justifies loading the model: `min_swap_tasks` requests are
   waiting, or the oldest has waited `max_accumulate_secs`, or one of them is
   within `cold_start_secs` of its deadline. Every request waiting at that
   moment is released together;
3. it is within `cold_start_secs` of its own deadline.

Released requests then take the normal dispatch path, including the runner's
engine-swap queue ([engine-swaps.md](engine-swaps.md)) and, when enabled, the
gateway batch queue.

At most `chunk_size` released deferred requests per model are in flight at once.
A large backlog therefore reaches the runner in chunks, and an interactive
request for another model on the same GPU waits for one chunk, not for the
whole backlog. A request that reaches its deadline ignores this limit. For
streaming responses the slot is freed when the stream starts, not when it ends.

## Limits of phase 1

- If only a sleeping host can serve the model (wake-on-demand enabled and a
  wakeable runner offers it), the request waits like one for a cold model:
  the host is woken when its group is released (enough requests, oldest waited
  `max_accumulate_secs`, or a deadline near), or sooner if another caller wakes
  it and loads the model. Deferred work alone therefore does not wake a host
  for every request.
- If the model cannot be served at all (unknown, or nothing to wake), the
  request is not deferred and gets the normal error at once.
- The decision is per gateway and does not know runner queue depth; it only
  knows which models are loaded.
- Only sync requests here; for work that can wait longer, see
  [async-jobs.md](async-jobs.md).

## Configuration

```toml
[deferred]
enabled = false            # requires [gateway] enabled = true
max_sync_wait_secs = 600
chunk_size = 32
min_swap_tasks = 64
max_accumulate_secs = 120
cold_start_secs = 60

[deferred.key_default_wait_secs]    # optional, see above
[deferred.class_default_wait_secs]  # optional, see above
```

## Rollout

Deploy the backend with `[deferred] enabled = false` first; nothing changes.
Enable it and have one background caller (an agent, a bulk embedder) send the
header. Watch the request latency and model loads in the admin dashboard. No
runner change is required.
