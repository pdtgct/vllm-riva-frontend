---
parent: high-level-design
prefix: ING
facets: [FILE, HTTP]
---

# Complete files

## Context and Design Philosophy

Complete-file transcription has two frontend entry points on this server: the Riva `Recognize` RPC
and the frontend's `POST /plugins/riva/v1/audio/transcriptions`. Both run on one complete-file path,
chosen at startup. When the session factory declares `supports_transcribe_file`, it is the
factory's `transcribe_file`, which runs the whole file as one input-driven stream and returns its
per-utterance finals (The session path, below). Otherwise it is core's transcription serving
(`OpenAIServingTranscription`), which sends a file to the model as one ordinary request, or as one
input-driven stream for a model whose persistent state runs input-driven; a model plugin that
serves files there walks the whole file through the streaming transition on its own state
slot. This leaf is what the frontend adds in front of either path: the
request guard, the in-flight file gate, locale transport, the bounded in-memory body handling for
the HTTP route, and the `Recognize` adapter. Core's own `POST /v1/audio/transcriptions` runs on
core's service and stays core's, outside this leaf's ingress cap, gate and guard.

Principles:

- **Core's service over re-implementation.** On core's path the frontend routes to core's
  service, keeps core's response, error shape and server-load accounting, and adapts only the
  differences at the boundary. On the session path the factory's file call does the work, and the
  frontend builds core's response shapes from its finals and keeps core's error shape. Clients of
  the HTTP route get core's OpenAI-shaped response on either path.
- **Files must not displace streams.** Files are admitted by a frontend gate before they enter
  core's queue, because a queued file counts against the engine's active-request limit and could
  make streams refuse admission.
- **Unsupported is refused, not ignored.** A request feature the file path cannot honour is
  answered explicitly before a permit is taken.
- **Only a long file's audio touches the filesystem.** The frontend holds a request's audio in
  memory only, within configured bounds, except for a file above core's limits when long files are
  on (Long files, below).
- **Bounded and owned.** A file request is an owner task; its reads and waits are finite; a client
  disconnect releases everything it held.

On core's path the service is core's internal serving class, which RFC 2 documents as not yet a
stable contract. The frontend pins the parts it uses (the constructor-built state attribute,
`create_transcription`, the request model, `read_upload_with_limit`, the request-ID derivation and
the engine client's `abort`) with tests that fail when core changes them, including: a
client-supplied `X-Request-Id` does not reach core; on core's path a file has one engine request ID
(one engine input, or for an input-driven model one stream of its chunk inputs; the model declares `max_audio_clip_s=None` and no
explicit language detection, so core issues no chunk or language-detection requests with other
IDs). On the session path a file is one input-driven stream that the factory's `transcribe_file`
runs, with no engine request ID of the frontend's (The session path).

## Capability and route addition

Complete files need the served model's `transcription` task. Core builds
`state.openai_serving_transcription` and attaches `POST /v1/audio/transcriptions` only for such a
model, so both core's route and the state attribute are the capability signal:

- `attach_router` adds the frontend's file route, `POST /plugins/riva/v1/audio/transcriptions`,
  when core's `POST /v1/audio/transcriptions` is present, and adds no file route when it is
  absent. It replaces nothing: core's route stays registered and unchanged. The frontend serves no
  translation route; `/v1/audio/translations` stays core's (the model refuses translation), and
  the frontend does not mount, replace or shadow it.
- `init_state` finds the service at `state.openai_serving_transcription` and derives one **files
  enabled** flag: true when the service is present and the gate sizing allows files (below). That
  one flag decides `Recognize`'s capability and the `type=offline` listing (streaming leaf).
  Without the service, `Recognize` answers `UNIMPLEMENTED`, the file route does not exist (core
  attached none), and no `offline` entry is listed.
- When the service is present but files are disabled by the tiny-deployment rule (below), the
  frontend's route stays registered, because `attach_router` runs before `init_state` sizes the
  gate; it refuses every request with `unsupported_capability`, projected as HTTP 501, as its first
  step (before the ingress cap and before reading a body, creating no owner), and `Recognize`
  answers `UNIMPLEMENTED`. Core's own route keeps serving: the tiny-deployment rule governs the
  frontend's file surfaces only.

**Core's route.** Core's `POST /v1/audio/transcriptions` keeps core's behaviour whether or not the
frontend is loaded. It is outside the frontend's ingress cap, file gate, guard and memory bound,
and files sent there are outside the capacity relation below, so they can hold state slots and
active-request capacity that the gate sizing leaves for streams. The model plugin refuses beam
search and completion limits on that route once core passes those request fields to the model (a
pending core change). That refusal closes only the beam-search and completion-limit gap: it puts
none of core's traffic behind the frontend's ingress cap or file gate, so files sent there still
compete with streams for slots. Operators therefore do not expose core's file route to untrusted
clients, before and after that change; the deployment guide says so.

## One gate

One counting gate of `max_concurrent_files` covers `Recognize` and the frontend's file route
together; files sent to core's own route are outside it.

- Waiters wait in the frontend, as owner tasks, not in core's queue. A wait is bounded by
  `file_gate_wait_timeout`; expiry answers `busy` with `authority: load_shed`.
- A permit is held from the moment the request has passed every earlier check until the response
  body has been fully sent (including `stream=true`), and releases then. For `Recognize` it is held
  until the response is returned. gRPC writes that unary response after the handler returns, so
  the frontend does not bound its delivery; the server's stop at the drain deadline ends it.
- The gate caps files in flight; it does not reserve capacity for streams. A finished file's slot
  stays occupied until the engine retires it, so for a short time slightly more than
  `max_concurrent_files` slots can be held by files. Streams keep the engine's admission, and
  `capacity` or `active_limit` refusals remain possible under combined load.
- `init_state` fails unless `max_concurrent_files` is below both the state-slot count and the
  engine's active-request limit (vehicle leaf, Capacity), so even a full gate leaves slots for
  streams, as far as the frontend's own files are concerned: traffic on core's route is not
  counted. That rule needs at least two of each, so smaller servers have files disabled instead (below).
- Gate waiters, body readers and executing files are file owners and count against the
  sub-cap `max_file_owners` inside the ingress cap (vehicle leaf), so a file backlog never refuses a
  stream. A file arriving at a full sub-cap answers `busy` (`authority: load_shed`).
- When `min(slots, active limit)` is below 2 and `max_concurrent_files` is not configured, complete
  files are disabled at startup with a warning: the files-enabled flag is false (`Recognize`
  answers `UNIMPLEMENTED`, the route refuses with 501, no `offline` entry is listed). An explicitly configured size that fails the
  check fails startup.
- Closing admission at drain, or core setting `state.draining`, refuses new waiters; waiters are
  owners and are cancelled with the rest. A recorded fault (vehicle leaf, escalation) also closes
  the gate: an owner admitted before the fault that reaches the gate after it is refused with
  `service_unavailable`.

## The request guard

Before taking a permit, the frontend's file route and `Recognize` refuse any request that asks for
something the model's single-slot file path cannot do. The model's own refusal of beam search and
completion limits takes effect only on a core that passes those request fields to the model, a
pending core change; the frontend's guard does not depend on it and applies on every core.

- `use_beam_search` true. Core's beam path resubmits fresh request ids with `max_tokens=1`, which
  cannot keep one acoustic slot.
- any completion limit: `max_completion_tokens` present. A limit ends the file with a `length`
  finish before its end token, and for an ordinary request on core's path core returns the
  partial text of such an ending as success (HLD Completeness), so the client would get a truncated transcript reported as complete. A file
  needs no completion limit: the frontend's duration caps bound its length, and the serving model
  plugin's documentation sizes `--max-model-len` on either path (vehicle leaf, Deployment).
- any non-default value of a sampling field that core forwards into the engine's sampling
  parameters: `temperature`, `top_p`, `top_k`, `min_p`, `frequency_penalty`, `presence_penalty`,
  `repetition_penalty`, `seed` and `watermarking`. A value equal to core's field default (for
  `temperature`, `frequency_penalty` and `presence_penalty` 0; for `top_p` 1; `top_k` 0; `min_p` 0;
  `repetition_penalty` 1; `seed` and `watermarking` absent) is accepted; the model decodes
  greedily, so any other value would be silently meaningless. The set is the list in core's
  `TranscriptionRequest.to_sampling_params`, and a test fails when core adds a forwarded field;
- a client `vllm_xargs` with any key other than `locale` (route; below).

The route answers 400 (core's error shape, `invalid_config_field` naming the field) and `Recognize`
never sets these fields. Refusing a token limit in the generation configuration, or a foreign end
token, at startup is the model plugin's check; the frontend guard covers per-request limits only.

**Explicit versus inherited values.** Core's request model has fields that default to `None` and
then inherit the server's generation settings. The guard distinguishes three states: an omitted
field (always accepted), an explicit client value equal to core's default (accepted), and an
explicit non-default client value (refused). The effective inherited value, taken from the served
model's generation settings, is the operator's configuration and is not inspected per request;
`init_state` logs a warning when those settings carry any of the guarded sampling keys, because the
greedy decode ignores them.

**Accepted but ignored fields.** On the non-beam path core accepts some fields it never forwards
to the engine: `n` and `length_penalty` (beam search only) and `include_stop_str_in_output`. An
explicit `n` other than 1, `length_penalty` other than 1.0, and `include_stop_str_in_output` true
are refused with 400 `invalid_config_field` before a permit is taken; the same
explicit-versus-default rule applies. The stream-option fields (`stream_include_usage`,
`stream_continuous_usage_stats`) are not in this set: core's request validation rejects either one
enabled without `stream=true`, so the frontend leaves them to core's validation. Fields
the model itself refuses (`prompt`, `hotwords`, `to_language`) are not ignored: they pass to core
and get its 400.

**Field allowlist.** Core's request model accepts extra fields. The route validates the text
parts against an explicit allowlist of the field names and aliases of core's `TranscriptionRequest`
(including the alias `timestamp_granularities[]`); a part whose name is not in the list is refused
with 400 `invalid_config_field` naming it, and a test fails when core adds or renames a field.

## HTTP route

### Ingress

The route runs in this order, each step before the next:

0. **Files-enabled check**: while files are disabled and the service is present, the route
   answers 501 `unsupported_capability` at once, before the ingress cap and before any read, and
   creates no owner.
1. **Ingress cap** (vehicle leaf): atomically admit the owner. A draining plugin answers 503
   `service_unavailable`; a full cap answers 503 `busy` (`authority: load_shed`). Both create no
   owner or permit.
2. **Content type**: `multipart/form-data` with exactly one syntactically valid ASCII boundary
   parameter. JSON, URL-encoded forms, missing or duplicate boundaries, malformed or non-ASCII
   boundary syntax fail before body parsing as `malformed_request` (400). A syntactically valid
   `Content-Type` or boundary above its configured byte cap is `request_too_large` (413).
3. **Body read**: the body is read in chunks under `http_multipart_envelope_max_bytes` and the
   total read time `http_body_read_timeout`; each chunk goes to the parser as it arrives and is not
   retained, so the encoded body is never held whole. A `Content-Length` above the cap is rejected before
   any read; a missing or chunked length is supported under the same running count. A body above
   the cap answers 413 `request_too_large` before core is called; a read that exceeds the time
   (a stalled upload) answers `request_timeout` with HTTP 408. A disconnect during the read
   discards only bounded memory.
4. **Parse**: the raw ASGI body chunks feed `python-multipart.MultipartParser` callbacks directly.
   The route calls no `request.form()`, uses no file-object `FormParser` and no helper permitted to
   spool. The one file part goes to a bounded in-memory buffer, text parts to separately bounded
   buffers. Nothing reaches the filesystem, except the file part of a long file (Long files, below).
5. **Validate and guard**: field set, locale, core's upload limit, then the guard.
6. **Permit** (the gate), then **call** core's service.

### Multipart limits

While parsing, the handler enforces total bytes, part count, part-header bytes, text-field bytes and
file bytes before extending a buffer. Every ASGI chunk fragmentation, including a split inside a
boundary, parses equivalently. Parser truncation or disconnect is never success and discards only
bounded in-memory state. Malformed framing, a truncated body, a duplicate field, a second `file`
part and a missing `file` part are `malformed_request` (400). Filename, boundary and part content
type are untrusted metadata: never a path or a persisted value.

Limits are configuration of the frontend (vehicle leaf): `http_multipart_envelope_max_bytes`,
`http_content_type_max_bytes`, `http_multipart_boundary_max_bytes`, `http_multipart_max_parts`,
`http_multipart_max_header_bytes`, `http_text_field_max_bytes`, `http_body_read_timeout`.
`init_state` requires `http_multipart_envelope_max_bytes` to be finite, positive and at least
core's upload limit (`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` MiB) plus the framing allowance of 262,144
bytes, so that an ordinary single-file request reaches the semantic audio limit before the envelope
limit.

### Request construction and the upload limit

The text parts are the form fields of core's `TranscriptionRequest`. The frontend validates them
with core's model so core's semantics apply: a repeated name is allowed only for a field core
declares as a list, and any other duplicate is `malformed_request`; unknown or invalid fields and
values answer core's validation error. The `file` part becomes an in-memory upload object (a
`BytesIO`-backed upload; nothing is spooled), which core's request type requires.

Core's upload limit applies to the file part as core's route would: the frontend runs the file part
through core's own `read_upload_with_limit`, so an oversized file produces core's validation error
with core's message and status.

### Locale on the route

On core's path the route does not apply exact-locale transport (the session path resolves the
locale itself, The session path). It forwards the client's `language` field to core
unchanged, and the model maps it to a locale (the model plugin's language rules). Absent `language`
is the model's default. A client `vllm_xargs` is accepted only when it contains the single key
`locale`: the value is validated against the factory's `locales` (`unknown_locale`, 400) and
forwarded as given, which the model takes ahead of its language mapping; any other key is refused
with 400. The `model` field is validated by core against every served name, as core's own route
does.

### Locale transport for `Recognize`

Exact-locale transport applies to `Recognize`, whose clients name locales. `Recognize` (on the
session path, steps 1 and 2, and the locale goes to `transcribe_file` as `locale`):

1. takes `language_code`, or `default_locale` when empty; when that is also `None`, the client must
   name one (`invalid_config_field` naming `language_code`);
2. validates it against the factory's `locales`; an unknown value is `unknown_locale`;
3. sends it exactly as `vllm_xargs={"locale": <locale>}`, which the model takes ahead of its own
   language mapping;
4. sets `language` to the locale's language only when that language is in the model's
   `supported_languages` (the model class attribute of the service), else `None`; the same applies
   to `auto`, which has no language. A locale's language is the lowercase letters before the first
   `-` or uppercase letter when there are two or three of them (the model plugin's definition,
   which a test pins).

### Calling core

After the guard and the permit, the route calls `create_transcription(audio, request, raw_request)`
and returns core's response as core's route does: a JSON response for a complete result, an error
response with its status for an `ErrorResponse`, or an event stream for `stream=true`.

**Request ID and abort ownership.** Core derives the engine request ID from the request: in
`_create_speech_to_text` it is `f"{task_type}-{_base_request_id(raw_request)}"` with task type
`transcribe`, and `_base_request_id` (`serve/engine/serving.py`) returns the `X-Request-Id` header
of the raw request when present and a random id otherwise. A file is one input, so the engine
request ID equals that string. The route fixes the ID by generating a UUID and giving core a new
Starlette `Request` built over a copy of the original scope whose header list has every client
`x-request-id` entry removed and the frontend's lowercase `(b"x-request-id", <uuid>)` entry added;
it never mutates the original request, whose headers Starlette caches on first access. So the
engine ID is `transcribe-<uuid>`, known to the frontend. `Recognize` has no HTTP request: it builds
a minimal Starlette `Request` from a synthetic scope `{"type": "http", "headers": [(b"x-request-id",
<uuid>)]}`. Core reads that request's headers for the request ID and for tracing headers, and writes
per-request metadata to its `state` (which Starlette creates on demand); it reads no body and polls
no disconnect, so the minimal scope is sufficient.

The frontend does not rely on core's cancellation handling or on closing generators to stop
inference. Core aborts the engine request when its awaited call is cancelled, but the owner never
cancels that call while the engine lives: core decodes audio on an executor thread, so a cancelled await would release the
frontend's accounting while the thread still holds the audio; a request can still be submitted to
the engine after a cancelled await; and for `stream=true` the call has already returned an event
generator, whose remaining work no cancellation of the call reaches. So on client disconnect,
deadline, shutdown or any failure the route's owner calls the engine client's
`abort(<engine request ID>)` itself, within the bound below. This holds equally while a pull of a
streaming response's generator is outstanding. Cancelling the child that made the call, or closing
the outer generator, is never treated as ending the engine request.

**Structured ownership.** The route does not rely on core's `with_cancellation` either: it spawns
a handler task and a disconnect-listener task and cancels the pending one without awaiting it. The
route's owner task owns the core call (a child task) and the disconnect watcher (a second child).
While the engine lives, nothing in the frontend cancels the core call or an outstanding pull of its
event generator: each ends through the engine aborts below, in `drain` and `stop` alike. After a cause is selected no new
pull begins; a continuation that takes over inherits an outstanding call or pull, awaits it while
it repeats the abort, and then sends the final abort and closes the generator.

A file request passes four milestones: the permit; the return of core's service call, once core's
preprocessing (decode and prompt construction) is done, which for `stream=true` returns an event
generator; the exhaustion of that generator (`stream=true` only); and the delivery of the response.
The owner alone advances the event generator, one pull at a time. Pulls never overlap, so the
generator is never closed while a pull is running.

**One terminal cause.** The owner records exactly one terminal cause at its operation boundaries:
the permit, the call's return, each generator pull and each response send. A client disconnect or
RPC cancellation observed before any cause is selected wins and produces no response. Otherwise the
first of shutdown, a deadline (compared by the errors leaf's deadline rule) or a failure stays
primary and decides the response. A disconnect observed after a cause was selected suppresses the
response and leaves the recorded cause unchanged. A later abort, close or settlement failure never
changes the response.

**Abort and settlement.** When a cause is selected after the permit and before the call has
returned or, for `stream=true`, before the generator is exhausted, the owner aborts the engine
request ID and repeats the abort every 250 ms until the call has returned and any outstanding pull
has finished (a decode in progress finishes, the request reaches the engine, and the repeated abort
ends it). Core submits the request to the engine lazily, on the generator's first pull, so an abort
sent before submission finds nothing and a pull can submit the request between two retries.
Therefore, once the call has returned and any outstanding pull has finished, the owner sends one
final awaited abort for the ID, before it closes the generator and before any accounting is
released. Once the engine is dead no abort can end the call, so the owner cancels the call and any
outstanding pull instead, again every 250 ms until they have ended, and sends no further abort; a
request whose call the dead engine left waiting is answered without waiting for its cleanup (vehicle
leaf, Faults and escalation). A thread in which core still decodes the file of a cancelled call keeps
that file's memory after the permit is released; once the engine is dead, admission stays closed,
the gate refuses its queued waiters and a file that receives the permit is refused before its call
starts, so no other file uses the permit. The owner then cancels the disconnect
watcher and, for a returned event generator, closes it with `aclose`. Aborting an ID the engine does not know is harmless. The cleanup deadline starts when the
cause is selected and covers the abort retries, the final abort, the generator's close and the
children's settlement: `session_cleanup_timeout`, or, for a cause selected during a drain's
graceful work, the smaller of that and the time left to the drain deadline. The deadline is fixed
when it starts: neither the drain deadline passing nor the settlement's cancellation of the owner
extends or restarts it. An owner that the settlement (vehicle leaf) cancels before it selected a
cause starts its cleanup deadline at that cancellation, as `session_cleanup_timeout`; this new
deadline is the one exception to the errors leaf's deadline rule, and no later cancellation
restarts it. The bound limits the wait, not the settlement, which can outlast it.
The same contract applies to `Recognize`, whose engine request ID is fixed by its synthetic request.

**Cleanup continuation.** A file request's cleanup is a cleanup continuation registered in the owner
registry with the request's record. It owns the abort retries, the final abort, the generator's
close, the children's settlement and the exactly-once release of the permit, the file-owner slot
and the server-load count: accounting is never released while work it covers still runs. Normally
the owner runs the continuation to its end before it returns. When the cleanup bound expires first,
the handler sends its response, if any, and transfers ownership of the remaining cleanup to the
continuation; the record stays registered, with the permit, slot and count, until the continuation
finishes. `drain`'s settlement awaits every continuation before `drain` returns, raises or
re-raises a cancellation, so no continuation can still abort or submit engine work once core shuts
the engine down; `stop` runs the same settlement and awaits a continuation that remains, with the
children it holds. A request the plugin cancels (at the drain's settle point, or in the
settlement of `drain` or `stop`) is the exception: its handler answers at once, if a response is
still due, with the response of the cause already selected or, when none was selected,
`service_unavailable`, delivers nothing after an observed disconnect, and hands the whole cleanup
to the continuation in every case, so the client learns of the shutdown while the listener is still
up. The stuck permit is visible rather
than hidden. A disconnect before the permit is taken discards only multipart memory,
with no abort. A cause selected after the service completed normally (the call returned for a
complete response, the generator exhausted for `stream=true`), including a disconnect during the
response send, suppresses the response only, with no abort.

**Load accounting.** The route does its own server-load accounting instead of calling core's
`load_aware_call`: when `enable_server_load_tracking` is set, the owner increments
`server_load_metrics` when it is admitted, and the cleanup continuation decrements it exactly once,
after settlement and after the response send finished or failed, whether the owner ran the
continuation itself or handed it over. Core's decorator catches only `Exception`, so cancellation
could leak its counter, and its decrement rides on a response background task that does not run
when a send fails; a decrement owned by the continuation is exactly once on normal completion,
cancellation, failed sends and a handler that answered before settlement.

**Deadline and streams.** `file_execution_timeout` is an absolute deadline from the permit to the
return of core's service call, and for `stream=true` to the exhaustion of core's event generator,
not around `create_transcription` alone. Delivery after that point is governed only by
`response_send_timeout` for each send, so a complete response whose inference finished within the
deadline is not turned into a timeout by a slow send. For `stream=true` the deadline includes
delivery pacing: each pull of the generator waits until the previous event has been sent, so a slow
event-stream reader consumes `file_execution_timeout`. Before response headers are sent, any failure is an
ordinary HTTP error in core's shape. After headers are sent, a failure ends the event stream with
core's streaming error event shape when it can be serialized, or closes the connection; an HTTP
status is never sent after headers. On shutdown with no cause already selected, the route answers
`service_unavailable` (503 before headers; stream termination after, errors leaf). The permit is
released after the engine request is aborted, the children have settled and the send has finished
or failed.

The route bounds each response send: a reader that stalls longer than `response_send_timeout`
(default 60 s) is cancelled. While core's service call is still executing, including an event stream
whose generator is not exhausted, the engine request is aborted; after the service completed
normally, delivery is suppressed and nothing is aborted. In both cases the permit is released after
settlement. Once a send bound counts as passed (ING-EP-110), the terminal send gets one attempt that
covers the whole response, not each ASGI message: before response headers, the response's start and
body messages, sent in sequence, are one attempt; after headers, the termination of the event stream
is the terminal send. A terminal send still unsettled when its attempt ends stays owned under the
request's registry record (ING-FILE-079). A refusal that creates no owner sends its HTTP 503 or 501
response as one attempt, owned by its handler and the registry as ING-EP-094 and ING-EP-095
prescribe.

Core's own errors pass through unchanged: a returned `ErrorResponse` is returned as core's route
returns it, and a raised exception is re-raised from the route handler (the owner carries it out of
the core-call child), so that core's application exception handlers shape it as they shape core's
own route. Core then owns the delivery of that error response: the re-raise ends the frontend's
delivery obligation and counts as the end of its response send, while the cleanup continuation
keeps the record, permit, file-owner slot and load count until the frontend's children and the
core-call child have settled. A returned `ErrorResponse` stays a response the frontend delivers
under `response_send_timeout`.

Two exceptions of core's are not re-raised: its refusal of a file because its engine is shutting
down, and `EngineDeadError`. Core's handlers would answer 500, and the client has received nothing,
so the route answers its own 503 `service_unavailable`, which a client can retry (errors leaf,
Decisions).

## `Recognize`

`Recognize` is wire-unary. After request validation it:

1. converts the request's audio to an in-memory 16 kHz mono 16-bit WAV (audio leaf; no filesystem
   use);
2. takes a gate permit;
3. calls core's transcription service with those bytes, the exact locale (the transport above, with
   `language_code` as the locale), `response_format="json"`, no streaming, no beam search and no
   completion limit, and the minimal synthetic request that fixes its engine request ID (see Request
   ID and abort ownership), under the same abort, settlement and accounting rules as the route;
4. returns one `RecognizeResponse` with one result and one alternative carrying the transcript,
   only after the service completes normally. The result's `audio_processed` is the duration of the
   WAV handed core; the alternative carries no `confidence`, because core's service returns text only
   and the proto makes 0.0 the sentinel for an unset confidence.

On core's path it uses no session factory, no full-context algorithm of its own and no second
segmenter; the session path (below) hands the samples to the factory's file call instead.

**Validation before the permit.** Before taking a permit, `Recognize` validates the complete format
(or resolves and validates a RIFF header, streaming leaf), the locale, the encoded-request bound,
the RIFF-header bound and the decoded-duration bound. At each validation, permit and terminal
boundary, a cancellation or an already-expired RPC deadline wins if already observed; otherwise the
specific validation error wins. `init_state` requires `unary_max_decoded_duration_seconds` to be at
most core's decode-duration limit (`VLLM_MAX_AUDIO_DECODE_DURATION_S`), so a request the frontend
accepts is not rejected by core's decoder.

**After handing the request to core.** Core's execution is bounded by `file_execution_timeout`, for
`Recognize` and the route alike; its default is `max(300 s, 2 * unary_max_decoded_duration_seconds)`
(1200 s at the defaults), generous so legitimate long files are not cut. The RPC's absolute deadline
applies to `Recognize` from servicer entry, through validation, the gate wait and execution; where
it and `file_execution_timeout` both apply, the earliest wins under the errors leaf's precedence
rule. Expiry of the bound is
`request_timeout`; cancellation or deadline expiry aborts the engine request and settles under the
rules above, the permit being released after settlement, and emits no response. When the engine
dies while a file runs on core's path, the file ends with `service_unavailable`: core raises
`EngineDeadError`, or the plugin ends a call or an event pull that core leaves waiting (vehicle
leaf, Faults and escalation). Core's own engine watchdog ends the server, so the frontend does not
escalate. On the session path it escalates as a stream's does (The session path).

**Server-load accounting.** `Recognize` has no HTTP request, so it is outside the server-load
counter, which reports HTTP load; only the route is counted.

**Errors.** Core's service reports expected failures in two ways, and the errors leaf projects
each separately: a returned `ErrorResponse` object, and an exception raised from the call (the
model's `ValueError` from `get_generation_prompt`, decoder `ValueError`s such as an invalid file or
an exceeded duration limit, and `VLLMValidationError`). The errors leaf's classification of raised
exceptions is authoritative.

**Model length.** The frontend cannot compute a file's token count (it depends on the model's
emission bound), so on either path it computes no token budget, adds no startup relation between
its duration caps and `max_model_len`, and derives no length refusal of its own. On either path
the frontend bounds a file's duration: on the session path by `unary_max_decoded_duration_seconds`
on both entries, on core's path by core's decode-duration limit on the route and by
`unary_max_decoded_duration_seconds` on `Recognize`. The serving model plugin's documentation
sizes `--max-model-len` on either path. On the session path a file is one stream: on the reference
model plugin's release core `--max-model-len` bounds no stream, so the duration cap is a file's
only length bound, and a refusal the factory's `transcribe_file` raises (for example the session's
`input_capacity`) is projected as a stream's (The session path). On core's path the reference
model plugin (v0.2.0rc2) refuses every file; historically its model applied no input-length limit
there and refused no file for its length. For an ordinary request on core's path (a file core
does not serve as an input-driven stream), a file whose tokens reach `--max-model-len` ends with
a `length` finish, and on a core without the pending change that turns such an ending into a
failure, core returns the partial transcript as success, HTTP 200 on the route and a normal
`RecognizeResponse` for `Recognize`. The deployment guide states
which bound applies on each path (vehicle leaf, Deployment).

**Memory.** Request audio is held in bounded memory; no filesystem write, local spool or retained
upload artifact is created on success, rejection, cancellation, disconnect, shutdown or failure.
The same holds for the file route's whole request path, except for a long file, which leaves nothing
behind on any of these endings (Long files, below). Client fixture reads and test-result writes
are outside this prohibition.

## The session path

A session factory that declares `supports_transcribe_file` transcribes a complete file itself, as
one input-driven stream, and returns its per-utterance finals (the model plugin's file call). On
such a server, `init_state` chooses that call as the complete-file path once the factory is known
and logs the choice; otherwise files run on core's service as above. Files are sized only where
core serves transcription, so a factory whose file call has no core service beside it leaves files
disabled, with a warning. Older model plugins and cores therefore keep core's path unchanged.

What stays the same on both paths: the files-enabled flag, the route's registration beside core's
route, the ingress cap and file-owner sub-cap, the request guard, the gate and its permit, the
owner's causes, deadlines (`file_execution_timeout`, the RPC deadline, the send bound), the
cleanup continuation and the exactly-once release of the permit, file-owner slot, admission and
load count.

What differs:

- **The call.** The owner calls `transcribe_file(samples, locale=..., **options)` in a child task,
  with the options `open` would take for a stream (punctuation cleanup where supported, word
  offsets when requested and supported). The call is self-contained: it has no engine request ID,
  and cancelling its task makes the factory end the stream and take over its cleanup; the stream's
  state slot frees when its generation ends, not at the cancellation. A cause after the permit
  therefore cancels that task, and the cleanup continuation waits for it to end before releasing;
  a call that has not ended by the cleanup deadline is logged and still awaited. A refusal or
  failure the call raises, even synchronously, is the session seam's and is projected as streams
  project it (`busy` for capacity, `service_unavailable` for a dead engine), never re-raised to
  core's exception handlers; a dead engine also escalates to the plugin's fault, as on the stream
  path, whichever cause decides the response.
- **Audio.** `Recognize` hands the call the samples it already decodes (no WAV). The route decodes
  the upload with core's own audio decoder, in memory, to mono 16 kHz, within
  `unary_max_decoded_duration_seconds` and core's decode-byte limit; a decoder failure is projected
  as core's are. The decode runs inside the call child, after the permit and under
  `file_execution_timeout`, so the gate bounds concurrent decodes as on core's path. It runs on a
  worker thread, the one exception to the frontend's on-loop decoding: core's decoder is
  synchronous and whole-file, and a long file would block the loop. The thread cannot be
  interrupted, so a cancellation during the decode takes effect when it ends, before
  `transcribe_file` is called, and the owner's cleanup counts the decode among the call's pending
  work. The duration and decode-byte limits bound how long it runs. Once the route has built the
  call, only the call holds the upload, until the decode ends: the request and its upload object
  are dropped, and the owner hands the decode over without keeping it.
- **The route's request.** The locale is `vllm_xargs.locale`; else a `language` that names the
  default locale's language or exactly one served locale's language selects that locale; else the
  factory's default, resolved as a stream's is (with no default, a locale is required). Fields
  the call cannot honour are refused before the permit: a `model` core's model registry does not
  serve as a base model (400 here; core's own route answers 404), a `language` that is not the
  locale's language, a non-empty `prompt`, `hotwords` or `to_language`, response formats other than `json`,
  `text` and `verbose_json` (core's route builds no others either), word timestamps without the
  factory's word offsets, and `stream=true` with `verbose_json`.
- **The route's response.** The frontend builds core's shapes from the transcript: `json` and
  `text` answer `{"text", "usage"}` as core's route does; `verbose_json` answers one segment per
  non-empty final (from the previous final's end to its own processed audio, `seek` the start in whole
  seconds as core counts it, `compression_ratio` computed from the text as core does) and, when asked, the words in
  seconds. The fields with no source on this path are not computed: `avg_logprob` and
  `temperature` are 0.0, `tokens` is empty (the finals carry no token IDs) and `no_speech_prob` is
  null, as on core's path.
  `stream=true` answers one event with the whole text, a usage event when asked (or forced by core's
  option), then `[DONE]`: the call returns once, so there is nothing earlier to stream. Token
  counts are not computed on this path, so usage reports them as 0.
- **`Recognize`'s response.** One result per non-empty final, in order, as streaming finals are projected
  (a transcript the response cannot be built from is `internal`):
  the final's text, confidence at the proto's unset 0.0, its words when `enable_word_time_offsets`
  asked and the factory supports them (accepted only then), and `audio_processed` the audio
  processed when the utterance closed. A file without a final answers one empty result over the
  whole file.

## Long files

Core refuses an upload above `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` and audio above
`VLLM_MAX_AUDIO_DECODE_DURATION_S`. A model plugin may be able to transcribe longer files, for
example window by window. Its session factory then declares `supports_long_files` and offers
`transcribe_file(samples, *, locale)` for audio of any length. The declaration is separate from
`supports_transcribe_file`, so ordinary files may stay on core's service.

Only the frontend's file route takes long files, and only when `long_files` is true and the factory
declares them. Otherwise nothing in this section happens: no packet is read, no process starts and
no directory is checked. What the other sections say of the body limits, the permit and the
execution deadline holds for a long file as this section changes it.

```mermaid
flowchart TD
  body[Read the body] --> size{Above core's<br/>upload limit?}
  size -- yes --> disk[Rest of the upload goes to disk]
  size -- no --> packets{Duration by<br/>its packets?}
  packets -- within core's limit --> ordinary[Ordinary file]
  packets -- above it --> disk
  packets -- cannot tell --> disk
  disk --> decode[Decode to disk in a child process]
  decode -- "packets could not tell,<br/>within core's limit" --> ordinary
  decode --> call[transcribe_file on a map of the samples]
```

**Which file is long.** The first of two tests is the size: the parser hands the file part to the
disk as soon as it is above core's upload limit. The second is the duration of an upload that
stayed in memory, which the durations of its packets give without a decode. A packet without a
duration, or packets whose sum and last end are more than 1 s apart, cannot tell; then the decode
does, and a file that ends within core's limit goes the ordinary way. A container's own statement of
its duration is not used, because a client writes it.

Ordinary files must not get worse because long files are on, so this test runs in the server, on a
thread. Core opens the same bytes in the same process, with the same library, whenever libsndfile
cannot read them, so an attacker gains nothing by it. The end is measured from the first packet, as
some containers do not start at zero. The pass stops at the first packet above the limit. It gives up,
as if the packets could not tell, after more packets than a file within the limit can have (one each
2.5 ms, the shortest of a codec in use). At most four passes run at once, each on a daemon thread of
its own, not on the executor that core's decodes and the disk work share, because a native call that is
stuck cannot be stopped. Such a pass keeps its turn, and its upload in memory, until the call returns.
While all four are stuck, files go to core at once, with one warning. A pass that fails or takes more than 10 s leaves the file an
ordinary one, with a warning. So does a file of unknown length for which there is no place, budget or
space, or which the decoder refuses: core accepts or refuses it as before.

**The upload.** Body bytes go to disk in blocks of 1 MiB, each after its budget and the disk's free
space allow it. An upload of hours may take longer than `http_body_read_timeout`, so each block written
lets the read last `long_file_upload_timeout` from then on, if that is later. Bytes that fill no block
do not count: a client that sends one byte a minute would otherwise hold its owner for ever. A declared
length gives no time either, because it proves nothing. The rest of the body stays within
`http_multipart_envelope_max_bytes`, however the server cuts the body into chunks.

**The decoder.** A thread that decodes cannot be stopped, and a decoder of untrusted input should
not be able to end the server. So one child process a file decodes. It
imports PyAV and numpy, and neither vLLM nor torch; it closes every descriptor but its own; it
gives FFmpeg a list of allowed containers and no protocol, so that a playlist cannot name another
file. It asks before it writes each block, and the server answers once the budget allows it. It
averages the channels and resamples to 16 kHz as core's decoder does, and refuses a sample that is
not finite. A small file can state a sample rate of 1 Hz and become gigabytes, so it resamples in slices
of about one block, and on Linux it bounds its own memory to 1 GiB above what its imports hold. The
server kills it at a refusal, at a disconnect and when it gives no message for
`long_file_decode_timeout`. It ends when the server does: on Linux by the parent-death signal, elsewhere when
its standard input closes.

**The disk.** Both files, the upload and the samples, are created with `mkstemp` (mode 0600) and
unlinked as soon as they are open. Their space therefore returns when the last descriptor and map
close, also after a crash. The upload is closed after the decode. The budget
(`long_file_disk_bytes`) is reserved before each write, for all requests together. What other
programs write is seen as the disk's free space (`long_file_min_free_bytes`), from which the bytes
already granted to other long files and not yet written are taken off. The decoder has written a
grant when it asks for the next one.

**What a request holds.**

| Held | Taken | Freed |
| --- | --- | --- |
| Ingress admission and file-owner slot | at the request's start, as for every file | when the request and its children have ended |
| A place (`long_file_max_concurrent`) | when the file goes to disk; with none free the request is refused at once, or goes to core if its length is unknown | when the decoder and the call have ended |
| Disk budget | with each block | when the file is closed, for the samples when their map is gone too |
| File-gate permit | never: the factory bounds its own windows | |

`file_execution_timeout` does not bound the call, whose length follows the file's; the factory
bounds each window. A disconnect, a failure, a shutdown and a second cancellation end the child or
the call and free everything in the table. The response is built only from a finished
call, as on the session path, so no partial transcript is ever sent.

**Refusals.** `busy` (503, `authority: load_shed`): no free place, budget or disk space.
`request_too_large` (413): one file above the whole budget or above
`long_file_max_duration_seconds`. `request_timeout`: a stalled upload (408) or a stalled decoder
(504). `invalid_audio` (400): the decoder cannot read the file to its end. `internal` (500): the
child ended on its own. The fields refused on the session path are refused here before the decode,
or after it when only the decode could tell that the file is long.

## Memory per owner

A file owner holds these simultaneous copies, all bounded by configuration. These are the counted
allocations; core's decode memory is not counted.

- **Route:** the parsed file part (up to the file bound), the in-memory upload object built from it
  (the part buffer is handed over, not copied), the `bytes` object core's upload helper joins from
  it, and core's own decoded array (core's limits, not counted). The encoded body is not retained
  beyond the part. Frontend-held: at most `3 x http_multipart_envelope_max_bytes` (about 97 MiB at
  the defaults).
- **`Recognize`:** the encoded request (up to `unary_max_encoded_audio_bytes`), the decoded
  `float32` samples (at most 600 s x 16 kHz x 4 bytes, 38 MB), the resampler's per-slice state and
  temporary arrays (decode runs in slices, below 1 MB each; a 4 MiB allowance), and the WAV (19 MB
  at 600 s). At most `unary_max_encoded_audio_bytes + 6 x 16000 x unary_max_decoded_duration_seconds
  + 44` bytes plus the 4 MiB allowance (about 91 MiB at the defaults). On the session path there is
  no WAV: the samples go to the factory's call, and on core's path only the WAV outlives validation.
- **Route on the session path:** ingestion holds what core's path holds (at most
  `3 x http_multipart_envelope_max_bytes`); then the upload bytes the decode holds (up to the file
  bound) and the decoded `float32` samples (38 MB at 600 s), the request's upload object being
  dropped once the call is built. At most the larger of `3 x http_multipart_envelope_max_bytes`
  and `http_multipart_envelope_max_bytes + 4 x 16000 x unary_max_decoded_duration_seconds + 4 MiB`
  bytes (the allowance belongs to the second term only); the first term decides at the defaults
  (about 97 MiB), excluding core's decode memory.

The per-owner bound is the larger of the two formulas, so it grows with the configured upload and
duration limits. At the default configuration both paths stay under 128 MiB, which is the
acceptance limit: a test sends one maximal request on each path with core's service replaced by a
stub that reads the bytes and returns a transcript, and measures the increase of `tracemalloc`'s
traced peak over the baseline taken before the request (numpy buffers are traced). The default
total is `max_file_owners` times the bound: 3 to 6 owners (the derived gate of 1 to 4 permits plus
2 waiters), at most 768 MiB. Core's own decode memory is bounded by core's limits and is not part
of this budget. A long file holds at most what an ordinary file holds during its ingestion: core's
upload limit and one block, or the whole upload when only its duration is above the limit. Its
samples are in the page cache, which the kernel can take back.

## Equivalence

A complete file's transcript equals the transcript of a factory session on the same server fed the
same audio. The model plugin runs both at the one lookahead the server was started with (owed in its session
specification, HLD Constraints), which is also the cadence of the frontend's streaming surfaces. Under matched
conditions: the same decoded samples, with the `Recognize` conversion's 16-bit requantization
applied to the stream side too (audio leaf); the same locale, precision and endpointing
setting (the model plugin's file design states the model's side). The frontend's contribution is
that the decoded samples it hands to core are exactly the samples the stream side would hand to
`feed`, and that the locale core sees is the locale a stream would open with. The end-to-end
comparison is an integration test under the model plugin's conditions: the file's request ends
with EOS, the comparison session is flushed successfully with a fixed locale, and endpointing is
disabled on both. Core returns success for a file without checking for an abnormal finish reason
(Deferred 1), so neither this test nor the gate establishes that a failed file is reported as a
failure.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
| --- | --- | --- | --- |
| Complete files | Core's transcription service through one gate; the factory's `transcribe_file` instead when the factory declares it | A stream at a long cadence; a second algorithm | The model's file path exists for this; a second code path would drift from streams. A factory whose file call runs the stream's own transition is that path, answered per utterance |
| Session-path route response | Core's shapes built by the frontend from the transcript; `stream=true` as one event | Refuse `verbose_json` and `stream=true`; a NIM HTTP shape | OpenAI-style clients keep working; the neutral log-probability fields are the cost of core's required segment fields |
| Session-path `Recognize` | One result per final | One joined result | Matches the per-utterance finals of streams and keeps each utterance's processed audio and words |
| HTTP route | A route of its own, `POST /plugins/riva/v1/audio/transcriptions`, added beside core's, with in-memory parsing, gate and guard, calling core's service | Override core's `POST /v1/audio/transcriptions`; middleware that buffers and replays the body to core's route | An override changes core's own surface, so core's route would behave differently depending on which plugins are loaded; core's form parser spools large uploads to disk and a replayed body would be parsed twice; middleware also cannot refuse before core reads the form |
| Core's file route | Untouched, outside the frontend's ingress cap, gate and guard; operators do not expose it to untrusted clients, before and after the model's own refusal takes effect | Guard or gate it from the frontend | Guarding core's route means intercepting it, which the namespace decision rules out; its traffic is core's. The model plugin's refusal will cover beam search and completion limits once core passes the request fields, but files on that route still bypass the frontend's gate and compete with streams for slots |
| File-route response | Core's OpenAI shape | A Speech NIM HTTP shape | The tenet: core's service satisfies the contract; a NIM HTTP response is a non-goal |
| Parser | Bounded in-memory `MultipartParser` with the frontend's limits as configuration | Core's form parsing; fixed constants | Core's parser can spool; the limits are operator-visible bounds on frontend memory |
| Request time | `http_body_read_timeout` for the read, `file_execution_timeout` (derived, generous) for core, `response_send_timeout` for each send | Only a read timeout; one total timeout | Every wait of an owner is bounded, so the owner stops waiting to deliver its response within those bounds even when an engine call or reader stalls; the bound ends the waiting, it does not guarantee that the client receives the response; separate bounds keep each generous for its own phase. The bounds limit response waiting, not resource retention: when the handler answers before its children settle, the cleanup continuation keeps the permit, file-owner slot and load count until cooperative settlement ends them, which a stuck engine call can delay without limit (vehicle leaf, `stop(state)`) |
| Gate wait expiry | `busy` with `authority: load_shed` | `admission_wait_timeout` | The error catalog reserves that code for a bounded wait on an admission queue; the gate is local load control and clients retry it as `busy` |
| Gate size | Below both the slot count and the active-request limit; files disabled (route stays registered, refuses with 501) when capacity is below 2 and no cap is configured | Equal to the limit | A full gate must leave slots for streams |
| Ownership of the core call | The route's owner task owns the call and the disconnect watcher; it cancels the call only once the engine is dead, until then aborts the engine ID repeatedly until the call returns, and holds accounting until the call has ended | Core's `with_cancellation`; cancelling the call child | The decorator does not await the cancelled child, and cancelling the await leaves core's executor-thread decode holding audio outside the frontend's accounting |
| Stream deadline | Absolute through generator exhaustion | A timeout around `create_transcription` | For `stream=true` the call returns before the work is done |
| End of the execution deadline | The core call's return, or generator exhaustion for `stream=true`; each send bounded separately | The end of the response | A complete response whose inference finished in time should not become a timeout because a send was slow; the send bound covers its delivery. For `stream=true`, pulls wait on sends, so the deadline includes delivery pacing and a slow reader consumes it |
| File terminal cause | One cause at operation boundaries; a disconnect observed before any cause wins; otherwise the first of shutdown, deadline or failure; a later disconnect suppresses the response and keeps the recorded cause | Priority by kind; the last cause wins | Racing causes must yield one testable response; a client that left receives nothing either way |
| Event generator | Advanced and closed by the owner alone, one pull at a time; aborts repeat until any outstanding pull has finished | Close it from the cancelling task | An asynchronous generator cannot be closed while a pull is running, and the pull ends only when the abort reaches the engine |
| Stopping inference | The route fixes the engine request ID through `X-Request-Id` and calls `abort` itself | Close the generator; cancel the call child | Core aborts on cancellation of its awaited call, which the owner never cancels while the engine lives (its decode runs on an executor thread outside the frontend's accounting); a request can still be submitted after a cancelled await; and a returned event generator is out of that call's reach |
| Accounting on unsettled children | A registered cleanup continuation keeps the permit, file-owner slot and load count until they settle and releases each exactly once | Hand off to a bounded cleanup capacity; release in the handler's `finally` | Releasing accounting while work still runs would let new files overcommit slots, and a handler that has answered can no longer run a `finally` for work that settles later |
| Final abort | One awaited abort after the call returned and any pull finished | Stop at the call's return | Core submits lazily, so earlier aborts can all precede submission |
| Server-load counter | The owner increments when admitted; the owner or its cleanup continuation decrements exactly once after settlement and the send | Wrap `load_aware_call` | The core decorator misses cancellation and failed sends |
| Ignored fields | Explicit non-default `n`, `length_penalty`, `include_stop_str_in_output` refused | Accept silently | Unsupported features are refused, never ignored |
| Request fields | Explicit allowlist; explicit non-default sampling refused; inherited values not inspected | Pass unknown fields to core; refuse inherited values | Extra fields would reach the model unvalidated; inherited values are operator configuration |
| File owners | Counted in `max_file_owners` inside the ingress cap | A shared cap | A backlog of waiting files must not refuse streams |
| Equivalence reference | A factory session on the same server, which the model plugin runs at the file path's lookahead | A session on a server configured for another lookahead | The file runs at the configured lookahead, so only a session at that cadence compares exactly |
| Model length | On either path, the frontend's duration caps bound a file, with no token budget, no startup relation between those caps and `max_model_len` and no length refusal of the frontend's own; the serving model plugin's documentation sizes `--max-model-len` on either path | A startup check; a frontend length refusal of an over-length file; per-lookahead `--max-model-len` counts in the deployment guide | The frontend cannot compute a file's token count, which needs the model's emission bound. On the session path a file is one stream, and on the reference model plugin's release core `--max-model-len` bounds no stream, so the duration cap is a file's only length bound; a refusal `transcribe_file` raises is the session's and is projected as a stream's. On core's path the frontend projects no model length refusal: a length-worded error from core is classified like any other (errors leaf) |
| `Recognize` accounting | Outside the server-load counter | Count it too | The counter reports HTTP load; the synthetic request exists only to fix the engine request ID |
| Gate placement | In the frontend, before `generate` | Core's queue | A queued file counts against the active-request limit and refuses streams |
| Guard | `use_beam_search`, completion limits, non-default sampling fields and foreign `vllm_xargs` keys refused with 400 on the frontend's surfaces, independently of the model's own refusal | Ignore; pass through; rely on the model's refusal | Beam search cannot keep one slot; a completion limit ends a file early and core reports the truncated text as success; client extras would reach the model; the model's refusal depends on a pending core change |
| Locale on `Recognize` | `language_code` is the locale; exact in `vllm_xargs`; `language` set only for a supported language | Pass `language` and let the model map it | A Riva client that names a locale must get that locale; a guessed region changes transcripts silently |
| Locale on the route | `language` forwarded unchanged; client `vllm_xargs` allowed with only `locale` | Exact-locale transport as for `Recognize` | OpenAI-style clients send languages, which the model maps; an explicit locale remains reachable through `locale` |
| Upload limit | Core's `read_upload_with_limit` on the in-memory upload | A frontend limit | The same limit, message and status as core's route |
| Files above core's limits | Written to disk by the route, decoded once in a child process, handed over as a read-only map | A shared memory segment; a pipe from the decoder to the factory; the decode in a thread | Eight hours are 1.8 GB of samples, which memory may not hold; the factory needs the end of the file before it can place its last windows; a thread cannot be stopped |
| Long files by default | On when the factory declares them, off with one option or variable | Off by default | A model that takes long files should do so without configuration; an operator who may keep no audio on a disk needs one switch |
| Upload object | In-memory (`BytesIO`) | `UploadFile` backed by a spooled file | Spooling writes large uploads to disk |
| Re-raised core exceptions | Core's exception handlers deliver the HTTP error response; the re-raise ends the frontend's delivery obligation, and the cleanup continuation keeps the accounting until the frontend's and the core call's children settle; a returned `ErrorResponse` stays frontend-delivered and bounded | The frontend keeps ownership and bounds the response core's handler emits | Bounding the output of core's exception handlers would require wrapping core, which the port must not do; the accounting stays exact because it ends with the children, not with the send |
| Permit release | When the response body is sent | When the service returns | A streaming response is still using the slot after the service returns |
| Decode-duration check | Startup check against core's limit | Let core reject | A request the frontend accepts and core rejects has already cost a permit |

## Open Questions & Future Decisions

### Deferred
1. Partial transcripts after an engine error: core's serving returns text for an `error` or `abort`
   ending of an ordinary request today, for every model (a file core serves as one input-driven
   stream raises on an `error` finish). A core change will make those failures; until it lands, a file
   whose request ends that way can return a partial transcript as success, or an empty one when the
   engine refused the request because it was shutting down (vllm-project/vllm#75328 makes that
   refusal an error). The frontend does not inspect finish reasons.
2. Exact-locale transport on the route for clients that cannot name a locale in `vllm_xargs`: they
   rely on the model's language mapping, including `language_locales`.
3. `endpointing_config` on `Recognize` stays refused on both paths. Trigger: a client that needs
   a non-default end-of-utterance window for complete files. Shape: pass the stream's
   `EndpointingOptions` (ING-EOU-008) to `transcribe_file`, which takes `open`'s options.
4. Token IDs in `verbose_json` segments on the session path. Trigger: the session's reports carry
   their label IDs. Shape: fill `tokens` from them.
5. Equivalence depends on core's audio decoder returning the integer-exact 16-bit values; a decode
   backend that rescales or dithers would break it. A CPU test fixes the expectation.

## References

- Core serving: `vllm/entrypoints/speech_to_text/transcription/api_router.py`,
  `.../transcription/protocol.py`, `.../base/serving.py`, `.../base/utils.py`,
  `vllm/entrypoints/serve/utils/api_utils.py`, `vllm/envs.py` on `pdtgct/vllm` at
  `fab1cba836` (the model plugin's release core, carrying RFC 1 with input-driven streams and
  `token_values`, and RFC 2).
- RFC 2 endpoint plugins: `docs/design/endpoint_plugins.md`; namespaced plugin routes:
  `docs/usage/security.md`.
- Model plugin: `docs/intent/transcription/` (`FILE-*`), `docs/intent/registration/`.
- `python-multipart` `MultipartParser`.
- Vehicle leaf (capacity, ingress cap, configuration), session leaf (locale rule), streaming leaf
  (header inference, `Recognize` limits), audio leaf (WAV encode), errors leaf.
