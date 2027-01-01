# vllm-riva-frontend on vLLM core: high-level design

## Problem

Clients written for NVIDIA Riva and Speech NIM (Riva gRPC, the Riva Realtime WebSocket, NIM HTTP)
should be able to use an ASR model served by vLLM without changes to the client. This frontend
translates those dialects to vLLM. It ran as an application plugin on vLLM-Omni; this design moves
it onto vLLM core as an endpoint plugin, so that one `vllm serve` process with two installed plugins
(this frontend and a streaming model plugin) serves every surface.

## Approach

1. **An RFC 2 endpoint plugin.** The frontend is one `EndpointPlugin` (`RivaFrontendPlugin`, name
   `riva_frontend`) in the `vllm.endpoint_plugins` group, declaring
   `required_tasks = ("realtime", "transcription")`, so core loads it for a model that has either task.
   It serves its HTTP and WebSocket surfaces under its own prefix, `/plugins/riva/v1/`, and
   replaces, shadows or wraps none of core's routes. Core calls its lifecycle methods:
   `attach_router` (the namespaced routes and a path-scoped authentication middleware),
   `init_state` (configuration, model checks, one API server process, the authentication check,
   session factory), `start`
   (the gRPC listener), `ready`, `drain` and `stop`.
2. **Streams through the model's session factory.** Live streams (Riva `StreamingRecognize`, the
   Riva Realtime WebSocket) run on a session factory that the model plugin publishes. The factory
   is discovered by entry point and used through a structural protocol: neither package imports
   the other. A model without the `realtime` task serves no live stream; both surfaces then refuse
   with `unsupported_capability`, and complete files are served.
3. **Complete files through the session factory or core.** Riva `Recognize` and the frontend's
   `POST /plugins/riva/v1/audio/transcriptions` both run behind one frontend-owned in-flight file
   gate and request guard, on one complete-file path chosen at startup: the session factory's
   `transcribe_file`, which runs each file as one stream, when the factory declares
   `supports_transcribe_file`, else core's transcription service on the same server. Core's own
   `POST /v1/audio/transcriptions` and `/v1/realtime` stay core's, outside the frontend's gate.

## Target users

- Operators who run Riva or Speech NIM clients and want vLLM as the server.
- vLLM maintainers reviewing RFC 2, for whom this is a reference consumer of the endpoint plugin
  lifecycle.

## Goals

1. A stock Riva client (`nvidia-riva/python-clients`) streams, recognizes complete files and lists
   models against `vllm serve`, unmodified. The gRPC clients take the server's `host:port`; the
   Realtime WebSocket client takes `host:port/plugins/riva` as its `--server` argument, because it
   builds its URLs by appending `/v1/...` to that argument.
2. The Riva Realtime WebSocket dialect keeps its contract.
3. One server, one engine: no second inference engine, no sidecar.
4. Every task the frontend starts has an owner until it ends. Graceful work is bounded by core's one
   shutdown deadline; after it, the frontend aborts its remaining work and awaits it before `drain`
   returns, so nothing it owns can submit engine work after `drain` or `stop` returns.

## Non-goals

- A Speech NIM HTTP response shape for complete files: clients get core's OpenAI transcription
  response.
- Serving models other than those whose plugin publishes a session factory. On a server with the
  `transcription` task alone, where no installed factory serves the model, the frontend turns itself
  off with a warning and the server starts without it.
- Changing vLLM core beyond RFC 1 and RFC 2.
- Replacing, shadowing or guarding core's routes. Core's `/v1/realtime` and
  `POST /v1/audio/transcriptions` keep core's behaviour, outside the frontend's ingress cap, file
  gate and guard. The model plugin refuses beam search and completion limits on core's route once
  core passes those request fields to the model (a pending core change); until then, and to keep
  streams before files, operators do not expose core's file route to untrusted clients.

## Tenets

- **Core's serving services over dialect re-implementation.** Where a core service satisfies a
  surface's contract (complete-file transcription), the frontend routes to it and adapts protocol
  differences at the boundary, accepting dialect changes that do not break that contract (the NIM
  HTTP response becomes OpenAI's shape). It implements only what core lacks (Riva gRPC, the Riva
  Realtime WebSocket framing). The tenet never overrides the stock Riva gRPC contract or the Riva
  Realtime WebSocket contract, which are constraints.
- **Streams before files** (from the model plugin): when stream and file service compete, the
  choice favours streams; the file gate exists for that. The gate covers the frontend's traffic
  (`Recognize` and its file route); files sent to core's own route are outside it.

## System design

```mermaid
flowchart LR
  subgraph Clients
    RG[Riva gRPC client]
    RW[Riva Realtime WS client]
    OH[OpenAI-style HTTP client]
  end
  subgraph "vllm serve (one process)"
    AU[Core auth middleware]
    subgraph "riva_frontend plugin"
      PA[Path-scoped auth]
      GS[gRPC servicer]
      WS[Realtime WS route]
      FR[File route + gate + guard]
      LC[Lifecycle and owner registry]
    end
    SF[Model plugin session factory]
    TS[Core transcription service]
    CR[Core /v1/realtime and /v1/audio/transcriptions]
    EN[AsyncLLM engine]
  end
  CC[Core-API client] -- "/v1/..." --> CR
  RG -- StreamingRecognize --> GS
  RG -- Recognize --> GS
  RW -- "/plugins/riva/v1/realtime?intent=transcription" --> AU
  OH -- "POST /plugins/riva/v1/audio/transcriptions" --> AU
  AU --> PA
  PA --> WS
  PA --> FR
  GS -- streams --> SF
  WS -- streams --> SF
  GS -- files --> FR
  FR -- "transcribe_file" --> SF
  FR -- "core's path" --> TS
  SF --> EN
  TS --> EN
  CR --> EN
```

Core's authentication middleware checks `--api-key` only on its own prefixes (`/v1`, `/v2`,
`/inference`, `/cohere`). The path-scoped middleware applies the same keys, through core's own
token check, to every HTTP and WebSocket request under `/plugins/riva/` (after `root_path`), with
core's exemption for `OPTIONS`. Core registers its authentication after the plugin hooks, so
`init_state` resolves the tokens from core's installed middleware. Authentication is off only when
no key is configured and core's authentication middleware is not installed; it is on only when a
key is configured and exactly one readable registration of that middleware exists, whose tokens it
uses; every other combination fails startup. The class, its `tokens` argument and
`verify_token` are core internals outside RFC 2's supported surface; the frontend pins them with
tests. The gRPC listener is outside `--api-key`. The stock Realtime client sends no `Authorization`
header, so under `--api-key` it needs an intermediary that adds one.

| Component | Role |
| --- | --- |
| Lifecycle (`RivaFrontendPlugin`) | Reads configuration from `--additional-config` (key `riva_frontend`), checks the served model's tasks, resolves the session factory, owns the registry of transport owner tasks, runs `drain` and `stop`, escalates faults |
| gRPC servicer | `StreamingRecognize`, `Recognize`, `GetRivaSpeechRecognitionConfig`, health, reflection, on the frontend's own listener |
| Path-scoped authentication | Middleware added in `attach_router`; applies core's configured `--api-key` tokens, through core's token check, to every HTTP and WebSocket request under `/plugins/riva/`; touches no other path |
| Realtime WebSocket route | `/plugins/riva/v1/realtime`; serves a connection whose query is exactly `intent=transcription` and refuses any other query before accepting the connection, creating no owner or lease |
| File route | `POST /plugins/riva/v1/audio/transcriptions`, added when core serves transcription; applies the ingress cap, file gate and guard, then runs the file on the complete-file path: the factory's `transcribe_file`, or core's transcription service |
| Realtime bootstrap | `POST /plugins/riva/v1/realtime/transcription_sessions`, returning the session defaults the WebSocket dialect echoes |
| Audio frontend | Decode and resample to 16 kHz mono `float32` (μ-law, A-law, PCM16, RIFF/WAV) |
| Error catalog | One mapping from frontend and seam failures to Riva gRPC status codes and NIM WebSocket error codes |
| Operational routes | NIM `health/ready`, `health/live`, `version` and `metadata` under `/plugins/riva/v1/` as HTTP routes; `health/ready` reports the frontend's `ready` predicate |

**Readiness.** Core's `/ready` is this process's aggregate readiness: engine health, every
plugin's `ready` and core's `state.draining`; it needs no token and is the probe for orchestrators.
Core's `/health` keeps its engine-health behaviour and does not read plugin readiness. The
frontend's admission paths read `state.draining` as well as their own state, so they refuse new
owners from the moment core sets it, before or without a `drain` call.

### Session-factory seam

- **Discovery.** Entry-point group `vllm_riva_frontend.session_factories`, owned and documented
  here. `init_state` calls each factory constructor with `(engine_client, engine_client.model_config)`
  unchanged; a constructor returns `None` when it does not serve the model. Exactly one factory must
  accept, unless the configuration names one. A constructor that raises fails startup; that raise is
  the frontend's only engine-capability check.
- **Protocol** (as published by the model plugin's session design; its `open` signature is owed
  there, see Constraints): the factory exposes `locales`, `default_locale` (possibly `None`),
  optionally `supports_endpointing`, `supports_word_time_offsets` and
  `supports_punctuation_cleanup`, `open(*, locale, endpointing=None, word_time_offsets=False,
  punctuation_cleanup=False)` (the frontend passes an option only when its flag is true),
  `drain(deadline) -> list` of retained task faults (absolute `time.monotonic()` deadline) and
  `teardown_all() -> set` of tasks; a lease exposes `feed` (returns segment reports), `update_locale`
  (returns `None`), `flush` (returns the terminal segment report), `finish`, `abort`, `release` and
  synchronous `teardown`. A factory that declares `supports_transcribe_file` also offers
  `transcribe_file(samples, *, locale, ...)`, which takes `open`'s options and returns a file's
  per-utterance finals (files leaf, The session path). A factory that declares
  `supports_long_files` offers `transcribe_file(samples, *, locale)` for audio of any length (files
  leaf, Long files).
- **Cadence.** The cadence (the duration of audio the model processes per step) belongs to the
  model plugin, which runs every session and every complete file at the lookahead the server was
  started with, as a deployed Riva pipeline fixes its own. The frontend neither names nor reads a
  cadence: no Riva or Realtime request field selects one, so the frontend has none to pass on.
  Clients send audio in messages of any duration, within the ingress limits; the model plugin's
  session layer accumulates it into model chunks, and message boundaries do not change the
  cadence.
- **Locale.** A stream's locale is the client's, validated against `locales`; when the client
  names none, `default_locale`; when that is `None`, the client must name one.
- **Error contract.** Seam exceptions carry `session_error` (`refused` or `failed`) and `reason`;
  the error catalog maps each reason on its own (for example `locale` is the client's bad input,
  `capacity` and `active_limit` are load, `expired` is an idle stream the engine ended), never all
  refusals to capacity.

### Lifecycle

- **Owners.** The frontend owns one registry of transport owner tasks (one per gRPC stream,
  WebSocket session or file request); the factory owns every engine-facing task of its sessions.
  No detached tasks: a cancelled call settles before abort and release run.
- **Bounded ingress.** A finite ingress cap admits a connection's owner before any configuration or
  audio is read; reads and waits are bounded in time; a client disconnect releases what it held.
  This cap bounds frontend memory and work; the file gate (below) separately bounds files in
  inference.
- **Bounds.** Every lease call runs under a finite frontend bound (configuration, first audio, idle,
  finalization, cleanup). Core sets no deadline for an admitted stream, so these bounds are the only
  deadlines on a stream and `init_state` compares none of them with an engine stream deadline. The
  engine still ends a stream when core pauses it in abort mode, shuts down or an operator aborts the
  request, at any time, including while client-idle timing is suspended during a lease call; when
  that end finds the lease open with no unit outstanding, no `flush` in progress and no cancellation
  requested, the lease fails `expired`, reported as an idle timeout. During `drain`, every bound on
  graceful work is capped by the remaining time to one absolute deadline, never enlarged; the one
  exception is a stream cleanup that begins during graceful drain, which takes that remaining time
  in place of the frontend's own cleanup bound (session leaf). Cleanup calls that begin after the
  deadline (an owner's `abort` and `release`) run under the frontend's own cleanup bound instead,
  and a cleanup already running keeps the deadline it began with; when that bound expires, the owner
  cancels the outstanding call and hands the session to the factory's cleanup through a cancelled
  `release`. The settlement then awaits the factory's cleanup with `factory.drain(math.inf)`, so
  each handed-over generation task completes its cancellation, including the engine client's abort
  of its request, and only then closes the factory with `teardown_all()` and awaits every task it
  returns.
- **`drain(state, timeout)`.** Health `NOT_SERVING`; close admission; let owners finish until a
  settle point, or until none remains, whichever comes first; then each remaining stream's owner
  finalizes it (the client gets its final after release) or, if that cannot finish, cleans it up as
  the session design prescribes (abort an open lease, never a flushed one, then release), all
  within the deadline; once no owner remains and gRPC has sent every owner's answer, end the long-lived RPCs
  that own nothing (health `Watch`, reflection) and stop the gRPC server once with the remaining
  grace (a stop begun while an answer is still being sent can lose it; when the deadline comes
  first, the settlement follows at once and stops the server without grace instead; a call whose request message has not yet arrived is
  invisible to the plugin and can hold the stop to the deadline, never past it); then `factory.drain(...)`, logging the
  faults it returns. The settle point is a target for graceful work that leaves core time to shut
  the engine down; core's engine allocation, the rest of `--shutdown-timeout` after
  `--endpoint-plugin-drain-timeout`, is nominal, since a late settlement consumes it, and
  settlement (below) takes precedence over that target.
- **Settlement.** RFC 2 requires a plugin to settle or abort, and await, all work it owns before
  `drain` returns, raises or is cancelled, and `stop` to settle any background work. So when the
  deadline passes, or `drain` fails or is cancelled, the frontend settles in one order: owner
  settlement (cancelling each remaining owner's task, which aborts an open lease and releases it);
  an await of every owner, every cleanup continuation and every unsettled send, with the registry of
  unsettled sends closed first, so a refusal send that fails its bound afterwards is cancelled and
  awaited by its own handler; the end of the fault collector (which calls the factory);
  `factory.drain(math.inf)`, which awaits every handed-over factory cleanup task and, through it,
  the end of its generation task, and returns the faults the factory retains, even for a task whose
  session is gone; `teardown_all()` and an await of every task it returns, all of which have then
  ended; one more `factory.drain(now)`; and fault reporting. The factory is the sole reporter of its
  tasks' faults, each exactly once through `drain`; the frontend originates only a fault for a task
  `teardown_all` finds still running, which it cancels as a last resort. A generation task is
  cancelled by `abort` or a cancelled `open` and receives no cancellation after its cancellation
  handler has begun, so the engine client's abort of its request is never interrupted. No frontend
  or factory task can then submit engine work while core shuts the engine down. The deadline bounds
  the graceful work; the settlement after it is cooperative and has no fixed time limit. Core waits
  for a drain to end without a limit of its own, so only the orchestrator's kill grace bounds a hang
  there.
- **Startup rollback.** Core calls `stop` only for a plugin whose `start` completed. When
  `init_state` or `start` fails after the factory or a task exists, the frontend cancels and awaits
  the tasks it started, then settles the factory in the same order (`factory.drain(math.inf)`, then
  `teardown_all()` and an await of what it returns) before re-raising.
- **`stop(state)`.** Terminal: mark torn down and run the same settlement as `drain`, because core
  does not guarantee a stopped engine when `stop` runs; because only the factory reports task
  faults, nothing a `drain` settlement reported is reported again. It starts no engine work of its
  own beyond its owners' `abort` and `release`, and has no fixed time limit of its own. Core bounds
  all `stop` hooks together with `--endpoint-plugin-stop-timeout` (5 s by default, counted from the
  end of the drains and engine shutdown); at that limit core cancels the running `stop` and stops
  waiting for it. At a zero drain budget (core's default `--shutdown-timeout` of 0, or
  `--endpoint-plugin-drain-timeout` 0), core stops the engine before `stop`, so `stop` runs the
  whole settlement on a stopped engine and completes only if `abort`, `release` and the engine
  abort of each cancelled generation task end there; it can need up to `session_cleanup_timeout` plus the factory settlement. A
  deployment with that budget sets `--endpoint-plugin-stop-timeout` above `session_cleanup_timeout`;
  otherwise core cancels `stop` at its limit and owner cleanup may be cut short. A test in the model
  plugin repository's conformance suite, on the RFC 1 + RFC 2 build with a real engine client (its
  GPU lane), establishes that those calls end on a stopped engine; the frontend's RFC 2-only CPU
  lane covers the same order with a fake factory.
- **Faults.** A frontend task collects the factory's retained faults while serving (calling the
  factory's `drain` with an immediate deadline, serialized with the shutdown `drain`), and a
  listener monitor watches the gRPC server. The factory retains exactly the faults no caller can
  still see: a generation task's exception that no `open` or lease call surfaced (for example, the
  task ended after its session was handed over to a cleanup task, or failed while an uncancelled
  `abort` awaited it), for a generation task's end that does not establish that the engine retired the stream, the
  task's unreceived exception or otherwise an error stating that the stream's abort may not have
  been sent, and an exception of a
  cleanup task itself. After such an end the factory also refuses every later `open` with
  `retirement_failed`. A task cancelled as a last resort at shutdown is reported by the frontend
  alone. A refusal or failure surfaced to its caller is not itself retained. When the end behind a
  surfaced failure leaves retirement unestablished and the task left no unreceived exception other
  than a `CancelledError`, the factory retains the separate error that the stream's abort may not
  have been sent, and the collector escalates it to shutdown like any retained fault; `engine_dead`
  remains a direct escalation trigger. An `engine_dead` failure from any call, a collected fault, or
  an unexpected listener exit withdraws readiness and calls `state.request_shutdown()` (an orderly
  restart, not a latch). The same task reads whether core's engine is dead; when it is, the frontend
  refuses new work and ends the calls that still wait for the engine with `service_unavailable`.
  `drain` and `stop` signal the collector to end (it is never cancelled, so a
  call in progress is not lost), and `stop` cancels and awaits the listener monitor. `ready` reads
  attributes only, including `state.draining`, so it reports not ready from the moment core begins
  draining.

### Complete files

- **One gate.** A counting gate of `max_concurrent_files` covers `Recognize` and the frontend's HTTP
  route. It caps the frontend's files in flight; it does not reserve capacity for streams (a
  finished file's slot is held until it retires), and files sent to core's own route are outside it
  and outside the capacity check below. `init_state` fails unless the cap is below both the
  state-slot count and the engine's active-request limit; when that capacity is below 2 and no cap
  is configured, files are disabled with a warning instead (`Recognize` answers `UNIMPLEMENTED`, no
  `offline` listing, and the frontend's route refuses with 501).
- **Guard.** The frontend's route and `Recognize` refuse beam search, completion limits and the
  other fields of the files leaf before taking a gate permit. The model's own refusal of beam search
  and completion limits depends on a pending core change, and the frontend's guard does not depend
  on it.
- **Path.** Once the session factory is known, `init_state` chooses one complete-file path for
  both entries and logs it: the factory's `transcribe_file` when the factory declares
  `supports_transcribe_file` (the session path: each file is one input-driven stream on its own
  state slot, counted against the active-request limit like a stream), else core's transcription
  service (core's path). Files are served only where core serves transcription (Capability, below),
  on either path.
- **HTTP route.** The frontend's route is `POST /plugins/riva/v1/audio/transcriptions`, beside
  core's `POST /v1/audio/transcriptions`, which it leaves unchanged. After the
  ingress cap admits it, it reads the request body into memory up to a configured bound (larger
  bodies get 413), parses the multipart form in memory with the frontend's bounded parser,
  applies core's upload limit (`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`) to the file part as
  core's route would, refuses `use_beam_search` and completion limits with 400, and takes a gate
  permit. On core's path it calls core's transcription service with the audio bytes and a
  request built with an in-memory upload, returns core's response or event stream as core's route
  does, keeps core's server-load accounting, and on client disconnect cancels the core request and
  releases the permit. On the session path it decodes the upload in memory with core's audio
  decoder, within `unary_max_decoded_duration_seconds`, calls `transcribe_file`, and builds
  core's response shapes from the finals. The permit is held until the response body has been
  sent.
  A file above core's upload or duration limit goes to a factory that declares
  `supports_long_files`, and to nothing else: the route writes it to disk, decodes it there in a
  child process and hands `transcribe_file` a read-only map of the samples (files leaf, Long
  files). `Recognize` and core's route keep core's limits.
  `init_state` checks that the body bound covers core's upload limit. Core's serving class and
  decoder are internal, and RFC 2 documents the serving class as not yet a stable contract; the
  frontend pins what it uses with tests.
- **`Recognize`.** On core's path, converts the request's audio to an in-memory 16 kHz mono 16-bit
  WAV and calls the same service through the same gate; on the session path, hands the decoded
  samples to `transcribe_file` through the same gate and answers one result per utterance.
- **Locale.** On core's path: for `Recognize`, the client's locale is validated against the
  factory's `locales` and sent exactly as `vllm_xargs={"locale": ...}`; `language` carries the
  locale's language only when it is in the model's `supported_languages`, else `None` (also for
  `auto`). Languages core does not know remain reachable this way. The HTTP route keeps core's
  contract: it forwards the client's `language` unchanged, for the model to map, and accepts a
  client `vllm_xargs` whose only key is `locale`. On the session path the frontend resolves the
  locale itself and passes it to `transcribe_file` as `locale`: `Recognize` validates the client's
  locale as above; the route takes `vllm_xargs.locale`, else a `language` that names the default
  locale's language or exactly one served locale's language, else the default, and refuses a
  `language` that is not the locale's language. Defaults follow the factory's `default_locale`,
  on every surface and in the realtime bootstrap response; when it is `None`, the client must
  name a locale.
- **Capability.** `Recognize` and the HTTP route need the model's `transcription` task, on either
  path. Core attaches its transcription route only for such a model, so `attach_router` adds the
  frontend's file route only when core's `POST /v1/audio/transcriptions` is present (the frontend
  serves no translation route); without the task, `Recognize` answers `UNIMPLEMENTED`. Every model entry and response names the model vLLM serves
  (`--served-model-name`). `GetRivaSpeechRecognitionConfig` lists the model once per served locale with
  `type=online` when live streams are served and, when complete files are served, again per locale with `type=offline`; each
  entry names its `language_code` and the encodings and rates it accepts. Unsupported request
  features are refused explicitly, never ignored.

## Constraints

- **Engine.** vLLM with RFC 1 (persistent state), the input-driven streams and `token_values` the
  model plugin needs (as on its release core, `pdtgct/vllm` at `fab1cba836`), and RFC 2
  (endpoint plugin lifecycle: start and stop in vllm#65546, readiness and drain in its follow-up).
  A core with stream deadlines (the stream admission of vllm#67375) is outside the support
  boundary. The frontend needs nothing from RFC 1 beyond what the model plugin's session factory
  provides, so its CPU tests run against an RFC 2 build without RFC 1 (ING-EP-072); only GPU tests
  need RFC 1. Serving the model needs all of them. Besides the plugin API, the frontend uses core's transcription service and
  authentication middleware, which are not stable contracts; it pins both with tests. The
  model plugin's factory checks the engine client and model it serves on (a callable `generate`,
  `persistent_state` true, and the model's `token_value_names`), and core admits each stream
  through `generate`.
- **Model-plugin counterpart of the factory obligations.** The session factory's obligations
  (session leaf) include retaining the faults no caller can see, reporting each exactly once
  through `drain`, and owning each session through its generation task until that task ends, with
  no retirement wait apart from it. The model plugin's session specification states them, and the
  seam conformance suite's run against its real factory is the acceptance gate.
- **Model-plugin counterpart for `open`.** The frontend requires three things of the model
  plugin: a factory `open` that takes the locale and no cadence, and only the options its
  `supports_*` flags declare; the checkpoint's default lookahead
  when no `num_lookahead_tokens` override is given; and one lookahead for every session and for
  core's file path for the server's lifetime. The model plugin specifies and verifies the last
  before ING-FILE-056 is accepted. A model plugin that requires `num_lookahead_tokens` fails
  startup under the reference command; a factory whose `open` requires another argument raises on
  every `open`, so the server starts and each stream ends with `internal`.
- **Plugins.** `VLLM_PLUGINS=riva_frontend,nemotron_asr_streaming` for the reference model plugin,
  and `riva_frontend,parakeet_unified` for the Parakeet Unified plugin (core loads no endpoint plugin
  when the variable is unset), one API server process (the frontend's `init_state` refuses to
  start when the server runs more than one API server process, since every process would bind the
  gRPC port; a count core leaves unset in single-process mode is one), with the model plugin's
  serve flags (float32, its config format, tokenizer mode, `--max-num-seqs`, `--max-model-len`
  and optional lookahead overrides; no runner or scheduling flag, with
  `--enforce-eager --no-async-scheduling` as its reference configuration). The model plugin
  refuses experimental native burst (`experimental_native_burst`) at startup.
- **Model contract the frontend relies on.** Tasks exactly `transcription` and `realtime`; complete
  files advance at most one chunk per engine step on their own state slot; the model refuses at
  startup a generation-config token limit or foreign EOS; historically, on core's path, it applied no
  input-length limit of its own. The frontend bounds a file's duration on either path (on the session path by
  `unary_max_decoded_duration_seconds` on both entries; on core's path by core's decode-duration
  limit on the route and `unary_max_decoded_duration_seconds` on `Recognize`) and computes no
  token budget; the serving model plugin's documentation sizes `--max-model-len` on either path.
  On the session path a file is one stream: on the reference model plugin's release core
  `--max-model-len` bounds no stream, so the duration cap is a file's only length bound. On core's
  path an ordinary request (a file core does not serve as an input-driven stream) that reaches
  `--max-model-len` ends with a `length` finish (Completeness; vehicle leaf, Deployment). The frontend's guard covers the per-request limits only. On core's path a
  file's host buffer is freed when the engine reports the request finished, for any reason.
- **Completeness.** A stream's transcript is final only after a normal close. On the session path
  a complete file ends as a stream does: the frontend answers the finals the call returns,
  and projects a refusal or failure the call raises as a stream's. On core's path, for an ordinary
  request, core's serving returns text for an `error` or `abort` ending, and for a `length` ending
  at the server's `--max-model-len`; an independent core fix will make those failures, and until
  it lands that limitation stands for ordinary requests. For a file that core serves as one
  input-driven stream (a model whose persistent state runs input-driven), core raises on an
  `error` finish instead of returning text.
- **Only a long file's audio touches the filesystem.** The frontend holds the audio of streams, of
  `Recognize` and of ordinary files in memory only, within configured bounds. A file above core's
  limits is written to a configured directory on a disk when long files are on: in files without a
  name, readable by the server's user only, inside a disk budget, and gone when its request ends.
  `long_files: false` restores the rule without exception. Core's own file route is core's and
  spools large uploads as core does.
- **Public sources.** The Riva and NIM surfaces are defined from public protocol, client and
  documentation sources and our own measurements.

## Intent ownership

This repository owns the frontend's normative intent. Requirements carried over from the earlier
vLLM-Omni frontend keep their `ING-*` IDs when their normative content is unchanged apart from
vocabulary; a changed requirement gets a new ID. The Omni vehicle requirements are replaced by a
new facet for the core vehicle (`ING-EP`); the Speech NIM HTTP requirements are retired with that
module. Every spec ID cited in this repository resolves here or in the model plugin's repository.

## Key design decisions

| Decision | Choice | Alternatives considered and why not |
| --- | --- | --- |
| Integration vehicle | RFC 2 endpoint plugin | vLLM-Omni application plugin: the target is vLLM core; a fork-only seam has no upstream path |
| HTTP and WebSocket paths | Namespaced under `/plugins/riva/v1/`, as vLLM's security guide recommends for endpoint plugins; core's routes untouched | A dispatcher middleware claiming `/v1/realtime?intent=transcription` and an override of core's `POST /v1/audio/transcriptions`: the frontend would change core's own surfaces, and core's routes would depend on which plugins are loaded |
| `--api-key` on the namespace | A path-scoped middleware from `attach_router` that takes core's configured tokens and calls core's token check; off only with no key configured and no core authentication installed, on only with a configured key and exactly one readable registration, and startup fails otherwise | Rely on core: its check covers only `/v1`, `/v2`, `/inference` and `/cohere`, so the namespace would be unauthenticated; a copy of the token check: two implementations of a security check; a FastAPI dependency on each route: covers only routes that declare it, not unknown paths under the prefix, and needs separate WebSocket handling; a change to core's prefixes: outside RFC 1 and RFC 2 |
| Shutdown settlement | Graceful work within the deadline, then abort and await every owned task before `drain` ends, awaiting the factory's cleanup before closing it so no generation task is cancelled while it awaits the engine client's abort; `stop` settles in the same order | Return at the deadline with work still cancelling; a fixed wait in `stop`: RFC 2 requires owned work to be settled so that it cannot submit engine requests after the hook returns. Closing the factory with `teardown_all()` before its cleanup has ended: it cancels a generation task again while that task awaits the engine client's abort, and can interrupt the abort |
| Complete-file HTTP route | A namespaced route with in-memory parsing, gate and guard, running the chosen complete-file path (the factory's `transcribe_file`, or core's service) | Middleware that buffers and replays the body to core's route: core's form parser spools large uploads to disk and the body is parsed twice; no guard: the model's own refusal depends on a pending core change, and without it beam search and completion limits break the model's single-slot file path |
| Stream cadence | Owned by the model plugin; `open` takes no cadence, and the reported model name stays `--served-model-name` | A cadence fixed in the frontend: startup fails on a deployment that serves another; the frontend reading the factory's default to pass it back to `open`: the frontend would carry a value it never uses; a cadence per request in `custom_configuration`: Riva documents no lookahead key, and stock clients send none; a model name per cadence: the reported name would differ from `--served-model-name` |
| `Recognize` | The factory's `transcribe_file` when the factory declares it, else core's transcription service, through the file gate | A stream the frontend opens at a long cadence: the frontend would choose a cadence, which the model plugin owns; the factory's `transcribe_file` or core's file path exists for this |
| Session seam | Entry-point discovery, structural protocol, error attributes read with `getattr` | Importing the model plugin: couples two packages that release separately |
| Fault escalation | `request_shutdown()` on `engine_dead` or a collected retained fault | A failure latch: a state that outlives its cause |
| NIM HTTP module | Its response handling is removed and the complete-file path serves complete files in core's response shapes; its bounded in-memory multipart parser and limits are kept for the file route | Keep the whole module beside core's route: two implementations of one capability |

## Success metrics

1. CPU: lifecycle, seam conformance (the suite of the `vllm-riva-frontend-dev` distribution,
   run against the frontend's fake factory in the frontend's CPU lane, and against the model
   plugin's real factory in the model plugin repository's run, which is the seam's acceptance
   gate), error mapping, `--api-key` coverage of the namespace and the authentication startup
   check, core's routes left unchanged, refusal of a non-transcription WebSocket query, refusal of
   more than one API server process, readiness on core's `/ready` and admission refused while
   `state.draining`, file gate and guard, startup rollback, and settlement of owned work on every
   `drain` and `stop` path (completion, error, cancellation, zero timeout).
2. A40: `nvidia-riva/python-clients` streaming, complete-file and model-listing scripts unmodified;
   the Riva Realtime WebSocket client with `--server host:port/plugins/riva` (with API-key
   authentication disabled, neither `--api-key` nor `VLLM_API_KEY` set, since the stock client
   sends no token); the frontend's
   `POST /plugins/riva/v1/audio/transcriptions`; complete-file
   transcripts equal to the transcript of a factory session on the same server under
   matched conditions (the same decoded samples,
   with `Recognize`'s PCM16 requantization applied to the stream side too; the same locale,
   precision and endpointing; the same server fixes the cadence).
3. Mixed load: Riva streams' p95 final latency with one complete file in flight, submitted through
   `Recognize` or the frontend's file route and with no traffic on core's routes, within 10 % of
   the same run without it.

## References

- RFC 2 endpoint plugins: `docs/design/endpoint_plugins.md` and `vllm/plugins/endpoint_plugins/` on
  `pdtgct/vllm` branches `endpoint-plugin-lifecycle` (vllm#65546) and
  `endpoint-plugin-readiness-drain-review-20261111` (readiness and drain).
- vLLM's endpoint-plugin security guidance: `docs/usage/security.md` (namespaced plugin routes;
  the prefixes `--api-key` covers).
- RFC 1 persistent state with input-driven streams (the model plugin's release core):
  `pdtgct/vllm` at `fab1cba836`, where
  `vllm/v1/engine/async_llm.py` admits a persistent-state stream and raises
  `StreamAdmissionError` (`vllm/v1/engine/exceptions.py`) for a refused admission. A core with
  stream deadlines (the stream admission of vllm-project/vllm#67375) is outside the support
  boundary.
- Reference model plugin, which "the model plugin" names in this document:
  `pdtgct/vllm-nemotron-asr-streaming-plugin` (`docs/high-level-design.md`, `docs/intent/session/`,
  `docs/intent/transcription/`).
- Second model plugin: `pdtgct/vllm-parakeet-unified-plugin` (`docs/high-level-design.md`). Its session
  factory subclasses the reference plugin's and declares no endpointing. Its mode for complete files only
  has a second factory, which refuses live streams.
- Riva protocol and clients: `nvidia-riva/common`, `nvidia-riva/python-clients`.
