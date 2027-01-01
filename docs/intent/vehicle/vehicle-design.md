---
parent: high-level-design
prefix: ING
facets: [EP, VEH, ADM]
---

# Vehicle

## Context and Design Philosophy

The vehicle is the part of the frontend that vLLM core sees: one `EndpointPlugin`
(`RivaFrontendPlugin`) and the lifecycle methods core calls on it. It owns the package and its
declaration, its HTTP namespace and the authentication applied to it, the order of startup checks,
the registry of owner tasks, the ingress cap, the frontend's stream bounds, shutdown and its settlement, fault escalation, and the frontend's
configuration. Everything a surface does with a stream, a file or a
wire format belongs to another leaf; this leaf decides when those parts exist and when they stop.

Principles:

- **Fail at startup, name the option.** A server that cannot serve correctly does not start; the
  error names the option or check that failed, and a configuration error lists every failing
  option, not only the first.
- **Every task has an owner until it ends.** The frontend starts no task outside its registry,
  apart from the fault collector, the listener monitor, refusal sends and lifecycle helper tasks
  that the lifecycle invocation starting them (`init_state`, `start`, `drain`, `stop`) retains and
  awaits through cancellation before it exits. A refusal send runs as a
  task that its own request handler awaits inline under `response_send_timeout`, so the handler
  owns it; it enters the registry only when the handler abandons it (Owner registry, ING-EP-095).
  Engine-facing tasks belong to the model plugin's factory. `drain`, `stop` and a failed startup
  await every task they end before they return or raise.
- **Bounded everywhere.** Every read, wait and lease call has a finite bound, and during shutdown
  every wait of graceful work is capped by the time left to one deadline, never enlarged; the one
  exception is a stream cleanup that begins during graceful drain, which takes the time left in
  place of `session_cleanup_timeout` (session leaf, ING-LIFE-059). The settlement that follows
  graceful work is cooperative and has no fixed time limit.
- **Its own namespace.** Every HTTP and WebSocket route of the frontend is under
  `/plugins/riva/v1/`; core's routes are neither replaced, shadowed nor wrapped.
- **Recover, do not latch.** A fault withdraws readiness and asks core for an orderly restart; no
  state outlives its cause.
- **Core's lifecycle, not a parallel one.** The frontend implements the lifecycle methods core
  defines (`attach_router`, `init_state`, `start`, `ready`, `drain`, `stop`) and adds none.

## Package and declaration

The frontend is distributed as the package `vllm-riva-frontend` (import package
`vllm_riva_frontend`). Its one entry point is `riva_frontend` in the `vllm.endpoint_plugins` group,
resolving to a zero-argument factory that returns `RivaFrontendPlugin`. No Riva- or NIM-shaped
code, dependency or route is merged into vLLM.

The class declares:

| Attribute | Value | Reason |
| --- | --- | --- |
| `name` | `riva_frontend` | log name; `VLLM_PLUGINS` allowlists the entry-point name |
| `required_tasks` | `("realtime", "transcription")` | core loads the plugin when the model has either task: the streaming surfaces need `realtime`, complete files need `transcription`; the CPU-only render server has no engine and does not load the plugin |

The gRPC listener needs exactly one API server process, since every process would bind its port;
`init_state` enforces that (startup checks below).

Normal runtime dependencies are the Riva stubs (`nvidia-riva-client`, pinned), `grpcio` with its
health and reflection packages, `numpy`, `scipy` (the resampler) and `python-multipart` (the
file-route parser). The package has no resolver-owned dependency on vLLM, which the host environment
supplies, and none on the model plugin. It imports vLLM only inside the lifecycle methods, the
authentication middleware and the complete-file path (`Recognize` and the frontend's file route),
where the contract it uses is core's. It adds no vLLM version bound: the capability checks in
`init_state` decide whether a given build is usable (Decisions).

**Interpreter range.** The plugin is imported into vLLM's own interpreter, so it declares the
interpreter range vLLM declares (`requires-python` of the pinned core: `>=3.11,<3.15`) and stays
installable and importable across all of it. A narrower declaration is a defect even when every
current host runs one version. Every module compiles and imports on the lowest supported version,
using no syntax or name introduced later (a version-gated import or a declared compatibility
package is permitted; an unguarded one is not). That floor is proven by a gate that compiles and
imports every module on the lowest supported version, reports every offending module rather than
stopping at the first, and fails closed; a gate whose exit status a pipeline can mask, or that
reports one failure per module, does not count. The linter target version and the type checker's
language level name the lowest supported version, so a later-version-only construct fails review.
Versions in the range that no gate runs are recorded as declared-but-unverified, not reported as
supported. The record is the README's "Supported Python versions" section: a table with columns
`Python` and `Status` and one row per minor version of the declared range, in order, whose status
is `supported` when a CI workflow's `python-version` matrix executes that version and
`declared-but-unverified` otherwise.

## One process, one engine

When `riva_frontend` is loaded, one `vllm serve` API-server process serves, over exactly one engine
client and one session factory:

- core's `/v1/realtime` and, for a transcription model, `POST /v1/audio/transcriptions`, unchanged
  and outside the frontend's ingress cap, file gate and guard;
- the frontend's routes under `/plugins/riva/v1/` (the Realtime WebSocket route, the Realtime
  bootstrap, the file route and the operational routes) and its path-scoped authentication
  middleware, on the HTTP listener;
- the Riva servicer, on one separate gRPC listener.

The frontend creates no remote provider, provider-mode selector, internal WebSocket loopback,
second render or generation loop, dedicated batcher or second engine. Cross-session batching is
entirely the engine scheduler's.

The gRPC server is `grpc.aio.server()` with the servicer registered through the generated
`add_RivaSpeechRecognitionServicer_to_server`; no OS thread is committed per concurrent streaming
session for that session's duration. Every streaming adapter passes only its validated
locale to `SessionFactory.open` and carries no per-session override through a process-shared
object. Engine rendering and the streaming integration stay inside the model plugin's session; the
frontend renders no prompt and passes no transport-owned configuration to the engine. (The exact
locale the file path sends in `vllm_xargs` is request data the model defines, not transport-owned
configuration.)

## Lifecycle methods

Core calls the methods in this order; the frontend's work in each is fixed here.

| Method | Called | Frontend work |
| --- | --- | --- |
| `attach_router(app)` | `build_app`, after core's routers and before core's middleware | add the namespaced routes (the WebSocket route, the bootstrap, the operational routes, and the file route only when core's `POST /v1/audio/transcriptions` is present) and the path-scoped authentication middleware; fail on a path collision |
| `init_state(engine_client, state, args)` | `init_app_state`, engine running, after core's middleware is registered | the startup checks below, including the API-server-process and authentication checks, then build the owner registry, ingress cap, file gate, servicer and error catalog |
| `start(state)` | lifespan startup | bind and start the gRPC server, start the fault collector and listener monitor, then open admission; roll back on failure or cancellation |
| `ready(state)` | core's `/ready` and the operational readiness route | attribute reads only, including `state.draining` |
| `drain(state, timeout)` | graceful shutdown, after core sets `state.draining`, concurrently with other plugins | the graceful sequence below, then settlement |
| `stop(state)` | after HTTP stops, for a plugin whose `start` completed | terminal; awaits every task it cancels |

Core sets `state.draining` before it calls any `drain` hook and calls none when no shutdown budget
remains. Admission and `ready` therefore read `state.draining` as well as the plugin's own state,
so new owners are refused from the moment core sets it, with or without a `drain` call.

### `attach_router`

Every route the frontend adds is under `/plugins/riva/v1/`, the plugin-owned prefix that vLLM's
security guide recommends for endpoint plugins:

| Route | Leaf |
| --- | --- |
| WebSocket `/plugins/riva/v1/realtime` | streaming |
| `POST /plugins/riva/v1/realtime/transcription_sessions` (Realtime bootstrap) | streaming |
| `GET /plugins/riva/v1/health/ready`, `health/live`, `version`, `metadata` | operations |
| `POST /plugins/riva/v1/audio/transcriptions`, only when core's `POST /v1/audio/transcriptions` is registered | files |

All are new routes. The frontend replaces, shadows and wraps none of core's routes and does not
touch core's `/v1/realtime`, `POST /v1/audio/transcriptions` or `POST /v1/audio/translations`.

**Route checks.** The vehicle owns three checks that keep the frontend's routes and core's apart;
the operations leaf owns the route set they apply to.

- *Collision, in `attach_router`.* Before adding a route, the frontend checks `app.routes` for an
  existing route that would serve the same request: an HTTP route with the same path and method, a
  WebSocket route with the same path, or a mount whose path is a prefix of the frontend's path. It
  raises on a match, which stops startup, rather than rely on registration order. Core replaces a
  same-path, same-method operation silently, and an earlier WebSocket route or mount wins over a
  later route, so registration order would otherwise decide which handler serves.
- *Override, in `init_state`.* The check in `attach_router` cannot see routes added after it, and
  core attaches plugins in entry-point discovery order (`VLLM_PLUGINS` filters membership only), so
  step 7 of the startup checks verifies the final table.
- *Core's table unchanged, in CPU tests.* With the plugin loaded, core's route table is core's table
  without the plugin plus exactly the frontend's routes: every core route keeps its path, methods,
  endpoint and relative order, and every added route is under `/plugins/riva/v1/`. The same tests
  verify that the frontend's route set collides with no route of core's table.

**Core's startup listing.** Before it serves, core's launcher logs every route: an HTTP route by
path and methods, any other route by path and its endpoint's `__name__`. The Realtime WebSocket
route's endpoint is an ASGI app object rather than a function, so it carries a `__name__` of its
own, and a CPU test runs core's listing over the app with the plugin attached.

**Path-scoped authentication.** Core's authentication middleware checks `--api-key` only on its own
prefixes (`/v1`, `/v2`, `/inference`, `/cohere`), so it does not cover the namespace. `attach_router`
therefore adds one pure-ASGI middleware with `app.add_middleware`. `build_app` runs plugin hooks
before it registers core's middleware, and Starlette puts later middleware outermost, so this
middleware runs inside core's middleware (core's WebSocket metrics, authentication and CORS
middleware wrap it). For each scope it:

- passes a scope through unchanged when its type is neither `http` nor `websocket`, when its method
  is `OPTIONS` (core's exemption), or when its path, after removing `root_path` as core does, does
  not start with `/plugins/riva/` (so `/plugins/riva`, `/plugins/rivax` and every core path are
  untouched; the frontend has no route outside `/plugins/riva/v1/`);
- passes it through when authentication is off (the authentication check in `init_state`, below);
- otherwise checks the request's headers with core's own token check: the `verify_token` method of
  an instance of core's `AuthenticationMiddleware` that `init_state` builds with the tokens it
  resolves (below). An HTTP request that fails the check gets the response core's middleware sends,
  401 with `{"error": "Unauthorized"}`. A request that passes goes on to routing, so an unknown path
  under the namespace is authenticated before routing answers it (the errors leaf lists the
  responses).

**WebSocket refusal.** A WebSocket handshake that fails the check is refused before accept; that is
the normative behaviour. When the scope's `extensions` include the ASGI WebSocket denial-response
extension (`websocket.http.response`), the refusal carries core's 401 status and body, which is
how core's own middleware answers an unauthenticated handshake on `/v1/realtime`. When the
extension is absent, the middleware sends `websocket.close` before accept, which the ASGI server
answers with HTTP 403 and no body. Either way the connection is never accepted, so the refusal
fails closed whatever the server's capabilities.

The middleware is part of the HTTP surface only; the gRPC listener is outside `--api-key`. Until
`init_state` has resolved the tokens the middleware fails closed under the namespace. An HTTP
request gets 503 with the body `{"error": "Service Unavailable"}`. A WebSocket handshake is refused
before accept, by the rule of the WebSocket refusal above: a 503 response with the same body through
the denial-response extension when the scope offers it, otherwise `websocket.close` before accept
(HTTP 403). Core serves no request before `init_state` completes, so this state is not reachable in
a completed startup. The class, its `tokens` argument and `verify_token` are core internals outside
RFC 2's supported surface; tests pin them against core (the token check, the `tokens` keyword of the
middleware's registration, and the 401 body).

### `init_state`: startup checks

`init_state` validates in this order and raises one error naming every failed option within a step:

1. **Configuration** from `engine_client.vllm_config.additional_config["riva_frontend"]` (the
   configuration section below).
2. **Served identity**: `state.openai_serving_models.model_name()` is called once; its non-empty
   string result is the plugin lifetime's immutable served-model identity. The serving-model
   registry is the only identity authority: the frontend does not read the engine's `ModelConfig`,
   `state.args` or a serve-argument namespace, and does not parse CLI aliases. A missing registry,
   a missing or non-callable accessor, a raised lookup, or a non-string or empty result fails
   startup before the listener starts or any lease opens. Because the registry returns the first
   base-model name, the Riva gRPC and Realtime WebSocket surfaces expose only that primary
   identity: the canonical checkpoint identifier (when different) and every secondary alias are not
   additional selectors there. The file route's `model` field is validated by core against every
   served name, as core's own route does.
3. **Capacity**: data parallel size must be 1 (the model requires parallel sizes of 1, and slot
   count and active limit are read per engine), otherwise startup fails. The state-slot count and
   the active-request limit are then read (below).
4. **Complete-file service**: if `state.openai_serving_transcription` is present, the file gate and
   file-owner sub-cap are sized against the capacity of step 3, the multipart body bound is checked
   against core's upload limit, and `unary_max_decoded_duration_seconds` is checked against core's
   decode-duration limit (files leaf). If it is absent, complete files are not served: `Recognize`
   answers `UNIMPLEMENTED` and the frontend has no file route (core attached none, so
   `attach_router` added none). If `min(slots, active limit)` is below 2 and
   `max_concurrent_files` is not configured, complete files are disabled with a startup warning:
   one files-enabled flag becomes false, `Recognize` answers `UNIMPLEMENTED`, no `offline` entry is
   listed, and the frontend's route (already registered by `attach_router`) refuses with
   `unsupported_capability`, HTTP 501. An explicitly configured `max_concurrent_files` that fails
   the sizing check fails startup.
5. **API server processes**: `args.api_server_count` must count one process. Core leaves it `None`
   when it runs the single API server in this process, and `None` (or an absent attribute) counts as
   one; 1 is one; any larger value fails startup, naming the option, because every process would
   bind the gRPC port.
6. **Authentication**: two signals decide whether the namespace is authenticated and with which
   tokens. *Key configured* applies core's own selection rule (`register.py`): the candidate list
   is `args.api_key` when that list is non-empty, and otherwise the single value of
   `VLLM_API_KEY`; empty strings are then discarded, and a key is configured when the result is
   non-empty. Selection precedes filtering, so `--api-key ""` with a non-empty `VLLM_API_KEY`
   configures no key, as in core. *Registration* is found in the registered middleware list of the
   `app` kept from `attach_router` (core registers its middleware after `attach_router` and before
   `init_state`): the entries whose class is core's `AuthenticationMiddleware`. A registration is
   readable when it has a `tokens` keyword whose value is a non-empty list of non-empty strings.

   | Key configured | Core's `AuthenticationMiddleware` registrations | Result |
   | --- | --- | --- |
   | no | none | authentication off: the middleware passes every request through, as core does without a key |
   | yes | exactly one, readable | authentication on, verifying with that registration's tokens |
   | yes | none | startup fails |
   | no | one or more | startup fails |
   | either | more than one, or one that is not readable | startup fails |

   Each failure names the signals it compared. The resolved tokens are never logged.
7. **Build** (everything except the factory): registry, ingress cap, file sub-cap, gate, error
   catalog, and the verifier the authentication middleware calls. Then the override check (Route
   checks): the `app` kept from `attach_router` is searched, and `init_state` fails startup unless,
   in core's final table (after every plugin attached), the first route that matches each path the
   frontend added (and its method, for an HTTP route) is the frontend's own.
8. **Session factory, last**: discovery and the single-accept rule
   (session leaf), then the servicer, which needs the factory. The vehicle owns every factory a
   constructor returned: a factory that discovery discards (not the named one, or one of several
   accepting) is settled when it is discarded, the selected one in `drain`, `stop` or a
   rolled-back `start`, and any failure after a factory has been constructed settles every factory
   constructed so far (Factory settlement) before the error propagates, so a failed `init_state`
   leaves no engine-facing task.

**A server without the `realtime` task.** `init_state` reads the server's tasks from
`engine_client.get_supported_tasks()` after the configuration step. Without `realtime`, one
streams-enabled flag is false: `StreamingRecognize` and the Realtime WebSocket refuse with
`unsupported_capability` as their first step (streaming leaf), no `online` entry is listed, and the
rest of the plugin, its health and its readiness are as on any server. On such a server the session
factory is discovered second, right after the configuration, and settled if a later step fails.

If every constructor declines the model there, and `session_factory` names none, the frontend turns
itself off. It logs one warning with the entry-point names, removes its routes from the app, starts
no listener, and its other lifecycle methods do nothing; `ready` is true, so core's `/ready` does not
wait for it. The server then starts as it does when the frontend is not loaded, which is what
happened to such a model (Whisper, for example) before the plugin declared the `transcription` task.
Discovery comes before the other checks so that a setting that only the frontend refuses, such as
several API server processes, cannot stop a server the frontend has no part in. An invalid `riva_frontend`
configuration, a constructor that raises and a named factory that declines still fail startup: each
is a statement about this frontend, not about the model.

`init_state` binds no listener and starts no task that outlives it (a lifecycle helper task it
starts to settle factories after a failure is awaited, through cancellation, before it raises),
and the factory constructor starts no task or
session (the model plugin's constructor only records configuration and creates empty tables). A
factory that exists when `init_state` returns is therefore inert until the first `open`. Core
provides no hook between a completed `init_state` and `start` (it calls `stop` only for a plugin
whose `start` completed), and this invariant is what makes a startup failure in that interval,
for instance another plugin's `init_state` raising, leave nothing of this plugin's running.

If `--shutdown-timeout` is 0, or `--endpoint-plugin-drain-timeout` is 0, `init_state` logs a warning
that names the setting, says that no `drain` will run and that shutdown is `stop` alone. It reads
`--shutdown-timeout` from `engine_client.vllm_config` and `--endpoint-plugin-drain-timeout` from
`state.args`, where core's launcher reads them; an unset drain timeout means half of
`--shutdown-timeout`, which is 0 only when `--shutdown-timeout` is. The warning names the setting
because the two causes have different remedies. With a zero drain budget core stops the engine
before it calls `stop` (`stop(state)`), so `stop`'s settlement ends only when the lease calls and
the engine abort of each cancelled generation task end on a stopped engine. Core waits for `stop` no
longer than `--endpoint-plugin-stop-timeout`, then cancels it and stops waiting (Deployment).

#### The frontend's stream bounds

Core sets no deadline for an admitted stream. A stream that is never fed or parked idle stays
admitted, and counts against core's active limit, until its owner flushes or aborts it (session
leaf, Engine idle abort). The frontend's bounds are therefore the only deadlines on a stream, and
they end every idle stream:

| Frontend bound | Starts at | Default |
| --- | --- | --- |
| `first_audio_timeout` | successful `open` | 10 s |
| `session_idle_timeout` | successful `open`, reset by accepted audio | 45 s |
| `session_finalization_timeout` | accepted finalization | 30 s |
| `lease_call_timeout` | a `feed` or `update_locale` call starts | 45 s |

The engine still ends a stream on its own when core pauses the engine in abort mode, when core
shuts down, or when an operator aborts the request. When such an end arrives while the lease is
open, with no unit outstanding, no `flush` in progress and no cancellation requested by the
session, the model plugin reports it as the lease failure `expired` (`SESS-EXP-001`), and the
surface projects it as an idle timeout. These ends have no deadline and can come at any time,
including while client-idle timing is suspended during a lease call, so the frontend orders none
of its bounds against them.

`init_state` compares none of the four stream time bounds with an engine stream deadline and reads
no engine stream setting, so a `stream_admission_timeouts` field or a `stream_admission` key in
`--additional-config` changes no startup result. Its other checks against core settings stay: the
decode-duration and upload-size checks of the complete-file service (files leaf, `ING-FILE-046`),
capacity, the API server process count and authentication.

#### Capacity

The state-slot count is the engine's page count minus the reserved null page:
`vllm_config.cache_config.num_gpu_blocks - 1`, which core updates in the API server process after
the engine reports its cache configuration. The active-request limit is
`vllm_config.scheduler_config.max_num_active_seqs`, or `max_num_seqs` when that is unset. The file
gate size must be below both (files leaf). If either value is not yet available (the page count is
`None` or 0), startup fails: a server whose capacity is unknown cannot size a gate.

## Owners, ingress cap and bounded ingress

**Owner registry.** The plugin holds one registry of transport owner tasks: one per gRPC stream
(`StreamingRecognize`), one per Riva Realtime WebSocket session, one per `Recognize` call and one
per file-route request. A handler registers its owner task before it reads its first message or
request body and keeps it registered until its last cleanup step: for a stream, `SessionLease.release`
(or the factory's handover of a cancelled `open`); for a file request, the release of its file-gate
permit after its children have settled. The registry holds one record per owner. A file
request's cleanup runs as a cleanup continuation registered with its record: when the route or RPC
answers before settlement, the continuation keeps the record, with its permit, file-owner slot and
load count, until it finishes. `drain`'s settlement and `stop` cancel the owner and await the
continuation through that cancellation: the continuation still completes its abort retries, the
final abort, its children's settlement and the release of its accounting (files leaf), so
cancellation never cuts it short.

Admission refusals and query refusals register no owner. Each refusal send (an admission refusal's
response or status, a WebSocket query refusal's close before the handshake is accepted and, once
`init_state` has completed, the file route's refusal while files are disabled) is awaited inline by
its own request handler under `response_send_timeout` (session leaf, Sends). An engine-capacity
refusal is not among them: it is sent by the owner of the stream that `open` refused, under that
owner's record. Nor are the authentication middleware's responses: the middleware awaits them
inline in its ASGI invocation, starts no task and uses no registry, because it can run before
`init_state` has built one. If a refusal send is still unsettled one turn of the event loop after
its bound passed, or its handler is cancelled while the send is outstanding, the handler cancels
it and starts no further refusal frame; while the registry is open the send moves to the registry
as a send without an owner, from that moment of abandonment: it takes no
ingress-cap count, and the settlement and `stop` await it like an owner's send. Core keeps serving
HTTP while plugins drain (it stops the HTTP server only after `drain` and the engine shutdown), so
refusals can arrive during settlement; settlement therefore closes the registry to sends without
an owner before its final wait on unsettled sends (Settlement, step 3). A refusal send that passes
its bound after that is cancelled and awaited by its own handler, so no send becomes plugin work
that the final wait does not see. Two properties make this hold. The close of the registry, a
handler's check of whether the registry is open and the registration of its abandoned send run on
the event loop with no suspension between the check and the registration, so a send is either
registered before the close or handled by its own handler after it. A handler awaiting its
cancelled send after the close keeps awaiting it if the handler is itself cancelled, and re-raises
that cancellation only once the send has ended, so the send is never abandoned.

The frontend starts no task outside the registry, apart from four exceptions. Two are long-lived
supervision tasks that `start` creates: the fault collector, which settlement ends before the
factory settlement in `drain` and in `stop`, and the listener monitor, which `drain` leaves running
and `stop` ends and awaits. The third is a refusal send, which its own request handler awaits
inline and owns until abandonment moves it into the registry (above). The fourth is a lifecycle
helper task: work a lifecycle invocation (`init_state`, `start`, `drain`, `stop`) runs as its own
task so that a cancellation of the invocation cannot interrupt it (the settlement, a factory
settlement, a rolled-back `start`), and a `factory.drain(D)` call that `drain` stops waiting for at
`D`. The invocation retains each such task and awaits it through cancellation before it exits, so
none outlives it; a late `factory.drain(D)` outcome is propagated only after the settlement
completes (ING-EP-076). The model plugin's factory
owns every engine-facing task of its sessions.

**Ingress cap.** One finite positive cap (`load_shed_max_sessions`) counts active owners across
`StreamingRecognize`, `Recognize`, the Realtime WebSocket route and the frontend's file route
together. It excludes core's `/v1/realtime` and `POST /v1/audio/transcriptions`,
`GetRivaSpeechRecognitionConfig`, the bootstrap POST, the operational routes, a WebSocket connection
refused for its query (streaming leaf), and every request the authentication middleware refuses.
Before a handler reads its first message or body (for `Recognize`, whose request is already in
memory under the framework cap, at servicer entry before any decode), parses multipart or calls
`open`, it atomically checks that the plugin is serving (`state.draining` unset, admission open, not
torn down) and then that the count is below the cap, and registers its owner when both hold. A
recorded fault also closes admission (Faults and escalation). A plugin that is not serving answers
`service_unavailable`, even while the cap is full; a full cap answers retryable `busy` with
`authority: load_shed`. Below the cap the counter claims no residency, reserves no engine capacity
and queues nothing, and sessions already open continue unchanged. This cap bounds frontend memory and work; the
file gate (files leaf) separately bounds files in inference, and the engine's admission (below)
bounds streams.

**File sub-cap.** File owners (gate waiters, body readers and executing files, for `Recognize` and
the route) also count against their own sub-cap `max_file_owners`, which sits inside the ingress cap
and must be below it. A file request arriving at a full sub-cap answers `busy`
(`authority: load_shed`) while streams keep the remaining headroom (`load_shed_max_sessions -
max_file_owners` at least), so a file backlog never refuses a stream with `busy`.

**Memory bound.** Frontend audio memory is bounded per owner and in total.

- A file owner holds at most 128 MiB (files leaf, Memory per owner: the parsed part, the upload
  object, core's joined bytes for the route; the encoded request, decoded samples and WAV for
  `Recognize`) at the default configuration; the bound is derived from configuration (files leaf).
  The default file total is `max_file_owners` times that: 3 to 6 owners, because the derived gate
  is between 1 and 4, reaching 4 only when the smaller of slots and active limit is at least 16;
  at most 768 MiB.
- A stream owner holds one received message plus a decode slice. Decoding is incremental: the audio
  frontend decodes a message in slices whose decoded output is at most `pre_submit_max_samples`
  samples, so the decoded form never exceeds the pre-submit bound (about 1 MB with resampler
  temporaries). The received message is bounded by `grpc_receive_max_bytes` (32 MiB) or, for the
  Realtime WebSocket, the message text and its base64-decoded bytes (16 MiB plus 12 MiB at
  `ws_receive_max_bytes`). A stream owner is therefore at most about 32 MiB.
- The stream total is bounded by the ingress cap's stream capacity times that bound. Stream
  headroom is not a maximum: with no file owners the cap admits all 64 streams, so the stream-only
  worst case (every stream sending a maximal message at once) is about 2 GiB at the defaults;
  typical messages are kilobytes, and operators who need a smaller worst case lower the receive
  caps. The file figure excludes core's own decode memory and assumes the default caps; larger
  upload or duration limits raise it as the files leaf's formula gives.

The default `max_file_owners` is `max_concurrent_files + 2`, and the default `max_concurrent_files`
is capped at 4. While complete files are disabled or core's transcription service is absent, both
are 0: no file gate is built, and `Recognize` and the file route refuse without creating an owner.

**Engine refusals.** When `open` raises a `SessionRefused` with reason `capacity` or `active_limit`,
the surface consumes no audio and answers `busy` carrying `authority: provider`. Riva invents no
success acknowledgement and the Realtime configuration acknowledgement is not relabelled as
admission. The other seam reasons are mapped by the errors leaf.

**Bounded ingress.** Every read, wait and send of an admitted owner is finite: the first message
(`preconfiguration_timeout`), a file request's body read (`http_body_read_timeout`), a file-gate
wait (`file_gate_wait_timeout`) and each send (`response_send_timeout`, on every surface). A client
disconnect releases what the owner held: its multipart memory and, for a stream, its lease through
the session leaf's cleanup, and, once its children have settled (files leaf), its registry entry,
its ingress-cap count, its permit and its file-owner slot.

## Listener (`start`)

`start` builds one `grpc.aio.server()` with the Riva servicer, the standard gRPC health service and
server reflection registered, and sets health to `NOT_SERVING`. It binds the configured address (a
port of 0 is refused, because the bound port must be known) and starts the server; after the bind
the listener is locally reachable before `start` returns. Then `start` creates the fault collector
and the listener monitor, and opens admission as its last step; health becomes `SERVING` when
admission opens, so no owner is admitted before `start` completes. If `state.draining` is already
set at that step, `start` leaves health `NOT_SERVING`; admission refuses in any case, because it
reads the flag.

**Startup rollback.** Core calls `stop` only for a plugin whose `start` completed. If `start` fails
or is cancelled at any point, it rolls back what exists: it cancels the fault collector and the
listener monitor if it created them (so the rollback's listener exit is not reported as a fault),
closes the listener without grace if it was bound (`stop(0)`), awaits the tasks it cancelled, runs
the factory settlement (Settlement) and re-raises the failure or the cancellation. Admission opens
last, so no owner has run, no session exists and the factory holds no fault during a rollback;
cancelling the fault collector there loses nothing. A cancellation that arrives during the rollback
does not interrupt it; it is re-raised afterwards. Startup rollback after a later plugin fails is
core's `stop` call on this plugin, so `stop` is correct for a plugin that started.

`ready(state)` reads attributes only and is true while the listener is serving, the plugin is not
draining (neither `state.draining` nor the plugin's own drain flag is set) or torn down, and no
cleanup fault is recorded. Core's `/ready` aggregates it with engine health and `state.draining`
and is the process's readiness for orchestrators (a frontend that turned itself off answers true, so
that it holds nothing down); core's `/health` reports engine health only and
does not read it. The operational readiness route reports it alone (operations leaf).

## Shutdown

### `drain(state, timeout)`

`drain` computes the core deadline, `now + timeout`, and a target for graceful work,
`D = deadline - engine_reserve`, where `engine_reserve = max(5 s, 10% of timeout)`. The target is
meant to leave core time to shut the engine down, and settlement (below) takes precedence over the
target. Core reserves engine time of its own through `--endpoint-plugin-drain-timeout`, which gives
the drains a part of `--shutdown-timeout` (half by default) and leaves engine shutdown what remains
of `--shutdown-timeout` once the drains have settled, so `engine_reserve` is an additional margin
inside the drain budget. Every wait of
graceful work inside `drain`, including each lease call's bound and the factory wait, is at most the
time remaining to `D`: its own bound clipped to `D`, never enlarged. The one exception is a stream
cleanup that begins during graceful drain, which takes the time remaining to `D` in place of
`session_cleanup_timeout` (session leaf, ING-LIFE-059). The vehicle owns only the shutdown trigger,
`D` and the settlement; the session leaf's owner runs the legal, serialized finalization and cleanup
sequence for each stream. The clipping to `D` ends when the settlement begins, even while the
`drain` coroutine still runs; once `D` has passed, the settlement has begun or the graceful steps
are skipped, every send bound counts as passed for the rest of the call, and a cleanup bound already
running keeps the value it had when its cleanup began.

1. Set health to `NOT_SERVING` and close admission: new owners are refused (`state.draining` is
   already set by core).
2. Let owners finish normally until the settle point, `S = D - min(5 s, (D - t0) / 4)`, computed
   once from the instant `t0` at which `drain` computed `D`, or until no owner remains, whichever
   comes first. Clients that finish their audio get their finals. While an owner remains, health
   checkers and load balancers observe `NOT_SERVING` on a listener that still serves. Once the last
   owner (stream or file, with its cleanup continuation) has ended, or when none is open as `drain`
   begins, nothing is left to finish, so `drain` goes on to step 3 at once and ends without waiting
   for the settle point; the graceful work then takes as long as the open work needs, never more
   than `D`. The settlement that follows it (below) has no time limit.
3. At the settle point, or as soon as no owner remains, raise the shutdown trigger with `D` for
   every remaining stream owner. An owner whose lease is open and that has selected neither a
   client finalization nor an abnormal cause selects provisional shutdown mode when it observes the
   trigger; an owner already finalizing for its client or already cleaning up keeps that path, as
   the session leaf's shutdown finalization states. An owner in shutdown mode wakes if it is
   blocked in a transport receive by cancelling that receive (never a lease call), settles any
   outstanding call under that call's own deadline with the wait clipped to `D`, feeds the audio
   frontend's drained tail, calls `flush`, `finish` and `release`, delivers the final only after
   `release`, and ends the stream: gRPC `OK` after the final, WebSocket close 1001. An owner whose
   sequence fails or does not finish by `D` aborts as the session leaf states (an open or broken
   lease takes `abort` then `release`; a lease already flushed takes `release` only) and ends the
   stream with gRPC `UNAVAILABLE` (`service_unavailable`) or WebSocket close 1012. File requests
   still running at the settle point are cancelled (errors leaf: `service_unavailable`, 503 before
   headers, stream termination after) and take their cancellation path; the wait for their
   settlement is bounded by `min(session_cleanup_timeout, time to D)`, and children still unsettled
   stay under their cleanup continuation, with its permit and accounting, which the settlement
   awaits.
4. Wait until no owner remains and gRPC has sent every owner's answer, then stop the gRPC server once,
   gracefully, with the time remaining to `D` as the grace period. When `D` comes first, there is
   no graceful stop and step 5 is skipped: the settlement aborts the owners and stops the server
   without grace. The order matters
   because a stop begun while an answer is still being sent can lose the rest of it. In a graceful
   stop, gRPC announces the end of each connection, sends a ping, and closes the connection once
   the client has acknowledged the ping and no RPC is open. When no RPC is open as the stop
   begins, the ping follows every answer, so its acknowledgement shows that the client has received
   them. When an answer is still being sent, the acknowledgement can arrive first; gRPC then closes
   the connection as soon as it has handed the answer to the kernel. If client frames are unread
   at that moment, the kernel resets the connection and drops what the client has not received.
   An owner's record leaves the registry when its handler ends, before gRPC has sent the handler's
   response, so the registry also holds each RPC of the Riva service from its start until gRPC
   reports its end, and the plugin waits for the RPCs open when no owner remained. It does not wait
   for a later one, which is never an owner's: clients that keep calling a draining server would
   otherwise hold the stop to `D`. While the plugin waits, the listener still serves: health answers
   `NOT_SERVING` and new owners are refused. A health `Watch` and a server reflection stream own
   nothing but stay open for as long as their client keeps them, and would hold the stop to `D`;
   so the plugin ends each of them with `UNAVAILABLE` just before the stop, and ends one that
   arrives afterwards at once. The plugin never ends an owner's RPC before `D`. One kind of RPC escapes these
   rules. gRPC reads the request message of an RPC whose request is one message (`Recognize`,
   `GetRivaSpeechRecognitionConfig`, health `Check` and `Watch`) before it invokes the plugin's
   handler, so a client that has opened such an RPC but not yet sent its request holds a call the
   plugin cannot see: it is no owner, and the plugin cannot end it. Such a call may hold the stop to
   the end of its grace, never past `D`. The plugin does not intercept request reception to close
   this gap; the grace bounds it. An admitted `StreamingRecognize` call is not affected: gRPC
   invokes its handler before the first request message, and the handler registers its owner before
   its first read. A call whose handler abandoned a send its client did not take in time ends
   without a status; gRPC keeps it open, so it may hold the stop in the same way.

   gRPC's stop is not safe to cancel: once its grace has expired it awaits the future that every
   other stop awaits, and a cancellation there would cancel that future and fail the settlement's
   stop. The plugin therefore never cancels it. When `drain` is cancelled during the graceful stop,
   the settlement's stop without grace ends it.
5. End the fault collector: signal it to stop and await its end (a collection call in progress
   finishes, and its faults are recorded). Then call `factory.drain(D)`, wait on its cleanup tasks
   until `D`, and log the faults it returns.

When `timeout` is not larger than `engine_reserve`, `drain` skips steps 2 to 5 and goes straight to
the settlement, which aborts every owner (each takes its abnormal path with the same flushed-lease
rule).

### Settlement

RFC 2 requires a plugin to settle or abort, and await, all work it owns before `drain` returns,
raises or is cancelled. `drain` therefore settles on every exit: after step 5, when `D` or core's
deadline passes, when a step raises, and when `drain` is cancelled (core cancels it at its
deadline). Settlement runs these steps in order:

1. **Owner settlement.** It aborts every owner still registered by cancelling its task. A stream
   owner takes the session leaf's abnormal path with the shutdown abort row, unless it already
   selected a cause: an open or failed lease takes `abort` then `release`, a flushed lease `release`
   only. These cleanup calls run under the frontend's own cleanup bound, `session_cleanup_timeout`,
   not under the time to `D`, which has usually passed; a cleanup already running when the
   settlement begins keeps the bound fixed when it began. When that bound expires, the owner takes
   the same hand-over as before the deadline (session leaf, Cleanup order): it cancels an
   outstanding `release`, or cancels an outstanding `abort`, awaits that call's settlement, then
   begins `release`. The owner runs `release` as a task, lets it reach its first suspension, never
   cancels it before its first step, and awaits the cancelled call before the owner or its
   continuation counts as ended; the factory does not suspend in `release` before its hand-over
   coverage is in place (session leaf, Factory obligation 6). A cancelled `release` leaves the
   session with one tracked cleanup task of the factory (`SESS-REL-003`, `SESS-OWN-003`), registered
   when the cancellation is delivered inside the call; awaiting the cancelled call is what places
   that task in the factory before the factory settlement below. An owner whose `open` is pending
   cancels it, which hands a started session to one factory cleanup task (`SESS-OPEN-006`). If the
   cancelled `open`'s generation task never started, the factory drops the session and starts no
   cleanup task: that task never runs its body, makes no engine call and ends at the next step of
   the event loop, so it is untracked and harmless. A file owner takes its cancellation path, and
   its cleanup continuation runs the abort retries and the final abort (files leaf).
2. It stops the gRPC server without grace if it is still serving.
3. It closes the registry to sends without an owner (Owner registry), then awaits every owner
   task, every cleanup continuation (stream and file) with the children it holds, and every
   unsettled send in the registry, with or without an owner, until each has ended. A refusal send
   that passes its bound after the registry closed is cancelled and awaited by its own handler,
   so the registry gains no entry after this wait begins.
4. It ends the fault collector as graceful step 5 does, if it is still running.
5. It runs the factory settlement (below).

The order is fixed: owners settle before the factory closes, because a closed factory refuses
every lease call other than `teardown` (`SESS-OWN-006`), so an owner still cleaning up would lose
its `abort` and `release`; and the factory closes last, after every task it owns has ended, so the
settlement ends every engine-facing task without cancelling any of them while it awaits the engine
client's abort.

**Cancellation ownership.** A session's generation task is cancelled by the party that ends the
session: `abort` (`SESS-ABORT-001`), a cancelled pending `open` (`SESS-OPEN-006`) or the lease's
failure (`SESS-LEASE-008`), at most once. The factory's `open`, `abort`, `release` and its own
cleanup tasks deliver no cancellation to a generation task whose cancellation handler has begun
(session leaf, Factory obligation 5); `teardown_all` and the lease's `teardown()` cancel
unconditionally by contract and are excepted. The system-level property, which the settlement order
provides, is that a generation task receives no cancellation after its cancellation handler has
begun, that is, none while it awaits the engine client's abort of its request: a cancelled
`generate()` task awaits that abort, and a cancellation delivered then would interrupt it and could
leave the request un-aborted in the engine. The factory requests a generation task's cancellation
at most once, whether `abort`, a cancelled `open` or a lease failure asks for it (session leaf,
Factory obligation 5). The vehicle cancels no factory
task in any settlement (`drain`, `stop` or a rollback), except in the last-resort case of factory
settlement step 3. The factory's own tasks never cancel a generation task: a cleanup task awaits the
end of its session's generation task, and `release` awaits that end itself (session leaf, Factory
obligation 9).

**Factory settlement.** `drain`'s settlement, `stop`, a rolled-back `start` and a failed
`init_state` end the factory the same way, after the owners, continuations and unsettled sends
have ended and the fault collector has ended:

1. Call `factory.drain(math.inf)`. It awaits every factory cleanup task without cancelling it
   (`SESS-OWN-004`; the infinite deadline is Factory obligation 1 of the session leaf): the cleanup
   tasks of sessions handed over by a cancelled `release` or a cancelled `open`. A session whose
   `release` returned has no task left, because `release` returns only once its generation task has
   ended (Factory obligation 9). Each cleanup task ends only after its session's
   generation task has ended (Factory obligation 2), so every generation task the owners handed
   over finishes its cancellation, including the engine client's abort. The owners have ended, and
   each awaited its cancelled `release` before it counted as ended, so every hand-over has
   registered its cleanup task and no lease call can register a further one during the wait.
2. Call `factory.teardown_all()`. It marks the factory closed, cancels every task the factory owns
   and returns them (`SESS-OWN-005`): the generation task of every session still in the factory's
   table and every factory cleanup task. By step 1 every returned task has already ended, so its
   cancellation has no effect. Once closed, the factory refuses `open` and every lease call other
   than `teardown` (`SESS-OWN-006`) and starts no task (Factory obligation 7).
3. Await every returned task until each has ended. The wait does not stop at a task that ends with
   an exception, so no remaining task is skipped. A returned task that was not done when
   `teardown_all` returned violates the invariant of step 1 (for example, a session whose owner
   failed before handing it over): `teardown_all` cancelled it as a last resort, the wait awaits
   it, and the settlement records a last-resort fault keyed by that task object, the task the
   vehicle saw cancelled.
4. Call `factory.drain(now)` once more. It collects the faults of tasks that ended during steps 2
   and 3.
5. Report faults: the faults `factory.drain` returned in steps 1 and 4, as returned, and the
   last-resort faults of step 3. The factory is the sole reporter of its tasks' faults and returns
   each exactly once (Factory obligations 3 and 4): a cleanup task leaves the factory's
   table when it ends and drops its session, so only the factory still knows of its faults and of
   its generation task's. The vehicle therefore reads no exception from the tasks `teardown_all`
   returns, and the only faults it originates are last-resort cancellations. A later factory
   settlement on the same factory reports nothing twice by construction: `drain` has cleared what
   it returned, and a task that has already ended is never found still running again. In `drain`
   and `stop` the faults are logged and not escalated, because shutdown is already under way; in a
   failed startup they are logged and the startup error propagates.

These steps rely on the factory obligations the session leaf lists (Factory obligations 1 to 11),
which the frontend imposes on every factory and checks in its seam conformance suite. The model
plugin's session specification already states that `drain` awaits cleanup tasks and returns the
recorded cleanup faults once (`SESS-OWN-004`), that `teardown_all` closes the factory and cancels
and returns every task it owns (`SESS-OWN-005`), that a closed factory refuses `open` and lease
calls (`SESS-OWN-006`), that a cancelled `release` hands the session to the factory's cleanup
(`SESS-REL-003`), and that `release` awaits the end of the generation task, also after a cancelled
`abort` (`SESS-REL-001`, `SESS-ABORT-002`); the suite tests these as well, including that
`teardown_all` returns the generation task of a session whose `abort` was cancelled. The suite's run
against the model plugin's real factory is the acceptance gate (Open Questions, Dependencies).

This order settles the case where an owner's `abort` outlives its cleanup bound. The cancelled
`abort` leaves the lease `aborted` with its generation task cancelled and possibly still running
(the engine client awaiting its own abort). The owner's `release` hand-over gives the session to a
factory cleanup task, which waits for that generation task; step 1
awaits the cleanup task, and the generation task completes its abort before `teardown_all` runs.

The awaits have no fixed time limit; they are cooperative, as core's own shutdown is. Core waits
for a drain to end without a limit of its own, so only the orchestrator's kill grace bounds a hang
in a drain's settlement. A further cancellation of `drain` during settlement does
not interrupt it: settlement continues, and `drain` re-raises the cancellation after it completes,
however many cancellations arrive. When a step raised and `drain` was also cancelled, the
cancellation is re-raised; otherwise the step's exception is, after settlement. When settlement
ends, no frontend task and no factory task remains that can submit engine work while core shuts the
engine down.

**Zero budget.** If core's remaining budget is zero, core sets `state.draining` and calls no
`drain`; zero is core's default `--shutdown-timeout`. Admission and `ready`, and therefore core's
`/ready`, observe the flag at once (Lifecycle methods). gRPC health stays `SERVING` until `stop`
stops the listener, because only `drain` sets `NOT_SERVING`; a gRPC health checker sees the
listener close rather than a `NOT_SERVING` status, and every new owner is refused meanwhile. `stop`
settles everything that remains.

### `stop(state)`

`stop` is terminal, and core calls it only for a plugin whose `start` completed (including when a
later plugin's startup fails). Core does not guarantee that the engine has stopped when `stop`
runs: its contract says the engine may already be stopped, and core shuts the engine down in its
shutdown task, which runs only after a shutdown request. When the server exits without a
completed shutdown task, core cancels that task before stopping plugins, so `stop` can find live
owners on a live engine. `stop` therefore settles in `drain`'s order:

1. Mark the plugin torn down: admission refuses and `ready` is false.
2. Run the settlement (Settlement, steps 1 to 5) without a graceful phase: abort every owner by
   cancelling its task, stop the gRPC server without grace, await every owner, cleanup
   continuation and unsettled send (every send bound counts as passed once the plugin is torn
   down), end the fault collector, and run the factory settlement, which reports only what the
   factory's `drain` returns and any task it finds still running, so nothing a `drain` settlement
   reported is reported again.
3. Cancel and await the listener monitor.

A cancellation of `stop` does not interrupt these steps; it is re-raised afterwards. After a
completed `drain` settlement, `stop` finds no owner and no running factory task, and its factory
settlement ends at once (session leaf, Factory obligation 8).

With a zero shutdown budget (core's default `--shutdown-timeout`), core calls no `drain` and stops
the engine before it calls `stop`, so `stop` settles on a stopped engine the owners `drain` never
saw. Their `abort` and `release` end under `session_cleanup_timeout` like any other cleanup call,
but the factory settlement has no bound: it ends only when every generation task's engine abort ends
on the stopped engine. The design therefore requires that the model plugin's `abort` and `release`
and the abort of a cancelled `generate()` task end on an engine that core has stopped, and a
required test establishes it against the real factory on a stopped engine. That test runs in the
model plugin repository's conformance suite on the RFC 1 + RFC 2 build with a real engine client
(its GPU lane); the frontend's RFC 2-only CPU lane covers the same settlement order with the fake
factory. Core bounds all `stop` hooks together with `--endpoint-plugin-stop-timeout` (5 s by
default, counted from the end of the drains and engine shutdown): at that limit it cancels the
running `stop` and abandons it. `stop` runs its steps to the end through a cancellation, so the
abandoned settlement continues until the process exits, and owner cleanup still in progress then may
be cut short. On a stopped engine `stop` can need up to `session_cleanup_timeout` for its owners'
cleanup plus the factory settlement, so a deployment with a zero drain budget sets
`--endpoint-plugin-stop-timeout` above `session_cleanup_timeout` (Deployment). The same limit
applies on a live engine to a `generate()` task or engine-client call that never ends after its
cancellation.

`stop` starts no engine work of its own: the lease calls of its owners are the cleanup the
session leaf prescribes, and a cancelled `generate()` task completes the engine client's abort of
its request before the factory closes. `stop` awaits every task with no fixed time limit, as RFC 2
asks of `stop`.

## Faults and escalation

Two supervision tasks run while the plugin serves.

- **Fault collector.** It calls `factory.drain(now)` (an immediate deadline) every second and
  records the retained faults the factory returns. The call is serialized with the shutdown
  `drain`'s own call so that two callers never take the same faults. The factory retains exactly the
  faults of work no caller can still see (session leaf, Factory obligation 3): a generation task's
  exception, other than `CancelledError`, that no `open` or lease call surfaced to its caller, for
  example because the task ended after its session was handed over to a cleanup task or because its
  cancellation handler raised while an uncancelled `abort` awaited it; for a generation task whose end does not establish
  retirement, its unreceived exception or otherwise an error stating that the stream's abort may
  not have been sent; and an exception of a cleanup task itself. After an end that does not establish
  retirement the factory also refuses every later `open` with `retirement_failed` (Factory
  obligation 11), which a stream owner answers as it answers `engine_paused`; the retained fault is
  what ends the service. A refusal or failure surfaced to its caller is not itself retained: a
  capacity refusal reaches the owner with `session_error` `"refused"`, and a generation failure as a
  lease `reason` or with `session_error` `"failed"`. When the end behind a surfaced failure leaves
  retirement unestablished and the task left no unreceived exception other than a `CancelledError`,
  the factory retains the separate error that the stream's abort may not have been sent, and the
  collector escalates it to shutdown like any retained fault; `engine_dead` remains a direct
  escalation trigger. A cleanup task that `teardown_all` cancels as a last resort is reported only
  by the vehicle, as a last-resort cancellation fault (Settlement, step 3), never through `drain`.
  The factory returns retained faults only through `drain`, so without the collector a fault during
  normal service would stay invisible until shutdown. `drain` and `stop` end it by a signal
  (graceful step 5 or the settlement) and await its end; it is never cancelled there, so a call in
  progress is not lost. A rolled-back `start` cancels and awaits it, which loses nothing because no
  fault can exist before admission opens (Startup rollback).
- **Listener monitor.** It waits for the gRPC server's termination. An exit that is not caused by
  `drain` (including its settlement), `stop` or `start`'s own rollback is a fault. It runs until
  `stop` or a rolled-back `start` cancels and awaits it.

Escalation has exactly three triggers: any call that fails with reason `engine_dead`, a retained
fault returned by the collector during service (escalated as a cleanup fault), and an unexpected
listener exit. Ordinary refusals and request failures are never triggers: they are surfaced to the
owner that made the call and are not retained, and a test checks that an ordinary capacity refusal
and an ordinary generation failure produce no collected fault and no escalation. On any trigger the
plugin records the fault, which makes `ready` false, closes admission (new stream and file owners
and new file-gate waiters are refused; owners already admitted keep their cleanup and finalization
paths) and then calls `state.request_shutdown()` from the
event loop, which starts core's graceful shutdown; the frontend never sets `state.draining`
itself. The orchestrator restarts the process. A trigger
observed after shutdown has begun records the fault in the same way; core ignores the repeated
shutdown request. A cleanup bound that expires on one session is not a trigger: the owner stops
waiting, the session is handed to the factory's own cleanup, and any resulting retained fault
reaches the collector like any other (session leaf).

Engine death on core's file path is covered by core's own engine watchdog and error handling, not
by the frontend's escalation: core's watchdog starts core's own shutdown. A file on the session
path (files leaf) runs on the factory's file call, outside core's serving, so its engine death
escalates as a stream's does. The frontend's other triggers concern the stream path and its own listener.

When the engine dies, core raises `EngineDeadError` from the requests it has registered and from
every later call. It does not end a call that still waits for the engine's answer, such as the
admission of a stream or a file: the caller would wait for its own time limit. The plugin
therefore reads core's `engine_client.errored` whenever it decides whether to admit an owner, and
every second on a timer of its clock, which needs no task and does not wait for a collection in
progress:

1. The first time it is true, the plugin records a fault and closes admission for good, so new
   owners are refused at once, and so are the files that wait for a place in the file gate. It does
   not ask core to shut down: core's watchdog does, and an
   operator can have core keep the server alive.
2. A call that is still in flight one second later, or one second after it began, ends with
   `service_unavailable`. In that second core can deliver what the engine sent before it died, so a
   result that has arrived, or the events of a stream that core still holds, reach the client. The
   owner cancels the call, since no engine is left to abort at. The same bound covers the calls of a
   stream's cleanup, and the wait for a cancelled call that does not end.

Core stops its engine itself at the end of a shutdown, and `errored` is then true as well. After a
`drain` call the watch has ended. At a zero drain budget core calls no `drain`, so the plugin does
not read `errored` while core drains without it. Once `stop` has begun it reads it again, without
recording a fault: `stop` has to settle the owners, and a file's call that still waits for the
stopped engine ends only when it is cancelled.

Core learns of the death when the engine's process exits. While a failed engine process is still
shutting down, neither core nor the frontend can tell it from a busy one.

## Configuration

Options come from `--additional-config` under the key `riva_frontend`, a JSON object. Omission of
the key or of an option means its default. Validation is strict and runs in `init_state`:

- an unknown key fails, listing every unknown key;
- an explicit `null` fails, naming the option; no option accepts `null` to mean "no limit" or "use
  the default" (`grpc_keepalive_seconds`, `max_session_duration` and
  `long_file_max_duration_seconds` mean "off" by omission);
- every number is finite and positive, integers where the table says so;
- every failure names the plugin key `riva_frontend` and the offending option, and all failures are
  reported together;
- the relations in the table hold.

The options of long files can also be set with environment variables, so that a container's operator
can turn them off or move them without a new command line. The variable is
`RIVA_FRONTEND_` and the option in capitals. The option wins, with a warning when the two
differ. A value that does not parse, an empty one included, fails; so does a variable that begins
with `RIVA_FRONTEND_LONG_FILE` and names no option, because a misspelt switch would leave the disk
in use. Exempt are the names that Kubernetes generates for a service. No failure shows an environment
value.

The set is deliberately the set of options with an operator-visible effect; protocol constants
(timeouts of the model plugin, the resampler's window, the settle reserve) are not options.

| Option | Default | Meaning and relation |
| --- | --- | --- |
| `grpc_bind` | `0.0.0.0:50051` | `host:port`; port 1 to 65535 |
| `grpc_receive_max_bytes` | 33,619,968 | gRPC message cap; equals `unary_max_encoded_audio_bytes + grpc_config_envelope_max_bytes` |
| `grpc_config_envelope_max_bytes` | 65,536 | allowance for the non-audio part of a request |
| `grpc_keepalive_seconds` | off | keepalive ping interval, applied as the server option `grpc.keepalive_time_ms` (the value times 1000); omit to disable |
| `unary_max_encoded_audio_bytes` | 33,554,432 | encoded audio cap for `Recognize` |
| `unary_max_decoded_duration_seconds` | 600 | decoded duration cap for `Recognize`, and for the file route on the session path; at most core's decode-duration limit |
| `max_riff_header_bytes` | 1,048,576 | RIFF header scan bound; at most `unary_max_encoded_audio_bytes` |
| `load_shed_max_sessions` | 64 | ingress cap; above `max_file_owners` |
| `max_file_owners` | derived | file-owner sub-cap; default `max_concurrent_files + 2`, 0 while files are disabled or not served; at least `max_concurrent_files`, below `load_shed_max_sessions` |
| `max_concurrent_files` | derived | file-gate size; default `min(4, max(1, floor(min(slots, active limit) / 4)))`, 0 while files are disabled or not served; while files are enabled, below both slots and active limit; when unset and `min(slots, active limit) < 2`, complete files are disabled with a warning; when set and failing the check, startup fails |
| `file_gate_wait_timeout` | 30 s | bound on a gate wait |
| `pre_submit_max_samples` | 65,536 | samples handed to `feed` and not yet accepted, per stream |
| `preconfiguration_timeout` | 30 s | first message plus `open` |
| `first_audio_timeout` | 10 s | bound from `open` to the first accepted audio |
| `session_idle_timeout` | 45 s | bound on a stream with no accepted audio |
| `lease_call_timeout` | 45 s | bound on one `feed` or `update_locale` call |
| `session_finalization_timeout` | 30 s | bound from accepted finalization to the final result |
| `session_cleanup_timeout` | 30 s | abnormal-path `abort` and `release` bound outside drain and in the settlement after the drain deadline |
| `max_session_duration` | off | cap on a streaming session from `open`; no limit unless set |
| `ws_receive_max_bytes` | 16,777,216 | one received WebSocket message; at least `ws_event_envelope_max_bytes` |
| `ws_event_envelope_max_bytes` | 8,388,608 | one JSON event before decode |
| `realtime_precommit_max_samples` | 480,000 | 16 kHz samples a Realtime connection holds before its first `commit` (30 s) |
| `realtime_transcript_max_bytes` | 1,048,576 | UTF-8 bytes of a Realtime connection's cumulative transcript |
| `http_multipart_envelope_max_bytes` | 33,816,576 | whole file-route body; at least core's upload limit plus 262,144 bytes of framing |
| `http_content_type_max_bytes` | 4,096 | `Content-Type` value |
| `http_multipart_boundary_max_bytes` | 200 | boundary token |
| `http_multipart_max_parts` | 32 | parts per request |
| `http_multipart_max_header_bytes` | 8,192 | headers of one part |
| `http_text_field_max_bytes` | 4,096 | one text part |
| `http_body_read_timeout` | 120 s | total time to read the request body |
| `file_execution_timeout` | derived: `max(300 s, 2 * unary_max_decoded_duration_seconds)` | bound on core's execution of one file, `Recognize` and route |
| `response_send_timeout` | 60 s | bound on each send and close, on the route and both streaming surfaces (clipped to the RPC deadline and the drain deadline) |
| `long_files` | true | whether the file route takes files above core's limits, when the factory declares `supports_long_files` (files leaf, Long files); a boolean |
| `long_file_directory` | the system's temporary directory (`TMPDIR`) | where they are written; a named directory that is unsuitable fails startup |
| `long_file_disk_bytes` | 17,179,869,184 | disk budget of all long files: uploads and decoded samples |
| `long_file_min_free_bytes` | a tenth of the disk | free space every write leaves on the disk |
| `long_file_max_concurrent` | 8 | long files at once; each is also a file owner (`max_file_owners`) |
| `long_file_max_duration_seconds` | none | longest file |
| `long_file_upload_timeout` | 120 s | longest time from one block of the upload on disk to the next, after `http_body_read_timeout` |
| `long_file_decode_timeout` | 120 s | longest time without decoder progress |
| `session_factory` | unset | entry-point name that selects one factory when several accept |
| `resampler_identifier` | `scipy-poly-v1` | must equal the built-in identifier; a fixed fact |
| `deployment_image`, `pin`, `precision_policy` | `unspecified`, `unspecified`, `fp32-bringup-v1` | deployment-owned identifiers shown by the metadata route |

`plugin_shutdown_grace` is not an option: the shutdown budget is core's `--shutdown-timeout`.

Provenance values (`deployment_image`, `pin`, `precision_policy`, `resampler_identifier`) are
refused at startup if they carry leading or trailing whitespace or contain `://`, and
`deployment_image`, `precision_policy` and `resampler_identifier` are also refused when they are a
bare hexadecimal token of 8 to 64 characters. `pin` may be a git commit SHA, which is bare
hexadecimal by nature. What the rule excludes is a model-registry reference or a model-profile hash
presented as the deployment's identity; a commit identifier of the code being served is the
deployment's own fact. The two
deployment-owned values default to the literal `unspecified`, so a zero-configuration server never
advertises another deployment's image or pin.

## Deployment

The repository's deployment guide, `docs/deployment.md`, sets:

- `VLLM_PLUGINS=riva_frontend,nemotron_asr_streaming`: core loads no endpoint plugin when the
  variable is unset, and allowlists by entry-point name in every plugin group, so the model plugin
  must be named too;
- `--additional-config` carrying `riva_frontend` options;
- `--shutdown-timeout` and `--endpoint-plugin-drain-timeout` such that the drain budget `T` (the
  latter, or half of `--shutdown-timeout` when it is omitted) is at most `--shutdown-timeout` and
  its graceful-work target `T - engine_reserve(T)` is above the `session_finalization_timeout` the
  command passes (30 s by default), so that a finalization accepted as the drain begins ends under
  its own bound before `D`; the documented values are 60 s and 50 s, which put `D` 45 s after the drain begins
  and nominally leave engine shutdown 10 s. That allocation holds when the drains settle by their
  deadline: core cancels a drain still running at its deadline and then awaits its settlement with
  no limit, and engine shutdown gets `max(0, --shutdown-timeout - elapsed)`, so a settlement that
  ends at 55 s leaves it 5 s and one that ends after 60 s leaves it none;
- the model plugin's own serve flags (HLD Constraints). The reference deployment sets no
  lookahead, so the model plugin serves the default lookahead that the checkpoint's model
  configuration sets (3, or 320 ms, for the reference checkpoint), and the Riva streaming surfaces,
  complete files and core's own `/v1/realtime` all run at that cadence;
  an operator who sets `num_lookahead_tokens` in `--hf-overrides` moves all three together. This
  needs the model-plugin change the HLD records (Constraints): until it lands, a model plugin that
  requires `num_lookahead_tokens` fails startup under the reference command, and a factory whose
  `open` requires a cadence raises on every `open`, so the server starts and each stream ends with
  `internal`;
- `--max-model-len` as the serving model plugin's documentation sets it, on either complete-file
  path; the frontend computes no token budget for a file (it would need model-specific knowledge
  outside the structural seam). On the session path (a factory that declares
  `supports_transcribe_file`) both frontend file surfaces run each file as one stream through the
  factory's `transcribe_file` (files leaf, The session path), and bound its duration by
  `unary_max_decoded_duration_seconds` (600 s by default), which `init_state` keeps at or below
  core's decode-duration limit (`VLLM_MAX_AUDIO_DECODE_DURATION_S`); the guide states core's limit
  whenever it changes it. With the reference model plugin's factory, which declares
  `supports_transcribe_file`, on its release core `--max-model-len` bounds the length of no stream,
  so it bounds no file either and the duration cap is a file's only length bound; that plugin
  refuses a value below its floor (143 at v0.2.0rc2), and its README's command, which the guide
  follows, keeps 77,000. On core's path (a factory that does not declare
  `supports_transcribe_file`) the route admits a file up to core's decode-duration limit and
  `Recognize` up to `unary_max_decoded_duration_seconds`, and an ordinary request there (a file
  core does not serve as an input-driven stream) that reaches `--max-model-len` can end with a
  `length` finish that core returns as success (HLD Completeness). The per-lookahead counts the
  guide once required, a 600 s file at `1 + (C + 1) * Q + 1` tokens (76,918 at the reference
  `r = 3`, up to 82,513 at `r = 0`), sized core's transcription route under model plugin releases
  before v0.2.0rc1; the guide keeps them only as history.

One API-server process is required: `init_state` refuses to start when `--api-server-count` is
above 1 (startup checks). Data parallel size above 1 is refused at startup, because the model
requires parallel sizes of 1 and slot count and active limit are per engine.

The guide also sets:

- **Probes.** Orchestrators probe core's `/ready` for readiness. It needs no token, aggregates
  engine health, every plugin's `ready` and `state.draining`, and answers 503 from the moment core
  begins draining (operations leaf).
- **Realtime client.** The stock Riva Realtime client is run with `--server host:port/plugins/riva`,
  because it appends `/v1/...` to that argument (operations leaf).
- **Core's file route.** Core's `POST /v1/audio/transcriptions` is outside the frontend's ingress
  cap, file gate and guard, so it is not exposed to untrusted clients; they reach complete files
  through the frontend's route or `Recognize` (files leaf).
- **API key and the stock Realtime client.** Under `--api-key` the namespace requires a bearer
  token, and the stock Realtime client sends no `Authorization` header; a deployment that serves it
  puts an intermediary in front that adds the token to the bootstrap request and the WebSocket
  handshake.
- **Kill grace.** The orchestrator's grace period before it kills the process (for Kubernetes,
  `terminationGracePeriodSeconds`) is above the sum of `--shutdown-timeout` and
  `--endpoint-plugin-stop-timeout`, the length of the nominal shutdown: the drains and engine
  shutdown within `--shutdown-timeout`, then `stop` within its limit. A drain settlement that runs
  past its deadline first takes time from engine shutdown, and can lengthen the shutdown once it
  runs past the end of `--shutdown-timeout`, so a kill at the grace period can still cut the
  settlement, the engine's shutdown or `stop` short.
- **Stop limit at a zero drain budget.** With `--shutdown-timeout` 0 or
  `--endpoint-plugin-drain-timeout` 0, `stop` runs the whole settlement on a stopped engine and can
  need up to `session_cleanup_timeout` (30 s by default) plus the factory settlement. A deployment
  with that budget sets `--endpoint-plugin-stop-timeout` above `session_cleanup_timeout`; otherwise
  core cancels `stop` at that limit and owner cleanup may be cut short (`stop(state)`).
- **Python API server only.** The serve mode that runs core's Rust frontend
  (`vllm/entrypoints/cli/serve.py`) starts a Rust frontend process instead of Python API-server
  processes, so no endpoint plugin loads and `init_state`'s checks never run. The frontend does not
  support that mode.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
| --- | --- | --- | --- |
| Vehicle | RFC 2 endpoint plugin, one class | A fork-only application plugin; patches to core | The lifecycle (`start`, `drain`, `stop`, `request_shutdown`) is what a long-lived listener needs and has an upstream path; patching core would merge Riva-shaped code into vLLM |
| vLLM version gate in packaging | None; `init_state` checks capabilities (session factory constructor raising on a missing engine call, and the `realtime` and `transcription` tasks, which decide the surfaces it serves) | A lower bound on `vllm`; a version check at startup | No release carries RFC 1 and RFC 2 yet, so a bound would name a version that does not exist; a capability failure names the missing call, which is what the operator needs. A version gate is deferred until releases carry both |
| Stream time bounds against core | Compare none of the four stream time bounds with an engine stream deadline; read no engine stream setting; keep every other startup check against core settings | Read `scheduler_config.stream_admission_timeouts` with fixed defaults when absent; read it only when present | The target core has no stream deadlines and no such field. With fixed defaults, deadlines that no engine enforces would cap the frontend's bounds. Reading the field only when present adds a startup check whose only use is a core outside the support boundary (HLD Constraints). Deferred 6 states the trigger for a comparison |
| Transcription-only model with no factory | The frontend turns itself off with one warning; the server starts | Fail startup naming the entry points; serve complete files on core's service without a factory | The operator's server worked before the plugin declared the `transcription` task, and the frontend adds nothing it needs. Failing would turn an upgrade of the frontend into an outage of a server it does not serve. The surfaces need a factory's locales and defaults, so serving without one is a separate design |
| `stream_admission` in `--additional-config` | Ignore it, like any other key outside `riva_frontend` | Fail startup naming `--stream-admission-timeouts` | The key changes nothing in core or in the frontend; a refusal would name a flag the target core does not have |
| CPU test build | Every CPU test on RFC 2 without RFC 1 | Every CPU test on the RFC 1 + RFC 2 build | The frontend needs nothing from RFC 1 beyond what the factory provides, so an RFC 2-only build tests the plugin against the lifecycle it targets |
| Stream deadlines | The frontend's bounds are the only deadlines on a stream; `expired` is an engine end that has no deadline | Bounds checked below engine deadlines; engine deadlines as the only idle mechanism | Core ends no idle stream by time, so a stream with no frontend bound would hold a state slot until its owner ends it; a frontend timeout names its cause and releases its own resources |
| Slot count and active limit | `num_gpu_blocks - 1` and `max_num_active_seqs or max_num_seqs`, read from `vllm_config` in `init_state` | A new `EngineClient` method; probing the scheduler | These values are already in the configuration the plugin is handed after the engine reports its cache; a new protocol method would be a core change outside RFC 1 and RFC 2 |
| Derived `max_concurrent_files` default | A quarter of the smaller of slots and active limit, between 1 and 4; files disabled when capacity is below 2 and the cap is not configured | A fixed default | A fixed number would fail small deployments and over-admit files on large ones; the HLD's startup check is kept as the guard |
| Cleanup bound expiry | Hand the session to the factory's cleanup; not an escalation trigger | Escalate to `request_shutdown()` | The factory already owns a session whose owner is gone and retains a fault only for work no caller can still see (session leaf, Factory obligation 3); restarting the process because one release was slow turns a slow engine call into an outage |
| Escalation triggers | `engine_dead`, a retained fault collected during service, an unexpected listener exit | A failure latch; every error; every generation-task exception | A latch outlives its cause. Orderly restart is core's tool for a plugin that cannot continue. Capacity refusals and request failures are routine and already surfaced to their owner; escalating them would turn load into restarts |
| Fault collection | A task polling `factory.drain(now)` every second | A fault callback registered with the factory; collecting only at shutdown | The seam has no callback and adding one changes the model plugin's protocol; collecting only at shutdown leaves a dead engine unnoticed during service. The 1 s period is a constant, not an option |
| HTTP and WebSocket paths | Every route under `/plugins/riva/v1/`, as vLLM's security guide recommends for endpoint plugins; core's routes untouched | A dispatcher middleware claiming `/v1/realtime?intent=transcription`; an override of core's `POST /v1/audio/transcriptions` | The frontend would change core's own surfaces, and core's routes would behave differently depending on which plugins are loaded. The stock Realtime client reaches the namespace through its `--server` argument (operations leaf) |
| `--api-key` on the namespace | A path-scoped pure-ASGI middleware from `attach_router` that calls core's `verify_token` with core's configured tokens | Rely on core's middleware; a copy of the token check; a FastAPI dependency on each route; a change to core's guarded prefixes | Core's check covers only `/v1`, `/v2`, `/inference` and `/cohere`, so the namespace would be unauthenticated; a copy is a second implementation of a security check; a dependency covers only routes that declare it, not unknown paths under the prefix, and needs separate WebSocket handling; a prefix change is a core change outside RFC 1 and RFC 2 |
| `--api-key` scope | Every path under `/plugins/riva/` after `root_path`, as the HLD sets; `/plugins/riva` itself untouched | Also guard `/plugins/riva` without the trailing slash | The frontend has no route outside `/plugins/riva/v1/`, so that path reaches no frontend handler; guarding exactly the HLD's prefix keeps one scope across the documents |
| Token source | Read from core's installed `AuthenticationMiddleware` in `init_state`, used only when a key is configured by core's rule and exactly one readable registration exists; every disagreement fails startup | Recompute from `--api-key` and `VLLM_API_KEY`; read in `attach_router`; use installed tokens whenever readable | Core registers its middleware after the plugin hooks, so `attach_router` cannot see it; the installed tokens are what core enforces on its own prefixes, and recomputing them alone is a second copy of core's precedence rule. The configured-key signal is a cross-check in both directions: a key without readable middleware would leave the namespace open, and middleware without a key means a registration core did not make, whose tokens the frontend cannot trust |
| WebSocket authentication refusal | Refused before accept; core's 401 where the ASGI denial-response extension exists, otherwise a close before accept (HTTP 403) | 401 unconditionally; accept, then close with a code | A denial body needs the extension, which not every ASGI server offers; a close before accept fails closed on every server; accepting would expose the WebSocket to an unauthenticated client |
| One API server process | `init_state` refuses a count above 1, `None` counting as one | A declaration on the plugin class that core enforces; per-process gRPC ports | Core's endpoint-plugin protocol has no such declaration; every process would bind the same gRPC port; per-process ports would need a client-visible port scheme |
| Route table after attach | `init_state` verifies core's final table still routes the frontend's paths to its handlers | Rely on plugin order | Core attaches in entry-point discovery order and `VLLM_PLUGINS` only filters membership, so a later plugin can override the frontend and no list order prevents it |
| Route collisions | Raise in `attach_router` for any route of the frontend (all are new) that an existing HTTP route, WebSocket route or mount would serve (in `init_state` on a server without `/v1/realtime`, once a factory serves the model: ING-EP-118) | Last registration wins (core's behaviour); check HTTP routes only | Core overrides silently; two plugins serving one path is a deployment error that should stop the server; a WebSocket route or mount earlier in the table wins over a later route, so checking HTTP routes alone misses it |
| Core's route table | CPU tests verify that core's table with the plugin is core's table without it plus exactly the frontend's namespaced routes | Check only that the frontend's routes are present | The namespace exists so that core's surfaces do not depend on which plugins load; only a comparison against core's own table shows that no core route changed |
| Configuration channel | `--additional-config` key `riva_frontend`, strict validator, errors listed together | A separate flag; a file path option | One flag surface already exists and core's own settings use it; strictness names the failing option. Core hashes `additional_config` into the compile cache key, which costs nothing under eager execution |
| Plugin shutdown budget | No separate plugin shutdown budget; `drain` uses the time core passes it | A `plugin_shutdown_grace` option as the drain budget | Core passes `drain` the time left to its drain deadline, which `--shutdown-timeout` and `--endpoint-plugin-drain-timeout` set; two budgets would disagree |
| File backlog and streams | File owners count against a sub-cap `max_file_owners` inside the ingress cap | One shared cap | A backlog of waiting files would fill a shared cap and refuse streams with `busy`; the sub-cap leaves streams the remaining headroom |
| Startup order | Factory built last; any later failure runs the factory settlement; admission opens last in `start`; a failed or cancelled `start` tears the factory down and awaits what it cancels before re-raising | Build it first; re-raise without awaiting | A factory owns engine-facing tasks, so a failed startup must not leave any, and core calls `stop` only for a plugin whose `start` completed; admitting before `start` completes would admit owners into a failing plugin |
| Live streams at drain | The frontend finalizes them at the settle point (tail, `flush`, final, then gRPC `OK` or WebSocket 1001); failures abort with `UNAVAILABLE` or 1012 | Cancel everything at the settle point; wait for clients | Clients that sent audio get a complete transcript; an aborted stream is told to retry elsewhere |
| Drain with no owner left | Step 2 ends when the last owner ends, and at once when none is open | Hold `NOT_SERVING` on a serving listener until the settle point, owners or not | Holding keeps an idle server in its drain for most of its budget (40 s of the documented 50 s drain budget) and delays engine shutdown and exit by as much; health and core's `/ready` already report `NOT_SERVING` and 503 from the start of the drain, and a client that reaches a closed listener retries elsewhere just as it does on `NOT_SERVING` |
| Start of the listener stop | One graceful stop, begun once no owner remains and gRPC has sent every owner's answer; when `D` comes first, only the settlement's stop without grace; just before the graceful stop the plugin ends each health `Watch` and reflection stream with `UNAVAILABLE`, and it refuses new ones the same way | Begin the stop at the settle point, with owners finishing under its grace; begin it once the registry holds no owner; a fixed delay before the connection closes | gRPC's graceful stop can close a connection before the client has the whole answer when the stop begins while the answer is being sent, and an owner's record leaves the registry before gRPC has sent its handler's response. A stop begun after the answers is acknowledged by each client after it has received them, so it needs no fixed delay, which would be too short for a slow client and needless for a fast one |
| Drain deadline | A graceful-work target `D = deadline - max(5 s, 10% of timeout)`; settlement may run past it | The full core deadline | The target aims to leave core time to shut the engine down after plugins drain; core's engine allocation, the rest of `--shutdown-timeout` after `--endpoint-plugin-drain-timeout`, is nominal because a late settlement consumes it, so the target is not a guarantee, and settlement takes precedence |
| Shutdown settlement | Graceful work within `D`, then abort and await every owner, continuation, unsettled send and the fault collector, then the factory settlement, before `drain` returns, raises or re-raises a cancellation | Return at the deadline with work still cancelling; leave the remainder to `stop` | RFC 2 requires owned work to be settled so that it cannot submit engine requests after the hook returns; core shuts the engine down once `drain` returns |
| Factory settlement | Owners, continuations and unsettled sends settle and the fault collector ends; then `factory.drain(math.inf)`, then `teardown_all()`, await every task it returns, then `factory.drain(now)` once more, and report the faults both `drain` calls return plus last-resort cancellations | `teardown_all()` first and await what it returns; `factory.drain` with a large finite deadline, then `teardown_all()`; the lease's `teardown()` on bound expiry | `teardown_all` cancels unconditionally, so calling it while a generation task is still completing the engine client's abort (after `abort` or a cancelled `open`) interrupts that abort. `factory.drain(math.inf)` lets every handed-over generation task finish its cancellation, so the later `teardown_all` cancels only ended tasks. A finite bound reintroduces a deadline after which `teardown_all` would cancel a task still awaiting the abort. `teardown()` also cancels again and starts no factory task that the settlement could await |
| Cancellation of a generation task | Owned by the party that ends the session: `abort`, a cancelled `open` or a lease failure, and requested by the factory at most once per task; no cancellation reaches a generation task after its cancellation handler has begun; the vehicle cancels a factory task only as a last resort, when `teardown_all` returns one still running, and records it as a fault | `teardown_all` alone, as the single cancellation; re-cancel still-running tasks periodically; a change to `teardown_all` so that it skips tasks already cancelled | The session leaf's cleanup cancels the generation task through `abort` before the factory closes, so `teardown_all` can never be the only cancellation; a cancellation delivered while the task awaits the engine client's abort interrupts that abort, so the factory guards its request to one per task. Skipping cancelled tasks in `teardown_all` would alter its terminal contract (it cancels every task it owns, `SESS-OWN-005`) for a case the settlement order already makes safe. Core's `--endpoint-plugin-stop-timeout` bounds how long it waits in `stop` for a task that never ends, and the orchestrator's kill grace bounds a drain's wait |
| Factory seam obligation | The frontend imposes the numbered obligations of the session leaf (Factory obligations 1 to 11) on every factory, checks them in its seam conformance suite, and is owed them as statements in the model plugin's session specification. The suite also tests what `SESS-OWN-003` to `SESS-OWN-006`, `SESS-OWN-012`, `SESS-REL-001`, `SESS-REL-003`, `SESS-ABORT-002`, `SESS-LEASE-008` and `SESS-LEASE-009` state | Settle through a new factory method that also awaits; collect faults from the tasks `teardown_all` returns; leave the coverage untested | After `drain(math.inf)` an ended cleanup task has left the factory's table and dropped its session, so `teardown_all` no longer returns it or its generation task, and a generation task's exception raised while the task awaits the engine abort would reach no caller. Only the factory sees every task it owns, so it must keep their faults. A gap in one factory's ownership would break `drain`'s guarantee silently, so the suite that every factory runs checks every obligation |
| Cleanup after the drain deadline | `session_cleanup_timeout`, then the same cancelled-`release` hand-over as before the deadline; the factory settlement ends whatever the hand-over leaves | The time remaining to `D`; unbounded `abort` and `release`; the lease's `teardown()` on expiry | After `D` the remaining time is zero, which would skip `abort` and `release`; an unbounded call can hang on a stuck engine; one expiry rule in and out of shutdown keeps the owner's sequence identical; the hand-over's cleanup task, which the factory settlement awaits, covers the generation task, which `teardown()` would cancel again while it awaits the engine client's abort, and leave unawaited |
| Rollback ownership of factories | The vehicle settles every constructed factory: a discarded candidate when discarded, the selected one on any later failure or at shutdown; the constructor and `init_state` start no task | Settle only the selected factory; allow constructors that start tasks | A discarded candidate is still a factory whose tasks nobody else would end; core has no hook between `init_state` and `start`, so only an inert factory makes a failure in that interval safe |
| `stop` order | `drain`'s settlement order: owners take the shutdown abort row, then the factory settlement | Close the factory first and have owners call the lease's `teardown()` | Core does not guarantee a stopped engine when `stop` runs, so a further cancellation of an aborted generation task could still interrupt the engine client's abort; one settlement order serves `drain`, `stop` and rollback |
| `stop` wait | Await every owner, continuation, send and factory task, with no fixed time limit | A fixed 1 s wait that returns whether or not tasks finished | RFC 2 makes `stop` cooperative and requires it to settle background work; a task left running could still call the engine client while core deletes app state. Core's `--endpoint-plugin-stop-timeout` bounds how long it waits for `stop` |
| Refusal sends during settlement | Each admission or query refusal send is awaited inline by its own handler under `response_send_timeout`; a send abandoned after its bound enters the registry from the moment of abandonment while the registry is open; settlement closes the registry before its final wait, and a refusal send that passes its bound after that is cancelled and awaited by its own handler | Register every refusal send in the registry when it starts; snapshot the abandoned sends when settlement begins; refuse all requests without sending once settlement begins | Core keeps HTTP serving while plugins drain, so refusals arrive during settlement. A snapshot misses a send abandoned while the final wait runs, which then outlives `drain` as detached plugin work. Registering every send at creation adds a registry entry to the common path for a case the close already settles. Refusing without a send would drop the `service_unavailable` answer that tells a client to retry elsewhere |
| Fault reporting across settlements | The factory is the sole reporter of its tasks' faults, each exactly once through `drain`; the vehicle reports `drain`'s faults as returned, calls `factory.drain(now)` again after awaiting what `teardown_all` returns, and originates only last-resort cancellations, keyed by the task it saw cancelled | Merge `drain`'s faults with the exceptions of the tasks `teardown_all` returns and deduplicate per task; report everything `teardown_all` returns each time | `drain` returns exceptions without the task that raised them, and exception identity is not task identity (two tasks can raise one object; the fault for an unestablished retirement is no task's own result), so a per-task deduplication cannot be implemented through the seam. `teardown_all` returns ended tasks still in the factory's table again, so reading their exceptions makes `stop` after a `drain` settlement log the same faults twice. One reporter makes repetition impossible by construction |
| Ending the fault collector | Signal it and await its end; its call in progress finishes | Cancel it | The factory clears faults as `drain` returns them, so cancelling a call in progress could lose the faults it was taking |
| Draining signal | Admission and `ready` read `state.draining` besides the plugin's own state | Close admission only in `drain` | Core sets the flag before any `drain` call and calls none when no budget remains; reading it refuses new owners from that moment |
| `max_session_duration` | Off by default | 600 s | A default cap truncates legitimate long streams; operators set it when they want one |
| Memory bound | `max_file_owners` times the body bound plus per-stream bounds, default file sub-cap modest | Unbounded waiters | The bound is stated so operators can size memory; the defaults keep it near half a gigabyte |
| Data parallel | Refused when above 1 | Support per-rank ports | The model requires parallel sizes of 1; slots and active limit are per engine |
| Tiny deployments | Files disabled with a warning when no cap is configured and capacity is below 2; the route stays registered and refuses with 501; an explicit failing cap fails startup | Always fail; remove the route | A one-slot server is valid for streams only; an operator who configured files expects them |
| File-path engine death | Core's watchdog on core's file path, with the calls in flight ended by the frontend; frontend escalation on the session path | Frontend escalation on both | A file request on core's path lives in core's serving, which already reports it; the session path's file call does not |
| `pin` provenance | May be a commit SHA | Refuse all bare hex | The rule exists to keep registry identities out; a commit SHA is the deployment's own identifier |
| Interpreter range | The range vLLM declares, with a fail-closed gate | A range chosen by the frontend | The plugin runs in vLLM's interpreter; a narrower range excludes supported hosts |
| Served identity | `model_name()` once, primary identity only on Riva and Realtime | Accept every alias | Riva clients read one name from the listing; the registry is the sole authority for it |

## Open Questions & Future Decisions

### Dependencies

**Factory obligations in the model plugin.** The model plugin's session specification states the
factory obligations of the session leaf (Factory obligations 1 to 11), and the seam conformance
suite's run against its real factory is the acceptance gate (`SESS-FAC-007`). The frontend pairs
with a model plugin release whose suite run against this frontend's development distribution
passes.

### Deferred
1. A vLLM version gate in `init_state`, once releases carry RFC 1 and RFC 2.
2. If core adds callbacks or a client protocol for slot count and active limit, `init_state` reads
   them there instead of from configuration.
3. **Startup failure between `init_state` and `start`.** Core has no hook for this interval. The
   frontend relies on the invariant that `init_state` and the factory constructor start no task,
   listener or session (startup checks); a factory constructor that acquires resources would need
   a core cleanup hook or a broader lifecycle decision. A test verifies the invariant against the
   model plugin's factory constructor.
4. **gRPC health at zero budget.** With `--shutdown-timeout` 0 (core's default) no `drain` runs,
   and gRPC health stays `SERVING` until `stop` while core's `/ready` and admission refuse
   (Settlement, Zero budget). A later change could have the fault collector's tick set
   `NOT_SERVING` once it observes `state.draining`.
5. **Rust frontend mode.** Unsupported (Deployment); supporting it needs a separate design and
   evidence, since no Python endpoint plugin loads there.
6. **Engine stream deadlines.** Core ends no admitted stream by time (The frontend's stream
   bounds). Trigger: core adds any deadline on an admitted stream, for a stream never fed, parked
   idle, draining or finalizing. Shape: `init_state` reads each deadline from core's public
   configuration and fails startup unless the matching frontend bound is below it, so that the
   engine's end stays a backstop; the errors leaf reassesses whether an engine end in a given
   phase (for example during finalization) still projects as an idle timeout or needs a
   phase-specific mapping.

## References

- RFC 2 endpoint plugins: `docs/design/endpoint_plugins.md` and
  `vllm/plugins/endpoint_plugins/interface.py` on `pdtgct/vllm` branches `endpoint-plugin-lifecycle`
  (vllm#65546: start and stop) and `endpoint-plugin-readiness-drain-review-20261111` (readiness,
  `state.draining` and drain settlement); core's shutdown task, which drains plugins and then
  stops the engine, and its plugin `stop` call at lifespan exit:
  `vllm/entrypoints/launchers/launcher.py` and `vllm/entrypoints/launchers/utils/server_utils.py`;
  the engine client's abort of a cancelled `generate()`: `vllm/v1/engine/async_llm.py`; core's
  `/ready` and `/health`:
  `vllm/entrypoints/serve/instrumentator/health.py`; the single-process API server count:
  `vllm/entrypoints/cli/serve.py`.
- vLLM's endpoint-plugin security guidance: `docs/usage/security.md` (namespaced plugin routes; the
  prefixes `--api-key` covers).
- RFC 1 persistent state with input-driven streams (the model plugin's release core):
  `pdtgct/vllm` at `fab1cba836`, where
  `vllm/v1/engine/async_llm.py` admits a persistent-state stream and raises
  `StreamAdmissionError` (`vllm/v1/engine/exceptions.py`) for a refused admission. A core with
  stream deadlines (the stream admission of vllm-project/vllm#67375) is outside the support
  boundary.
- Core middleware order and authentication: `vllm/entrypoints/launchers/app.py`,
  `vllm/entrypoints/serve/middleware/register.py`, `.../authenticate.py` (`AuthenticationMiddleware`,
  `verify_token`).
- Model plugin: `pdtgct/vllm-nemotron-asr-streaming-plugin` (`docs/intent/session/`,
  `docs/intent/registration/`).
- High-level design: `docs/high-level-design.md`.
