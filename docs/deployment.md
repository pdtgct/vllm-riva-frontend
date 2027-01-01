# Deployment

This guide serves the Riva frontend and a streaming model plugin from one `vllm serve` process. The
frontend is a vLLM endpoint plugin (`riva_frontend`); the model plugin publishes the session
factory the frontend's streams run on. The commands and values below are for the Nemotron plugin
(`pdtgct/vllm-nemotron-asr-streaming-plugin`, entry point `nemotron_asr_streaming`); [Parakeet
Unified](#parakeet-unified) gives what differs for the Parakeet Unified plugin
(`pdtgct/vllm-parakeet-unified-plugin`, entry point `parakeet_unified`). The frontend and the model
plugin are installed into the environment of a vLLM build that carries RFC 2 (endpoint plugins);
the frontend needs nothing else of core. The model plugin's own requirements of vLLM are in its
documentation.

## Serve

<!-- @spec ING-EP-113 -->

```bash
export VLLM_PLUGINS=riva_frontend,nemotron_asr_streaming

vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --max-model-len 77000 \
    --shutdown-timeout 60 \
    --endpoint-plugin-drain-timeout 50 \
    --additional-config '{"riva_frontend": {"grpc_bind": "0.0.0.0:50051", "deployment_image": "registry.example/riva-frontend:0.5.0rc5", "pin": "unspecified"}}'
```

One process serves:

- on the HTTP port, core's own routes, unchanged (`/v1/realtime`, `POST /v1/audio/transcriptions`,
  `/health`, `/ready`), and the frontend's routes, all under `/plugins/riva/v1/`: the Riva Realtime
  WebSocket (`/plugins/riva/v1/realtime?intent=transcription`), its bootstrap
  (`POST /plugins/riva/v1/realtime/transcription_sessions`), complete-file transcription
  (`POST /plugins/riva/v1/audio/transcriptions`) and the operational routes
  (`/plugins/riva/v1/health/ready`, `/plugins/riva/v1/health/live`, `/plugins/riva/v1/version`,
  `/plugins/riva/v1/metadata`);
- Riva gRPC (`StreamingRecognize`, `Recognize`, `GetRivaSpeechRecognitionConfig`, health and
  reflection) on its own listener at `grpc_bind`.

## Settings

**`VLLM_PLUGINS`.** Core loads no endpoint plugin when the variable is unset, and it allowlists by
entry-point name in every plugin group, so both the frontend and the model plugin are named.

**Frontend options.** The frontend reads its options from the `riva_frontend` object of the
additional configuration (the JSON object in the command above). Omitted options take their
defaults; an unknown option, an explicit `null` or a value out of range stops startup with an
error naming every failing option. `deployment_image` and `pin` identify this deployment on
`GET /plugins/riva/v1/metadata`; they default to `unspecified`. `pin` may be a commit SHA.

**Stream bounds.** Core sets no deadline for an admitted stream, so the frontend's own bounds
(`first_audio_timeout`, `session_idle_timeout`, `lease_call_timeout`,
`session_finalization_timeout`) end every idle stream. Core takes no stream deadline flag, and
the frontend reads none.

**Shutdown.** Core splits `--shutdown-timeout` between the plugins' drains and engine shutdown:
`--endpoint-plugin-drain-timeout` is the drain budget `T` (half of `--shutdown-timeout` when
omitted, and at most `--shutdown-timeout`), and engine shutdown gets what remains of
`--shutdown-timeout` once the drains have settled. The frontend
finalizes open streams, settles files and stops the gRPC listener by its drain deadline,
`T - max(5 s, T / 10)` after the signal, and leaves the remainder of `T` to core as a margin. The
drain deadline must exceed `session_finalization_timeout`, so that a stream whose finalization
was accepted as the drain began ends under its own bound. The documented values,
`--shutdown-timeout 60` and `--endpoint-plugin-drain-timeout 50`, put the drain deadline at 45 s,
15 s past the default `session_finalization_timeout` of 30 s, and nominally leave engine shutdown
10 s; with the default drain budget of 30 s the drain deadline would be 25 s, below
`session_finalization_timeout`. The
nominal allocation holds when the drains settle by their 50 s deadline. Core cancels a drain still
running at that deadline and then waits for its settlement with no limit; the frontend's
settlement awaits every owner and the session factory before `drain` returns. Engine shutdown then
gets `max(0, 60 s - elapsed)`: a settlement that ends at 55 s leaves it 5 s, and one that ends
after 60 s leaves it none. A zero
`--shutdown-timeout` means no drain runs, and the frontend logs a warning at startup. The drain
ends once no stream or file remains, so an idle server may close its gRPC listener soon after
`SIGTERM`, before health checkers observe `NOT_SERVING`; an open health `Watch` or reflection stream
then ends with `UNAVAILABLE`, and a reply already being sent may complete until the drain deadline,
at which any unfinished call ends.
A client that has opened a call but not yet sent its request message (a `Recognize`, configuration
or health call) can hold the listener stop until the drain deadline, never past it. A deployment
whose load balancers must stop routing to the server first adds a pre-stop delay before the signal
(for Kubernetes, a `preStop` hook).

**Shutdown signal.** Send `SIGTERM` or `SIGINT` to the `vllm serve` API-server process only; in a
terminal, use `kill -INT <api-server-pid>`. A signal sent to the whole process group, such as
Ctrl-C, also reaches the engine process, which then shuts down without waiting for the frontend's
drain: the drain is cancelled and open streams end with an error and no final result.

Kubernetes and `docker stop` signal only the container's main process, so start `vllm serve` as
that process (exec form); a shell wrapper that runs it without `exec` may not forward the signal.
Both platforms force-kill after a grace period (by default 30 s for Kubernetes'
`terminationGracePeriodSeconds` and 10 s for `docker stop --time`), which is below the shutdown
timeout above. Set the grace period above the sum of `--shutdown-timeout` and
`--endpoint-plugin-stop-timeout`, with room for process exit and any pre-stop hook, or a kill cuts
the nominal shutdown short. A drain settlement that runs past its deadline first takes time from
engine shutdown, and can delay `stop` once it runs past the end of `--shutdown-timeout`; a kill at
the grace period can then still cut them short.

## Operations

- The kill grace (for Kubernetes, `terminationGracePeriodSeconds`) is above the sum of
  `--shutdown-timeout` and `--endpoint-plugin-stop-timeout` (5 s by default), the length of the
  nominal shutdown: the drains and engine shutdown within `--shutdown-timeout`, then the plugin's
  `stop` within the stop limit, which core starts when the drains and engine shutdown have ended.
  A drain settlement that runs past its deadline (Shutdown, above) first takes time from engine
  shutdown, and can lengthen the shutdown once it runs past the end of `--shutdown-timeout`, so a
  kill at the grace period can still cut the settlement, the engine's shutdown or `stop` short.
- At a zero drain budget (core's default `--shutdown-timeout 0`, or
  `--endpoint-plugin-drain-timeout 0`) core calls no `drain` and stops the engine before it calls
  `stop`, so `stop` runs the whole settlement on a stopped engine and can need up to
  `session_cleanup_timeout` (30 s by default) plus the factory settlement. A deployment with a zero
  drain budget sets `--endpoint-plugin-stop-timeout` above `session_cleanup_timeout`, for example
  `--endpoint-plugin-stop-timeout 35`. Otherwise core cancels `stop` at the limit and stops waiting
  for it, and owner cleanup may be cut short.
- The serve mode that runs core's Rust frontend is unsupported: it starts a Rust frontend process
  instead of Python API-server processes, so no endpoint plugin loads and the frontend's startup
  checks never run.
- When the engine process exits, the frontend answers new files and streams at once, files already
  waiting for the engine in about two seconds, and such streams within a few seconds, with 503
  (`UNAVAILABLE` on gRPC). `/ready` answers 503 from then on; gRPC health stays `SERVING` until the
  server drains. Core then shuts the server down, unless
  `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH` is set. A live stream or a long file that core fails for this
  reason makes the frontend request the shutdown in either case. A file's event stream that has
  started keeps its status 200 and ends with an error event, whose code is 503 or, when core writes
  the event itself, 500. While a failed engine process is still exiting, requests wait as they do
  for a busy engine.
- Orchestrators probe core's `/ready` for readiness. It needs no token, reports engine health,
  every plugin's readiness and `state.draining`, and answers 503 once core begins draining.
- A liveness probe that cannot supply the bearer token probes core's `/health`, which stays
  unauthenticated. Under `--api-key`, tooling that probes the frontend's operational routes under
  `/plugins/riva/v1/` supplies the token.

**One API server, one engine.** Every API-server process would bind the gRPC port, so one API
server process is required (`--api-server-count` at most 1; headless mode runs none and is
refused). Data parallel size must be 1 and a larger value is refused at startup: the model needs
parallel sizes of 1, and slot count and active limit are read per engine.

## Model plugin settings

This section describes the Nemotron plugin, except for its last part,
[Parakeet Unified](#parakeet-unified).

The model plugin's flags in the command above are the serve command of its README at v0.2.0rc4:
`--dtype float32`, its config format and tokenizer mode, `--max-num-seqs 64` and
`--max-model-len 77000`. That release runs on the model plugin's release core (README,
Requirements).

- The command sets no runner flag and no scheduling flag. On the release core, an unset
  `--async-scheduling` means asynchronous scheduling, and core captures the model's segment graphs
  through its capture hook. `--enforce-eager --no-async-scheduling` is the model plugin's
  synchronous reference configuration, not its default; the model plugin's manual (Serving
  configurations) says how to select it. Core resolves no prefix caching for this model, so the
  command omits `--no-enable-prefix-caching`; passing it is harmless.
- The command sets no lookahead, so the model plugin serves the checkpoint's default lookahead,
  which the checkpoint's model configuration sets. The reference checkpoint sets 3 (320 ms); a
  checkpoint whose configuration sets another default serves that one. Riva streams, complete
  files and core's own `/v1/realtime` all run at the served cadence.
  To serve another cadence, set `num_lookahead_tokens` in `--hf-overrides` to one of the model
  plugin's implemented lookaheads (0, 1, 3, 6 or 13: 80, 160, 320, 560 or 1120 ms); clients cannot
  choose a cadence per request.
- This needs a model plugin release whose factory `open` takes only the locale and that defaults
  to the checkpoint's lookahead (HLD, Constraints). With an earlier release: a model plugin that
  requires `num_lookahead_tokens` fails startup under this command; a factory whose `open`
  requires a cadence raises on every `open`, so the server starts and each stream ends with
  `internal`.
- On the release core, `--max-model-len` bounds the length of no stream, and a complete file that
  the factory's `transcribe_file` serves is one stream, so it bounds no file either. The model
  plugin refuses a value below 143, its README's command keeps 77,000, and its manual (Sizing
  `--max-model-len`) gives the sizing and the memory a larger value costs. On this path the
  frontend's own limit bounds a complete file's length: the file route and `Recognize` both admit
  a file up to `unary_max_decoded_duration_seconds` (600 s by default), which startup keeps at or
  below core's decode-duration limit (Complete files, below). The frontend does not compute a
  token budget. With any other model plugin, on either path, size `--max-model-len` and file
  limits from that model plugin's documentation; when its factory does not declare
  `supports_transcribe_file`, complete files use core's transcription service instead.
- Historical: under model plugin releases before v0.2.0rc1, on cores before input-driven streams,
  core's transcription route ended a file at `--max-model-len` tokens, and this guide sized
  `--max-model-len` for a file as long as core's decode-duration limit. With lookahead `r`,
  `Q = (r + 1) * 10 + 1` tokens per chunk and `C` whole chunks of `(r + 1) * 1280` samples at
  16 kHz, a file needed `1 + (C + 1) * Q + 1` tokens: a 600 s file needed 76,918 at `r = 3`,
  76,114 at `r = 6`, 75,578 at `r = 13`, 78,773 at `r = 1` and 82,513 at `r = 0`, so a deployment
  that set the override for `r = 1` or `r = 0` needed `--max-model-len` at least that count.

### Parakeet Unified

The frontend's flags, shutdown settings and routes are the same. Three things change in the command:

- `VLLM_PLUGINS=riva_frontend,parakeet_unified`. The list does not need `nemotron_asr_streaming`.
- The model argument is a local directory, which the plugin's converter writes from NVIDIA's `.nemo`
  archive.
- The model plugin's flags are those of the plugin's
  [quick start](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/quickstart.md), which gives
  the conversion and the full command with this frontend. Use its `--max-num-seqs` and
  `--max-model-len`, not the values above. Use plugin release v0.1.0rc2 or later: v0.1.0rc1 fails to
  start when a server with a lower `--max-num-seqs` used the same compile cache before. Complete files alone need
  v0.1.0rc3 ([below](#models-that-serve-complete-files-only)). With its default compiled
  encoder, the plugin refuses `--max-num-seqs` above 388 at the default geometry. One A40 kept up with 40 real-time
  streams over core's `/v1/realtime`
  ([evidence](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/v0.1.0rc2/docs/evidence.md#latency-and-capacity-on-an-a40));
  the number of real-time streams through this frontend has not been measured.

The model's behaviour also differs. This list is for the live mode, which serves streams:

- The server runs every stream at one geometry (left context, chunk and right context), which
  `default_geometry` in `--hf-overrides` sets. `num_lookahead_tokens` does not apply. The default
  decodes 560 ms of audio at a time and looks 560 ms ahead.
- The factory serves no endpointing. The frontend refuses an `endpointing_config.stop_history` above
  zero, and accepts `runtime_config` `force_eou` but ignores it. Each stream has one final, when it
  ends.
- The only locale is `en-US`.
- The factory declares `supports_transcribe_file`, so complete files run on it, and the model refuses
  core's transcription route. gRPC `StreamingRecognize`
  ([evidence](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/evidence.md#the-installed-package-on-an-a40))
  and complete files
  ([evidence](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/evidence.md#whole-files-on-an-a40))
  have been checked on one A40; the Realtime WebSocket has not.

## Models that serve complete files only

A model with the `transcription` task and without the `realtime` task serves complete files through
`Recognize`, the frontend's file route and core's `POST /v1/audio/transcriptions`.
`StreamingRecognize` answers `UNIMPLEMENTED`, and the Realtime WebSocket sends one `error` with
`unsupported_capability` and closes with 1008. `GetRivaSpeechRecognitionConfig` lists `offline` entries
only.

The default `max_concurrent_files` leaves most of the engine to streams, which such a server does not
have, so raise it. Three options go together: `max_concurrent_files` must be below `--max-num-seqs`,
`max_file_owners` at least `max_concurrent_files`, and `load_shed_max_sessions`, 64 by default, above
`max_file_owners`. With `--max-num-seqs 66`, for example:

```json
{"riva_frontend": {"max_concurrent_files": 64, "max_file_owners": 66, "load_shed_max_sessions": 67}}
```

The Parakeet Unified plugin has a second mode that is such a model. Its
[quick start, step 7](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/quickstart.md#7-transcribe-whole-files)
starts that mode with these three options and sends a file through each of the three routes. The plugin's
[evidence](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/evidence.md#the-whole-file-mode-on-an-a40)
gives its speed, accuracy and memory on one A40. That mode also takes
[files above vLLM's limits](#files-above-vllms-limits) from plugin release v0.1.0rc4 on, and its command there
has other numbers than the example above, because the parts of long files need engine slots too.

If no installed model plugin serves the model (a Whisper server that names `riva_frontend` in
`VLLM_PLUGINS`, for example), the frontend logs a warning and turns itself off, and the server starts
without the Riva surfaces.

Core skips frontend releases up to v0.5.0rc2 for such a model.

## Complete files

Complete files need the model's `transcription` task; without it, `Recognize` answers
`UNIMPLEMENTED` and the frontend's file route is absent. The file gate defaults to a quarter of the
smaller of the state-slot count and the active-request limit, between 1 and 4; on a server where
that smaller value is below 2, complete files are disabled with a startup warning unless
`max_concurrent_files` is set. The multipart body bound (`http_multipart_envelope_max_bytes`)
must be at least core's upload limit (`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`) plus 262,144 bytes, and
`unary_max_decoded_duration_seconds` at most core's `VLLM_MAX_AUDIO_DECODE_DURATION_S`.

When the model plugin's session factory declares `supports_transcribe_file`, both file entries
run on it instead of core's transcription service, and startup logs which path is active. Each
file is then one stream: it holds one state slot and counts against the active-request limit like
a stream, under the same file gate. The file route decodes uploads with core's decoder and builds
core's response shapes itself. In `verbose_json`, `avg_logprob`, `temperature` (0.0), `tokens`
(empty) and `no_speech_prob` (null) are not computed on this stream-packed file path;
`stream=true` returns the whole text as one event. `Recognize` answers one result per utterance.

## Files above vLLM's limits

vLLM refuses an upload above 25 MB and audio above 600 s (`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`,
`VLLM_MAX_AUDIO_DECODE_DURATION_S`). The frontend's file route takes longer files when the model
plugin's session factory declares `supports_long_files`. Core's `POST /v1/audio/transcriptions` keeps
vLLM's limits, and `Recognize` its own (`unary_max_encoded_audio_bytes`,
`unary_max_decoded_duration_seconds`). One model plugin declares it today: Parakeet Unified from v0.1.0rc4 on, in
its [whole-file mode](#models-that-serve-complete-files-only). In two runs on one A40,
that mode transcribed a file of 3.9 hours at 326 and 331 times real time, counted from the end of the upload
([evidence](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/evidence.md#files-above-vllms-limits-on-an-a40)).
With other plugins, such files are refused as before, and nothing is written to disk.

**Such a file is written to disk while it is transcribed.** The upload and its decoded samples (230 MB
an hour) go to files that have no name and that only the server's user can read. Their space is freed
when the last use of them ends. That is normally the end of the request, later if the model plugin
keeps the samples, and at the latest the end of the server. Audio within vLLM's limits stays in memory,
with one exception: a file whose packets do not tell its length is decoded on the disk to find out.

This is on by default. To turn it off, so that no audio reaches a disk, use either form:

```bash
export RIVA_FRONTEND_LONG_FILES=false
```

```json
{"riva_frontend": {"long_files": false}}
```

The startup log says whether long files are on, with the directory and the budget, or why they are off.

| Option in `riva_frontend` | Environment variable | Default | Meaning |
| --- | --- | --- | --- |
| `long_files` | `RIVA_FRONTEND_LONG_FILES` | `true` | the switch; the variable takes `true`, `false`, `1` or `0` |
| `long_file_directory` | `RIVA_FRONTEND_LONG_FILE_DIRECTORY` | the system's temporary directory (`TMPDIR`) | where the files are written |
| `long_file_disk_bytes` | `RIVA_FRONTEND_LONG_FILE_DISK_BYTES` | 17179869184 (16 GiB) | what all long files may use together |
| `long_file_min_free_bytes` | `RIVA_FRONTEND_LONG_FILE_MIN_FREE_BYTES` | a tenth of the disk | free space that must stay on the disk |
| `long_file_max_concurrent` | `RIVA_FRONTEND_LONG_FILE_MAX_CONCURRENT` | 8 | long files at once |
| `long_file_max_duration_seconds` | `RIVA_FRONTEND_LONG_FILE_MAX_DURATION_SECONDS` | none | longest file |
| `long_file_upload_timeout` | `RIVA_FRONTEND_LONG_FILE_UPLOAD_TIMEOUT` | 120 | seconds in which an upload above vLLM's limit must deliver its next 1 MiB, once `http_body_read_timeout` has passed |
| `long_file_decode_timeout` | `RIVA_FRONTEND_LONG_FILE_DECODE_TIMEOUT` | 120 | seconds without decoder progress before the request fails |

An option wins over its variable, and a warning names both when they differ. A value that cannot be
read stops the server, and so does a variable that begins with `RIVA_FRONTEND_LONG_FILE` and is not in
the table.

- **The directory** must be on a disk. If you name one that is missing, not writable or in memory
  (tmpfs), the server does not start. If the default one is unsuitable, the server starts with long
  files off and logs a warning.
- **In a container** the temporary directory is usually the container's writable layer. Kubernetes counts
  that layer against the pod's `ephemeral-storage` limit and evicts a pod that exceeds it. Mount a volume,
  name it in `long_file_directory`, and set `long_file_disk_bytes` below its size. The budget is one
  server's: it does not see other servers on the same disk, but `long_file_min_free_bytes` does.
- **Concurrency.** Each long file also takes one of `max_file_owners`, which defaults to
  `max_concurrent_files` plus 2. Raise it when several long files are to run beside ordinary ones, and keep
  `load_shed_max_sessions` above it. A long file takes no place of `max_concurrent_files`, but the model plugin may
  need engine slots for its parts: take `--max-num-seqs` from the plugin's quick start.
- **Proxies.** A proxy in front must allow the upload's size and a response that takes as long as the
  transcription, because nothing is sent before the end. In nginx, for example, these are
  `client_max_body_size`, `proxy_read_timeout` and `proxy_request_buffering`; a proxy that buffers
  requests writes the audio to its own disk.
- **Ordinary files.** While long files are on, the frontend adds up the durations of the packets of every
  upload before it goes on: some tens of milliseconds for a file of ten minutes. If that fails, or takes
  more than 10 s, the server logs a warning and treats the file as an ordinary one. A file whose packets
  do not tell its length takes one of the `long_file_max_concurrent` places while it is decoded. If there
  is no place, budget or space for it, or it cannot be decoded, it is an ordinary file too.

What a refused client receives, and what to do:

| Answer | Cause | Action |
| --- | --- | --- |
| 503 `busy` that names `long_file_max_concurrent` or `long_file_disk_bytes` | the places or the budget are in use | retry later, or raise the option |
| 503 `busy` that names `long_file_min_free_bytes`, or says that the disk is full | the disk is nearly full | free space, or name another directory |
| 413 `request_too_large` | one file is above the whole budget or `long_file_max_duration_seconds` | raise the option, or split the file |
| 408 `request_timeout` | the upload stalled | check the client and the proxy |
| 504 `request_timeout` that names `long_file_decode_timeout` | the decoder stalled | check the disk; a damaged file can cause it |
| 400 `invalid_audio` | the file cannot be decoded to its end | check the file |

The server logs a warning with the reason for each 503. A 503 before that, without one of these names,
comes from `max_file_owners` or `load_shed_max_sessions`.

## Authentication and exposure

Under `--api-key`, the frontend's path-scoped middleware applies core's token check to every HTTP
request and WebSocket handshake under `/plugins/riva/`, including the operational routes and
paths that match no route; no other path is touched. Core's `/health` and `/ready` stay
unauthenticated.

- The stock Riva Realtime client is run with `--server host:port/plugins/riva`: it appends
  `/v1/...` to that argument, so it reaches the bootstrap and the WebSocket under the namespace.
- The stock Realtime client sends no `Authorization` header. Under `--api-key`, a deployment that
  serves it puts an intermediary in front that adds the bearer token to the bootstrap request and
  the WebSocket handshake.
- To evaluate the stock Realtime client, run it against a server with authentication disabled:
  neither `--api-key` nor `VLLM_API_KEY` set.
- Core's `POST /v1/audio/transcriptions` is outside the frontend's ingress cap, file gate and
  guard, so it is not to be exposed to untrusted clients; they reach complete files through the
  frontend's file route or `Recognize`. Nemotron streaming and Parakeet Unified's live mode refuse
  every file request on core's route. Parakeet Unified's mode for complete files accepts them there.
- The gRPC listener is outside `--api-key` and `VLLM_API_KEY`. It is not to be exposed to
  untrusted clients without an authenticating intermediary in front of it, or secured at the
  network layer.
