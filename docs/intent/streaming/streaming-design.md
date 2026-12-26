---
parent: high-level-design
prefix: ING
facets: [GRPC, NIMWS, EOU]
---

# Streaming surfaces

## Context and Design Philosophy

This leaf is the wire contract of the two live-stream surfaces and of the Riva gRPC service as a
whole: the `RivaSpeechRecognition` servicer (`StreamingRecognize`, `Recognize`,
`GetRivaSpeechRecognitionConfig`) and the Riva Realtime WebSocket (its route, session bootstrap,
events). `Recognize` is described here as a gRPC wire contract (message handling, limits, header
inference); its execution path is in the files leaf. How a stream is driven (owner, terminal cause,
bounds) is the session leaf; the error catalog and its projections are the errors leaf; decode is
the audio leaf.

Principles:

- **The stock client is the contract.** A Riva client generated from the public protocol, and the
  `nvidia-riva/python-clients` tools, work unmodified. Where a client's defaults send a value the
  model cannot honour, the value is accepted and the deviation is documented, rather than rejected.
- **Honest subset.** Every request field is honoured, accepted as model-intrinsic, or rejected
  naming the field. Nothing is silently ignored.
- **Direct translation.** Each event maps straight to a lease call or lease result.
- **Public sources define the dialect.** The Riva protocol is `nvidia-riva/common`; the Realtime
  dialect is the public NIM Realtime reference and `riva/client/realtime.py` of `nvidia-riva/python-clients`.

## Riva gRPC servicer

The servicer implements all three RPCs of `nvidia.riva.asr.v1.RivaSpeechRecognition`, with message
types from the generated stubs of the public `nvidia-riva-client` package (pinned), not vendored
code. It is registered on the plugin's `grpc.aio.server()` (vehicle leaf).

| RPC | Mapping |
| --- | --- |
| `StreamingRecognize` | session factory (below) |
| `Recognize` | complete file on the complete-file path, the factory's `transcribe_file` or core's transcription service (files leaf); request handling below |
| `GetRivaSpeechRecognitionConfig` | static description (below) |

### `StreamingRecognize`

The first request message is `streaming_config`; any other message first is `protocol_order`
(`FAILED_PRECONDITION`). The handler validates it completely and calls
`open` before advancing the request iterator; every later message carries `audio_content`, a
`runtime_config` rider or both; a later
`streaming_config` is terminal `protocol_order` with abnormal lease cleanup. The session opens with
the validated locale and the end-of-utterance options below, never a cadence; the model plugin runs it at the server's cadence, as it does a Realtime
WebSocket session, so a clip transcribed over either decodes on the same lookahead. The Riva
protocol has no cadence field, and the frontend reads no `custom_configuration` key for one.

Validation of the first message covers:

- the audio cell: a concrete accepted `(encoding, sample_rate_hertz, audio_channel_count)` (audio
  leaf), or the explicit deferred-header declaration `ENCODING_UNSPECIFIED` (below);
- `language_code` (session leaf's locale rule), `model` (empty or the served identity),
  `max_alternatives`, and every other `RecognitionConfig` field per the disposition table;
- the request-level `runtime_config` rider;
- `interim_results` (both values honoured).

A single legal message can carry more audio than the pre-submit bound. The handler splits the
decoded samples into `feed` calls of at most `pre_submit_max_samples` samples and pauses reading
from the transport while it feeds, so a legal message never overflows the bound. The Realtime
adapter does the same for an `input_audio_buffer.append`. `buffer_overflow` is therefore not
reachable on the streaming surfaces for legal messages from the pre-submit layer; the code is kept
reserved there. (It remains reachable from the model plugin's session capacity limits, errors
leaf.)

The servicer writes exactly one `StreamingRecognizeResponse` for each request message after the
first that it handles without ending the stream, and writes it once every `feed` call for that
message has returned, the `force_segment` call of a `force_eou` rider included. A message on which
the stream fails (a later `streaming_config`, a refused rider, a refused RIFF header, a failed
`feed`, cancellation or a deadline) gets no response; the stream ends with its status instead. A
message that calls no `feed` (bytes of a RIFF header not yet resolved, bytes past the header's
`data` length, an empty `audio_content`, a `force_eou` the factory cannot honour) gets its response,
with no results, once it is handled. The model plugin's `feed` returns only after the model has
produced the outcome of every unit the call completed (`SESS-IN`), so the response follows the
model's processing of the message's audio; audio short of a unit stays buffered in the session and
is processed with a later message. The frontend relies on that behaviour and does not check it; the
response count does not depend on it. Each result holds one alternative whose `transcript` is the
text of one segment (see End-of-utterance below). `feed` returns segment reports in unit order;
the message's response holds, in that order, one result with `is_final=true` for each segment the
message's `feed` calls closed with text that is not whitespace only, then, when `interim_results`
is true and the last report of all of the message's `feed` calls is an open segment report whose
text is not whitespace only, one result with `is_final=false` holding that text, whether or not it
changed. A message whose reports produce no result gets a response with no results; with
`interim_results` true a client therefore receives at most one interim per message, not one per
unit. Client half-close maps to
`flush` (session leaf): after `finish` and `release` succeed and before the server closes the
stream, the servicer writes one further response holding the finals of the segments the
finalization tail closed and then exactly one terminal final, the terminal report's text, empty
when it has none. The same response, then gRPC `OK`, is what a shutdown finalization produces at
drain (vehicle and session leaves). A stream of N audio messages therefore carries N responses,
then one finalization response. A
final result also carries `audio_processed`: the report's `processed_samples` (the real 16 kHz
samples in the units the model has completed, padding excluded) divided by 16000; an interim
carries it too. The alternative's `confidence` is 1.0 on an interim and on a final with text and
0.0 on an empty final. With `enable_word_time_offsets`, a final carries
one `WordInfo` per word of the report: `word`, `start_time` and `end_time` in whole
milliseconds, and `confidence`; an interim carries no words. The frontend sets no other field (no
stability, channel tag or speaker tag). When cancellation, a deadline or an abort during shutdown wins before the final,
the servicer emits no fabricated final response; a cleanup failure never replaces the
already-selected cancellation or deadline status, and on an otherwise normal path follows the
session leaf's cleanup rules. Transcript text is the model's output relayed unchanged.

### `RecognitionConfig` field disposition

Protobuf scalars default to zero, so zero means "unset" for `audio_channel_count` and
`max_alternatives` (normalized to 1) and, with `ENCODING_UNSPECIFIED`, for `sample_rate_hertz` and
`audio_channel_count` as header constraints. A non-zero `sample_rate_hertz` or `audio_channel_count`
under `ENCODING_UNSPECIFIED` is a constraint the resolved header must match; under a concrete
encoding the same fields are the concrete audio configuration and are validated against the
accept-matrix. The generated client's defaults (all zero or empty, plus the values the stock tools
set from a WAV header) must pass.

The disposition covers every field of `RecognitionConfig` at the pinned stub version (2.26.0 lists
fifteen). A contract test walks `RecognitionConfig.DESCRIPTOR`, so a stub upgrade that adds a field
fails until the field is dispositioned. Rejected fields answer `INVALID_ARGUMENT`
(`invalid_config_field`) for scalar or default-shape fields and `UNIMPLEMENTED`
(`unsupported_capability`) for absent capability classes, in both cases naming the field.

| Field | Disposition |
| --- | --- |
| `encoding` | honoured: `LINEAR_PCM`, `MULAW`, `ALAW`; `ENCODING_UNSPECIFIED` defers to header inference |
| `sample_rate_hertz` | honoured: 8000, 16000 (the accept-matrix, audio leaf); with a concrete encoding, 0 is unset and `unsupported_format` naming the field; with `ENCODING_UNSPECIFIED`, 0 means unconstrained |
| `language_code` | honoured: any key of the factory's `locales`; empty means `default_locale` |
| `audio_channel_count` | honoured: 1; 0 means unset and is normalized to 1; larger is rejected (`unsupported_format`) |
| `max_alternatives` | honoured: 1 (greedy decode has one hypothesis); 0 means unset and is normalized to 1; larger is rejected |
| `enable_automatic_punctuation` | honoured on `StreamingRecognize` when the factory declares `supports_strip_punctuation`: `false`, the proto default, opens the session with `strip_punctuation=True`, which removes punctuation and lowercases text and words; otherwise, and on `Recognize`, either value is accepted and punctuation follows the checkpoint |
| `verbatim_transcripts` | model-intrinsic: neither value changes output |
| `profanity_filter` | rejected when true |
| `enable_word_time_offsets` | honoured on `StreamingRecognize` when the factory declares `supports_word_time_offsets`: words on finals; otherwise, and on `Recognize`, rejected when true |
| `enable_separate_recognition_per_channel` | rejected when true (mono only) |
| `model` | honoured: empty or the served identity; any other value is rejected naming `model` |
| `speech_contexts` | accepted when no context lists a phrase, whatever its `boost`; rejected when any context lists a phrase (word boosting; `unsupported_capability`) |
| `diarization_config` | accepted when `enable_speaker_diarization` is false, whatever its other fields; rejected when it is true (`unsupported_capability`) |
| `custom_configuration` | rejected when non-empty |
| `endpointing_config` | on `StreamingRecognize`, dispositioned as End-of-utterance below states; on `Recognize`, rejected when any field is non-zero (`unsupported_capability`) |

`StreamingRecognitionConfig.interim_results` is honoured for both values. The request-level
`runtime_config` of a `StreamingRecognizeRequest` (a rider, not a `RecognitionConfig` field) is
never treated as a `RecognitionConfig` field or silently ignored. On the first message a non-empty
rider is `invalid_config_field` naming `runtime_config`, before `open`. On an audio message the one
accepted rider is `{"force_eou": "true"}`, the forced end-of-utterance that the public protocol
documents for this map (`{"force_eou": "false"}` is accepted and forces nothing): after the message's audio, the servicer flushes the resampler's lookahead
(audio leaf; no samples at 16 kHz) and feeds it in a `feed` call of its own with
`force_segment=True`, so the forced segment holds every sample the client sent. Any other key or
value is `invalid_config_field` naming `runtime_config` and is terminal: none of that message's
audio is fed, and the open lease takes `abort` then `release`. (The unary `RecognizeRequest` of the
pinned stubs has no such field.)

`verbatim_transcripts`, and `enable_automatic_punctuation` where it is not honoured, are accepted
under either value because the public `python-clients` tools send them by default (`--no-verbatim-transcripts` defaults to
off, so verbatim is requested; `--automatic-punctuation` defaults to off), and rejecting a
canonical default would break the connectivity the honest subset exists to keep. The deviation is
stated in the servicer's user-facing documentation and in the configuration RPC's description.

### Header inference

The canonical `python-clients` file tools declare no encoding: `RecognitionConfig.encoding` is left
unset and the raw file bytes, RIFF header included, are streamed as audio. So when
`encoding` is `ENCODING_UNSPECIFIED`, the format is resolved from a RIFF/WAVE header at the head of
the audio:

- the header's format code (PCM-16, mu-law, A-law), sample rate and channel count resolve the cell;
  the header bytes are stripped and never decoded as audio;
- the resolved cell is validated against the accept-matrix exactly as a declared one is; a declared
  `sample_rate_hertz` or `audio_channel_count` is a constraint the header must match;
- for streaming this is a fully validated deferred-header mode: the owner completes `open` before
  reading audio, buffers at most `max_riff_header_bytes` after `open`, and calls no `feed` until
  the cell resolves;
- unary `Recognize` resolves and validates its already-complete request before it takes a
  file-gate permit;
- no complete parseable header within the bound, or an off-matrix cell, is `unsupported_format`
  naming the fields;
- a declared non-`UNSPECIFIED` encoding is never overridden by a header;
- the `data` chunk's declared length decides how much of the stream is audio: a length of 0 or
  `0xFFFFFFFF` (the sentinels of a header written before the length was known) means "to the end
  of the stream"; any other length is explicit and truncates the audio at that many bytes; chunks
  after `data` are ignored.

### Message limits

`init_state` requires finite positive `unary_max_encoded_audio_bytes`,
`unary_max_decoded_duration_seconds`, `max_riff_header_bytes` and `grpc_config_envelope_max_bytes`.
`grpc_receive_max_bytes` equals the encoded-audio limit plus the envelope allowance. That framework
message cap applies to every request message of both RPCs: a message above it may be rejected by
gRPC itself with its native `RESOURCE_EXHAUSTED` framing error before the servicer runs, the one
exception to the stable catalog-detail rule.

The size and duration limits below are unary only. A `StreamingRecognize` message is limited only
by the framework cap and is decoded in bounded slices (audio leaf), and a stream's total duration is
unlimited unless `max_session_duration` is set. A resource or decode failure after `open` ends the
session with abnormal lease cleanup (session leaf) and its phase-table code.

### Unary `Recognize` request handling

The handler for `Recognize` runs here up to the point where it hands audio to the files leaf's path.
It processes request audio in bounded memory and performs no filesystem write, local spool or
retained upload artifact on success, rejection, cancellation, deadline or failure; client fixture
reads and test-result writes are outside this prohibition.

For `Recognize`, every encoded-size or decoded-duration overflow the handler can reach returns
`RESOURCE_EXHAUSTED` with code `request_too_large` before the handler takes a file-gate permit.
Before allocating decoded or resampled audio, the handler derives the duration from the bounded
payload bytes and the fixed-width cell of the accept-matrix (PCM16 two bytes per sample; G.711 one
byte), so conversion cannot create an unbounded second copy.

### `GetRivaSpeechRecognitionConfig`

The response is static, derived from the session factory and the accept-matrix. It lists the
served-model identity once for each pair of type and locale, because the stock Riva client scripts
(`nvidia-riva/python-clients`, `scripts/asr/transcribe_file.py` and
`transcribe_file_offline.py`) answer `--list-models` by keeping the entries whose
`parameters["type"]` is `online` (streaming) or `offline` (complete files) and grouping them by the
single `parameters["language_code"]` each entry carries:

- for each locale in the factory's `locales`, in code-point order, an entry with
  `parameters["type"] = "online"`, when the streams-enabled flag is true (the server has the
  `realtime` task);
- then, for each locale in the same order, an entry with `parameters["type"] = "offline"`, when the
  shared files-enabled flag is true (the transcription task is present and the tiny-deployment
  exception has not disabled files);
- `auto` is listed when it is a member of the factory's `locales`, and is never synthesized;
- in each entry: `language_code` set to that entry's locale (no plural `language_codes`), sample rates `8000,16000`, encodings
  `LINEAR_PCM,MULAW,ALAW`, and the model-intrinsic notes for punctuation and verbatim transcripts.

## Riva Realtime WebSocket

### WebSocket route

`attach_router` registers a WebSocket route at `/plugins/riva/v1/realtime` (vehicle leaf). Core's
`/v1/realtime` is a separate route that the frontend does not touch: a client that connects there
gets core's own realtime dialect.

The route serves a connection only when strict percent and UTF-8 decoding of its query string
yields the multiset of pairs exactly `{("intent", "transcription")}`, the query the stock client
sends. Any other query is refused: a missing or blank query, a duplicate, unsupported or additional
pair, a different value, and a query whose percent encoding or UTF-8 is malformed. The refusal is
the route handler's first step, before the ingress cap, and it closes the connection before
accepting it (an ASGI `websocket.close` with code 1008 before `websocket.accept`), so the ASGI
server rejects the handshake with HTTP 403. A refused connection is never accepted, so it reads no
client message, sends no event, creates no owner or lease, takes no ingress-cap count and is not
counted by core's WebSocket gauges, which count accepted connections. The close is a send bounded
by `response_send_timeout` (session leaf). Authentication (vehicle leaf) runs before the route, so
a handshake without a valid token is refused before accept whatever its query: with core's 401
where the ASGI server offers the WebSocket denial-response extension, otherwise with HTTP 403
(vehicle leaf, WebSocket refusal).

A connection with the served query then meets the ingress cap (Refusal before configuration,
below) and, when admitted, is served by the adapter below.

### Receive cap

The route enforces `ws_receive_max_bytes` on each connection it accepts by counting the bytes of
every received message itself; it does not depend on a server setting. It requires
`ws_receive_max_bytes` to be at least `ws_event_envelope_max_bytes` (startup check). Two sizes
apply to a received message:

- above `ws_receive_max_bytes`: the connection is closed with 1009 (an `error` carrying
  `request_too_large` precedes the close when the connection can still send);
- above `ws_event_envelope_max_bytes` but within the receive cap: before any JSON or base64
  decode, one `error` carrying `request_too_large`, then close 1009.

A frame the server's own limit rejects first may produce the server's native close 1009 without
the stable event; the route's caps hold whichever limit is lower. The bound on an
`input_audio_buffer.append` is the envelope cap: an append above `ws_event_envelope_max_bytes` is
refused as above (`request_too_large`, close 1009) before any decode, `feed` or allocation, so an
append the adapter decodes carries at most the samples that the cap's base64 payload can encode.
Before resample allocation the adapter derives that decoded sample count from the payload length
and splits the append into feeds of at most `pre_submit_max_samples` samples, which remains the
separate bound on samples outstanding at `feed`.

### Bootstrap

`POST /plugins/riva/v1/realtime/transcription_sessions` returns the default transcription-session
object shaped per the public NIM Realtime reference (the stock client posts `{}` and echoes the
result back as its first update). It carries the served-model identity, `modalities: ["text"]`,
`input_audio_format: "pcm16"`, `input_audio_params` of 16 kHz mono, `recognition_config` with
`max_alternatives: 1`, disabled `speaker_diarization` and `word_boosting`, an empty
`endpointing_config`, `client_secret: null`, and `input_audio_transcription.language` set to the
factory's `default_locale`. When `default_locale` is `None`, the language is empty and the client
must name one in its update. The route creates no owner and starts no timer. The stock client
builds this URL and the WebSocket URL by appending `/v1/...` to its `--server` argument, so it
reaches both with `--server host:port/plugins/riva` (operations leaf).

### Refusal before configuration

A connection with the served query that the ingress cap or a draining plugin (`state.draining`
set, or admission closed) refuses is handled in this order:
the adapter accepts the WebSocket, sends one `error` carrying the catalog code (`busy` with its
`authority`, or `service_unavailable`), and closes (1013 for both; see the errors leaf). It sends no
`conversation.created`, creates no owner or lease, and reads no client event. This refusal is
distinct from the query refusal above: the connection is accepted so that the client receives the
catalog code, while a refused query never opens a session dialect (errors leaf).

On a server without the `realtime` task the adapter refuses every such connection in the same way,
before the ingress cap, with `unsupported_capability` and close 1008: the code is final, while 1013
tells a client to try again. `StreamingRecognize` answers the same code as `UNIMPLEMENTED`, as
`Recognize` does where complete files are not served. The bootstrap `POST` keeps returning the
session defaults; it opens no stream.

### Events

On an admitted connection the adapter sends `conversation.created` before processing client events.
Client and server events map directly to the lease:

| Event | Mapping |
| --- | --- |
| `transcription_session.update` | first update: validate, `open`, then `transcription_session.updated`; later: only locale is mutable, through the serialized `update_locale`, acknowledged after success; other changed fields answer `config_change_rejected` (session leaf) |
| `input_audio_buffer.append` | audio leaf decode, the bounded pre-submit buffer and read-side flow control, then serialized `feed` |
| `input_audio_buffer.commit` | the first one after audio starts transcription (below); every answered one is acknowledged with `input_audio_buffer.committed`; a `commit` before any audio is not answered; none forces a sub-cadence engine step |
| `input_audio_buffer.clear` | see below; acknowledged with `input_audio_buffer.cleared` |
| `input_audio_buffer.done` | after the first `commit`, the only event that triggers final-tail flush: tail, `flush`, `finish`, `release` (session leaf); before it, the lease is released with no `flush`, no transcription event is sent and the connection closes 1000 |
| `input_audio_buffer.append` with `runtime_config` `{"force_eou": "true"}` | as `append`, then the resampler's flushed lookahead in a `feed` call of its own with `force_segment=True` (before the first `commit`, a force offset at the end of the held audio); `"false"` forces nothing; any other key or value is one `error` with `invalid_config_field` naming `runtime_config`, and none of the append is fed |
| open segment's changed text | `conversation.item.input_audio_transcription.delta` with the segment's `item_id`, carrying the segment's whole text so far; an unchanged text sends nothing |
| closed segment (`model`, `forced` or `terminal`), text not whitespace only | `conversation.item.input_audio_transcription.completed` with the segment's text, `is_last_result: false`, `usage` `{"type": "duration", "seconds": processed_samples / 16000}` and, with `recognition_config.enable_word_time_offsets`, `words_info.words[]` (`word`, `start_time` and `end_time` in milliseconds as numbers, `confidence`, `speaker_tag` 0); the next segment takes a new `item_id` |
| terminal report after release | after the terminal segment's own `completed` when it has text, exactly one `completed` with `is_last_result: true`, sent even when empty: `transcript` the concatenation of every per-utterance transcript, `words_info.words` empty, `usage` all real audio; then close 1000; a shutdown finalization sends the same events, then close 1001 (vehicle leaf) |
| transcription failure | `conversation.item.input_audio_transcription.failed` |
| protocol or session failure | `error` |

A delta carries the segment's whole text so far, which may revise the previous delta's in any
character, and is sent only when that text changed. Each closed segment with text yields one
`completed` with `is_last_result: false`, and the session ends with the one cumulative `completed`
that has `is_last_result: true`.

Transcription starts at the first `input_audio_buffer.commit` that follows audio. Before it the
owner decodes each `append` as usual and holds the 16 kHz samples instead of feeding them, at most
`realtime_precommit_max_samples` (default 480,000, 30 s). The bound counts each `append`'s whole
input samples at 16 kHz, those the resampler still delays included, and is checked before the
`append` is decoded: an `append` past it is `buffer_overflow`, close 1011, and nothing of it is
decoded or fed. The held audio, delayed samples included, counts as audio for the `commit` rule
below and as accepted audio for the first-audio and idle bounds. A forced end-of-utterance on a held `append` records the held-sample
count after it as a force offset; a force at the previous offset coalesces with it. The first
answered `commit` feeds the held audio in order, in slices of at most `pre_submit_max_samples`,
split at each force offset with `force_segment=True` on the slice that ends there; every later
`append` is fed as it arrives. A `commit` before any audio is not answered and starts nothing, so
a later one is the first. `clear` before the first `commit` also discards the held audio and its
force offsets. A session that ends before its first `commit`, by `done` or the shutdown trigger,
sends no transcription event: the lease takes `abort` and `release` with no `flush`, the receive
observer reads after `done` as after any accepted `done`, and the connection closes 1000 (`done`)
or 1001 (shutdown); a cleanup failure or a cleanup-bound expiry there is instead the stream's cause
(ING-NIMWS-031). The cumulative `completed` takes an item id of its own, after the items of the
per-utterance events. The owner holds the cumulative transcript, at
most `realtime_transcript_max_bytes` of UTF-8 (default 1,048,576); a per-utterance `completed`
that would pass it is not sent, and the connection ends with `buffer_overflow`, close 1011. Malformed JSON, a non-object or malformed envelope, an unknown
event type, or structurally invalid required fields or field types on a known event mutate no
state; the adapter emits one field-specific `error` with catalog code `invalid_event` when a response
can be serialized safely, then closes 1008. A structurally valid event carrying semantically
unsupported configuration instead takes the specific catalog code of the configuration rules below.
After `input_audio_buffer.done` the owner keeps a bounded receive observer until the final's send
begins or the shutdown trigger cancels it (session leaf). A malformed or unknown envelope it sees
keeps `invalid_event` (1008), and a message above the receive cap keeps `request_too_large` (1009);
every other client message (`append`, `clear`, `commit`, `done`, `transcription_session.update`)
fails the session with `session_terminal` and suppresses the final if its send has not begun. Once
the final's send has begun it is irrevocable and later traffic is not read.

Each Realtime owner processes accepted commands through one FIFO. Every accepted
`input_audio_buffer.append` ahead of a `clear` completes its bounded lease handoff, or before the
first `commit` its hold, before `clear` takes effect; after the first `commit` that audio
therefore survives `clear`, while held audio does not. At that point `clear` discards all audio
not yet handed to `feed`: raw-byte residual, deferred-header bytes, decoded pieces still local to
the frontend, the resampler's pending output and, before the first `commit`, the held audio and its
force offsets. It resets the resampler (FIR history, delay compensation and
lookahead) to its initial state (audio leaf), acknowledges `input_audio_buffer.cleared`, and never
cancels or rewinds audio handed to `feed`, audio the lease
accepted or model state. Clearing a partial deferred RIFF header restarts the bounded scan from
empty.

### Audio format and configuration

`input_audio_format` and `input_audio_params` are validated jointly against the accept-matrix:
`(pcm16, 16000, mono)`, `(pcm16, 8000, mono)`, `(g711_ulaw, 8000, mono)` and `(g711_alaw, 8000,
mono)`. The G.711 names are the OpenAI Realtime enum values. Every other combination, including
16 kHz G.711 or non-mono, answers `unsupported_format` naming the fields.

`input_audio_format: "none"` is the declaration the stock file-mode client sends with raw container
bytes. It is a fully validated deferred-header mode, handled as `ENCODING_UNSPECIFIED` above:
`open` first, at most `max_riff_header_bytes` buffered after it, RIFF/WAVE header resolved and
stripped, declared `input_audio_params` enforced as constraints, no `feed` until resolution,
`unsupported_format` naming the fields on failure. A declared non-`"none"` format is never
overridden by a header. `"none"` is a documented compatibility declaration of the stock client and
does not join the honoured OpenAI enum.

The first update's sections are dispositioned field for field like the gRPC table:
`recognition_config`, `speaker_diarization`, `word_boosting`, `endpointing_config`,
`custom_configuration`. `input_audio_transcription.model` is empty or the served identity;
`input_audio_transcription.language` follows the locale rule. While the factory's `default_locale`
is set, the default object round-trips without rejection; when it is `None`, the default object's
language is empty and the client must name a locale. A section becomes non-default only through
its enable toggle, non-zero windows or non-emptiness; the gRPC table's acceptance of a phrase-free
`speech_contexts` and a disabled `diarization_config` with other fields set does not extend to
these sections. A non-empty `input_audio_transcription.prompt` and `modalities` other than
`["text"]` are `invalid_config_field` naming `prompt` or `modalities`: they are scalar or
default-shaped fields, not capability sections. `id`, `object`, `client_secret` and
`provenance` are echo keys, not configuration. Unknown keys answer `invalid_config_field` naming the
dialect-native field. Rejections name the dialect's own field names.

Initial configuration is all-or-nothing: if any field is invalid, the adapter emits every field
error, calls no `open`, emits no `transcription_session.updated` and stays unconfigured, so a later
complete corrected update can succeed. The first `transcription_session.updated` means only
"configured"; it may carry the deployment's provenance object and never uses admission vocabulary.

## End-of-utterance

The model plugin's session decides where a segment ends; the frontend dispositions the client's
fields, passes them to `open`, and projects the session's segment reports (session leaf, session
protocol) onto each dialect. A factory declares what it serves with `supports_endpointing`,
`supports_word_time_offsets`, `supports_punctuation_cleanup` and `supports_strip_punctuation`; the
frontend passes an `open` option only when its flag is `True`, so a factory without the flags is
opened with `locale` alone and closes segments only at `flush`. The frontend never passes
`leading_space`, so the session keeps its default, `True`: every final after the stream's first
keeps its leading space, and the finals concatenate into the stream's transcript.

`endpointing_config`, on `StreamingRecognize` and in the first Realtime
`transcription_session.update`:

| Field | Disposition |
| --- | --- |
| `stop_history` zero or absent | the server's default (`endpointing=None`), whatever the other five fields hold; the session chooses the window |
| `stop_history` positive | accepted as a whole number of milliseconds within the protocol's `int32` range and passed as `stop_history_ms`; the session rounds it to the nearest whole frame, halves up (80 ms frames: 100 ms is one frame, 4500 ms 56), and refuses a value past its window's capacity (from 5160 ms at 80 ms frames), which the frontend answers as `unsupported_capability` naming the field |
| `stop_history` otherwise | negative, fractional, non-finite, larger than `int32`, or not a JSON number (a boolean, a string or null): `invalid_config_field`, on the first update and on every later one. Fractional and non-number values can arrive only on the Realtime route; the session takes whole milliseconds |
| `stop_threshold`, `start_history`, `start_threshold`, `stop_history_eou`, `stop_threshold_eou` | accepted and ignored, whatever their value: no value reaches the session; the Realtime echo leaves them out, and a later update that changes them changes nothing |

A factory that does not declare `supports_endpointing` answers a positive `stop_history` with
`unsupported_capability` naming the section. The Realtime adapter echoes the accepted `endpointing_config`
in `transcription_session.updated` (its `stop_history` when not zero, the ignored fields left out); a later update that changes `stop_history` to another well-formed value (a section without `stop_history` leaves it unchanged; the echo and the comparison use the client's value, not the session's rounding to whole frames), or
changes `enable_word_time_offsets` or `enable_automatic_punctuation`, answers
`config_change_rejected`, since options hold for the stream's life; a malformed `stop_history`
gets its field error alone. `turn_detection` stays
an unknown key.

Both routes open the session with `punctuation_cleanup=True` when the factory declares it; no
client field selects it. Both open it with `strip_punctuation=True` when the factory declares
`supports_strip_punctuation` and the client's `enable_automatic_punctuation` is false, the default
of both dialects, so a client that omits the field gets text without punctuation,
lowercased. A forced end-of-utterance (`force_eou`, above) closes the open segment at the end of the audio the message carried; the session pads to the unit boundary and counts only
real samples in `processed_samples`. A forced report with empty text adds no result on gRPC and
sends nothing on Realtime; the next final starts a new segment either way. Every stream ends with
exactly one terminal final, empty when no text remains: on gRPC one `is_final=true` result, on
Realtime the cumulative `completed` of a session that reached its first `commit`.

The frontend's part is validated by the seam conformance suite, whose adapter scripts the engine's
end-of-utterance tokens and per-label values, and by dialect tests on scripted segment reports;
never by golden parity, since the NeMo reference model has no endpointing. The dialect
tests also check the wire shapes.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
| --- | --- | --- | --- |
| One leaf for the gRPC facet | `Recognize`'s wire handling here, its execution path in the files leaf | Split the facet between streaming and files | A facet belongs to exactly one leaf, and the servicer, field table, limits and header inference are shared by both RPCs; the files leaf owns what is specific to complete files |
| Stubs | `nvidia-riva-client` generated stubs, pinned | Vendored codegen | The canonical client and the servicer then share one proto artifact; one fewer build step |
| Streaming cadence | The model plugin's; the frontend passes none | A frontend constant; a `custom_configuration` key | The lookahead is the model's setting; Riva documents no key for it; one cadence for both streaming surfaces |
| Configuration listing shape | One entry per type and locale, types `online` and `offline`, singular `language_code` | One entry per type listing every locale in `language_codes`; type `streaming` | The stock scripts select `online` or `offline` entries and group them by the singular `language_code`; the online filter excludes `streaming`, and a plural `language_codes` leaves the grouping key empty |
| `verbatim_transcripts`, punctuation | `verbatim_transcripts` accepted under either value; `enable_automatic_punctuation` honoured on streams where the factory can strip, else accepted under either value | Reject the non-default | The canonical tools send a value by default; rejecting a default breaks the stock client; a false field asks for text without punctuation, so the session strips it, and its `strip_punctuation` also lowercases |
| Streaming response framing | One response per request message after the first, written after `feed` returns for all of its audio, results possibly empty; one finalization response | One response per report; responses only when a report has text | NVIDIA's public streaming client (`nvidia-riva/cpp-clients`, `riva/clients/asr/streaming_recognize_client.cc`, `PostProcessResults`) pairs response i with request i and prints latency only when the response count equals the audio request count or that count plus one; NVIDIA's public Python client skips responses without results; one response per message keeps both clients and asrbench's `riva-grpc` latency comparable |
| Empty `speech_contexts`, disabled diarization | On gRPC, accepted when no context lists a phrase, and a `diarization_config` with `enable_speaker_diarization` false; both are unset in meaning. Realtime keeps its section rule | Reject any non-empty list or any set field; relax the Realtime sections too | The public streaming client always sends one `SpeechContext`, with no phrases and `boost` 10 unless boosted words are given, and a `diarization_config` with `max_speaker_count` 4 and diarization off unless asked; neither asks for a capability. The Realtime sections keep their rule, which keeps the change to the dialect whose stock client needs it |
| Streaming request-level rider | `runtime_config` accepted only as `{"force_eou": "true"}` or `{"force_eou": "false"}` on audio messages; anything else rejected | Ignore unknown keys | The public protocol documents `force_eou` for this map; rejecting every other key keeps the honest subset |
| Receive cap | The route counts bytes and closes 1009 | Read the ASGI server's limit and fail if smaller; set the server limit | A plugin cannot set the ASGI server's frame limit and the server does not expose it uniformly; counting makes the cap independent of server settings. The server's own limit still bounds what arrives before the count |
| WebSocket `none` format | Deferred-header mode, outside the honoured enum | Honour as an OpenAI enum value | It is a client-specific declaration; keeping it separate keeps the OpenAI enum exact |
| Deltas and `completed` | The segment's whole text in each delta, sent when it changed; one `completed` per closed segment with text and one cumulative terminal `completed` with `is_last_result: true` | Suffix deltas; a terminal `completed` with the last segment only | A whole-text delta stays true when the session revises an interim; the stock client keeps only the last `completed` as its final transcript (`riva/client/realtime.py`), so the terminal one must hold the whole stream |
| `clear` and resampler state | Discard all audio not yet handed to `feed` and reset the resampler to its initial state | Continuity across `clear` (keep FIR history and delayed samples) | `clear` means discard what is buffered; delayed samples surviving it would reach the engine after the client asked to discard them |
| Traffic after `done` | A bounded receive observer until the final's send begins; observed traffic fails with `session_terminal` | Stop reading at `done`; let traffic race the close | Reading only between calls makes the outcome depend on timing; an observer gives one testable result |
| Message limits | Framework cap for both RPCs; size and duration limits for `Recognize` only | Apply the unary limits to streams | A stream's duration is open-ended by design; `max_session_duration` is the option that bounds it |
| `commit` | Transcription starts at the first `commit` after audio; audio before it is held, up to a bound | Advisory `commit`; force a step | Holding keeps the client's forces in place; the cadence stays the model's |
| Large legal messages | Split into feeds of at most the pre-submit bound, reads paused while feeding | Reject a message above the bound with `buffer_overflow` | A client may legally send a large message; rejecting it would turn framing choices into errors; `buffer_overflow` stays reserved at this layer |
| RIFF `data` length | 0 and `0xFFFFFFFF` mean to end of stream; an explicit length truncates; later chunks ignored | Trust the declared length; reject unknown length | Writers that stream a WAV cannot know the length; a declared length is a promise about the file |
| Admission refusal | Accept, `error`, close 1013, no `conversation.created` | Deny the upgrade; send `conversation.created` first | The client must receive the catalog code, and a session that was never admitted should not be announced |
| Realtime path | A WebSocket route at `/plugins/riva/v1/realtime` | A dispatcher middleware claiming `/v1/realtime?intent=transcription` ahead of core's route | Core's `/v1/realtime` would behave differently depending on which plugins are loaded; the namespace leaves core's route untouched and the stock client reaches it through `--server` |
| Any query other than exactly `intent=transcription` | Refused before accept: close before `websocket.accept`, which the ASGI server answers with HTTP 403; no owner or lease | Accept, send `error`, close 1008; an HTTP denial response carrying a catalog body; pass to core's route | No session dialect is open, so there is no event to carry a code, and accepting would count a connection that is never served; a denial body needs the ASGI WebSocket denial-response extension, which not every server offers (the authentication refusal uses it only where present; vehicle leaf), and the stock client does not read a refused handshake's body; a different route is not the client's request |
| Bootstrap default locale | The factory's `default_locale` | Always `auto` | The default is the model's to define |
| End-of-utterance | The session closes segments; the frontend dispositions fields and projects reports | Frontend-side segmentation | Segmentation needs the decoder's labels and state, which only the model plugin has; the frontend keeps the wire contract |
| `audio_processed` and `confidence` | `audio_processed` on every result, from the report's `processed_samples`; alternative `confidence` 1.0 on an interim and on a final with text, 0.0 on an empty final; word `confidence` from the report | `audio_processed` on finals only; an alternative confidence derived from the words | The proto defines `audio_processed` as the audio processed so far; the session reports the real samples its completed units hold, so the value excludes padding and audio still pending |

## Open Questions & Future Decisions

### Deferred
1. The second end-of-utterance pass (`stop_history_eou`, `stop_threshold_eou`) and threshold
   values other than the build defaults; trigger: the session serves them.
2. Whether `GetRivaSpeechRecognitionConfig` should list unsupported features explicitly, if stock
   clients need it.
3. A Realtime `provenance` object in `transcription_session.updated`: its contents are the
   deployment's own identifiers (operations leaf); whether stock clients need it is unconfirmed.

## References

- Riva protocol: `nvidia-riva/common` (`riva/proto/riva_asr.proto`); generated stubs in
  `nvidia-riva-client` 2.26.0 (`riva/client/proto`).
- Stock clients: `nvidia-riva/python-clients` (`riva/client/asr.py`, `riva/client/argparse_utils.py`,
  `riva/client/realtime.py`, `scripts/asr/`), checked at commit `5bb8bd6`.
- Public Speech NIM Realtime and ASR documentation.
- Model plugin: `pdtgct/vllm-nemotron-asr-streaming-plugin` (`docs/intent/session/`).
- Session leaf (owner, bounds, finalization), audio leaf (decode), errors leaf (catalog), files
  leaf (`Recognize` execution), vehicle leaf (listener, namespace and authentication), operations
  leaf (stock-client `--server`).
