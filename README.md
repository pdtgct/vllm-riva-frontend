# vLLM Riva frontend

`vllm-riva-frontend` is a [vLLM](https://github.com/vllm-project/vllm) endpoint plugin that lets
clients written for NVIDIA Riva and Speech NIM use an ASR model served by `vllm serve`, unchanged.
One `vllm serve` process, with this plugin and a streaming model plugin installed, serves:

- **Riva gRPC**: `nvidia.riva.asr.v1.RivaSpeechRecognition` (`StreamingRecognize`, `Recognize`,
  `GetRivaSpeechRecognitionConfig`), with gRPC health and reflection, on its own listener;
  compatible with the public [`nvidia-riva-client`](https://github.com/nvidia-riva/python-clients)
  and any client generated from the public Riva protos;
- **Riva Realtime WebSocket** at `/plugins/riva/v1/realtime?intent=transcription`, with the session
  bootstrap at `POST /plugins/riva/v1/realtime/transcription_sessions`, on the HTTP port; the stock
  Riva Realtime client reaches it with `--server host:port/plugins/riva`;
- **complete files** at `POST /plugins/riva/v1/audio/transcriptions`: the transcription request and
  response of core's route, behind the frontend's ingress cap, file gate, request guard and bounded
  in-memory multipart parser; with a model plugin that takes long files, also files above vLLM's
  upload and duration limits, which go through a disk
  ([deployment guide](docs/deployment.md#files-above-vllms-limits));
- the NIM **operational routes** `/plugins/riva/v1/health/ready`, `/plugins/riva/v1/health/live`,
  `/plugins/riva/v1/version` and `/plugins/riva/v1/metadata`.

Every HTTP and WebSocket route is under `/plugins/riva/v1/`; core's routes, including `/v1/realtime`
and `POST /v1/audio/transcriptions`, are unchanged.

Streams run on the session factory the model plugin publishes. Complete files run on the factory's
`transcribe_file` when the factory offers it (one input-driven stream per file, answered per
utterance), and on core's transcription service otherwise. The plugin creates no second engine and adds no code to vLLM. It does not
define transport security: under core's `--api-key`, the frontend applies core's token check to
every HTTP and WebSocket request under `/plugins/riva/`, and the gRPC listener is secured at the
network layer.

## Requirements

- A vLLM build carrying RFC 2 (endpoint plugins, `vllm-project/vllm#65546`; readiness and drain,
  `#67294`, when present) and the core the model plugin needs: RFC 1's persistent state, D4
  input-driven streams and `token_values` (`vllm-project/vllm#74077`), as on `pdtgct/vllm`
  `stage2-d4-token-values-20261214` at `fab1cba836` (`vllm/v1/engine/async_llm.py`,
  `StreamAdmissionError` in `vllm/v1/engine/exceptions.py`), the release core of both model
  plugins below. A core with stream deadlines (the stream admission of `#67375`) is outside the
  support boundary. The package declares no dependency on vLLM: the host environment supplies it,
  and startup checks the capabilities it needs.
- A model plugin that publishes a session factory in the `vllm_riva_frontend.session_factories`
  entry-point group. Two exist ([Model plugins](#model-plugins)).
- A Python version vLLM supports (below).

The seam conformance suite checks the session-factory obligations of the session design: a
`release` that returns once the generation task has ended, at most one cancellation request per
generation task apart from teardown, and the `retirement_failed` refusal after an unestablished
retirement. A factory qualifies only once its own seam conformance run against the same release
passes.

This repository is a development preview and is not published to PyPI. Install a tagged release
from git:

```bash
pip install "git+https://github.com/pdtgct/vllm-riva-frontend.git@v0.5.0rc3"
```

A model plugin's tests install the seam conformance suite, the separate distribution
`vllm-riva-frontend-dev` with no runtime role, from the same tag as the frontend. It requires the
frontend at exactly its version, and no index carries the frontend, so install both from the tag
in one command:

```bash
pip install \
  "git+https://github.com/pdtgct/vllm-riva-frontend.git@<tag>" \
  "git+https://github.com/pdtgct/vllm-riva-frontend.git@<tag>#subdirectory=dev"
```

In a `pyproject.toml`, list the same two direct references, at the same tag, among the test
dependencies.

The GitHub release notes for the tag give the full pinned recipe: the vLLM build and the model
plugin version it was tested with.

## Model plugins

| Model plugin | Model | Entry point for `VLLM_PLUGINS` | How it streams |
| --- | --- | --- | --- |
| [`vllm-nemotron-asr-streaming-plugin`](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin) ([quick start](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin/blob/main/docs/quickstart.md)) | [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | `nemotron_asr_streaming` | Cache-aware: it keeps encoder caches and decoder state between chunks. It serves endpointing. |
| [`vllm-parakeet-unified-plugin`](https://github.com/pdtgct/vllm-parakeet-unified-plugin) ([quick start](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/quickstart.md)) | [`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b), English | `parakeet_unified` | Buffered: it keeps a window of recent audio and decoder state, and runs the encoder over the window for each chunk. It serves no endpointing, so a stream has one final, when it ends. A second mode serves complete files only. |

One server process serves one model. The Parakeet Unified plugin installs the Nemotron plugin as a
dependency and does not need `nemotron_asr_streaming` in `VLLM_PLUGINS`.

## Supported Python versions

The plugin is imported into vLLM's interpreter, so it declares vLLM's range. A version is
`supported` when CI runs the test suite on it; the others in the range are declared but not yet
verified.

<!-- @spec ING-EP-022 -->

| Python | Status |
| --- | --- |
| 3.11 | supported |
| 3.12 | supported |
| 3.13 | declared-but-unverified |
| 3.14 | declared-but-unverified |

## Serve

Install the frontend and the model plugin into the vLLM environment, allowlist both and pass the
frontend's options through `--additional-config` under the key `riva_frontend`. The deployment
guide, [`docs/deployment.md`](docs/deployment.md), has the full command for the Nemotron plugin, the
changes for the Parakeet Unified plugin, the settings the command depends on and their reasons.

Clients select the served model by its primary identity: the first name `--served-model-name`
gives (or the model path when it is unset). Riva gRPC and the Realtime WebSocket accept only that
name; the file route validates `model` as core's route does.

## Compatibility scope

The streaming and `Recognize` surfaces accept mono PCM16 at 8 or 16 kHz and mono G.711 μ-law and
A-law at 8 kHz; 8 kHz input is resampled to 16 kHz with a pinned resampler whose identifier
`/plugins/riva/v1/metadata` reports. Other formats, translation, diarization and word boosting are
refused explicitly, naming the field; on Riva gRPC a `speech_contexts` entry with no phrases and a
`diarization_config` with diarization off ask for nothing and are accepted, as NVIDIA's public
streaming client sends both by default.

Riva `StreamingRecognize` answers every audio message with exactly one response, written once the
model has processed the message's audio: the finals the message closed and, with
`interim_results` true, the open segment's latest text as one interim. A message that produces
neither gets a response with no results, and half-close gets one response with the remaining
finals. A stream of N audio messages therefore carries N + 1 responses, which NVIDIA's public
streaming client needs to report latency.

Streams carry one final per utterance when the model plugin's session factory serves endpointing:
`endpointing_config.stop_history` sets the end-of-utterance window, rounded half-up to 80 ms frames
and refused from 5160 ms (0 means the server default); the other endpointing fields are accepted
and ignored. `runtime_config` `{"force_eou": "true"}` on an audio message or Realtime `append`
closes the utterance at once, `{"force_eou": "false"}` forces nothing, and
`enable_word_time_offsets` adds word times and confidences to each final. A factory that does not
serve an option refuses it, naming the field, except `force_eou`, which is then ignored. Every
stream ends with one terminal final, empty when no text remains.

On the Realtime WebSocket, transcription starts at the first `input_audio_buffer.commit`: audio
appended before it is held, at most `realtime_precommit_max_samples`, and a session that ends
before it sends no transcription event. Each delta carries the open utterance's whole text and is
sent when that text changed; each utterance ends with its own `completed`, and the last
`completed`, with `is_last_result: true`, carries the stream's whole transcript.

On streams, `enable_automatic_punctuation` is honoured when the model plugin's factory can strip
punctuation: false, the default of both dialects, gives text without punctuation and lowercased.
`verbatim_transcripts` (`enable_verbatim_transcripts` in the Realtime dialect), and
`enable_automatic_punctuation` on `Recognize`, are accepted under either value and do not change
the output: punctuation and normalization follow the checkpoint. Complete files decode greedily, so the file route refuses
beam search, completion limits and non-default sampling fields.

When the model plugin's factory transcribes complete files itself (`supports_transcribe_file`),
`Recognize` answers one result per utterance, with word times when `enable_word_time_offsets` is
set and the factory serves them; `endpointing_config` stays refused on `Recognize`. The file route
then refuses `prompt`, `hotwords`, `to_language`, `srt`, `vtt` and `diarized_json`, and a
`language` that does not match the locale (with no `vllm_xargs.locale`, a `language` selects the
served locale with that language). An unserved `model` answers 400 here, where core's route
answers 404. Its `verbose_json` has one segment per utterance, whose `seek` is the segment's
start in whole seconds, as core's own `verbose_json` counts it, not OpenAI's 10 ms frames;
`avg_logprob`, `temperature` (0.0), `tokens` (empty) and `no_speech_prob` (null) are not
computed on this stream-packed file path. `stream=true` answers one event with the whole text,
then usage when asked, then `[DONE]`; token counts in usage are 0.

Every failure the frontend raises carries a stable error code: in the gRPC status details, in the
Realtime `error` event, and in core's HTTP error shape on the file route. Some refusals carry no
code and answer as the framework or core does: an HTTP request under `/plugins/riva/` while
authentication is still initializing (503, `{"error": "Service Unavailable"}`) or refused by it
(401, `{"error": "Unauthorized"}`); a WebSocket handshake under `/plugins/riva/` while
authentication is still initializing or refused by it, which is never accepted: it gets that 503
or 401 response through the ASGI WebSocket denial-response extension when the server offers it,
and otherwise a close before accept, which the server answers with HTTP 403 and no body; a
Realtime connection whose query is not exactly `intent=transcription` (refused before accept,
HTTP 403, no body); an unknown path under `/plugins/riva/` (404, or a WebSocket closed before
accept); a gRPC message above the receive cap (gRPC's native `RESOURCE_EXHAUSTED`); the status the
listener stop gives an RPC that has not sent its own; and core's own errors on the file route, in
core's shape unchanged.

## Documentation

- [`docs/deployment.md`](docs/deployment.md): the serve command and its settings.
- [`docs/high-level-design.md`](docs/high-level-design.md) and the leaf designs under
  [`docs/intent/`](docs/intent): the normative design and specifications.

## License and development

Licensed under the [Apache License 2.0](LICENSE).

Install the locked development environment with `uv sync --group dev`. The tests need a vLLM tree
carrying RFC 2 on `PYTHONPATH`. The default `pytest` command runs the complete suite and enforces
package line coverage above 90%; during a focused edit, use `pytest --no-cov PATH_OR_NODE_ID`.
