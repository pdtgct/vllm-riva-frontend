# Rust Riva frontend

An alternative to the Python frontend in this repository: the Riva speech
surface served from vLLM's Rust frontend (`vllm-rs`). The Python package is
unchanged and remains the reference.

## Layout

| Crate | Owns |
| --- | --- |
| `proto` (`vllm-riva-proto`) | The Riva protocol bindings, built from `nvidia-riva/common`. |
| `frontend` (`vllm-riva-frontend`) | The Riva gRPC surface: request validation, audio decode, the error catalog, and the `Session` and `SessionFactory` traits it serves from. It knows no model and no engine. |
| `nemotron` (`vllm-riva-nemotron`) | Nemotron ASR streaming session logic with no I/O: the audio packer, frame arithmetic, endpointing options, label vocabulary, segmenter, and the checkpoint card. `tests/parity.rs` holds it to the Python session code on 200 recorded streams. |
| `server` (`vllm-riva-server`, binary `vllm-riva-rs`) | The composition: `vllm-rs` with one frontend extension that serves the Riva surface from Nemotron sessions on the server's engine. |

The Rust server serves the Nemotron model only. The Parakeet Unified plugin
works with the Python frontend and has no adapter here.

`proto`, `frontend` and `nemotron` form one workspace and build on their own.
`server` links vLLM's Rust frontend and is a workspace of its own.

## How the extension works

`vllm-riva-rs` is `vllm-rs` with these additions, through the extension
entry point of vllm-project/vllm#74422 and the core branch
`rust-frontend-engine-extension`:

1. It registers the plugin's tokenizer mode, a processor spec that declares
   no chat media for the checkpoint's model type, and the capability it
   serves for that model type: speech-to-text. The Python launcher passes
   the model's capabilities (`transcription`, `persistent_state`) to the
   binary. A binary that has not declared a capability that needs routes
   refuses the model at startup, so `vllm-rs` without the extension refuses
   this model, and `vllm serve` and `frontend --dry-run` with it accept it.
2. Its server callback reads the same capability list and refuses a model
   the Riva surface has no service for. It takes a handle to the running
   server and serves the Riva gRPC surface on its own listener. The handle
   keeps nothing of the server alive; each session takes a lease on the
   server and reaches the engine-core client through the lease. The
   frontend's HTTP routes (under `/plugins/riva/v1/`) join the server's
   router. A session is one persistent-state stream on the engine: each
   audio unit is one stream input, and each completion report becomes a
   segment report.
3. It registers the model as the server's realtime model, so the server's
   own `/v1/realtime` and `/plugins/riva/v1/realtime` are served together
   from one session factory. The server owns the `/v1/realtime` protocol; a
   transcription there is one stream with endpointing disabled, as on the
   Python route.
4. It adds the Riva surface to the server's `/ready`. `/ready` answers 200
   once the engine is connected and healthy and the Riva listener serves,
   and 503 during shutdown.

A session call that finds the engine dead ends the frontend's readiness,
closes admission, and shuts the server down.

The Riva listener drains on the server's shutdown signal. The server keeps
its engine client until the last session has returned its lease, or until
its shutdown deadline. A Riva surface that cannot start stops the process.

The `frontend` crate is generic over its session factory and names no
model. The `server` crate chooses the factory in one place (`ModelAdapter`
in `server/src/extension.rs`); the Nemotron ASR streaming adapter is the
only one today.

The extension has no command-line flags of its own, because the `vllm-rs`
command line is closed. `VLLM_RIVA_CONFIG` names a JSON file of frontend
options (`grpc_bind` and the limits in `frontend/src/config.rs`); unset,
every option has its default.

## Building

The self-contained crates:

```bash
cargo test --workspace
```

The binary builds against the branch `rust-frontend-engine-extension` of
`pdtgct/vllm`, pinned by commit in `server/Cargo.toml`: the extension entry
point, the server handle and its leases, the model's capabilities, and
persistent-state streams in the Rust engine-core client. The repository is private, so Cargo fetches it with the
git command line:

```bash
CARGO_NET_GIT_FETCH_WITH_CLI=true cargo build --manifest-path server/Cargo.toml
```

## Status

Verified: the gRPC surface against a mock session; session logic against the
Python session code; the engine session against a scripted engine; checkpoint
loading against a synthetic checkpoint; `frontend --dry-run` on the binary.

vLLM's Python decoder reads the session's requests
(`server/tests/python_wire.rs`, run with `--ignored`), and a session runs
through the engine-core client's ZMQ transport against a mock engine
(`server/tests/zmq.rs`).

On an NVIDIA A40 (2026-12-20), one `vllm serve` on the core at `de35ef185b`
(the first run at `0545f81c45`) with the model plugin at `bfd501a4e5`, compiled, with the default graph and
scheduling settings, served the same probes through this binary and then
through the Python frontend:

- The stock Riva Python client's 144 `StreamingRecognize` runs returned the
  same responses from both frontends: every transcript, word time,
  confidence and `audio_processed` value is equal.
- The 16 Riva Realtime runs returned the same events in the same order; three
  runs differ in the last digits of a word confidence (at most 3e-8).
- `/v1/realtime` returned the same text and usage as the Python route for
  three recordings (English and Chinese), `prompt_tokens` 1 included, with
  one `transcription.delta` fewer per recording.
- During the 222 s of engine startup nothing listened on the HTTP port;
  `/health`, `/ready` and the Riva readiness route then answered 200 in the
  same second, because the binary listens once it has connected the engine.

The run found three defects, each fixed with a test or a rerun:

- vLLM's Rust server served connections without upgrades, so a WebSocket
  closed after its handshake.
- Riva streams were opened without the punctuation cleanup rules that the
  Python frontend applies to every stream.
- The server waited out its shutdown deadline (60 s, where the Python
  frontend stopped in 6 s), because the session factory kept the server's
  handle. The engine now gives the handle up once the Riva listener has
  drained, and a second run on an A40 stopped in 9 s with the engine client
  shut down.

A review of the core additions and this extension by two models
(2026-12-20) then found lifecycle defects that the runs above had not
exercised. Each is fixed with a test that fails without the fix, and a
third A40 run on the core at `7861675e30` checked the first three:

- An open `/v1/realtime` connection was outside the server's drain and held
  the server to its shutdown deadline. On `SIGTERM` an idle connection and
  one with a transcription in progress now close with code 1001, and an idle
  Riva Realtime connection with 1012, all within 0.4 s; the process stopped
  in 10 s.
- The Riva surface followed only the caller's shutdown token, so it kept
  serving when the server shut itself down. With the engine process killed,
  the binary now exits with status 1 within a second and both ports close.
- A Riva surface that could not start ended the process with status 0. With
  the gRPC port taken, the process now exits with status 1 and names the
  address.
- The drain's grace did not bound an HTTP session when no gRPC call was
  open.
- A caller that stopped waiting for a stream admission could leave an
  admitted stream in the engine with no owner, and a client abort ended a
  stream with a closed-stream error.

On an NVIDIA A40 (2026-12-23), four servers on one pod, two with this binary
at `6ed26335` and two with the Python frontend from the same commit, all on
the core at `a061a0d88f` and the model plugin at `7c5fc06` with
`--max-num-seqs 256`, served a public Riva streaming client at 1, 64 and
128 streams of 160 ms chunks:

- Transcripts were equal: on 384 LibriSpeech test-clean files each Rust
  server differed from the first Python server on one utterance, as the
  second Python server did, and word error rate was 0.0276 to 0.0277 on all
  four. Every server answered 26 audio messages with 27 responses.
- The client's median response latency was lower with this binary in five
  of six cells and unchanged beyond the round's bound in one. At 128 streams
  it fell from 132.0 ms to 122.0 ms at the host's own clock setting and from
  85.1 ms to 78.3 ms with the CPU clocks held high; at 64 streams from
  108.4 ms to 99.4 ms and from 54.3 ms to 53.4 ms (no change).
- At 64 and 128 streams this process used 0.09 to 0.30 of a core, and the
  Python API server 0.43 to 0.99.

With a stand-in engine and no GPU (see below), the release binary served
256 and 384 slots of back-to-back clips with no failed stream, on 0.23 and
0.31 of a laptop core. `load_shed_max_sessions` defaults to 64 and bounds
the streams the frontend holds, so it is the one setting to raise for more;
a slot's next clip can open before its last one ends, so allow twice the
slots. The frontend sets no HTTP/2 stream limit.

Not yet verified on a GPU: the file route, an engine that dies during a
stream, and more than 128 concurrent streams.

On `/v1/realtime`, the server sends one `transcription.delta` for each
engine output that carries tokens, as the Python route does, while audio
still arrives. One behavior differs from the Python route: a
`session.update` whose language has no served locale is refused with
`invalid_language`, where Python fails the next commit.

The Linux build needs the OpenSSL headers (`libssl-dev` on Debian and
Ubuntu). The Realtime bootstrap and WebSocket
routes and the file route are tested against a scripted session.

The file route decodes RIFF/WAVE uploads on the accept-matrix only; the
Python frontend decodes every container the host's audio loader reads. A
field value of the wrong type is refused with the frontend's own
`invalid_config_field` error, where the Python route answers with the host's
validation error.

The frontend's HTTP routes apply the host's API-key check; the gRPC surface
applies none, as in the Python frontend.

## Measuring the frontend's CPU without a GPU

`server/examples` holds three tools for the frontend's own CPU cost. The measurement runs the release binary as
`vllm serve` runs it, with an engine that computes nothing:

- `standin_engine.rs` joins the frontend's engine sockets, grants every stream and answers each unit of audio at its
  next step (20 ms by default) with one label on every second unit of a stream. The labels are not a transcript.
- `grpc_load.rs` sends paced `StreamingRecognize` clips on a number of slots, opening a slot's next clip when the last
  clip's audio is written.
- `supervise.py` binds the listeners, starts the three processes and prints the CPU time the frontend used during the
  load and the stand-in's CPU time.

From `rust/server`:

```
CARGO_NET_GIT_FETCH_WITH_CLI=true cargo build --release --bin vllm-riva-rs --examples
python3 examples/supervise.py --frontend target/release/vllm-riva-rs \
    --engine target/release/examples/standin_engine --load target/release/examples/grpc_load \
    --model <checkpoint directory> --streams 128 --seconds 60
```

The stand-in speaks the engine protocol of the pinned vLLM revision. Latency and throughput from such a run say
nothing about a real engine.

