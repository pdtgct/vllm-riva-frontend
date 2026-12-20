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

`proto`, `frontend` and `nemotron` form one workspace and build on their own.
`server` links vLLM's Rust frontend and is a workspace of its own.

## How the extension works

`vllm-riva-rs` is `vllm-rs` with these additions, through the extension
entry point of vllm-project/vllm#74422 and the core branch
`rust-frontend-engine-extension`:

1. It registers the plugin's tokenizer mode and the checkpoint's model type
   as a speech model, so `vllm serve` and `frontend --dry-run` accept the
   model and the flags it is served with. `vllm-rs` without the extension
   refuses the model at startup.
2. Its server callback takes a handle to the running server, reaches the
   engine-core client through it, and serves the Riva gRPC surface on its own
   listener. The frontend's HTTP routes (under `/plugins/riva/v1/`) join the
   server's router. A session is one persistent-state stream on the engine: each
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
its engine client until the extension drops the handle. A Riva surface that
cannot start stops the process.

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
point, the server handle, and persistent-state streams in the Rust
engine-core client. The repository is private, so Cargo fetches it with the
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

Not yet verified: a run against the Python engine with the model plugin, and
a stock Riva client against the binary. A first run on a GPU (2026-12-20)
built the binary on Linux and started it under `vllm serve`, and stopped
before it served a stream, for three reasons, each since fixed and not yet
rerun on a GPU:

- `vllm serve` refused to start a Rust frontend for a model that supports
  transcription. The launcher now passes the fact to the binary, which
  refuses the model unless an extension registered it.
- The binary refused the checkpoint as multimodal, because
  `processor_config.json` names a feature extractor. A registered speech
  model now loads with no multimodal spec.
- The model plugin's `main` runs on the release core
  (`stage2-d4-token-values-20261214`), and this binary needs the core that
  `rust-frontend-engine-extension` is built on. The plugin branch
  `port/rebased-core-20261220` builds its state spec for either core.

On `/v1/realtime`, three behaviors differ from the Python route. The server
sends one `transcription.delta` for each audio append that brought tokens,
where Python sends one for each engine output. A `session.update` whose
language has no served locale is refused with `invalid_language`, where
Python fails the next commit. The usage's `prompt_tokens` is 1, which has
not been compared with the Python route.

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
