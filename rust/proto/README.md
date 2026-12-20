# vllm-riva-proto

Rust bindings for the public Riva ASR protocol. The definitions under `riva/proto/` are copied
unchanged from [`nvidia-riva/common`](https://github.com/nvidia-riva/common) at commit `71df982`
and keep its MIT license (`riva/LICENSE`). `build.rs` compiles them with `protox`, so the build
needs no `protoc`.
