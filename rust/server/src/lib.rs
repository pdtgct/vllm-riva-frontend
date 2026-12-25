// SPDX-License-Identifier: Apache-2.0

//! vLLM's Rust frontend with the Riva speech surface.
//!
//! The binary is `vllm-rs` with one frontend extension: beside vLLM's own
//! routes it serves the Riva gRPC surface of [`vllm_riva_frontend`] from
//! Nemotron ASR streaming sessions ([`session`]) on the server's engine.

pub mod checkpoint;
pub mod engine;
pub mod extension;
pub mod realtime;
pub mod session;
