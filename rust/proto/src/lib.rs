// SPDX-License-Identifier: Apache-2.0

//! Messages and gRPC bindings generated from the public Riva protocol
//! definitions of `nvidia-riva/common` (MIT, see `riva/LICENSE`).

/// `nvidia.riva`: the audio encodings and the request id.
pub mod riva {
    tonic::include_proto!("nvidia.riva");

    /// `nvidia.riva.asr`: the `RivaSpeechRecognition` service.
    pub mod asr {
        tonic::include_proto!("nvidia.riva.asr");
    }
}

pub use riva::{AudioEncoding, asr};

/// The encoded `FileDescriptorSet` of the definitions, for server reflection.
pub const FILE_DESCRIPTOR_SET: &[u8] = tonic::include_file_descriptor_set!("riva_descriptor");

/// The full name of the ASR service, as health checks and reflection name it.
pub const ASR_SERVICE_NAME: &str = "nvidia.riva.asr.RivaSpeechRecognition";
