// SPDX-License-Identifier: Apache-2.0

//! The frontend's options and their defaults.

use std::net::SocketAddr;
use std::time::Duration;

use serde::Deserialize;

use crate::audio::RESAMPLER_ID;

/// The frontend's options. Every option has a default, so an empty object is
/// a complete configuration; an unknown key is an error.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FrontendConfig {
    /// The address of the Riva gRPC listener.
    pub grpc_bind: SocketAddr,
    /// The largest gRPC request message.
    pub grpc_receive_max_bytes: usize,
    /// The interval of HTTP/2 keepalive pings; off when unset.
    pub grpc_keepalive_seconds: Option<f64>,
    /// The largest encoded audio of one `Recognize` request.
    pub unary_max_encoded_audio_bytes: usize,
    /// The longest decoded audio of one `Recognize` request.
    pub unary_max_decoded_duration_seconds: f64,
    /// How many bytes a deferred RIFF/WAVE header may span.
    pub max_riff_header_bytes: usize,
    /// How many streams and complete files the frontend serves at once.
    pub load_shed_max_sessions: usize,
    /// How many complete files run at once; the rest wait.
    pub max_concurrent_files: usize,
    /// How long a complete file waits for its turn.
    pub file_gate_wait_timeout: f64,
    /// The most samples handed to a session in one call.
    pub pre_submit_max_samples: usize,
    /// How long a stream may take to send its configuration.
    pub preconfiguration_timeout: f64,
    /// How long a configured stream may take to send its first audio.
    pub first_audio_timeout: f64,
    /// How long a stream may go without sending audio.
    pub session_idle_timeout: f64,
    /// How long one session call may take.
    pub session_call_timeout: f64,
    /// How long the final tail may take.
    pub session_finalization_timeout: f64,
    /// The longest stream; unbounded when unset.
    pub max_session_duration: Option<f64>,
    /// The largest Realtime WebSocket message.
    pub ws_receive_max_bytes: usize,
    /// The largest Realtime event, read before any JSON or base64 decode.
    pub ws_event_envelope_max_bytes: usize,
    /// The most 16 kHz samples a Realtime connection holds before its first
    /// `input_audio_buffer.commit`.
    pub realtime_precommit_max_samples: usize,
    /// The largest cumulative transcript of one Realtime connection.
    pub realtime_transcript_max_bytes: usize,
    /// The largest body of a file-route request.
    pub http_multipart_envelope_max_bytes: usize,
    /// The largest `Content-Type` header value of a file-route request.
    pub http_content_type_max_bytes: usize,
    /// The most parts of a file-route request.
    pub http_multipart_max_parts: usize,
    /// The largest value of one text part of a file-route request.
    pub http_text_field_max_bytes: usize,
    /// How long a file-route request's body may take to arrive.
    pub http_body_read_timeout: f64,
    /// How long one file-route transcription may run once it holds its
    /// permit; `max(300, 2 * unary_max_decoded_duration_seconds)` when
    /// unset.
    pub file_execution_timeout: Option<f64>,
    /// How long one response may wait for the client to take it.
    pub response_send_timeout: f64,
    /// The deployment's image, as the metadata route shows it.
    pub deployment_image: String,
    /// The deployment's source pin, as the metadata route shows it.
    pub pin: String,
    /// The deployment's precision policy, as the metadata route shows it.
    pub precision_policy: String,
    /// The resampler, as the metadata route shows it; only the built-in one.
    pub resampler_identifier: String,
}

impl Default for FrontendConfig {
    fn default() -> Self {
        Self {
            grpc_bind: SocketAddr::from(([0, 0, 0, 0], 50051)),
            grpc_receive_max_bytes: 33_619_968,
            grpc_keepalive_seconds: None,
            unary_max_encoded_audio_bytes: 33_554_432,
            unary_max_decoded_duration_seconds: 600.0,
            max_riff_header_bytes: 1_048_576,
            load_shed_max_sessions: 64,
            max_concurrent_files: 1,
            file_gate_wait_timeout: 30.0,
            pre_submit_max_samples: 65_536,
            preconfiguration_timeout: 30.0,
            first_audio_timeout: 10.0,
            session_idle_timeout: 45.0,
            session_call_timeout: 45.0,
            session_finalization_timeout: 30.0,
            max_session_duration: None,
            ws_receive_max_bytes: 16_777_216,
            ws_event_envelope_max_bytes: 8_388_608,
            realtime_precommit_max_samples: 480_000,
            realtime_transcript_max_bytes: 1_048_576,
            http_multipart_envelope_max_bytes: 33_816_576,
            http_content_type_max_bytes: 4_096,
            http_multipart_max_parts: 32,
            http_text_field_max_bytes: 4_096,
            http_body_read_timeout: 120.0,
            file_execution_timeout: None,
            response_send_timeout: 60.0,
            deployment_image: "unspecified".to_owned(),
            pin: "unspecified".to_owned(),
            precision_policy: "fp32-bringup-v1".to_owned(),
            resampler_identifier: RESAMPLER_ID.to_owned(),
        }
    }
}

/// Every problem of a configuration, so one start reports them all.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid riva frontend configuration: {}", failures.join("; "))]
pub struct ConfigError {
    pub failures: Vec<String>,
}

impl FrontendConfig {
    /// Parse a JSON object of options and validate it.
    pub fn from_json(json: &str) -> Result<Self, ConfigError> {
        let config: Self = serde_json::from_str(json).map_err(|error| ConfigError {
            failures: vec![error.to_string()],
        })?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut failures = Vec::new();
        let mut positive = |name: &str, ok: bool| {
            if !ok {
                failures.push(format!("{name} must be positive and finite"));
            }
        };
        let seconds = |value: f64| value.is_finite() && value > 0.0;
        positive("grpc_receive_max_bytes", self.grpc_receive_max_bytes > 0);
        positive(
            "grpc_keepalive_seconds",
            self.grpc_keepalive_seconds.is_none_or(seconds),
        );
        positive(
            "unary_max_encoded_audio_bytes",
            self.unary_max_encoded_audio_bytes > 0,
        );
        positive(
            "unary_max_decoded_duration_seconds",
            seconds(self.unary_max_decoded_duration_seconds),
        );
        positive("max_riff_header_bytes", self.max_riff_header_bytes > 0);
        positive("load_shed_max_sessions", self.load_shed_max_sessions > 0);
        positive("max_concurrent_files", self.max_concurrent_files > 0);
        positive(
            "file_gate_wait_timeout",
            seconds(self.file_gate_wait_timeout),
        );
        // One resampled input sample is two output samples.
        positive("pre_submit_max_samples", self.pre_submit_max_samples >= 2);
        positive(
            "preconfiguration_timeout",
            seconds(self.preconfiguration_timeout),
        );
        positive("first_audio_timeout", seconds(self.first_audio_timeout));
        positive("session_idle_timeout", seconds(self.session_idle_timeout));
        positive("session_call_timeout", seconds(self.session_call_timeout));
        positive(
            "session_finalization_timeout",
            seconds(self.session_finalization_timeout),
        );
        positive(
            "max_session_duration",
            self.max_session_duration.is_none_or(seconds),
        );
        positive("response_send_timeout", seconds(self.response_send_timeout));
        for (name, value) in [
            (
                "http_multipart_envelope_max_bytes",
                self.http_multipart_envelope_max_bytes,
            ),
            (
                "http_content_type_max_bytes",
                self.http_content_type_max_bytes,
            ),
            ("http_multipart_max_parts", self.http_multipart_max_parts),
            ("http_text_field_max_bytes", self.http_text_field_max_bytes),
        ] {
            positive(name, value > 0);
        }
        positive(
            "http_body_read_timeout",
            seconds(self.http_body_read_timeout),
        );
        positive(
            "file_execution_timeout",
            self.file_execution_timeout.is_none_or(seconds),
        );
        positive("ws_receive_max_bytes", self.ws_receive_max_bytes > 0);
        positive(
            "ws_event_envelope_max_bytes",
            self.ws_event_envelope_max_bytes > 0,
        );
        positive(
            "realtime_precommit_max_samples",
            self.realtime_precommit_max_samples > 0,
        );
        positive(
            "realtime_transcript_max_bytes",
            self.realtime_transcript_max_bytes > 0,
        );
        if self.ws_receive_max_bytes < self.ws_event_envelope_max_bytes {
            failures.push(
                "ws_receive_max_bytes must be at least ws_event_envelope_max_bytes".to_owned(),
            );
        }
        if self.unary_max_encoded_audio_bytes > self.grpc_receive_max_bytes {
            failures.push(
                "unary_max_encoded_audio_bytes must not exceed grpc_receive_max_bytes".to_owned(),
            );
        }
        for (option, value) in [
            ("deployment_image", &self.deployment_image),
            ("pin", &self.pin),
            ("precision_policy", &self.precision_policy),
            ("resampler_identifier", &self.resampler_identifier),
        ] {
            failures.extend(provenance_failure(option, value));
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(ConfigError { failures })
        }
    }
}

/// Why a value cannot be published as this deployment's provenance.
// @spec ING-EP-052
fn provenance_failure(option: &str, value: &str) -> Option<String> {
    let bare_hex = (8..=64).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_hexdigit());
    if value.is_empty() {
        Some(format!("{option} must be a non-empty string"))
    } else if value != value.trim() {
        Some(format!("{option} must not carry surrounding whitespace"))
    } else if value.contains("://") {
        Some(format!("{option} must not be a registry reference (://)"))
    } else if option != "pin" && bare_hex {
        // A commit SHA is the deployment's own pin; elsewhere a bare hex token
        // would present a profile hash as the deployment's identity.
        Some(format!("{option} must not be a bare hexadecimal token"))
    } else if option == "resampler_identifier" && value != RESAMPLER_ID {
        Some(format!(
            "{option} must be the built-in resampler {RESAMPLER_ID:?}, not {value:?}"
        ))
    } else {
        None
    }
}

impl FrontendConfig {
    /// The bound on one file-route transcription.
    pub(crate) fn file_execution_bound(&self) -> Duration {
        let derived = (2.0 * self.unary_max_decoded_duration_seconds).max(300.0);
        seconds(self.file_execution_timeout.unwrap_or(derived))
    }
}

/// A validated option in seconds as a [`Duration`].
pub(crate) fn seconds(value: f64) -> Duration {
    Duration::from_secs_f64(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_object_is_the_defaults() {
        assert_eq!(
            FrontendConfig::from_json("{}"),
            Ok(FrontendConfig::default())
        );
    }

    #[test]
    fn every_failure_is_reported_at_once() {
        let error = FrontendConfig::from_json(
            r#"{"session_idle_timeout": 0, "load_shed_max_sessions": 0,
                "unary_max_encoded_audio_bytes": 99999999}"#,
        )
        .unwrap_err();
        assert_eq!(
            error.failures,
            [
                "load_shed_max_sessions must be positive and finite",
                "session_idle_timeout must be positive and finite",
                "unary_max_encoded_audio_bytes must not exceed grpc_receive_max_bytes",
            ]
        );
        assert!(FrontendConfig::from_json(r#"{"grpc_port": 1}"#).is_err());
    }

    #[test]
    fn provenance_is_the_deployments_own_identifiers() {
        let error = FrontendConfig::from_json(
            r#"{"deployment_image": "https://registry/image", "pin": "0123abcd",
                "precision_policy": "0123abcd", "resampler_identifier": "other"}"#,
        )
        .unwrap_err();
        assert_eq!(
            error.failures,
            [
                "deployment_image must not be a registry reference (://)",
                "precision_policy must not be a bare hexadecimal token",
                "resampler_identifier must be the built-in resampler \"scipy-poly-v1\", not \"other\"",
            ]
        );
    }
}
