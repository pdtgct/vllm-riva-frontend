// SPDX-License-Identifier: Apache-2.0

//! The error catalog: stable codes and their projection into each dialect.
//!
//! One catalog of codes is projected mechanically into Riva gRPC statuses,
//! Realtime WebSocket closes and HTTP statuses, so a failure means the same
//! thing on every surface.

use std::fmt;

use crate::session::{SessionError, SessionFailure, SessionRefusal};

/// A stable catalog code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Code {
    ServiceUnavailable,
    Busy,
    IdleTimeout,
    FinalizationTimeout,
    ConfigurationTimeout,
    RequestTimeout,
    RequestTooLarge,
    ProtocolOrder,
    InvalidConfigField,
    UnsupportedCapability,
    UnknownLocale,
    UnsupportedFormat,
    InvalidAudio,
    BufferOverflow,
    Internal,
}

impl Code {
    /// The code as clients read it, at the head of every error text.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ServiceUnavailable => "service_unavailable",
            Self::Busy => "busy",
            Self::IdleTimeout => "idle_timeout",
            Self::FinalizationTimeout => "finalization_timeout",
            Self::ConfigurationTimeout => "configuration_timeout",
            Self::RequestTimeout => "request_timeout",
            Self::RequestTooLarge => "request_too_large",
            Self::ProtocolOrder => "protocol_order",
            Self::InvalidConfigField => "invalid_config_field",
            Self::UnsupportedCapability => "unsupported_capability",
            Self::UnknownLocale => "unknown_locale",
            Self::UnsupportedFormat => "unsupported_format",
            Self::InvalidAudio => "invalid_audio",
            Self::BufferOverflow => "buffer_overflow",
            Self::Internal => "internal",
        }
    }

    /// The gRPC status of the code.
    pub fn grpc_status(self) -> tonic::Code {
        match self {
            Self::ServiceUnavailable => tonic::Code::Unavailable,
            Self::Busy | Self::RequestTooLarge | Self::BufferOverflow => {
                tonic::Code::ResourceExhausted
            }
            Self::IdleTimeout => tonic::Code::Aborted,
            Self::FinalizationTimeout | Self::ConfigurationTimeout | Self::RequestTimeout => {
                tonic::Code::DeadlineExceeded
            }
            Self::ProtocolOrder => tonic::Code::FailedPrecondition,
            Self::InvalidConfigField
            | Self::UnknownLocale
            | Self::UnsupportedFormat
            | Self::InvalidAudio => tonic::Code::InvalidArgument,
            Self::UnsupportedCapability => tonic::Code::Unimplemented,
            Self::Internal => tonic::Code::Internal,
        }
    }

    /// The HTTP status of the code.
    pub fn http_status(self) -> u16 {
        match self {
            Self::ServiceUnavailable | Self::Busy => 503,
            Self::IdleTimeout | Self::ConfigurationTimeout | Self::RequestTimeout => 408,
            Self::FinalizationTimeout => 504,
            Self::RequestTooLarge | Self::BufferOverflow => 413,
            Self::ProtocolOrder
            | Self::InvalidConfigField
            | Self::UnknownLocale
            | Self::UnsupportedFormat
            | Self::InvalidAudio => 400,
            Self::UnsupportedCapability => 501,
            Self::Internal => 500,
        }
    }

    /// The default detail of the code.
    fn description(self) -> &'static str {
        match self {
            Self::ServiceUnavailable => "the service is not available",
            Self::Busy => "the server is at capacity; retry later",
            Self::IdleTimeout => "no audio was accepted within the idle bound",
            Self::FinalizationTimeout => "finalization did not complete within its bound",
            Self::ConfigurationTimeout => "configuration did not complete within its bound",
            Self::RequestTimeout => "the request exceeded its time bound",
            Self::RequestTooLarge => "the request exceeds a size limit",
            Self::ProtocolOrder => "a message arrived out of protocol order",
            Self::InvalidConfigField => "a configuration field is invalid",
            Self::UnsupportedCapability => "the capability is not served",
            Self::UnknownLocale => "the locale is not served",
            Self::UnsupportedFormat => "the audio format is not supported",
            Self::InvalidAudio => "the audio cannot be decoded",
            Self::BufferOverflow => "a buffer limit was exceeded",
            Self::Internal => "an internal error occurred",
        }
    }
}

/// Whose limit a [`Code::Busy`] refusal reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Authority {
    /// The frontend's own ingress cap or file gate.
    LoadShed,
    /// The engine refused the stream.
    Provider,
}

impl Authority {
    fn as_str(self) -> &'static str {
        match self {
            Self::LoadShed => "load_shed",
            Self::Provider => "provider",
        }
    }
}

/// A failure carrying one catalog code, projected by every surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontendError {
    pub code: Code,
    pub detail: String,
    /// The request fields at fault, by their dialect names, in order.
    pub fields: Vec<&'static str>,
    /// Set on [`Code::Busy`] only.
    pub authority: Option<Authority>,
}

impl FrontendError {
    /// An error with the code's default detail.
    pub fn new(code: Code) -> Self {
        Self::with_detail(code, code.description())
    }

    pub fn with_detail(code: Code, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
            fields: Vec::new(),
            authority: None,
        }
    }

    /// An error about one request field; the detail leads with its name.
    pub fn field(code: Code, field: &'static str, detail: impl fmt::Display) -> Self {
        Self::with_detail(code, format!("{field}: {detail}")).with_fields([field])
    }

    /// A refusal at one of the frontend's own limits.
    pub fn load_shed(detail: impl Into<String>) -> Self {
        Self {
            authority: Some(Authority::LoadShed),
            ..Self::with_detail(Code::Busy, detail)
        }
    }

    pub fn with_fields(mut self, fields: impl IntoIterator<Item = &'static str>) -> Self {
        self.fields = fields.into_iter().collect();
        self
    }

    /// The gRPC status: `<code>: <detail>`, then `(fields: a, b)` when the
    /// error names fields.
    pub fn to_status(&self) -> tonic::Status {
        tonic::Status::new(self.code.grpc_status(), self.to_string())
    }
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.code.as_str())?;
        // A busy error leads with its authority on every surface.
        if let Some(authority) = self.authority {
            write!(f, "authority: {}; ", authority.as_str())?;
        }
        f.write_str(&self.detail)?;
        if !self.fields.is_empty() {
            write!(f, " (fields: {})", self.fields.join(", "))?;
        }
        Ok(())
    }
}

impl std::error::Error for FrontendError {}

impl From<SessionError> for FrontendError {
    fn from(error: SessionError) -> Self {
        match error {
            SessionError::Refused(refusal) => match refusal {
                SessionRefusal::Locale => Self::new(Code::UnknownLocale),
                SessionRefusal::Capacity => Self {
                    authority: Some(Authority::Provider),
                    ..Self::with_detail(Code::Busy, "the engine refused the stream")
                },
                SessionRefusal::Endpointing { message } => {
                    Self::field(Code::InvalidConfigField, "endpointing_config", message)
                }
                SessionRefusal::Unavailable { message } => {
                    Self::with_detail(Code::ServiceUnavailable, message)
                }
            },
            SessionError::Failed(failure) => match failure {
                SessionFailure::Expired => {
                    Self::with_detail(Code::IdleTimeout, "the engine ended an idle stream")
                }
                SessionFailure::EngineDead => {
                    Self::with_detail(Code::ServiceUnavailable, "the engine is dead")
                }
                SessionFailure::InputCapacity => Self::with_detail(
                    Code::BufferOverflow,
                    "the session's input limit was exceeded",
                ),
                SessionFailure::OutputCapacity => Self::with_detail(
                    Code::BufferOverflow,
                    "the session's output (transcript) limit was exceeded",
                ),
                SessionFailure::Other { message } => {
                    Self::with_detail(Code::Internal, format!("the session failed: {message}"))
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_text_names_code_authority_and_fields() {
        let busy = FrontendError::load_shed("64 streams are open");
        assert_eq!(
            busy.to_string(),
            "busy: authority: load_shed; 64 streams are open"
        );
        assert_eq!(busy.to_status().code(), tonic::Code::ResourceExhausted);

        let field = FrontendError::field(
            Code::InvalidConfigField,
            "model",
            "this server serves \"a\"",
        );
        assert_eq!(
            field.to_string(),
            "invalid_config_field: model: this server serves \"a\" (fields: model)"
        );
    }
}
