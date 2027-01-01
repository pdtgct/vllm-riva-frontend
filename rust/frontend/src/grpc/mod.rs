// SPDX-License-Identifier: Apache-2.0

//! The Riva gRPC surface: `nvidia.riva.asr.RivaSpeechRecognition`, with gRPC
//! health and server reflection, on the frontend's own listener.

mod linger;
mod recognize;
mod stream;
mod validate;

use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tokio_util::sync::CancellationToken;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};
use tracing::info;
use vllm_riva_proto::asr::riva_speech_recognition_config_response::Config;
use vllm_riva_proto::asr::riva_speech_recognition_server::{
    RivaSpeechRecognition, RivaSpeechRecognitionServer,
};
use vllm_riva_proto::asr::{
    RecognizeRequest, RecognizeResponse, RivaSpeechRecognitionConfigRequest,
    RivaSpeechRecognitionConfigResponse, StreamingRecognizeRequest, StreamingRecognizeResponse,
};
use vllm_riva_proto::{ASR_SERVICE_NAME, FILE_DESCRIPTOR_SET};

use crate::Frontend;
use crate::config::seconds;
use crate::grpc::linger::Lingering;

/// How long a stream's last status may take to reach its client once the
/// drain's grace has ended.
const STATUS_FLUSH: Duration = Duration::from_secs(1);

const MODEL_INTRINSIC_NOTE: &str = "on streams, enable_automatic_punctuation=false (the default) \
    removes punctuation and lowercases the text where the model supports it; otherwise \
    punctuation follows the checkpoint. verbatim_transcripts is model-intrinsic: either value is \
    accepted, and transcripts are never re-normalized";

struct RivaService {
    frontend: Arc<Frontend>,
}

#[tonic::async_trait]
impl RivaSpeechRecognition for RivaService {
    type StreamingRecognizeStream = ReceiverStream<Result<StreamingRecognizeResponse, Status>>;

    async fn streaming_recognize(
        &self,
        request: Request<Streaming<StreamingRecognizeRequest>>,
    ) -> Result<Response<Self::StreamingRecognizeStream>, Status> {
        let deadline = stream::rpc_deadline(request.metadata());
        let admission = self.frontend.admit().map_err(|error| error.to_status())?;
        // One response in flight: the session is not asked for more while
        // the client has not taken the last one.
        let (responses, receiver) = mpsc::channel(1);
        let frontend = Arc::clone(&self.frontend);
        tokio::spawn(async move {
            frontend.serve_stream(request.into_inner(), responses, deadline).await;
            drop(admission);
        });
        Ok(Response::new(ReceiverStream::new(receiver)))
    }

    async fn recognize(
        &self,
        request: Request<RecognizeRequest>,
    ) -> Result<Response<RecognizeResponse>, Status> {
        let deadline = stream::rpc_deadline(request.metadata());
        self.frontend
            .recognize(request.into_inner(), deadline)
            .await
            .map(Response::new)
            .map_err(|error| error.to_status())
    }

    /// The static description of the served model: one entry per type and
    /// locale, the shape the stock `--list-models` scripts group by.
    async fn get_riva_speech_recognition_config(
        &self,
        _request: Request<RivaSpeechRecognitionConfigRequest>,
    ) -> Result<Response<RivaSpeechRecognitionConfigResponse>, Status> {
        let frontend = &self.frontend;
        let entry = |kind: &str, locale: &String| Config {
            model_name: frontend.served_model.clone(),
            parameters: [
                ("type", kind),
                ("language_code", locale),
                ("sample_rates", "8000,16000"),
                ("encodings", "LINEAR_PCM,MULAW,ALAW"),
                ("notes", MODEL_INTRINSIC_NOTE),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value.to_owned()))
            .collect(),
        };
        let locales = frontend.factory.locales();
        let model_config = ["online", "offline"]
            .into_iter()
            .flat_map(|kind| locales.iter().map(move |locale| entry(kind, locale)))
            .collect();
        Ok(Response::new(RivaSpeechRecognitionConfigResponse {
            model_config,
        }))
    }
}

/// Serve the Riva gRPC surface on `listener` until `shutdown` is cancelled
/// and the drain that follows has ended.
///
/// When `shutdown` is cancelled the frontend stops admitting, health reports
/// `NOT_SERVING` and every open stream finalizes as if its client had
/// half-closed. Whatever is still running `grace` later ends with
/// `UNAVAILABLE`. During the drain a closing connection discards what its
/// client still sends, so that no reply is lost to a connection reset.
///
/// Once no stream or file is left, the drain waits at most five seconds more
/// for the connections, and never past the grace. Connections that are still
/// open then, such as one with a health `Watch`, are left behind.
/// The session factory must stay usable until this returns.
pub async fn serve(
    frontend: Arc<Frontend>,
    listener: TcpListener,
    shutdown: CancellationToken,
    grace: Duration,
) -> Result<(), tonic::transport::Error> {
    let config = &frontend.config;
    let (health_reporter, health) = tonic_health::server::health_reporter();
    health_reporter.set_serving::<RivaSpeechRecognitionServer<RivaService>>().await;
    let reflection = |builder: tonic_reflection::server::Builder<'static>| {
        builder
            .register_encoded_file_descriptor_set(FILE_DESCRIPTOR_SET)
            .register_encoded_file_descriptor_set(tonic_health::pb::FILE_DESCRIPTOR_SET)
    };
    let reflection_v1 = reflection(tonic_reflection::server::Builder::configure())
        .build_v1()
        .expect("the embedded descriptor sets decode");
    let reflection_v1alpha = reflection(tonic_reflection::server::Builder::configure())
        .build_v1alpha()
        .expect("the embedded descriptor sets decode");
    let service = RivaSpeechRecognitionServer::new(RivaService {
        frontend: Arc::clone(&frontend),
    })
    .max_decoding_message_size(config.grpc_receive_max_bytes);

    let local_addr = listener.local_addr().ok();
    info!(address = ?local_addr, service = ASR_SERVICE_NAME, "serving Riva gRPC");
    let drain = {
        let (frontend, shutdown) = (Arc::clone(&frontend), shutdown.clone());
        async move {
            shutdown.cancelled().await;
            frontend.begin_drain();
            health_reporter
                .set_not_serving::<RivaSpeechRecognitionServer<RivaService>>()
                .await;
        }
    };
    let grace_ended = CancellationToken::new();
    // A client may still be sending as its connection closes.
    let connections = TcpListenerStream::new(listener).map({
        let drain = linger::Drain {
            begun: shutdown.clone(),
            grace_ended: grace_ended.clone(),
        };
        move |stream| stream.map(|stream| Lingering::new(stream, drain.clone()))
    });
    let serve = Server::builder()
        .http2_keepalive_interval(config.grpc_keepalive_seconds.map(seconds))
        .add_service(service)
        .add_service(health)
        .add_service(reflection_v1)
        .add_service(reflection_v1alpha)
        .serve_with_incoming_shutdown(connections, drain);
    tokio::pin!(serve);

    // Connections without a stream or file to serve hold the drain only briefly.
    let idle = {
        let (frontend, shutdown) = (Arc::clone(&frontend), shutdown.clone());
        async move {
            shutdown.cancelled().await;
            // Nothing is admitted from here on.
            frontend.begin_drain();
            frontend.streams.close();
            frontend.streams.wait().await;
            tokio::time::sleep(linger::LINGER).await;
        }
    };
    // The grace bounds every stream and file, not only the gRPC calls: the
    // listener can finish while an HTTP session still runs.
    let grace_timer = tokio::spawn({
        let grace_ended = grace_ended.clone();
        async move {
            shutdown.cancelled().await;
            tokio::time::sleep(grace).await;
            grace_ended.cancel();
        }
    });
    let result = tokio::select! {
        result = &mut serve => result,
        () = idle => Ok(()),
        () = grace_ended.cancelled() => {
            frontend.stopping.cancel();
            // Each remaining stream ends with its status; then the listener
            // is dropped with whatever is left.
            tokio::time::timeout(STATUS_FLUSH, &mut serve).await.unwrap_or(Ok(()))
        }
    };
    frontend.streams.close();
    tokio::select! {
        () = frontend.streams.wait() => {}
        () = grace_ended.cancelled() => frontend.stopping.cancel(),
    }
    // A session told to stop ends with its status; one that cannot send it,
    // to a client that has stopped reading, is left behind.
    let _ = tokio::time::timeout(STATUS_FLUSH, frontend.streams.wait()).await;
    // Nothing is left to serve; a connection left behind stops waiting too.
    grace_timer.abort();
    grace_ended.cancel();
    result
}
