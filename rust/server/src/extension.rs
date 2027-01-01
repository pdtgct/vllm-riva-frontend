// SPDX-License-Identifier: Apache-2.0

//! The Riva surface as an extension of vLLM's Rust frontend.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use async_trait::async_trait;
use llm_multimodal::registry::{ModelRegistryError, RegistryResult};
use llm_multimodal::{
    Modality, ModelMetadata, ModelProcessorSpec, PreprocessedEncoderInputs, PromptReplacement,
    TokenId,
};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;
use tracing::{error, info};
use vllm_chat::{ModelCapability, ModelRegistry};
use vllm_engine_core_client::protocol::output::EngineCoreOutput;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_riva_frontend::http::FrontendSlot;
use vllm_riva_frontend::session::{SessionError, SessionFailure, SessionRefusal};
use vllm_riva_frontend::{Frontend, FrontendConfig, SessionFactory, grpc, http};
use vllm_server::{Server, ServerConfig, ServerHandle, ServerLease};

use crate::checkpoint::Checkpoint;
use crate::engine::{EngineStream, StreamEngine};
use crate::realtime::{EngineDead, NemotronRealtime, RealtimeSlot};
use crate::session::NemotronFactory;

/// The environment variable that names a JSON file of [`FrontendConfig`]
/// options. Unset, every option has its default.
// TODO: take the options as command-line flags once an extension can declare
// its own (vllm-project/vllm#74449).
pub const CONFIG_ENV: &str = "VLLM_RIVA_CONFIG";

/// The tokenizer mode the Nemotron ASR streaming plugin is served with.
const TOKENIZER_MODE: &str = "nemotron_asr_streaming";

/// The `model_type` of the Nemotron ASR streaming checkpoint's config.
const MODEL_TYPE: &str = "nemotron3_5_asr";

/// The Nemotron ASR streaming checkpoint as vLLM's chat routes see it: a
/// model that takes no media in a chat message. Its audio enters through the
/// Riva surface and `/v1/realtime`, whose sessions build engine requests
/// themselves.
struct NoChatMedia;

fn no_chat_media<T>() -> RegistryResult<T> {
    Err(ModelRegistryError::UnsupportedModel(
        "the model takes no media in a chat message".to_string(),
    ))
}

impl ModelProcessorSpec for NoChatMedia {
    fn name(&self) -> &'static str {
        MODEL_TYPE
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata.config_model_type() == Some(MODEL_TYPE)
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        no_chat_media()
    }

    fn placeholder_token_id(&self, _metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        no_chat_media()
    }

    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::new())
    }

    fn prompt_replacements(
        &self,
        _metadata: &ModelMetadata,
        _preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        Ok(Vec::new())
    }
}

/// The model families this binary serves beside vLLM's own.
///
/// The Nemotron ASR streaming checkpoint has no chat template: its sessions
/// build engine requests themselves, so its tokenizer mode names no renderer
/// of its own. The binary declares that it serves the checkpoint's
/// speech-to-text, which vLLM's Rust frontend has no routes for.
pub fn register_models(registry: &mut ModelRegistry) {
    registry.renderers.alias(TOKENIZER_MODE, "hf");
    registry.multimodal.register(&NoChatMedia);
    registry.served.serve(MODEL_TYPE, ModelCapability::Transcription);
}

/// How long before the server's shutdown deadline the Riva grace ends. After
/// the grace each session is told to stop and has two status flushes to end;
/// one whose client takes no status, or whose admission is still pending, is
/// left behind. A shutdown timeout of at most the margin leaves no grace.
const DRAIN_MARGIN: Duration = Duration::from_secs(3);

/// The engine of the running server.
///
/// The handle keeps nothing of the server alive. Each stream holds a lease
/// on the server until the stream is dropped, and [`serve`] holds one until
/// the Riva listener has drained or its grace has ended, so the server shuts
/// its engine client down once both have been returned.
struct ServerEngine(ServerHandle);

fn shutting_down() -> SessionError {
    SessionRefusal::Unavailable {
        message: "the server is shutting down".to_string(),
    }
    .into()
}

#[async_trait]
impl StreamEngine for ServerEngine {
    async fn open(
        &self,
        admission: EngineCoreRequest,
    ) -> Result<Box<dyn EngineStream>, SessionError> {
        let lease = self.0.lease().ok_or_else(shutting_down)?;
        let client = lease.engine_core_client().expect("checked when the Riva surface started");
        let stream = client.open(admission).await?;
        Ok(Box::new(LeasedStream {
            stream,
            _lease: lease,
        }))
    }
}

/// A stream and the lease that keeps its engine client. The stream is
/// dropped first.
struct LeasedStream {
    stream: Box<dyn EngineStream>,
    _lease: ServerLease,
}

#[async_trait]
impl EngineStream for LeasedStream {
    async fn send(&mut self, input: EngineCoreRequest) -> Result<(), SessionFailure> {
        self.stream.send(input).await
    }

    async fn close(&mut self, close: EngineCoreRequest) -> Result<(), SessionFailure> {
        self.stream.close(close).await
    }

    async fn next(&mut self) -> Result<Option<EngineCoreOutput>, SessionFailure> {
        self.stream.next().await
    }
}

/// What a model gives the Riva surface: the sessions its services run on and,
/// when it has one, its implementation of vLLM's `/v1/realtime`.
///
/// The frontend crate is generic over the session factory. This is where the
/// binary chooses the factory from what the launcher reports of the model.
struct ModelAdapter {
    sessions: Arc<dyn SessionFactory>,
    realtime: NemotronRealtime,
}

/// Refuse a model the Riva surface has no service for. The surface serves
/// speech recognition on persistent-state streams.
fn check_capabilities(capabilities: &[ModelCapability]) -> Result<()> {
    for needed in [
        ModelCapability::Transcription,
        ModelCapability::PersistentState,
    ] {
        if !capabilities.contains(&needed) {
            bail!(
                "the Riva surface serves speech recognition on persistent-state streams; the \
                 launcher reports no {needed} for this model"
            );
        }
    }
    Ok(())
}

fn frontend_config() -> Result<FrontendConfig> {
    let Some(path) = std::env::var_os(CONFIG_ENV) else {
        return Ok(FrontendConfig::default());
    };
    let json = std::fs::read_to_string(&path)
        .with_context(|| format!("failed to read {CONFIG_ENV} {}", path.display()))?;
    Ok(FrontendConfig::from_json(&json)?)
}

/// Serve the Riva surface beside the server's own routes, and the model on
/// the server's own `/v1/realtime`.
///
/// The frontend's HTTP routes join the server's own; they answer "not ready"
/// until the Riva surface serves, and so does the server's `/ready`. The Riva
/// listener starts once the server has connected its engine, and drains when
/// `shutdown` is cancelled or the server shuts itself down. A Riva surface
/// that stops serving or that finds the engine dead cancels `shutdown`: the
/// process serves both surfaces or neither. One that cannot start, or whose
/// listener fails, also fails the server, so the process exits with an error.
pub fn riva_extension(server: Server, shutdown: CancellationToken) -> Result<Server> {
    let riva = frontend_config()?;
    let config = server.config().clone();
    check_capabilities(&config.model_capabilities)?;
    let (handle_tx, handle_rx) = oneshot::channel();
    let slot = FrontendSlot::default();
    let routes = slot.clone();
    let realtime = RealtimeSlot::default();
    let server = server.realtime_model({
        let realtime = realtime.clone();
        move |_server| Arc::new(realtime)
    });
    let server = server.task(async move {
        let served = serve(riva, config, handle_rx, slot, realtime, shutdown.clone()).await;
        match &served {
            // The server shuts down once it has taken the error.
            Err(error) => error!(error = format!("{error:#}"), "the Riva surface failed"),
            Ok(()) => shutdown.cancel(),
        }
        served
    });
    let ready = routes.clone();
    let server = server.ready_when(move || ready.is_ready());
    Ok(server.router_extension_with_server(move |router, handle| {
        // The receiver is gone only if the Riva task has already failed.
        let server = handle.clone();
        let _ = handle_tx.send(handle);
        // The server guards its own prefixes only: the frontend's routes
        // apply the same API-key check themselves.
        router.merge(http::router(
            routes,
            Arc::new(move |headers| server.is_authorized(headers)),
        ))
    }))
}

async fn serve(
    riva: FrontendConfig,
    config: ServerConfig,
    handle: oneshot::Receiver<ServerHandle>,
    slot: FrontendSlot,
    realtime: RealtimeSlot,
    shutdown: CancellationToken,
) -> Result<()> {
    let checkpoint = Checkpoint::resolve(&config).await?;
    let listener = TcpListener::bind(riva.grpc_bind)
        .await
        .with_context(|| format!("failed to bind the Riva gRPC address {}", riva.grpc_bind))?;
    let handle = tokio::select! {
        handle = handle => handle.ok(),
        () = shutdown.cancelled() => None,
    };
    let Some(handle) = handle else {
        // The server ended before it built its router.
        return Ok(());
    };
    let Some(lease) = handle.lease() else {
        // The server shut down before the Riva surface started.
        return Ok(());
    };
    if lease.engine_core_client().is_none() {
        bail!(
            "the Riva surface needs a server that drives engine core itself; this server \
             was given another Llm"
        );
    }
    let names = lease.served_model_names();
    let served_model = names.first().cloned().context("the server serves no model name")?;
    let grace = config.shutdown_timeout.saturating_sub(DRAIN_MARGIN);
    // The server aborts this task once no lease is left. A session returns its
    // lease before its last reply has reached the client, so the listener's
    // drain needs one of its own. Without a grace there is no drain to protect.
    let lease = (!grace.is_zero()).then_some(lease);
    // The server also shuts itself down, when its engine dies or one of its
    // listeners fails; the Riva surface drains on either signal.
    let stop = CancellationToken::new();
    tokio::spawn({
        let (shutdown, draining, stop) =
            (shutdown.clone(), handle.draining().clone(), stop.clone());
        async move {
            tokio::select! {
                () = shutdown.cancelled() => {}
                () = draining.cancelled() => {}
            }
            stop.cancel();
        }
    });
    // The margin after the grace is the sessions' and the engine client's.
    let _lease = AbortOnDropHandle::new(tokio::spawn({
        let stop = stop.clone();
        async move {
            stop.cancelled().await;
            tokio::time::sleep(grace).await;
            drop(lease);
        }
    }));
    let dead = Arc::new(OnceLock::<Arc<Frontend>>::new());
    let adapter = nemotron(Arc::new(ServerEngine(handle)), checkpoint, {
        let dead = Arc::clone(&dead);
        Arc::new(move || {
            if let Some(frontend) = dead.get() {
                frontend.engine_dead();
            }
        })
    })?;
    let frontend = Frontend::new(riva, served_model, adapter.sessions);
    let _ = dead.set(Arc::clone(&frontend));
    realtime.set(adapter.realtime);
    slot.set(Arc::clone(&frontend));
    info!("the Riva surface is ready");
    let serving = grpc::serve(Arc::clone(&frontend), listener, stop, grace);
    tokio::pin!(serving);
    let served = tokio::select! {
        result = &mut serving => result,
        () = frontend.faulted() => {
            // @spec ING-EP-111
            error!("a Riva session found the engine dead; shutting the server down");
            shutdown.cancel();
            serving.await
        }
    };
    Ok(served?)
}

/// The adapter of the Nemotron ASR streaming checkpoint.
fn nemotron(
    engine: Arc<dyn StreamEngine>,
    checkpoint: Checkpoint,
    engine_dead: EngineDead,
) -> Result<ModelAdapter> {
    let factory = Arc::new(NemotronFactory::new(
        engine,
        checkpoint.card,
        checkpoint.vocabulary,
    )?);
    Ok(ModelAdapter {
        sessions: Arc::clone(&factory) as _,
        realtime: NemotronRealtime::new(factory, engine_dead),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_without_the_served_capabilities_is_refused() {
        use ModelCapability::{PersistentState, Transcription};

        assert!(check_capabilities(&[PersistentState, Transcription]).is_ok());
        let refused: Vec<_> = [&[][..], &[Transcription], &[PersistentState]]
            .into_iter()
            .map(|capabilities| check_capabilities(capabilities).unwrap_err().to_string())
            .collect();
        expect_test::expect![[r#"
            [
                "the Riva surface serves speech recognition on persistent-state streams; the launcher reports no speech-to-text for this model",
                "the Riva surface serves speech recognition on persistent-state streams; the launcher reports no persistent state for this model",
                "the Riva surface serves speech recognition on persistent-state streams; the launcher reports no speech-to-text for this model",
            ]
        "#]]
        .assert_debug_eq(&refused);
    }
}
