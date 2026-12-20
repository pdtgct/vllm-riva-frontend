// SPDX-License-Identifier: Apache-2.0

//! The Riva surface as an extension of vLLM's Rust frontend.

use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use async_trait::async_trait;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::{error, info};
use vllm_chat::ModelRegistry;
use vllm_engine_core_client::EngineCoreClient;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_llm::EngineCoreLlm;
use vllm_riva_frontend::http::FrontendSlot;
use vllm_riva_frontend::session::{SessionError, SessionRefusal};
use vllm_riva_frontend::{Frontend, FrontendConfig, grpc, http};
use vllm_server::{Server, ServerConfig, ServerHandle};

use crate::checkpoint::Checkpoint;
use crate::engine::{EngineStream, StreamEngine};
use crate::realtime::{NemotronRealtime, RealtimeSlot};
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

/// The model families this binary serves beside vLLM's own.
///
/// The Nemotron ASR streaming checkpoint has no chat template: its sessions
/// build engine requests themselves, so its tokenizer mode names no renderer
/// of its own, and its audio enters through the Riva surface, never through
/// a chat message.
pub fn register_models(registry: &mut ModelRegistry) {
    registry.renderers.alias(TOKENIZER_MODE, "hf");
    registry.multimodal.register_speech_model(MODEL_TYPE);
}

/// How long before the server's shutdown deadline the Riva grace ends. After
/// the grace each session is told to stop and has two status flushes to end;
/// one whose client takes no status, or whose admission is still pending, is
/// left behind. A shutdown timeout below the margin leaves no grace.
const DRAIN_MARGIN: Duration = Duration::from_secs(3);

/// The engine of the running server.
///
/// It keeps the server's handle, and so the engine client, until the Riva
/// listener has drained.
struct ServerEngine(Mutex<Option<ServerHandle>>);

impl ServerEngine {
    fn new(server: ServerHandle) -> Result<Self> {
        if client(&server).is_none() {
            bail!(
                "the Riva surface needs a server that drives engine core itself; this server's \
                 Llm is not an EngineCoreLlm"
            );
        }
        Ok(Self(Mutex::new(Some(server))))
    }

    /// Drop the server's handle. The server's state holds the session
    /// factory through its realtime model and readiness check, so the
    /// factory outlives the Riva listener; the handle must not, or the
    /// server would wait for it until its shutdown deadline.
    fn release(&self) {
        // Also called while a panic unwinds, where a second panic aborts.
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
    }
}

fn client(server: &ServerHandle) -> Option<&EngineCoreClient> {
    let llm: &dyn Any = server.llm();
    llm.downcast_ref::<EngineCoreLlm>().map(EngineCoreLlm::engine_core_client)
}

#[async_trait]
impl StreamEngine for ServerEngine {
    async fn open(
        &self,
        admission: EngineCoreRequest,
    ) -> Result<Box<dyn EngineStream>, SessionError> {
        let server = self.0.lock().expect("no holder panics").clone();
        let Some(server) = server else {
            return Err(SessionRefusal::Unavailable {
                message: "the server is shutting down".to_string(),
            }
            .into());
        };
        let client = client(&server).expect("checked when the engine was built");
        client.open(admission).await
    }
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
    let (handle_tx, handle_rx) = oneshot::channel();
    let slot = FrontendSlot::default();
    let routes = slot.clone();
    let realtime = RealtimeSlot::default();
    let server = server.realtime_model(Arc::new(realtime.clone()));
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
    let served_model = handle
        .served_model_names()
        .first()
        .cloned()
        .context("the server serves no model name")?;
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
    // Released on every way out of this function, a panic included: the
    // server shuts its engine client down only once the handle is dropped.
    let engine = Release(Arc::new(ServerEngine::new(handle)?));
    let factory = Arc::new(NemotronFactory::new(
        Arc::clone(&engine.0) as _,
        checkpoint.card,
        checkpoint.vocabulary,
    )?);
    let frontend = Frontend::new(riva, served_model, Arc::clone(&factory) as _);
    let faulted = Arc::clone(&frontend);
    realtime.set(NemotronRealtime::new(
        factory,
        Arc::new(move || faulted.engine_dead()),
    ));
    slot.set(Arc::clone(&frontend));
    info!("the Riva surface is ready");
    let grace = config.shutdown_timeout.saturating_sub(DRAIN_MARGIN);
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
    drop(engine);
    Ok(served?)
}

/// Releases the engine's server handle when dropped.
struct Release(Arc<ServerEngine>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.release();
    }
}
