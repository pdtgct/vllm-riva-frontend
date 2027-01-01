// SPDX-License-Identifier: Apache-2.0

//! A scripted session factory and a served frontend for the surface tests.

// Each test binary uses its own part of this module.
#![allow(dead_code)]

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tonic::transport::Channel;
use vllm_riva_frontend::http::{FrontendSlot, router};
use vllm_riva_frontend::session::{
    Capabilities, CloseReason, OpenOptions, SegmentReport, Session, SessionError, SessionFactory,
    SessionFailure, SessionRefusal,
};
use vllm_riva_frontend::{Frontend, FrontendConfig, grpc};
use vllm_riva_proto::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;

/// How a scripted stream ended.
#[derive(Debug, Clone, PartialEq)]
pub enum End {
    Finished,
    /// Dropped without `finish`: the engine stream is aborted.
    Aborted,
}

/// What one scripted stream saw.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub options: OpenOptions,
    pub samples: usize,
    /// The largest piece one `feed` carried.
    pub largest_feed: usize,
    pub forced_segments: usize,
    pub end: End,
}

/// A model that says "one" for each whole second of audio it has heard.
#[derive(Default)]
pub struct Scripted {
    pub capabilities: Capabilities,
    /// Refuse every `open` for lack of engine capacity.
    pub refuse: bool,
    /// Never return from `feed`.
    pub stall: bool,
    /// Never return from `finish`.
    pub stall_finish: bool,
    /// Pad every stream's last transcript with this many bytes.
    pub padding: usize,
    /// Fail every `feed` because the engine is dead.
    pub engine_dead: bool,
    pub records: Mutex<Vec<Record>>,
    /// The samples every stream has been fed so far.
    pub fed: AtomicUsize,
    pub locales: Vec<String>,
}

impl Scripted {
    pub fn new() -> Self {
        Self {
            locales: vec!["de-DE".to_owned(), "en-US".to_owned()],
            ..Self::default()
        }
    }

    pub fn records(&self) -> Vec<Record> {
        self.records.lock().unwrap().clone()
    }
}

struct ScriptedSession {
    factory: Arc<Scripted>,
    record: Option<Record>,
}

impl ScriptedSession {
    fn report(&self, closed: Option<CloseReason>) -> SegmentReport {
        let samples = self.record.as_ref().unwrap().samples;
        SegmentReport {
            text: vec!["one"; samples / 16_000].join(" "),
            closed,
            processed_samples: samples as u64,
            words: None,
        }
    }
}

#[async_trait]
impl Session for ScriptedSession {
    async fn feed(
        &mut self,
        samples: &[f32],
        force_segment: bool,
    ) -> Result<Vec<SegmentReport>, SessionError> {
        if self.factory.stall {
            std::future::pending::<()>().await;
        }
        if self.factory.engine_dead {
            return Err(SessionFailure::EngineDead.into());
        }
        let record = self.record.as_mut().unwrap();
        record.samples += samples.len();
        self.factory.fed.fetch_add(samples.len(), Ordering::Relaxed);
        record.largest_feed = record.largest_feed.max(samples.len());
        record.forced_segments += usize::from(force_segment);
        Ok(vec![
            self.report(force_segment.then_some(CloseReason::Forced)),
        ])
    }

    async fn update_locale(&mut self, locale: &str) -> Result<(), SessionError> {
        if !self.factory.locales.iter().any(|served| served == locale) {
            return Err(SessionRefusal::Locale.into());
        }
        self.record.as_mut().unwrap().options.locale = locale.to_owned();
        Ok(())
    }

    async fn finish(mut self: Box<Self>) -> Result<Vec<SegmentReport>, SessionError> {
        if self.factory.stall_finish {
            std::future::pending::<()>().await;
        }
        let mut report = self.report(Some(CloseReason::Terminal));
        report.text.push_str(&"x".repeat(self.factory.padding));
        self.record.as_mut().unwrap().end = End::Finished;
        Ok(vec![report])
    }
}

impl Drop for ScriptedSession {
    fn drop(&mut self) {
        self.factory.records.lock().unwrap().extend(self.record.take());
    }
}

/// The factory handle a frontend holds; the test keeps the [`Scripted`].
pub struct ScriptedFactory(pub Arc<Scripted>);

#[async_trait]
impl SessionFactory for ScriptedFactory {
    fn locales(&self) -> &[String] {
        &self.0.locales
    }

    fn default_locale(&self) -> &str {
        "en-US"
    }

    fn capabilities(&self) -> Capabilities {
        self.0.capabilities
    }

    async fn open(&self, options: OpenOptions) -> Result<Box<dyn Session>, SessionError> {
        if self.0.refuse {
            return Err(SessionRefusal::Capacity.into());
        }
        Ok(Box::new(ScriptedSession {
            factory: Arc::clone(&self.0),
            record: Some(Record {
                options,
                samples: 0,
                largest_feed: 0,
                forced_segments: 0,
                end: End::Aborted,
            }),
        }))
    }
}

/// A frontend served on a loopback port.
pub struct Served {
    pub address: SocketAddr,
    /// The address of a server of the frontend's HTTP routes.
    pub http: SocketAddr,
    pub model: Arc<Scripted>,
    pub shutdown: CancellationToken,
    pub listener: JoinHandle<Result<(), tonic::transport::Error>>,
}

impl Served {
    pub async fn start(config: FrontendConfig, model: Scripted) -> Self {
        Self::start_with_grace(config, model, Duration::from_secs(5)).await
    }

    pub async fn start_with_grace(
        config: FrontendConfig,
        model: Scripted,
        grace: Duration,
    ) -> Self {
        let model = Arc::new(model);
        let frontend = Frontend::new(
            config,
            "parakeet",
            Arc::new(ScriptedFactory(Arc::clone(&model))),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let shutdown = CancellationToken::new();
        let slot = FrontendSlot::default();
        slot.set(Arc::clone(&frontend));
        let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http = http_listener.local_addr().unwrap();
        tokio::spawn(
            async move { axum::serve(http_listener, router(slot, Arc::new(|_| true))).await },
        );
        let listener = tokio::spawn(grpc::serve(frontend, listener, shutdown.clone(), grace));
        Self {
            address,
            http,
            model,
            shutdown,
            listener,
        }
    }

    pub async fn channel(&self) -> Channel {
        Channel::from_shared(format!("http://{}", self.address))
            .unwrap()
            .connect()
            .await
            .unwrap()
    }

    pub async fn client(&self) -> RivaSpeechRecognitionClient<Channel> {
        RivaSpeechRecognitionClient::new(self.channel().await)
    }

    /// Wait until the model has been fed `samples` samples in all.
    pub async fn fed(&self, samples: usize) {
        for _ in 0..500 {
            if self.model.fed.load(Ordering::Relaxed) >= samples {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the model was not fed {samples} samples");
    }

    /// The streams' records once every stream has ended.
    pub async fn records(&self, count: usize) -> Vec<Record> {
        for _ in 0..500 {
            let records = self.model.records();
            if records.len() >= count {
                return records;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("{count} streams did not end");
    }
}

/// A relay to `server` that forwards its bytes at 16 KiB every 5 ms.
pub async fn slow_link(server: SocketAddr) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (client, _) = listener.accept().await.unwrap();
        let server = TcpStream::connect(server).await.unwrap();
        let (mut from_client, mut to_client) = client.into_split();
        let (mut from_server, mut to_server) = server.into_split();
        tokio::spawn(async move { tokio::io::copy(&mut from_client, &mut to_server).await });
        let mut bytes = vec![0; 16_384];
        while let Ok(read @ 1..) = from_server.read(&mut bytes).await {
            if to_client.write_all(&bytes[..read]).await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    address
}

/// A relay to `server` that never closes its side of the server's connection.
/// The task it returns ends once the server has closed that connection fully.
pub async fn held_link(server: SocketAddr) -> (SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let held = tokio::spawn(async move {
        let (client, _) = listener.accept().await.unwrap();
        let server = TcpStream::connect(server).await.unwrap();
        let (mut from_client, mut to_client) = client.into_split();
        let (mut from_server, mut to_server) = server.into_split();
        let replies =
            tokio::spawn(async move { tokio::io::copy(&mut from_server, &mut to_client).await });
        let _ = tokio::io::copy(&mut from_client, &mut to_server).await;
        let _ = replies.await;
        // A connection that the server has closed refuses further bytes.
        while to_server.write_all(&[0]).await.is_ok() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    (address, held)
}

/// A RIFF/WAVE file of one channel.
pub fn wav(format: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend(b"RIFF");
    bytes.extend((36 + data.len() as u32).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(format.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(rate.to_le_bytes());
    bytes.extend((rate * u32::from(bits) / 8).to_le_bytes());
    bytes.extend((bits / 8).to_le_bytes());
    bytes.extend(bits.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend((data.len() as u32).to_le_bytes());
    bytes.extend(data);
    bytes
}
