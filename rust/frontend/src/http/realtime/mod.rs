// SPDX-License-Identifier: Apache-2.0

//! The Riva Realtime WebSocket surface: the bootstrap route and the
//! WebSocket route.
//!
//! The WebSocket route serves only the exact query `intent=transcription`.
//! One connection is one session: client events are processed one at a
//! time, so reads pause while the session takes audio, which is the
//! connection's backpressure.
//!
//! Event shapes follow the public client (`riva/client/realtime.py` of
//! `nvidia-riva/python-clients`) and the OpenAI Realtime `error` object.

mod update;

use std::collections::BTreeMap;
use std::future::Future;

use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{RawQuery, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep_until, timeout};
use tokio_tungstenite::tungstenite;
use uuid::Uuid;

use super::FrontendSlot;
use crate::audio::{Decoder, Sniff, sniff_riff};
use crate::config::{FrontendConfig, seconds};
use crate::error::{Code, FrontendError};
use crate::session::{
    Endpointing, OpenOptions, SegmentReport, Session, SessionError, SessionRefusal, WordTiming,
};
use crate::utterances::{SegmentProjection, Utterance};
use crate::{Frontend, shutting_down};

const ERROR: &str = "error";
const FAILED: &str = "conversation.item.input_audio_transcription.failed";
const COMPLETED: &str = "conversation.item.input_audio_transcription.completed";

pub(super) fn routes() -> Router<FrontendSlot> {
    Router::new()
        .route("/realtime/transcription_sessions", post(bootstrap))
        .route("/realtime", get(realtime))
}

fn hex_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

/// HTTP 200 and the default session object, in any state of the frontend.
///
/// It opens nothing and starts no timer; a frontend that is not serving
/// refuses on the WebSocket route instead.
// @spec ING-NIMWS-025, ING-LIFE-045
async fn bootstrap(State(slot): State<FrontendSlot>) -> Json<Value> {
    let (model, locale) = match slot.get() {
        Some(frontend) => (
            frontend.served_model.as_str(),
            frontend.factory.default_locale(),
        ),
        None => ("", ""),
    };
    Json(update::bootstrap_session(hex_id("sess"), model, locale))
}

/// Percent-decode and UTF-8 decode, or `None` when either is malformed.
fn strict_unquote(raw: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(raw.len());
    let mut rest = raw.as_bytes();
    while let Some((&byte, tail)) = rest.split_first() {
        if byte != b'%' {
            bytes.push(byte);
            rest = tail;
            continue;
        }
        let escape = std::str::from_utf8(tail.get(..2)?).ok()?;
        if !escape.bytes().all(|digit| digit.is_ascii_hexdigit()) {
            return None;
        }
        bytes.push(u8::from_str_radix(escape, 16).ok()?);
        rest = &tail[2..];
    }
    String::from_utf8(bytes).ok()
}

/// Whether the query decodes strictly to just `intent=transcription`.
fn serves_query(query: &str) -> bool {
    let Some((key, value)) = query.split_once('=') else {
        return false;
    };
    !query.contains('&')
        && strict_unquote(key).as_deref() == Some("intent")
        && strict_unquote(value).as_deref() == Some("transcription")
}

/// Serve a connection with the exact query; refuse any other with HTTP 403
/// before the upgrade, reading nothing and admitting nothing.
// @spec ING-NIMWS-026, ING-NIMWS-027, ING-SHIM-022, ING-EP-095
async fn realtime(
    State(slot): State<FrontendSlot>,
    RawQuery(query): RawQuery,
    upgrade: WebSocketUpgrade,
) -> Response {
    if !serves_query(query.as_deref().unwrap_or_default()) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let config = slot.get().map(|frontend| frontend.config.clone()).unwrap_or_default();
    upgrade
        .max_message_size(config.ws_receive_max_bytes)
        .max_frame_size(config.ws_receive_max_bytes)
        .on_upgrade(move |socket| admit(slot, config, socket))
}

/// Admit or refuse the connection, then serve it to its one end.
// @spec ING-NIMWS-028, ING-NIMWS-029, ING-ERR-015, ING-ERR-051
async fn admit(slot: FrontendSlot, config: FrontendConfig, mut socket: WebSocket) {
    let Some(frontend) = slot.get() else {
        let refusal =
            FrontendError::with_detail(Code::ServiceUnavailable, "the server is not serving");
        return refuse(&mut socket, &config, &refusal).await;
    };
    match frontend.admit() {
        Err(refusal) => refuse(&mut socket, &config, &refusal).await,
        Ok(_admission) => {
            let serving = serve(frontend, socket);
            frontend.streams.track_future(serving).await;
        }
    }
}

fn close_message(code: u16) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: "".into(),
    }))
}

fn event_message(kind: &str, fields: Value) -> Message {
    let mut event = Map::new();
    event.insert("type".to_owned(), json!(kind));
    event.insert("event_id".to_owned(), json!(hex_id("event")));
    if let Value::Object(fields) = fields {
        event.extend(fields);
    }
    Message::Text(Value::Object(event).to_string().into())
}

/// The OpenAI-shaped `error` object with the catalog code.
fn error_object(error: &FrontendError) -> Value {
    let mut body = json!({"code": error.code.as_str(), "message": error.message()});
    if !error.fields.is_empty() {
        body["param"] = json!(error.fields.join(","));
    }
    if let Some(authority) = error.authority {
        body["authority"] = json!(authority.as_str());
    }
    body
}

/// Send the one `error` and close 1013, as one send under one bound: no
/// session is opened and nothing is read.
// @spec ING-NIMWS-028, ING-EP-095, ING-EP-110
async fn refuse(socket: &mut WebSocket, config: &FrontendConfig, error: &FrontendError) {
    let refusal = async {
        socket.send(event_message(ERROR, json!({"error": error_object(error)}))).await?;
        socket.send(close_message(1013)).await
    };
    let _ = timeout(seconds(config.response_send_timeout), refusal).await;
}

/// What produced a terminal error; it selects the event and the close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The client broke the protocol.
    Protocol,
    /// The client's input exceeded a limit or cannot be decoded.
    Input,
    /// The session factory refused to open the session.
    Factory,
    /// A session call failed or exceeded its bound.
    Engine,
    /// The drain's grace ended.
    Shutdown,
}

/// Why a connection stops being served before its normal close.
#[derive(Debug)]
enum End {
    /// The transport is gone, or a send exceeded its bound: nothing more is
    /// sent, the close included.
    Gone,
    /// One terminal error: its event, then its close.
    Terminal(FrontendError, Phase),
}

type Outcome<T> = Result<T, End>;

fn terminal(error: FrontendError, phase: Phase) -> End {
    End::Terminal(error, phase)
}

/// The event and close of a terminal error.
///
/// `service_unavailable` closes 1012 once the drain was observed, 1013 for a
/// refusal to open the session, and 1011 after an engine failure. A failure
/// of the transcription itself is a `failed` event of the open item; every
/// other error is an `error` event.
// @spec ING-ERR-016, ING-ERR-017, ING-ERR-018, ING-ERR-019, ING-ERR-020
// @spec ING-ERR-022, ING-ERR-023, ING-ERR-024, ING-ERR-026, ING-ERR-048
// @spec ING-ERR-062, ING-ERR-063
fn ending(code: Code, phase: Phase, drain_observed: bool) -> (&'static str, u16) {
    if code == Code::ServiceUnavailable {
        return match phase {
            _ if drain_observed => (ERROR, 1012),
            Phase::Shutdown => (ERROR, 1012),
            Phase::Factory => (ERROR, 1013),
            Phase::Engine => (FAILED, 1011),
            _ => (ERROR, 1011),
        };
    }
    let failing = matches!(code, Code::Internal | Code::InvalidAudio) && phase != Phase::Factory;
    (if failing { FAILED } else { ERROR }, code.realtime_close())
}

/// One client event of the dialect.
#[derive(Debug)]
enum ClientEvent {
    Update(Map<String, Value>),
    Append {
        audio: String,
        runtime_config: Map<String, Value>,
    },
    Commit,
    Clear,
    Done,
}

impl ClientEvent {
    fn kind(&self) -> &'static str {
        match self {
            Self::Update(_) => "transcription_session.update",
            Self::Append { .. } => "input_audio_buffer.append",
            Self::Commit => "input_audio_buffer.commit",
            Self::Clear => "input_audio_buffer.clear",
            Self::Done => "input_audio_buffer.done",
        }
    }
}

fn invalid_event(field: &'static str, detail: impl Into<String>) -> FrontendError {
    FrontendError::with_detail(Code::InvalidEvent, detail).with_fields([field])
}

/// One received message as an event, or the error it is.
///
/// Sizes are checked before any JSON or base64 decode: above
/// `ws_receive_max_bytes` or `ws_event_envelope_max_bytes` it is
/// `request_too_large`. Malformed JSON, a non-object, a missing or unknown
/// type and wrong field types are `invalid_event`.
// @spec ING-NIMWS-012, ING-NIMWS-015, ING-ERR-026
fn classify(body: &[u8], config: &FrontendConfig) -> Result<ClientEvent, FrontendError> {
    for (name, limit) in [
        ("ws_receive_max_bytes", config.ws_receive_max_bytes),
        (
            "ws_event_envelope_max_bytes",
            config.ws_event_envelope_max_bytes,
        ),
    ] {
        if body.len() > limit {
            return Err(FrontendError::with_detail(
                Code::RequestTooLarge,
                format!("a {}-byte message exceeds {name} ({limit})", body.len()),
            ));
        }
    }
    // Nesting past the parser's depth limit is malformed input too.
    let Ok(Value::Object(mut event)) = serde_json::from_slice(body) else {
        return Err(FrontendError::with_detail(
            Code::InvalidEvent,
            "the message is not a JSON object",
        ));
    };
    let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
    match kind {
        "input_audio_buffer.commit" => Ok(ClientEvent::Commit),
        "input_audio_buffer.clear" => Ok(ClientEvent::Clear),
        "input_audio_buffer.done" => Ok(ClientEvent::Done),
        "input_audio_buffer.append" => {
            let Some(Value::String(audio)) = event.remove("audio") else {
                return Err(invalid_event("audio", "audio must be a base64 string"));
            };
            // The container is structure; its values are configuration, so
            // a `force_eou` that is not "true" or "false" is a field error.
            let runtime_config = match event.remove("runtime_config") {
                None => Map::new(),
                Some(Value::Object(runtime_config)) => runtime_config,
                Some(_) => {
                    return Err(invalid_event(
                        "runtime_config",
                        "runtime_config must be an object",
                    ));
                }
            };
            Ok(ClientEvent::Append {
                audio,
                runtime_config,
            })
        }
        "transcription_session.update" => {
            let Some(Value::Object(session)) = event.remove("session") else {
                return Err(invalid_event("session", "session must be an object"));
            };
            let wrong = update::structure_errors(&session);
            if !wrong.is_empty() {
                return Err(FrontendError::with_detail(
                    Code::InvalidEvent,
                    "session fields have the wrong JSON type",
                )
                .with_fields(wrong));
            }
            Ok(ClientEvent::Update(session))
        }
        _ => Err(invalid_event(
            "type",
            format!(
                "unknown event type {}",
                event.get("type").unwrap_or(&Value::Null)
            ),
        )),
    }
}

/// Whether a `runtime_config` forces an end-of-utterance.
///
/// The one accepted key is `force_eou`: `"true"` forces, `"false"` forces
/// nothing; any other key or value is `invalid_config_field`.
// @spec ING-NIMWS-023
fn force_eou(runtime_config: &Map<String, Value>) -> Result<bool, Vec<FrontendError>> {
    let refuse =
        |detail: String| FrontendError::field(Code::InvalidConfigField, "runtime_config", detail);
    let mut found: Vec<_> = (runtime_config.keys())
        .filter(|key| *key != "force_eou")
        .map(|key| refuse(format!("{key:?} is not a supported runtime_config key")))
        .collect();
    let value = runtime_config.get("force_eou").map(|value| value.as_str());
    if !matches!(value, None | Some(Some("true" | "false"))) {
        found.push(refuse(
            "force_eou accepts only \"true\" or \"false\"".to_owned(),
        ));
    }
    if found.is_empty() {
        Ok(value == Some(Some("true")))
    } else {
        Err(found)
    }
}

/// The connection's audio before and after its format is known.
enum Audio {
    /// `input_audio_format: "none"`: the bytes so far of a RIFF/WAVE header.
    Header(Vec<u8>),
    Decoding {
        decoder: Decoder,
        /// Bytes left of a header's declared `data` length.
        remaining: Option<usize>,
    },
}

/// The next thing a connection acts on.
enum Next {
    Event(ClientEvent),
    /// The drain began: the connection finalizes as after `done`.
    Drain,
}

/// One admitted Realtime connection.
struct Connection<'a> {
    frontend: &'a Frontend,
    socket: WebSocket,
    /// The close was sent: nothing may follow it.
    closed: bool,
    drain_observed: bool,
    session: Option<Box<dyn Session>>,
    audio: Option<Audio>,
    session_id: String,
    item_id: String,
    projection: SegmentProjection,
    words: bool,
    punctuation: bool,
    /// What the honoured session echoes.
    format_name: String,
    rate: u32,
    channels: u32,
    locale: String,
    endpointing: Map<String, Value>,
    /// The settings a later update is compared with.
    baseline: BTreeMap<&'static str, Value>,
    /// Whether the first answered `commit` has started the session's audio.
    started: bool,
    /// Before that `commit`: the held 16 kHz audio, the input samples it
    /// counts for, and the force offsets (held-sample counts, increasing).
    held: Vec<f32>,
    held_input: usize,
    forces: Vec<usize>,
    /// Every utterance's text sent so far.
    transcript: String,
    /// When the bound on the next audio began, and the bound.
    audio_since: Instant,
    audio_bound: f64,
}

async fn at(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

/// Serve one admitted connection to its one end.
// @spec ING-NIMWS-017, ING-NIMWS-023, ING-ERR-005, ING-ERR-011
// @spec ING-ERR-027, ING-ERR-033, ING-ERR-034, ING-ERR-062, ING-LIFE-002
async fn serve(frontend: &Frontend, socket: WebSocket) {
    let longest = frontend
        .config
        .max_session_duration
        .map(|limit| Instant::now() + seconds(limit));
    let mut connection = Connection {
        frontend,
        socket,
        closed: false,
        drain_observed: false,
        session: None,
        audio: None,
        session_id: hex_id("sess"),
        item_id: hex_id("item"),
        projection: SegmentProjection::default(),
        words: false,
        punctuation: false,
        format_name: "pcm16".to_owned(),
        rate: 16_000,
        channels: 1,
        locale: String::new(),
        endpointing: Map::new(),
        baseline: BTreeMap::new(),
        started: false,
        held: Vec::new(),
        held_input: 0,
        forces: Vec::new(),
        transcript: String::new(),
        audio_since: Instant::now(),
        audio_bound: frontend.config.first_audio_timeout,
    };
    // Whatever ends the connection early drops the session, which aborts
    // its engine stream.
    let outcome = tokio::select! {
        biased;
        () = frontend.stopping.cancelled() => Err(terminal(shutting_down(), Phase::Shutdown)),
        () = at(longest) => Err(terminal(
            FrontendError::with_detail(
                Code::RequestTimeout,
                "the connection reached max_session_duration",
            ),
            Phase::Protocol,
        )),
        outcome = connection.run() => outcome,
    };
    if let Err(End::Terminal(error, phase)) = outcome {
        connection.session = None;
        connection.terminate(&error, phase).await;
    }
}

/// One session call under its bound.
async fn call<T>(
    limit: f64,
    expiry: Code,
    call: impl Future<Output = Result<T, SessionError>>,
) -> Outcome<T> {
    match timeout(seconds(limit), call).await {
        Ok(result) => result.map_err(|error| terminal(error.into(), Phase::Engine)),
        Err(_) => Err(terminal(FrontendError::new(expiry), Phase::Engine)),
    }
}

impl Connection<'_> {
    async fn run(&mut self) -> Outcome<()> {
        let conversation = json!({"id": hex_id("conv"), "object": "realtime.conversation"});
        self.emit(
            "conversation.created",
            json!({"conversation": conversation}),
        )
        .await?;
        self.configure().await?;
        let client = self.stream().await?;
        if !self.started {
            // A session that never committed ends with no flush and no
            // final.
            // @spec ING-NIMWS-031
            self.session = None;
            return self.close(if client { 1000 } else { 1001 }).await;
        }
        let reports = self.finalize(client).await?;
        // The final's send begins here: it is irrevocable from now on.
        self.project(reports, false).await?;
        self.close(if client { 1000 } else { 1001 }).await
    }

    // ------------------------------------------------------------- sends

    /// One send under the send bound. A send that exceeds it, or fails,
    /// ends the connection by the transport path.
    async fn send(&mut self, message: Message) -> Outcome<()> {
        let bound = seconds(self.frontend.config.response_send_timeout);
        match timeout(bound, self.socket.send(message)).await {
            Ok(Ok(())) => Ok(()),
            _ => Err(End::Gone),
        }
    }

    async fn emit(&mut self, kind: &str, fields: Value) -> Outcome<()> {
        self.send(event_message(kind, fields)).await
    }

    /// A non-terminal error event; the session continues.
    async fn emit_errors(&mut self, errors: &[FrontendError]) -> Outcome<()> {
        for error in errors {
            self.emit(ERROR, json!({"error": error_object(error)})).await?;
        }
        Ok(())
    }

    async fn close(&mut self, code: u16) -> Outcome<()> {
        self.send(close_message(code)).await?;
        self.closed = true;
        Ok(())
    }

    /// Send the terminal event and the close that follows it, as one send
    /// under one bound.
    // @spec ING-EP-110, ING-LIFE-061
    async fn terminate(&mut self, error: &FrontendError, phase: Phase) {
        if self.closed {
            return;
        }
        let (kind, close) = ending(error.code, phase, self.drain_observed);
        let mut fields = json!({"error": error_object(error)});
        if kind == FAILED {
            fields["item_id"] = json!(self.item_id);
            fields["content_index"] = json!(0);
        }
        let bound = seconds(self.frontend.config.response_send_timeout);
        let sequence = async {
            self.socket.send(event_message(kind, fields)).await?;
            self.socket.send(close_message(close)).await
        };
        let _ = timeout(bound, sequence).await;
        self.closed = true;
    }

    // ------------------------------------------------------------- reads

    /// The next client event, the drain, or the terminal error of an
    /// expired bound or an invalid message.
    // @spec ING-LIFE-039
    async fn next(&mut self, deadline: Instant, expiry: Code) -> Outcome<Next> {
        let frontend = self.frontend;
        let message = tokio::select! {
            biased;
            () = frontend.draining.cancelled() => {
                self.drain_observed = true;
                return Ok(Next::Drain);
            }
            () = sleep_until(deadline) => {
                return Err(terminal(FrontendError::new(expiry), Phase::Protocol));
            }
            message = receive(&mut self.socket) => message?,
        };
        classify(&message, &frontend.config).map(Next::Event).map_err(classified)
    }

    // ------------------------------------------------------ configuration

    /// Read updates until one validates and the session opens.
    ///
    /// A rejected first update emits every field error and leaves the
    /// session unconfigured for a corrected one, all within the original
    /// preconfiguration bound; any other event first is `protocol_order`.
    // @spec ING-NIMWS-029, ING-NIMWS-022, ING-NIMWS-023, ING-ERR-034
    // @spec ING-CORE-021, ING-LIFE-001, ING-ERR-016, ING-VEH-007
    // @spec ING-ERR-063
    async fn configure(&mut self) -> Outcome<()> {
        let frontend = self.frontend;
        let config = &frontend.config;
        let factory = &*frontend.factory;
        let deadline = Instant::now() + seconds(config.preconfiguration_timeout);
        loop {
            let session = match self.next(deadline, Code::ConfigurationTimeout).await? {
                Next::Drain => return Err(terminal(shutting_down(), Phase::Shutdown)),
                Next::Event(ClientEvent::Update(session)) => session,
                Next::Event(_) => {
                    return Err(terminal(
                        FrontendError::with_detail(
                            Code::ProtocolOrder,
                            "the first event must be transcription_session.update",
                        ),
                        Phase::Protocol,
                    ));
                }
            };
            let rejections = update::validate(&session, &frontend.served_model, factory, true);
            if !rejections.is_empty() {
                self.emit_errors(&rejections).await?;
                continue;
            }
            let capabilities = factory.capabilities();
            let (name, rate, channels) = update::declared_format(&session);
            let transcription = update::section(&session, "input_audio_transcription");
            let recognition = update::section(&session, "recognition_config");
            let endpointing = update::section(&session, "endpointing_config");
            let set = |key: &str| recognition.get(key) == Some(&Value::Bool(true));
            let language = transcription.get("language").and_then(Value::as_str);
            let locale = language.filter(|l| !l.is_empty()).unwrap_or(factory.default_locale());
            let options = OpenOptions {
                locale: locale.to_owned(),
                endpointing: update::stop_history(endpointing).ok().flatten().map(|stop| {
                    Endpointing {
                        stop_history_ms: Some(stop),
                        ..Endpointing::default()
                    }
                }),
                word_time_offsets: set("enable_word_time_offsets"),
                // `enable_automatic_punctuation: false` (the default) removes
                // punctuation where the model supports it.
                strip_punctuation: !set("enable_automatic_punctuation")
                    && capabilities.strip_punctuation,
            };
            let open = timeout(seconds(config.session_call_timeout), factory.open(options));
            let opened = match open.await {
                Ok(Ok(opened)) => opened,
                // A refusal of the configuration's own values leaves the
                // connection unconfigured: an `error` with no close, and a
                // corrected update within the original bound.
                Ok(Err(SessionError::Refused(
                    refusal @ (SessionRefusal::Locale | SessionRefusal::Endpointing { .. }),
                ))) => {
                    self.emit_errors(&[SessionError::from(refusal).into()]).await?;
                    continue;
                }
                Ok(Err(error)) => return Err(terminal(error.into(), Phase::Factory)),
                Err(_) => {
                    return Err(terminal(
                        FrontendError::new(Code::RequestTimeout),
                        Phase::Factory,
                    ));
                }
            };
            self.session = Some(opened);
            self.audio = Some(if name == update::DEFERRED {
                Audio::Header(Vec::new())
            } else {
                let cell = update::cell(name, rate, channels).expect("the update validated");
                Audio::Decoding {
                    decoder: Decoder::new(cell),
                    remaining: None,
                }
            });
            self.format_name = name.to_owned();
            (self.rate, self.channels) = (rate, channels);
            self.locale = locale.to_owned();
            self.words = set("enable_word_time_offsets");
            self.punctuation = set("enable_automatic_punctuation");
            self.endpointing = update::endpointing_echo(endpointing);
            self.baseline = update::default_settings(&frontend.served_model);
            self.baseline.extend(update::settings(&session, &frontend.served_model));
            self.audio_since = Instant::now();
            return self.emit_updated().await;
        }
    }

    /// The honoured session, as `transcription_session.updated` carries it.
    async fn emit_updated(&mut self) -> Outcome<()> {
        let mut session = update::bootstrap_session(
            self.session_id.clone(),
            &self.frontend.served_model,
            &self.locale,
        );
        session["input_audio_format"] = json!(self.format_name);
        session["input_audio_params"] =
            json!({"sample_rate_hz": self.rate, "num_channels": self.channels});
        if self.words {
            session["recognition_config"]["enable_word_time_offsets"] = json!(true);
        }
        if self.punctuation {
            session["recognition_config"]["enable_automatic_punctuation"] = json!(true);
        }
        session["endpointing_config"] = Value::Object(self.endpointing.clone());
        self.emit("transcription_session.updated", json!({"session": session})).await
    }

    // ----------------------------------------------------------- stream

    /// Serve client events until `done` (`true`) or the drain.
    // @spec ING-NIMWS-005, ING-NIMWS-018, ING-NIMWS-024, ING-LIFE-009
    // @spec ING-NIMWS-030
    async fn stream(&mut self) -> Outcome<bool> {
        loop {
            let deadline = self.audio_since + seconds(self.audio_bound);
            let event = match self.next(deadline, Code::IdleTimeout).await? {
                Next::Drain => return Ok(false),
                Next::Event(event) => event,
            };
            match event {
                ClientEvent::Done => return Ok(true),
                ClientEvent::Append {
                    audio,
                    runtime_config,
                } => self.append(&audio, &runtime_config).await?,
                ClientEvent::Commit => self.commit().await?,
                ClientEvent::Clear => {
                    match &mut self.audio {
                        Some(Audio::Header(buffered)) => buffered.clear(),
                        Some(Audio::Decoding { decoder, .. }) => {
                            *decoder = Decoder::new(decoder.format());
                        }
                        None => {}
                    }
                    self.drop_held();
                    self.emit(
                        "input_audio_buffer.cleared",
                        json!({"item_id": self.item_id}),
                    )
                    .await?;
                }
                ClientEvent::Update(session) => self.update(&session).await?,
            }
        }
    }

    /// Audio was accepted: the idle bound starts over.
    fn audio_accepted(&mut self) {
        self.audio_since = Instant::now();
        self.audio_bound = self.frontend.config.session_idle_timeout;
    }

    async fn feed(&mut self, samples: &[f32], force: bool) -> Outcome<()> {
        let limit = self.frontend.config.session_call_timeout;
        let session = self.session.as_mut().expect("the connection is configured");
        let reports = call(limit, Code::RequestTimeout, session.feed(samples, force)).await?;
        self.project(reports, true).await
    }

    /// Decode one append in bounded slices and feed each in turn.
    ///
    /// `runtime_config` `{"force_eou": "true"}` forces an end-of-utterance
    /// with a feed of its own after the append's audio, carrying the
    /// resampler's flushed lookahead; a model without endpointing ignores
    /// it. Any other key or value is an `invalid_config_field` error that
    /// feeds none of the append.
    // @spec ING-NIMWS-018, ING-LIFE-065, ING-NIMWS-023, ING-FE-023
    async fn append(&mut self, payload: &str, runtime_config: &Map<String, Value>) -> Outcome<()> {
        let config = &self.frontend.config;
        let force = match force_eou(runtime_config) {
            Ok(force) => force && self.frontend.factory.capabilities().endpointing,
            Err(rejections) => return self.emit_errors(&rejections).await,
        };
        let Ok(mut data) = base64::engine::general_purpose::STANDARD.decode(payload) else {
            return Err(terminal(
                FrontendError::with_detail(Code::InvalidAudio, "the audio is not valid base64")
                    .with_fields(["audio"]),
                Phase::Input,
            ));
        };
        let mut audio = self.audio.take().expect("the connection is configured");
        if let Audio::Header(buffered) = &mut audio {
            buffered.append(&mut data);
            let header = match sniff_riff(buffered, config.max_riff_header_bytes) {
                Ok(Sniff::Header(header)) => header,
                Ok(Sniff::Incomplete) => {
                    self.audio = Some(audio);
                    return Ok(());
                }
                Err(error) => {
                    return Err(terminal(update::format_error(error), Phase::Protocol));
                }
            };
            let cell = header
                .cell(self.rate, self.channels)
                .map_err(|error| terminal(update::format_error(error), Phase::Protocol))?;
            data = buffered.split_off(header.data_offset);
            audio = Audio::Decoding {
                decoder: Decoder::new(cell),
                remaining: header.data_length,
            };
        }
        let Audio::Decoding { decoder, remaining } = &mut audio else {
            unreachable!("the header was resolved above");
        };
        if let Some(remaining) = remaining {
            data.truncate(*remaining);
            *remaining -= data.len();
        }
        let outcome = if data.is_empty() && !force {
            Ok(())
        } else if self.started {
            self.feed_append(decoder, &data, force).await
        } else {
            self.hold(decoder, &data, force)
        };
        self.audio = Some(audio);
        outcome
    }

    async fn feed_append(
        &mut self,
        decoder: &mut Decoder,
        data: &[u8],
        force: bool,
    ) -> Outcome<()> {
        let bound = self.frontend.config.pre_submit_max_samples;
        for piece in decoder.decode(data, bound) {
            self.feed(&piece, false).await?;
        }
        if !data.is_empty() {
            self.audio_accepted();
        }
        if force {
            self.feed(&decoder.end_segment(), true).await?;
        }
        Ok(())
    }

    /// Decode one append before the first `commit` and hold it.
    ///
    /// The held total counts the append's whole input samples at 16 kHz,
    /// those the resampler still delays included, and is checked against
    /// `realtime_precommit_max_samples` before anything is decoded. A force
    /// records the count of held samples after the append's audio and the
    /// resampler's flushed lookahead as a force offset; a force at the
    /// previous offset coalesces with it.
    // @spec ING-NIMWS-030
    fn hold(&mut self, decoder: &mut Decoder, data: &[u8], force: bool) -> Outcome<()> {
        let config = &self.frontend.config;
        let limit = config.realtime_precommit_max_samples;
        let incoming = decoder.incoming_samples(data.len());
        if self.held_input + incoming > limit {
            return Err(terminal(
                FrontendError::with_detail(
                    Code::BufferOverflow,
                    format!(
                        "more than {limit} samples arrived before the first \
                         input_audio_buffer.commit"
                    ),
                ),
                Phase::Input,
            ));
        }
        // The append's audio is decoded before a force flushes the
        // resampler's lookahead, so the forced segment holds all of it.
        for piece in decoder.decode(data, config.pre_submit_max_samples) {
            self.held.extend(piece);
        }
        if force {
            self.held.extend(decoder.end_segment());
            if self.forces.last() != Some(&self.held.len()) {
                self.forces.push(self.held.len());
            }
        }
        if incoming > 0 {
            self.audio_accepted();
        }
        self.held_input += incoming;
        Ok(())
    }

    /// Discard the audio and force offsets held before the commit.
    fn drop_held(&mut self) {
        self.held = Vec::new();
        self.forces.clear();
        self.held_input = 0;
    }

    /// Answer a `commit`; the first one with audio starts the session.
    ///
    /// A `commit` before any audio is not answered and starts nothing. The
    /// first answered one feeds the held audio in order, in slices of at
    /// most `pre_submit_max_samples`, split at each force offset with the
    /// force on the slice that ends there. A later `commit` is answered and
    /// has no further effect.
    // @spec ING-NIMWS-005, ING-NIMWS-030
    async fn commit(&mut self) -> Outcome<()> {
        if !self.started && self.held_input == 0 {
            return Ok(());
        }
        self.emit(
            "input_audio_buffer.committed",
            json!({"item_id": self.item_id}),
        )
        .await?;
        if self.started {
            return Ok(());
        }
        self.started = true;
        let held = std::mem::take(&mut self.held);
        let mut points = std::mem::take(&mut self.forces);
        let forced = points.len();
        self.drop_held();
        if !held.is_empty() && points.last() != Some(&held.len()) {
            points.push(held.len());
        }
        let bound = self.frontend.config.pre_submit_max_samples;
        let mut start = 0;
        for (index, point) in points.into_iter().enumerate() {
            loop {
                let end = point.min(start + bound);
                self.feed(&held[start..end], end == point && index < forced).await?;
                start = end;
                if end == point {
                    break;
                }
            }
        }
        Ok(())
    }

    /// A later update: rejections first, then one truthful acknowledgement.
    ///
    /// Only the locale is mutable; every other changed field is
    /// `config_change_rejected`.
    // @spec ING-LIFE-008, ING-VEH-007
    async fn update(&mut self, session: &Map<String, Value>) -> Outcome<()> {
        let frontend = self.frontend;
        let factory = &*frontend.factory;
        let mut rejections = update::validate(session, &frontend.served_model, factory, false);
        // A malformed `stop_history` already has its field error; it is not
        // also a change of the section.
        let malformed =
            update::stop_history(update::section(session, "endpointing_config")).is_err();
        for (name, value) in update::settings(session, &frontend.served_model) {
            let changed = self.baseline.get(name) != Some(&value);
            if changed && !(malformed && name == "endpointing_config") {
                rejections.push(
                    FrontendError::with_detail(
                        Code::ConfigChangeRejected,
                        format!("{name} cannot change after configuration"),
                    )
                    .with_fields([name]),
                );
            }
        }
        self.emit_errors(&rejections).await?;
        let language = update::section(session, "input_audio_transcription")
            .get("language")
            .and_then(Value::as_str);
        let rejected = rejections.iter().any(|r| r.fields.iter().any(|f| f == "language"));
        if let Some(language) = language.filter(|_| !rejected) {
            let locale = if language.is_empty() {
                factory.default_locale()
            } else {
                language
            };
            if locale != self.locale {
                self.change_locale(locale).await?;
            }
        }
        self.emit_updated().await
    }

    /// Change the session's locale; a refusal keeps the prior locale.
    async fn change_locale(&mut self, locale: &str) -> Outcome<()> {
        let limit = seconds(self.frontend.config.session_call_timeout);
        let session = self.session.as_mut().expect("the connection is configured");
        match timeout(limit, session.update_locale(locale)).await {
            Ok(Ok(())) => {
                self.locale = locale.to_owned();
                Ok(())
            }
            Ok(Err(refused @ SessionError::Refused(SessionRefusal::Locale))) => {
                self.emit_errors(&[refused.into()]).await
            }
            Ok(Err(error)) => Err(terminal(error.into(), Phase::Engine)),
            Err(_) => Err(terminal(
                FrontendError::new(Code::RequestTimeout),
                Phase::Engine,
            )),
        }
    }

    // ------------------------------------------------------- projection

    /// Send the events of `reports` in the session's order.
    ///
    /// An open segment whose text changed is one `delta` of its item,
    /// carrying the segment's whole text so far. Each final with text is one
    /// `completed` of its item with `is_last_result: false`, after which the
    /// next segment takes a new item ID; the terminal report then ends the
    /// stream with one cumulative `completed` with `is_last_result: true`.
    // @spec ING-NIMWS-023, ING-NIMWS-032, ING-LIFE-002
    async fn project(&mut self, reports: Vec<SegmentReport>, interims: bool) -> Outcome<()> {
        for report in reports {
            match self.projection.project(report) {
                None => {}
                Some(Utterance::Interim { text, changed }) if interims && changed => {
                    let fields =
                        json!({"item_id": self.item_id, "content_index": 0, "delta": text});
                    self.emit("conversation.item.input_audio_transcription.delta", fields).await?;
                }
                Some(Utterance::Interim { .. }) => {}
                Some(Utterance::Final {
                    text,
                    seconds,
                    words,
                    last,
                }) => {
                    if !text.trim().is_empty() {
                        self.utterance(&text, seconds, words).await?;
                    }
                    if last {
                        // Every utterance's text, and no words.
                        let transcript = self.transcript.clone();
                        self.completed(&transcript, seconds, true, self.words.then(Vec::new))
                            .await?;
                    }
                }
            }
        }
        Ok(())
    }

    /// One per-utterance `completed`; past the transcript bound, none: the
    /// connection ends with `buffer_overflow`.
    async fn utterance(
        &mut self,
        text: &str,
        seconds: f64,
        words: Option<Vec<WordTiming>>,
    ) -> Outcome<()> {
        let limit = self.frontend.config.realtime_transcript_max_bytes;
        if self.transcript.len() + text.len() > limit {
            return Err(terminal(
                FrontendError::with_detail(
                    Code::BufferOverflow,
                    format!("the transcript would exceed {limit} bytes"),
                ),
                Phase::Input,
            ));
        }
        self.transcript.push_str(text);
        let words = self.words.then(|| words.unwrap_or_default());
        self.completed(text, seconds, false, words).await?;
        self.item_id = hex_id("item");
        Ok(())
    }

    async fn completed(
        &mut self,
        transcript: &str,
        seconds: f64,
        last: bool,
        words: Option<Vec<WordTiming>>,
    ) -> Outcome<()> {
        let mut fields = json!({
            "item_id": self.item_id,
            "content_index": 0,
            "transcript": transcript,
            "is_last_result": last,
            "usage": {"type": "duration", "seconds": seconds},
        });
        if let Some(words) = words {
            let words: Vec<_> = (words.iter())
                .map(|word| {
                    json!({
                        "word": word.word,
                        "start_time": f64::from(word.start_ms),
                        "end_time": f64::from(word.end_ms),
                        "confidence": word.confidence,
                        "speaker_tag": 0,
                    })
                })
                .collect();
            fields["words_info"] = json!({"words": words});
        }
        self.emit(COMPLETED, fields).await
    }

    // ------------------------------------------------------- finalization

    /// The one finalization: the decoder's tail, then the session's end.
    ///
    /// After `done` the connection keeps reading until the final's send
    /// begins: any message then is `session_terminal`, and a client that
    /// leaves ends the session without a final.
    // @spec ING-ERR-057, ING-ERR-058, ING-NIMWS-023, ING-LIFE-024
    async fn finalize(&mut self, client: bool) -> Outcome<Vec<SegmentReport>> {
        let config = &self.frontend.config;
        let tail = match &mut self.audio {
            Some(Audio::Decoding { decoder, .. }) => decoder.drain(),
            _ => Vec::new(),
        };
        let mut session = self.session.take().expect("the connection is configured");
        let ending = call(
            config.session_finalization_timeout,
            Code::FinalizationTimeout,
            async {
                let mut reports = if tail.is_empty() {
                    Vec::new()
                } else {
                    session.feed(&tail, false).await?
                };
                reports.extend(session.finish().await?);
                Ok(reports)
            },
        );
        if !client {
            return ending.await;
        }
        let socket = &mut self.socket;
        tokio::select! {
            biased;
            message = receive(socket) => {
                let event = classify(&message?, config).map_err(classified)?;
                Err(terminal(
                    FrontendError::with_detail(
                        Code::SessionTerminal,
                        format!("{} arrived after input_audio_buffer.done", event.kind()),
                    ),
                    Phase::Protocol,
                ))
            }
            reports = ending => reports,
        }
    }
}

/// The terminal error of a message that is not an event.
fn classified(error: FrontendError) -> End {
    let phase = if error.code == Code::RequestTooLarge {
        Phase::Input
    } else {
        Phase::Protocol
    };
    terminal(error, phase)
}

/// The body of the next text or binary message.
async fn receive(socket: &mut WebSocket) -> Outcome<axum::body::Bytes> {
    loop {
        match socket.recv().await {
            Some(Ok(Message::Text(text))) => return Ok(axum::body::Bytes::from(text)),
            Some(Ok(Message::Binary(body))) => return Ok(body),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
            Some(Ok(Message::Close(_))) | None => return Err(End::Gone),
            Some(Err(error)) => {
                // A message past the transport's size limit.
                let error = error.into_inner();
                let capacity = matches!(
                    error.downcast_ref::<tungstenite::Error>(),
                    Some(tungstenite::Error::Capacity(_))
                );
                return Err(if capacity {
                    terminal(
                        FrontendError::with_detail(
                            Code::RequestTooLarge,
                            "a message exceeds ws_receive_max_bytes",
                        ),
                        Phase::Input,
                    )
                } else {
                    End::Gone
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exact_query_is_served() {
        for query in ["intent=transcription", "%69ntent=transcriptio%6E"] {
            assert!(serves_query(query), "{query}");
        }
        for query in [
            "",
            "intent",
            "intent=",
            "intent=transcription&x=1",
            "intent=transcription&intent=transcription",
            "intent=Transcription",
            "intent=transcription%",
            "intent=transcription%2",
            "intent=transcription%zz",
            "intent=transcription%ff",
            "intent=transcription=",
        ] {
            assert!(!serves_query(query), "{query}");
        }
    }

    #[test]
    fn a_terminal_error_selects_its_event_and_close() {
        use Code::*;
        let endings = [
            (ServiceUnavailable, Phase::Shutdown, false),
            (ServiceUnavailable, Phase::Engine, true),
            (ServiceUnavailable, Phase::Factory, false),
            (ServiceUnavailable, Phase::Engine, false),
            (Busy, Phase::Factory, false),
            (Internal, Phase::Factory, false),
            (Internal, Phase::Engine, false),
            (InvalidAudio, Phase::Input, false),
            (UnsupportedFormat, Phase::Protocol, false),
            (RequestTooLarge, Phase::Input, false),
            (ProtocolOrder, Phase::Protocol, false),
            (SessionTerminal, Phase::Protocol, false),
            (IdleTimeout, Phase::Protocol, false),
            (BufferOverflow, Phase::Input, false),
        ]
        .map(|(code, phase, drain)| {
            let (event, close) = ending(code, phase, drain);
            format!("{} {phase:?} {} {close}", code.as_str(), event == FAILED)
        });
        expect_test::expect![[r#"
            [
                "service_unavailable Shutdown false 1012",
                "service_unavailable Engine false 1012",
                "service_unavailable Factory false 1013",
                "service_unavailable Engine true 1011",
                "busy Factory false 1013",
                "internal Factory false 1011",
                "internal Engine true 1011",
                "invalid_audio Input true 1008",
                "unsupported_format Protocol false 1008",
                "request_too_large Input false 1009",
                "protocol_order Protocol false 1008",
                "session_terminal Protocol false 1008",
                "idle_timeout Protocol false 1011",
                "buffer_overflow Input false 1011",
            ]
        "#]]
        .assert_debug_eq(&endings);
    }
}
