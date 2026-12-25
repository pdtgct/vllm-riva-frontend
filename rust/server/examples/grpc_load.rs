// SPDX-License-Identifier: Apache-2.0

//! A paced `StreamingRecognize` load, for measuring the frontend's CPU.
//!
//! Each of `streams` slots sends clips back to back for `seconds`: a
//! configuration with interim results, then one audio message per chunk at
//! real time, then a half-close. A slot opens its next clip as soon as the
//! last clip's audio is written, so two clips of one slot overlap briefly.
//! A slot starts a clip only if the clip's audio ends within `seconds`.
//!
//! Response i is paired with audio message i for the latency figures, which
//! run from just before the message is handed to the client library to the
//! arrival of its response. A clip counts in `clips` only if it ends cleanly
//! with one response per audio message and one more for the half-close;
//! otherwise it counts in `failures`, and its slot starts the next clip one
//! chunk later. The process exits with status 1 if any clip failed or none
//! completed.
//!
//! `grpc_load <address> <streams> <seconds> [chunk ms] [clip seconds]`

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::{Mutex, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use vllm_riva_proto::AudioEncoding;
use vllm_riva_proto::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;
use vllm_riva_proto::asr::streaming_recognize_request::StreamingRequest;
use vllm_riva_proto::asr::{
    RecognitionConfig, StreamingRecognitionConfig, StreamingRecognizeRequest,
};

#[derive(Default)]
struct Totals {
    messages: AtomicU64,
    responses: AtomicU64,
    clips: AtomicU64,
    failures: AtomicU64,
    latencies_us: Mutex<Vec<u64>>,
}

async fn clip(
    mut client: RivaSpeechRecognitionClient<tonic::transport::Channel>,
    chunks: usize,
    chunk: Duration,
    bytes: usize,
    totals: Arc<Totals>,
    written: tokio::sync::oneshot::Sender<()>,
) {
    let (requests, receiver) = mpsc::channel(4);
    let sent: Arc<Mutex<Vec<Instant>>> = Arc::default();
    let writer = {
        let (sent, totals) = (Arc::clone(&sent), Arc::clone(&totals));
        async move {
            let config = StreamingRecognizeRequest {
                streaming_request: Some(StreamingRequest::StreamingConfig(
                    StreamingRecognitionConfig {
                        config: Some(RecognitionConfig {
                            encoding: AudioEncoding::LinearPcm.into(),
                            sample_rate_hertz: 16_000,
                            ..RecognitionConfig::default()
                        }),
                        interim_results: true,
                    },
                )),
                ..Default::default()
            };
            if requests.send(config).await.is_err() {
                return;
            }
            // The first tick is immediate. A writer that falls behind sends
            // its late chunks at once.
            let mut pace = tokio::time::interval(chunk);
            for _ in 0..chunks {
                pace.tick().await;
                sent.lock().await.push(Instant::now());
                let message = StreamingRecognizeRequest {
                    streaming_request: Some(StreamingRequest::AudioContent(vec![1; bytes])),
                    ..Default::default()
                };
                if requests.send(message).await.is_err() {
                    return;
                }
                totals.messages.fetch_add(1, Ordering::Relaxed);
            }
            // The last chunk's audio takes its time too.
            pace.tick().await;
            let _ = written.send(());
        }
    };
    let reader = async {
        let mut responses = match client.streaming_recognize(ReceiverStream::new(receiver)).await {
            Ok(responses) => responses.into_inner(),
            Err(status) => {
                eprintln!("refused: {status}");
                totals.failures.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        let mut index = 0;
        loop {
            match responses.message().await {
                Ok(Some(_)) => {
                    let now = Instant::now();
                    totals.responses.fetch_add(1, Ordering::Relaxed);
                    if let Some(at) = sent.lock().await.get(index) {
                        let latency = now.duration_since(*at).as_micros() as u64;
                        totals.latencies_us.lock().await.push(latency);
                    }
                    index += 1;
                }
                Ok(None) if index == chunks + 1 => {
                    totals.clips.fetch_add(1, Ordering::Relaxed);
                    break;
                }
                Ok(None) => {
                    eprintln!("a clip ended with {index} responses, not {}", chunks + 1);
                    totals.failures.fetch_add(1, Ordering::Relaxed);
                    break;
                }
                Err(status) => {
                    eprintln!("failed: {status}");
                    totals.failures.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }
    };
    tokio::join!(writer, reader);
}

#[tokio::main]
async fn main() {
    let mut args = std::env::args().skip(1);
    let address = args.next().expect("the gRPC address, such as http://127.0.0.1:50051");
    let streams: u64 = args.next().expect("streams").parse().expect("streams");
    let seconds: u64 = args.next().expect("seconds").parse().expect("seconds");
    let chunk_ms: u64 = args.next().map_or(160, |ms| ms.parse().expect("chunk ms"));
    let clip_seconds: u64 = args.next().map_or(15, |s| s.parse().expect("clip seconds"));
    let chunk = Duration::from_millis(chunk_ms);
    let chunks = (clip_seconds * 1000 / chunk_ms) as usize;
    let bytes = (16 * chunk_ms * 2) as usize;
    if chunks == 0 || chunk * chunks as u32 > Duration::from_secs(seconds) {
        eprintln!(
            "a clip of {clip_seconds} s in chunks of {chunk_ms} ms does not fit in {seconds} s"
        );
        std::process::exit(2);
    }

    let channel = tonic::transport::Channel::from_shared(address)
        .expect("an address")
        .connect()
        .await
        .expect("the frontend listens");
    let client = RivaSpeechRecognitionClient::new(channel);
    let totals = Arc::new(Totals::default());
    let end = Instant::now() + Duration::from_secs(seconds);
    let mut slots = tokio::task::JoinSet::new();
    for slot in 0..streams {
        let (client, totals) = (client.clone(), Arc::clone(&totals));
        slots.spawn(async move {
            // Spread the slots over one chunk.
            tokio::time::sleep(chunk * slot as u32 / streams as u32).await;
            let mut clips = tokio::task::JoinSet::new();
            while Instant::now() + chunk * chunks as u32 <= end {
                let (written, done) = tokio::sync::oneshot::channel();
                let (client, totals) = (client.clone(), Arc::clone(&totals));
                clips.spawn(clip(client, chunks, chunk, bytes, totals, written));
                if done.await.is_err() {
                    tokio::time::sleep(chunk).await;
                }
            }
            while let Some(joined) = clips.join_next().await {
                joined.expect("a clip's task ran to its end");
            }
        });
    }
    while let Some(joined) = slots.join_next().await {
        joined.expect("a slot's task ran to its end");
    }

    let mut latencies = totals.latencies_us.lock().await.clone();
    latencies.sort_unstable();
    let at = |q: f64| latencies.get(((latencies.len() as f64 - 1.0) * q) as usize).copied();
    println!(
        "{{\"streams\": {streams}, \"chunk_ms\": {chunk_ms}, \"clip_seconds\": {clip_seconds}, \
         \"messages\": {}, \"responses\": {}, \"clips\": {}, \"failures\": {}, \
         \"latency_us_p50\": {:?}, \"latency_us_p99\": {:?}, \"latency_us_max\": {:?}}}",
        totals.messages.load(Ordering::Relaxed),
        totals.responses.load(Ordering::Relaxed),
        totals.clips.load(Ordering::Relaxed),
        totals.failures.load(Ordering::Relaxed),
        at(0.5).unwrap_or(0),
        at(0.99).unwrap_or(0),
        latencies.last().copied().unwrap_or(0),
    );
    // No clip completed, such as when none could start in time: the run
    // measured nothing.
    if totals.failures.load(Ordering::Relaxed) > 0 || totals.clips.load(Ordering::Relaxed) == 0 {
        std::process::exit(1);
    }
}
