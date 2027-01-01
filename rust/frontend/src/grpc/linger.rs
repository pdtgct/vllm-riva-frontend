// SPDX-License-Identifier: Apache-2.0

//! A connection that, while the server drains, reads what its client still
//! sends before it closes.
//!
//! Closing a socket that holds unread input resets the connection, and a
//! reset can destroy the part of a reply that has not reached the client.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;
use tonic::transport::server::{Connected, TcpConnectInfo};

/// The longest a drain waits for the clients of streams that have ended: a
/// closing connection for its client to close too, and the listener for every
/// connection to end. The drain's grace can end the wait sooner.
pub(super) const LINGER: Duration = Duration::from_secs(5);

/// The drain of the listener, as its connections see it.
#[derive(Clone)]
pub(super) struct Drain {
    /// Cancelled when the drain begins. Before it a connection closes at once.
    pub(super) begun: CancellationToken,
    /// Cancelled when the drain's grace ends. No connection waits past it.
    pub(super) grace_ended: CancellationToken,
}

/// A `TcpStream` whose shutdown, during a drain, ends once the client has
/// closed its side.
pub(super) struct Lingering {
    stream: TcpStream,
    drain: Drain,
    closing: Closing,
}

enum Closing {
    /// The write side is open.
    No,
    /// The write side is shut down; the wait ends with the future at the latest.
    Waiting(Pin<Box<dyn Future<Output = ()> + Send>>),
    Done,
}

impl Lingering {
    pub(super) fn new(stream: TcpStream, drain: Drain) -> Self {
        Self {
            stream,
            drain,
            closing: Closing::No,
        }
    }
}

impl Connected for Lingering {
    type ConnectInfo = TcpConnectInfo;

    fn connect_info(&self) -> Self::ConnectInfo {
        self.stream.connect_info()
    }
}

impl AsyncRead for Lingering {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for Lingering {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    /// Shut the write side down. During a drain, then discard input until the
    /// client closes.
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let Self {
            stream,
            drain,
            closing,
        } = &mut *self;
        if let Closing::No = closing {
            ready!(Pin::new(&mut *stream).poll_shutdown(cx))?;
            *closing = if drain.begun.is_cancelled() {
                let grace_ended = drain.grace_ended.clone().cancelled_owned();
                Closing::Waiting(Box::pin(async move {
                    let _ = tokio::time::timeout(LINGER, grace_ended).await;
                }))
            } else {
                Closing::Done
            };
        }
        if let Closing::Waiting(until) = closing {
            ready!(poll_closed(stream, until.as_mut(), cx));
            *closing = Closing::Done;
        }
        Poll::Ready(Ok(()))
    }
}

/// Discard what `stream` receives until its client has closed or `until`
/// completes.
fn poll_closed(
    stream: &mut TcpStream,
    mut until: Pin<&mut (dyn Future<Output = ()> + Send)>,
    cx: &mut Context<'_>,
) -> Poll<()> {
    let mut discarded = [0; 8192];
    // Tokio's cooperative budget makes one of the two polls pend when a client
    // sends without pause.
    loop {
        if until.as_mut().poll(cx).is_ready() {
            return Poll::Ready(());
        }
        let mut input = ReadBuf::new(&mut discarded);
        let read = ready!(Pin::new(&mut *stream).poll_read(cx, &mut input));
        if read.is_err() || input.filled().is_empty() {
            return Poll::Ready(());
        }
    }
}
