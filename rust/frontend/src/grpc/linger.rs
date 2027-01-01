// SPDX-License-Identifier: Apache-2.0

//! A connection that reads what its client still sends while it closes.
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

/// The longest a closing connection waits for its client to close too. The
/// drain's limit can end the wait sooner.
const LINGER: Duration = Duration::from_secs(5);

/// A `TcpStream` whose shutdown ends once the client has closed its side.
pub(super) struct Lingering {
    stream: TcpStream,
    /// Cancelled when the drain's grace ends: no connection waits past it.
    limit: CancellationToken,
    /// Completes when the wait must end; set once the write side is shut down.
    until: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
}

impl Lingering {
    pub(super) fn new(stream: TcpStream, limit: CancellationToken) -> Self {
        Self {
            stream,
            limit,
            until: None,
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

    /// Shut the write side down, then discard input until the client closes.
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let Self {
            stream,
            limit,
            until,
        } = &mut *self;
        if until.is_none() {
            ready!(Pin::new(&mut *stream).poll_shutdown(cx))?;
        }
        let until = until.get_or_insert_with(|| {
            let limit = limit.clone().cancelled_owned();
            Box::pin(async move {
                let _ = tokio::time::timeout(LINGER, limit).await;
            })
        });
        let mut discarded = [0; 8192];
        // Tokio's cooperative budget makes one of the two polls pend when a
        // client sends without pause.
        loop {
            if until.as_mut().poll(cx).is_ready() {
                return Poll::Ready(Ok(()));
            }
            let mut input = ReadBuf::new(&mut discarded);
            let read = ready!(Pin::new(&mut *stream).poll_read(cx, &mut input));
            if read.is_err() || input.filled().is_empty() {
                return Poll::Ready(Ok(()));
            }
        }
    }
}
