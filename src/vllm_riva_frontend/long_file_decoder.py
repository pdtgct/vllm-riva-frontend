"""The child process that reads an untrusted upload with FFmpeg.

``long_files`` runs this file as a script, never as a module of the package:
it imports only the standard library, numpy and PyAV, so the child loads
neither vLLM nor torch. The one argument is a JSON object:

* ``path``: the server's ``sys.path``, since the interpreter starts isolated;
* ``parent``: the server's process ID;
* ``source``: a descriptor of the encoded file, or ``null`` when the upload
  arrives on standard input, ``size`` bytes of it;
* ``pcm``: a descriptor to write 16 kHz mono float32 samples to, or ``null``
  to add up the packets' durations without decoding.

It answers on standard output, one line a message:

* ``n <bytes>``: it wants to write that many bytes, and waits for one byte
  on standard input before it does;
* ``p <seconds>``: the audio's duration, or ``p`` alone when the packets
  cannot tell;
* ``d <samples>``: the decoded file is complete;
* ``e <kind>``: it failed: ``invalid`` (the audio cannot be read) or
  ``full`` (the disk took no more).

It ends when standard input closes, which the end of the server causes.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import sys
import threading
from collections.abc import Iterator
from typing import Any

RATE = 16_000
#: Samples a block, 1 MiB: about 16 s of audio.
BLOCK = 262_144
#: How far the packets' sum and the last packet's end may differ, in seconds.
PACKET_TOLERANCE = 1.0
#: Containers of recorded audio. Formats that name other files or addresses
#: (playlists, ``concat``) are not among them, and no protocol is, so an
#: upload opens nothing but itself.
OPTIONS = {
    "format_whitelist": (
        "aac,ac3,aiff,amr,ape,asf,au,avi,caf,eac3,flac,flv,matroska,mov,mp3,"
        "mpeg,mpegts,ogg,tta,voc,w64,wav,wv"
    ),
    "protocol_whitelist": "none",
}


class InvalidAudio(Exception):
    """The upload is not audio that can be read to its end."""


def die_with(parent: int) -> None:
    """End this process when the server ends, a stuck native call included."""
    if sys.platform == "linux":
        import ctypes

        # PR_SET_PDEATHSIG; the server may have ended before it was set.
        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
        if os.getppid() != parent:
            os._exit(1)


def close_all_but(keep: set[int | None]) -> None:
    """Close every descriptor but the standard ones and ``keep``.

    An event loop other than asyncio's own leaves the server's descriptors
    open here when they are not marked close-on-exec: its sockets, say.
    """
    for name in os.listdir("/dev/fd"):
        if int(name) > 2 and int(name) not in keep:
            with contextlib.suppress(OSError):  # the listing's own
                os.close(int(name))


def say(message: str) -> None:
    """Send the server one line."""
    os.write(1, f"{message}\n".encode())


class Grants:
    """The server's permissions to write, read on a thread of their own.

    The thread also sees standard input close and ends the process.
    """

    def __init__(self) -> None:
        """Start to read standard input."""
        self._granted = threading.Semaphore(0)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while os.read(0, 1):
            self._granted.release()
        os._exit(1)

    def ask(self, count: int) -> None:
        """Wait until the server lets ``count`` bytes be written."""
        say(f"n {count}")
        self._granted.acquire()


def read_input(size: int) -> bytes:
    """``size`` bytes of standard input; its early end ends the process."""
    parts: list[bytes] = []
    while size:
        part = os.read(0, min(size, 1 << 20))
        if not part:
            os._exit(1)
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def packet_seconds(container: Any) -> float | None:
    """The sum of the packets' durations, or ``None`` when it cannot be told."""
    stream = container.streams.audio[0]
    total = end = 0
    for packet in container.demux(stream):
        if packet.size == 0:  # the flush packet after the last one
            continue
        if not packet.duration or packet.duration < 0:
            return None
        total += packet.duration
        if packet.pts is not None:
            end = max(end, packet.pts + packet.duration)
    seconds = float(total * stream.time_base)
    apart = abs(seconds - float(end * stream.time_base))
    return seconds if apart <= PACKET_TOLERANCE else None


def samples_of(container: Any) -> Iterator[Any]:
    """The first audio stream, mixed to mono and resampled, piece by piece.

    The channels are averaged at the native rate and one resampler takes the
    mean, as core does for the files its libsndfile backend reads, so both
    give the same samples.
    """
    import av

    to_float = av.AudioResampler(format="fltp")
    to_rate = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
    rate = taken = given = 0
    stream = container.streams.audio[0]
    for decoded in container.decode(stream):
        for frame in to_float.resample(decoded):
            channels = frame.to_ndarray()
            mono = channels.mean(axis=0) if len(channels) > 1 else channels[0]
            rate = rate or frame.sample_rate
            if frame.sample_rate != rate:
                raise InvalidAudio("the sample rate changes")
            taken += len(mono)
            if rate == RATE:
                yield mono
                continue
            native = av.AudioFrame.from_ndarray(mono[None], "fltp", "mono")
            native.sample_rate = rate
            for piece in to_rate.resample(native):
                given += piece.samples
                yield piece.to_ndarray()[0]
    if container.format.name == "flac" and taken < (stream.duration or 0):
        # FFmpeg may skip damaged FLAC frames, which core's decoder refuses.
        raise InvalidAudio("frames are missing")
    if rate not in (0, RATE):
        # The resampler's tail ends in padding: keep the audio's own length.
        left = -(-taken * RATE // rate) - given
        for piece in to_rate.resample(None):
            yield piece.to_ndarray()[0][: max(0, left)]
            left -= piece.samples


def write_samples(container: Any, pcm: int, grants: Grants) -> int:
    """Write the decoded audio to ``pcm`` in blocks; return its length."""
    import numpy as np

    total = held = 0
    pieces: list[Any] = []

    def flush() -> None:
        block = np.concatenate(pieces).astype("<f4", copy=False)
        if not np.isfinite(block).all():
            raise InvalidAudio("a sample is not finite")
        grants.ask(block.nbytes)
        view = memoryview(block).cast("B")
        while view:
            view = view[os.write(pcm, view) :]
        pieces.clear()

    for piece in samples_of(container):
        pieces.append(piece)
        held += len(piece)
        total += len(piece)
        if held >= BLOCK:
            flush()
            held = 0
    if held:
        flush()
    return total


def main(arguments: dict[str, Any]) -> None:
    """Read the upload and answer; see the module's description."""
    die_with(arguments["parent"])
    source, pcm = arguments["source"], arguments["pcm"]
    close_all_but({source, pcm})
    sys.path[:] = arguments["path"]
    import io

    import av

    file: Any
    if source is None:
        file = io.BytesIO(read_input(arguments["size"]))
    else:
        file = os.fdopen(source, "rb")
        file.seek(0)
    grants = Grants()
    try:
        with av.open(file, mode="r", options=OPTIONS) as container:
            if not container.streams.audio:
                raise InvalidAudio("no audio stream")
            if pcm is None:
                seconds = packet_seconds(container)
                say("p" if seconds is None else f"p {seconds}")
            else:
                say(f"d {write_samples(container, pcm, grants)}")
    except (av.error.FFmpegError, InvalidAudio, ValueError):
        say("e invalid")
    except OSError as error:
        full = error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG)
        if not full:
            raise
        say("e full")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
