"""The reader of untrusted uploads: a file's duration, and its decode.

``exceeds`` tells from the packets whether an upload is above a duration. The
server calls it on a thread, as core opens the same bytes in the same process
whenever libsndfile cannot read them.

``long_files`` runs this file as a script to decode a file to disk. The script
imports only the standard library, numpy and PyAV, so that the child process
loads neither vLLM nor torch. The one argument is a JSON object:

* ``path``: the server's ``sys.path``, since the interpreter starts isolated;
* ``parent``: the server's process ID;
* ``source``: a descriptor of the encoded file;
* ``pcm``: a descriptor to write 16 kHz mono float32 samples to.

It answers on standard output, one line a message:

* ``n <bytes>``: it wants to write that many bytes, and waits for one byte
  on standard input before it does; what it asked for before is written;
* ``d <samples>``: the decoded file is complete;
* ``e <kind>``: it failed: ``invalid`` (the audio cannot be read) or
  ``full`` (the disk took no more).

It ends when standard input closes, which the end of the server causes.
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any

RATE = 16_000
#: Samples a block, 1 MiB: about 16 s of audio.
BLOCK = 262_144
#: How far the packets' sum and the last packet's end may differ, in seconds.
PACKET_TOLERANCE = 1.0
#: The shortest packet of a codec in use, in seconds: Opus's.
SHORTEST_PACKET = 0.0025
#: The address space the decode may add to what the imports hold. A file of
#: ten hours needs some tens of MiB: its container's index, one frame and one
#: block. The rest is for an unusual file; a hostile one ends the decode here
#: before it takes the server's memory.
MEMORY = 1 << 30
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


def limit_memory() -> None:
    """Bound this process's address space; only Linux enforces it.

    What the imports hold comes first, whatever their thread pools reserve
    on a machine with many cores, so that ``MEMORY`` is the decode's own.
    """
    if sys.platform == "linux":
        import resource

        with open("/proc/self/statm", "rb") as file:
            held = int(file.read().split()[0]) * resource.getpagesize()
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = held + MEMORY
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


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


def open_audio(file: Any) -> Any:
    """Open ``file`` with FFmpeg, which opens nothing else.

    Raises:
        InvalidAudio: It has no audio stream.
        av.error.FFmpegError: FFmpeg cannot read it.
    """
    import av

    container = av.open(file, mode="r", options=OPTIONS)
    if not container.streams.audio:
        container.close()
        raise InvalidAudio("no audio stream")
    return container


def exceeds(
    audio: bytes, limit: float, stopped: Callable[[], bool]
) -> bool | None:
    """Whether the packets of ``audio`` last longer than ``limit`` seconds.

    ``None`` when they cannot tell: a packet has no duration, the packets lie
    apart, or there are more than a file within the limit can have. It stops
    at the first packet above the limit, and when ``stopped`` says so.
    """
    with open_audio(io.BytesIO(audio)) as container:
        stream = container.streams.audio[0]
        base = stream.time_base
        total = 0
        first = end = None
        for count, packet in enumerate(container.demux(stream)):
            if packet.size == 0:  # the flush packet after the last one
                continue
            if (
                not packet.duration
                or packet.duration < 0
                or count > limit / SHORTEST_PACKET
                or stopped()
            ):
                return None
            total += packet.duration
            if total * base > limit:
                return True
            if packet.pts is not None:
                first = packet.pts if first is None else first
                end = max(end or first, packet.pts + packet.duration)
        # Some containers do not start at zero.
        lasts = 0 if first is None or end is None else end - first
        apart = abs(total - lasts) * base
        return False if apart <= PACKET_TOLERANCE else None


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
            # One frame at 1 Hz would become gigabytes: about a block a time.
            step = max(1, BLOCK * rate // RATE)
            for start in range(0, len(mono), step):
                native = av.AudioFrame.from_ndarray(
                    mono[None, start : start + step], "fltp", "mono"
                )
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
        view = memoryview(block.tobytes())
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
    """Decode the upload and answer; see the module's description."""
    die_with(arguments["parent"])
    source, pcm = arguments["source"], arguments["pcm"]
    close_all_but({source, pcm})
    sys.path[:] = arguments["path"]
    import av
    import numpy  # noqa: F401  (loaded before the memory is bounded)

    grants = Grants()
    limit_memory()
    try:
        with os.fdopen(source, "rb") as file:
            file.seek(0)
            with open_audio(file) as container:
                say(f"d {write_samples(container, pcm, grants)}")
    except (av.error.FFmpegError, InvalidAudio, ValueError, MemoryError):
        say("e invalid")
    except OSError as error:
        full = error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG)
        if not full:
            raise
        say("e full")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
