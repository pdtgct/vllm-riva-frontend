"""Files above core's limits: their disk space, their decoder, their places.

The file route keeps an ordinary file in memory. A file above core's upload
or duration limit goes to disk instead, when the session factory declares
``supports_long_files``: the upload is written out as it arrives, a child
process decodes it once into 16 kHz mono float32, and the factory gets a
read-only memory map of the result. This module holds what that needs:

* ``open_long_files``: the startup checks of the directory;
* ``LongFiles``: the server's places and disk budget, and the test of a
  file's duration from its packets;
* ``LongFile``: what one request holds of them, each freed exactly once.

Both files of a request are unlinked as soon as they are open, so their space
returns when the last descriptor and map close, also after a crash.
"""

from __future__ import annotations

import asyncio
import ctypes
import errno
import importlib.util
import io
import json
import logging
import os
import sys
import tempfile
import threading
import traceback
import wave
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from contextlib import contextmanager, suppress
from typing import Any, TypeVar

import numpy as np

from vllm_riva_frontend import long_file_decoder
from vllm_riva_frontend.config import PLUGIN_KEY, FrontendConfig, StartupError
from vllm_riva_frontend.errors import FrontendError

T = TypeVar("T")

_LOG = logging.getLogger(__name__)

RATE = long_file_decoder.RATE
_SAMPLE_BYTES = 4
#: ``f_type`` of the file systems that keep files in memory: tmpfs, ramfs.
_IN_MEMORY = frozenset({0x01021994, 0x858458F6})
#: An upload with fewer bytes for each second of the duration limit is an
#: ordinary file: 4 kb/s, below what speech is encoded at in practice. A long
#: file below it goes to core, which refuses it as before.
_LEAST_BYTES_A_SECOND = 500
#: Seconds the packet pass may take in all. It reads at most core's upload
#: limit from memory, a fraction of a second of work, and every ordinary
#: compressed file waits for it.
_PACKET_PASS_SECONDS = 10.0
_NO_SPACE = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EFBIG})


class DecoderStalled(FrontendError):
    """The decoder made no progress within its bound (HTTP 504)."""

    def __init__(self) -> None:
        """Name the option that bounds the decoder."""
        super().__init__(
            "request_timeout",
            "the audio decoder made no progress within "
            "long_file_decode_timeout",
        )


class _NoSpace(Exception):
    """The disk has too little free space for the next write."""


def _busy(detail: str) -> FrontendError:
    _LOG.warning("%s: a long file was refused: %s", PLUGIN_KEY, detail)
    return FrontendError("busy", detail, authority="load_shed")


async def _to_end(work: Awaitable[T]) -> T:
    """Await ``work`` to its end; a cancellation meanwhile is raised then."""
    task = asyncio.ensure_future(work)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as error:
            cancelled = error
    if cancelled is not None:
        if not task.cancelled():
            task.exception()
        raise cancelled
    return task.result()


async def _in_thread(function: Callable[..., T], *arguments: Any) -> T:
    """Run a disk operation off the event loop, always to its end.

    A thread cannot be interrupted, so its descriptor stays open until then.
    """
    loop = asyncio.get_running_loop()
    return await _to_end(loop.run_in_executor(None, function, *arguments))


# ------------------------------------------------------------ the directory


def _on_disk(path: str) -> bool:
    """Whether ``path`` is on a disk; only Linux is asked."""
    if sys.platform != "linux":
        return True
    # ``os.statvfs`` does not give the type. ``f_type`` is the first member.
    result = ctypes.create_string_buffer(512)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.statfs(os.fsencode(path), result) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), path)
    return int.from_bytes(result.raw[:4], sys.byteorder) not in _IN_MEMORY


def _directory_fault(path: str) -> str | None:
    """What makes ``path`` unsuitable for long files, or ``None``."""
    if not os.path.isdir(path):
        return "is not a directory"
    try:
        descriptor, name = tempfile.mkstemp(dir=path, prefix="riva-long-file-")
        os.close(descriptor)
        os.unlink(name)
        if not _on_disk(path):
            return "is not on a disk: its files are kept in memory"
    except OSError as error:
        return f"is not writable ({error.strerror})"
    return None


# @spec ING-FILE-099
def open_long_files(
    config: FrontendConfig,
    *,
    clock: Any,
    upload_limit: int,
    duration_limit: float,
) -> LongFiles | None:
    """Check the directory and return the server's long files, or ``None``.

    ``upload_limit`` (bytes) and ``duration_limit`` (seconds) are the limits
    of an ordinary file. An unsuitable directory that the operator named
    fails startup; the default one turns long files off with a warning.

    Raises:
        StartupError: ``long_file_directory`` is not suitable.
    """
    if importlib.util.find_spec("av") is None:
        _LOG.warning(
            "%s: long files are off: PyAV (the package av) is not installed",
            PLUGIN_KEY,
        )
        return None
    named = config.long_file_directory
    try:
        directory = named or tempfile.gettempdir()
        fault = _directory_fault(directory)
    except OSError:
        directory, fault = "the system's temporary directory", "is not usable"
    if fault is not None:
        message = (
            f"{PLUGIN_KEY}.long_file_directory {fault}"
            if named
            else f"{PLUGIN_KEY}: long files are off: {directory} {fault}; "
            "name a directory on a disk with long_file_directory"
        )
        if named:
            raise StartupError([message])
        _LOG.warning(message)
        return None
    long_files = LongFiles(
        config,
        clock=clock,
        directory=directory,
        upload_limit=upload_limit,
        duration_limit=duration_limit,
    )
    _LOG.info(
        "%s: long files are on: files above %d bytes or %g s are written to "
        "%s, at most %d bytes for all of them, with %d bytes of the disk "
        "kept free",
        PLUGIN_KEY,
        upload_limit,
        duration_limit,
        directory,
        config.long_file_disk_bytes,
        long_files.min_free,
    )
    return long_files


# ---------------------------------------------------------------- the server


class LongFiles:
    """The places and the disk budget of the server's long files."""

    def __init__(
        self,
        config: FrontendConfig,
        *,
        clock: Any,
        directory: str,
        upload_limit: int,
        duration_limit: float,
    ) -> None:
        """Size the budget; the default free space is a tenth of the disk."""
        self.config = config
        self.clock = clock
        self.directory = directory
        self.upload_limit = upload_limit
        self.duration_limit = duration_limit
        disk = os.statvfs(directory)
        self.min_free: int = (
            config.long_file_min_free_bytes
            or disk.f_blocks * disk.f_frsize // 10
        )
        #: Long files that hold a place, and the bytes they have reserved.
        self.active = 0
        self.used_bytes = 0
        self._lock = threading.Lock()

    def charge(self, count: int) -> None:
        """Add ``count`` bytes, or less than none, to what is reserved."""
        with self._lock:
            self.used_bytes += count

    # @spec ING-FILE-100
    async def exceeds_duration(self, audio: bytes) -> bool | None:
        """Whether an upload held in memory lasts longer than core allows.

        ``None`` when only a decode can tell. The packets are read, not
        decoded, in the decoder's child process. Two kinds of file need no
        process: one too small to be long at any realistic bit rate, and a
        PCM WAV, whose size bounds its duration whatever its header claims.

        A pass that fails leaves the file to core, which decides on it as
        before: long files must not cost an ordinary file its transcript.
        """
        limit = self.duration_limit
        if len(audio) < limit * _LEAST_BYTES_A_SECOND:
            return False
        with suppress(wave.Error, EOFError):
            with wave.open(io.BytesIO(audio[:4096])) as header:
                rate = header.getframerate()
                frame = header.getnchannels() * header.getsampwidth()
            if len(audio) <= limit * rate * frame:
                return False
        work = asyncio.ensure_future(self.run_decoder(data=audio))
        timer = self.clock.timer(self.clock.monotonic() + _PACKET_PASS_SECONDS)
        try:
            await asyncio.wait(
                {work, timer}, return_when=asyncio.FIRST_COMPLETED
            )
            if not work.done():
                raise DecoderStalled
            answer = work.result()
            return float(answer) > limit if answer else None
        except Exception as error:
            if getattr(error, "code", None) != "invalid_audio":
                _LOG.warning(
                    "%s: a file's duration was not read (%s); the file goes "
                    "to the ordinary path",
                    PLUGIN_KEY,
                    type(error).__name__,
                )
            return False
        finally:
            timer.cancel()
            work.cancel()
            await _to_end(asyncio.wait({work}))  # the child has ended too

    # @spec ING-FILE-102
    async def run_decoder(
        self,
        *,
        data: bytes = b"",
        source: int | None = None,
        pcm: int | None = None,
        grant: Callable[[int], Awaitable[None]] | None = None,
    ) -> str:
        """Run ``long_file_decoder`` in a child process; return its answer.

        The child gets the two descriptors and no other of the server's.
        However this call ends, the child has ended too.

        Raises:
            FrontendError: ``invalid_audio``; ``busy`` when the disk is full;
                ``DecoderStalled`` after ``long_file_decode_timeout`` without
                a message; ``internal`` when the child ended on its own.
        """
        arguments = {
            "path": sys.path,
            "parent": os.getpid(),
            "source": source,
            "size": len(data),
            "pcm": pcm,
        }
        starting = asyncio.ensure_future(
            asyncio.create_subprocess_exec(
                sys.executable,
                # Isolated, without the ``site`` module: it starts faster, and
                # ``path`` gives it the server's own import path.
                "-I",
                "-S",
                long_file_decoder.__file__,
                json.dumps(arguments),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                pass_fds=[fd for fd in (source, pcm) if fd is not None],
            )
        )
        try:
            process = await asyncio.shield(starting)
            return await self._converse(process, data, grant)
        finally:
            await _to_end(_end_process(starting))

    async def _converse(
        self,
        process: asyncio.subprocess.Process,
        data: bytes,
        grant: Callable[[int], Awaitable[None]] | None,
    ) -> str:
        assert process.stdin is not None and process.stdout is not None

        async def feed() -> None:
            assert process.stdin is not None
            # A child that ended says so on its output.
            with suppress(ConnectionError):
                for start in range(0, len(data), 1 << 20):
                    process.stdin.write(data[start : start + (1 << 20)])
                    await process.stdin.drain()

        await self._within(feed())
        while True:
            line = await self._within(process.stdout.readline())
            kind, _, value = line.decode("ascii", "replace").partition(" ")
            if kind == "n" and grant is not None and value.strip().isdigit():
                await grant(int(value))
                process.stdin.write(b".")
            elif kind.strip() in ("p", "d"):
                return value.strip()
            elif line == b"e invalid\n":
                raise FrontendError(
                    "invalid_audio",
                    "Invalid or corrupted audio data. Ensure the input is a "
                    "valid audio or video file (e.g. a complete WAV, MP3, or "
                    "MP4).",
                )
            elif line == b"e full\n":
                raise _busy("the disk of the long files is full")
            else:
                _LOG.error("%s: an audio decoder process failed", PLUGIN_KEY)
                raise FrontendError(
                    "internal", "the audio decoder ended unexpectedly"
                )

    async def _within(self, step: Coroutine[Any, Any, T]) -> T:
        """One step of the conversation, within ``long_file_decode_timeout``."""
        task = asyncio.ensure_future(step)
        timer = self.clock.timer(
            self.clock.monotonic() + self.config.long_file_decode_timeout
        )
        try:
            await asyncio.wait(
                {task, timer}, return_when=asyncio.FIRST_COMPLETED
            )
            if not task.done():
                raise DecoderStalled
            return task.result()
        finally:
            timer.cancel()
            task.cancel()


async def _end_process(
    starting: asyncio.Future[asyncio.subprocess.Process],
) -> None:
    """Kill the child, if it started and still runs, and reap it."""
    try:
        process = await starting
    except Exception:
        return  # it did not start: the caller has the error
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    assert process.stdin is not None
    process.stdin.close()
    await process.wait()


# --------------------------------------------------------------- one request


class _DiskFile:
    """One unlinked file: its descriptor and the bytes it has reserved."""

    def __init__(self, files: LongFiles) -> None:
        self._files = files
        self.descriptor: int | None = None
        self.size = 0

    def open(self) -> None:
        """Create the file, readable by its owner only, and unlink it."""
        self.descriptor, name = tempfile.mkstemp(
            dir=self._files.directory, prefix="riva-long-file-"
        )
        os.unlink(name)

    async def reserve(self, count: int) -> None:
        """Take ``count`` bytes of the budget, then look at the free space."""
        self._files.charge(count)
        self.size += count
        await self._try(self._check_free, count)

    async def append(self, data: bytes) -> None:
        """Write ``data``, already reserved, at the end of the file."""
        await self._try(self._write, data)

    async def _try(self, function: Callable[[Any], None], argument: Any) -> Any:
        try:
            await _in_thread(function, argument)
        except _NoSpace:
            raise _busy(
                "the disk has less free space than long_file_min_free_bytes"
            ) from None
        except OSError as error:
            if error.errno not in _NO_SPACE:
                raise
            raise _busy("the disk of the long files is full") from None

    def _check_free(self, count: int) -> None:
        assert self.descriptor is not None
        disk = os.fstatvfs(self.descriptor)
        if disk.f_bavail * disk.f_frsize - count < self._files.min_free:
            raise _NoSpace

    def _write(self, data: bytes) -> None:
        assert self.descriptor is not None
        view = memoryview(data)
        while view:
            view = view[os.write(self.descriptor, view) :]

    def close(self) -> None:
        """Close the file and return its budget, once.

        The last close of an unlinked file frees its blocks, which takes a
        while for a large one, so a thread does it.
        """
        descriptor, self.descriptor = self.descriptor, None
        if descriptor is not None:
            threading.Thread(target=self._free, args=(descriptor,)).start()

    def _free(self, descriptor: int) -> None:
        os.close(descriptor)
        self._files.charge(-self.size)
        self.size = 0


# @spec ING-FILE-101, ING-FILE-103
class LongFile:
    """What one request holds: a place, two files and their budget.

    A request has nothing until its first ``write``. ``close`` may be called
    at any time and more than once; work in progress ends first. A mapped
    file's budget returns when the map is gone, not at ``close``.
    """

    def __init__(self, files: LongFiles) -> None:
        """Hold nothing yet."""
        self._files = files
        self._encoded = _DiskFile(files)
        self._pcm = _DiskFile(files)
        self._place = False
        self._working = False
        self._closing = False
        self._mapped = False
        #: Decoded samples, once ``decode`` has returned.
        self.length = 0

    @property
    def spooled(self) -> bool:
        """Whether the upload went to disk."""
        return self._place

    @property
    def memory_bytes(self) -> int:
        """The upload's bytes that stay in memory: core's upload limit."""
        return self._files.upload_limit

    @property
    def stall_timeout(self) -> float:
        """The longest time without upload progress, in seconds."""
        return self._files.config.long_file_upload_timeout

    @contextmanager
    def _work(self) -> Iterator[None]:
        self._working = True
        try:
            yield
        finally:
            self._working = False
            if self._closing:
                self.close()

    async def _reserve(self, file: _DiskFile, count: int) -> None:
        budget = self._files.config.long_file_disk_bytes
        if self._encoded.size + self._pcm.size + count > budget:
            raise FrontendError(
                "request_too_large",
                f"the file is not within long_file_disk_bytes ({budget} bytes)",
            )
        if self._files.used_bytes + count > budget:
            raise _busy("the long files have used up long_file_disk_bytes")
        await file.reserve(count)

    async def write(self, data: bytes) -> None:
        """Write the next piece of the upload; the first one takes a place.

        Raises:
            FrontendError: ``busy`` without a free place, budget or space;
                ``request_too_large`` above the whole budget.
        """
        with self._work():
            if not self._place:
                if self._files.active >= (
                    self._files.config.long_file_max_concurrent
                ):
                    raise _busy(
                        "long_file_max_concurrent long files are in progress"
                    )
                self._files.active += 1
                self._place = True
                await _in_thread(self._encoded.open)
            await self._reserve(self._encoded, len(data))
            await self._encoded.append(data)

    async def decode(self) -> float:
        """Decode the upload to the second file; return its seconds.

        Raises:
            FrontendError: As ``write`` and ``LongFiles.run_decoder``;
                ``request_too_large`` above
                ``long_file_max_duration_seconds``.
        """
        longest = self._files.config.long_file_max_duration_seconds

        async def grant(count: int) -> None:
            seconds = (self._pcm.size + count) / _SAMPLE_BYTES / RATE
            if longest is not None and seconds > longest:
                raise FrontendError(
                    "request_too_large",
                    "the audio is not within long_file_max_duration_seconds "
                    f"({longest:g} s)",
                )
            await self._reserve(self._pcm, count)

        with self._work():
            await _in_thread(self._pcm.open)
            pcm = self._pcm.descriptor
            assert pcm is not None
            answer = await self._files.run_decoder(
                source=self._encoded.descriptor, pcm=pcm, grant=grant
            )
            self.length = int(answer)
            size = self.length * _SAMPLE_BYTES
            # A map past the end of its file would end the server.
            if not size == self._pcm.size == os.fstat(pcm).st_size:
                raise FrontendError("internal", "the decoded file is not whole")
            self._encoded.close()
        if not self.length:
            raise FrontendError("invalid_audio", "No audio found in the input.")
        return self.length / RATE

    def samples(self) -> np.ndarray:
        """Map the decoded file read-only; the caller holds the only map."""
        assert self._pcm.descriptor is not None
        with os.fdopen(self._pcm.descriptor, "rb", closefd=False) as file:
            samples = np.memmap(file, np.float32, "r", shape=(self.length,))
        self._mapped = True
        weakref.finalize(samples.base, self._pcm.close).atexit = False
        return samples

    def call_ended(self, call: asyncio.Future[Any]) -> None:
        """Free everything once the call on the samples has ended.

        A failed call's traceback would keep its frames, and so the map,
        until the garbage collector runs.
        """
        pending: list[BaseException | None] = []
        try:
            pending.append(call.exception())
        except asyncio.CancelledError as cancelled:
            pending.append(cancelled)
        seen: set[int] = set()
        while pending:
            error = pending.pop()
            if error is None or id(error) in seen:
                continue
            seen.add(id(error))
            traceback.clear_frames(error.__traceback__)
            pending += [error.__cause__, error.__context__]
            pending += getattr(error, "exceptions", ())
        self.close()

    def close(self) -> None:
        """Free the place and the files, a mapped one when its map is gone."""
        if self._working:
            self._closing = True
            return
        self._encoded.close()
        if not self._mapped:
            self._pcm.close()
        if self._place:
            self._place = False
            self._files.active -= 1
