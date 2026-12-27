"""Files above core's limits: their disk space, their decoder, their places.

The file route keeps an ordinary file in memory. A file above core's upload
or duration limit goes to disk instead, when the session factory declares
``supports_long_files``: the upload is written out as it arrives, a child
process decodes it once into 16 kHz mono float32, and the factory gets a
read-only memory map of the result. This module holds what that needs:

* ``open_long_files``: the startup checks of the directory;
* ``LongFiles``: the server's places and disk budget, the test of a file's
  duration from its packets, and the decoder's process;
* ``LongFile``: what one request holds of them, each freed exactly once.

Both files of a request are unlinked as soon as they are open, so their space
returns when the last descriptor and map close, also after a crash.
"""

from __future__ import annotations

import asyncio
import ctypes
import errno
import functools
import importlib.util
import json
import logging
import os
import sys
import tempfile
import threading
import traceback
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
#: Seconds the packet pass may take in all. It reads at most core's upload
#: limit from memory, some tens of milliseconds of work, and every ordinary
#: file waits for it.
_PACKET_PASS_SECONDS = 10.0
#: Packet passes at once. A pass stuck in the library cannot be stopped and
#: keeps its upload, so this also bounds what stuck passes hold: four uploads
#: of core's upload limit. Four are enough, at tens of milliseconds a pass.
_PACKET_PASSES = 4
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


class _PassesStalled(Exception):
    """Every packet pass at work is past its time."""


class _NoSpace(Exception):
    """The disk has too little free space for the next write."""


def _busy(detail: str) -> FrontendError:
    _LOG.warning("%s: no room for a long file: %s", PLUGIN_KEY, detail)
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
        #: Long files that hold a place, the bytes they have reserved, and
        #: those of them that no write has yet taken from the free space.
        self.active = 0
        self.used_bytes = 0
        self.unwritten_bytes = 0
        self._lock = threading.Lock()
        #: The packet passes at work, each with the time it had to end by.
        self._passes: dict[asyncio.Future[bool | None], float] = {}
        self._stall_logged = False

    def charge(self, *, used: int = 0, unwritten: int = 0) -> None:
        """Change what is reserved, and what of it is not yet written."""
        with self._lock:
            self.used_bytes += used
            self.unwritten_bytes += unwritten

    # @spec ING-FILE-100
    async def exceeds_duration(self, audio: bytes) -> bool | None:
        """Whether an upload held in memory lasts longer than core allows.

        ``None`` when only a decode can tell. The packets are read, not
        decoded, on a thread of this process, as core's own decoder opens
        the same bytes. A pass that fails leaves the file to core, which
        decides on it as before: long files must not cost an ordinary file
        its transcript.
        """
        try:
            return await self._read_packets(audio)
        except _PassesStalled:
            if not self._stall_logged:
                self._stall_logged = True
                _LOG.warning(
                    "%s: every read of a file's duration is stuck; until one "
                    "returns, core decides on files within its upload limit",
                    PLUGIN_KEY,
                )
        except Exception as error:
            _LOG.warning(
                "%s: a file's duration was not read (%s); core decides on it",
                PLUGIN_KEY,
                type(error).__name__,
            )
        return False

    async def _read_packets(self, audio: bytes) -> bool | None:
        """Run the packet pass, within its time and after others if need be.

        Each pass has a daemon thread of its own: one that is stuck keeps no
        worker from core's decodes or the disk, and does not hold up the
        interpreter's exit. It keeps its turn until its call returns.
        """
        loop = asyncio.get_running_loop()
        deadline = self.clock.monotonic() + _PACKET_PASS_SECONDS
        while len(self._passes) >= _PACKET_PASSES:
            last = max(self._passes.values())
            if last <= self.clock.monotonic():
                raise _PassesStalled
            # A later arrival may take the turn that ends the wait.
            await self._until(min(deadline, last), *self._passes)
            if self.clock.monotonic() >= deadline:
                raise TimeoutError
        work: asyncio.Future[bool | None] = loop.create_future()
        self._passes[work] = deadline
        work.add_done_callback(self._pass_ended)
        stopped = threading.Event()

        def run() -> None:
            settle: Callable[[], None]
            try:
                answer = long_file_decoder.exceeds(
                    audio, self.duration_limit, stopped.is_set
                )
                settle = functools.partial(work.set_result, answer)
            except Exception as error:
                settle = functools.partial(work.set_exception, error)
            with suppress(RuntimeError):  # the loop is closed
                loop.call_soon_threadsafe(settle)

        try:
            threading.Thread(target=run, daemon=True).start()
        except RuntimeError as error:  # no more threads
            work.set_exception(error)
        try:
            await self._until(deadline, work)
            if not work.done():
                raise TimeoutError
            return work.result()
        finally:
            stopped.set()  # it ends at its next packet

    def _pass_ended(self, work: asyncio.Future[bool | None]) -> None:
        del self._passes[work]
        self._stall_logged = False
        work.exception()  # nobody may be waiting for it any more

    async def _until(self, deadline: float, *work: asyncio.Future[Any]) -> None:
        """Wait for the first of ``work`` until ``deadline``; cancel nothing."""
        timer = self.clock.timer(deadline)
        try:
            await asyncio.wait(
                {timer, *work}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            timer.cancel()

    # @spec ING-FILE-102
    async def run_decoder(
        self,
        *,
        source: int,
        pcm: int,
        grant: Callable[[int], Awaitable[None]],
    ) -> int:
        """Decode ``source`` to ``pcm`` in a child process; return the samples.

        The child gets the two descriptors and no other of the server's.
        ``grant`` allows each write or raises. However this call ends, the
        child has ended too.

        Raises:
            FrontendError: ``invalid_audio``; ``busy`` when the disk is full;
                ``DecoderStalled`` after ``long_file_decode_timeout`` without
                a message; ``internal`` when the child ended on its own.
        """
        arguments = {
            "path": sys.path,
            "parent": os.getpid(),
            "source": source,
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
                pass_fds=(source, pcm),
            )
        )
        try:
            process = await asyncio.shield(starting)
            return await self._converse(process, grant)
        finally:
            await _to_end(_end_process(starting))

    async def _converse(
        self,
        process: asyncio.subprocess.Process,
        grant: Callable[[int], Awaitable[None]],
    ) -> int:
        assert process.stdin is not None and process.stdout is not None
        while True:
            line = await self._within(process.stdout.readline())
            kind, _, value = line.decode("ascii", "replace").partition(" ")
            count = int(value) if value.strip().isdigit() else None
            if kind == "n" and count is not None:
                await grant(count)
                process.stdin.write(b".")
            elif kind == "d" and count is not None:
                return count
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
        bound = self.config.long_file_decode_timeout
        try:
            await self._until(self.clock.monotonic() + bound, task)
            if not task.done():
                raise DecoderStalled
            return task.result()
        finally:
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
        self._unwritten = 0

    def open(self) -> None:
        """Create the file, readable by its owner only, and unlink it."""
        self.descriptor, name = tempfile.mkstemp(
            dir=self._files.directory, prefix="riva-long-file-"
        )
        os.unlink(name)

    async def reserve(self, count: int) -> None:
        """Take ``count`` bytes of the budget, then look at the free space."""
        self.written()
        self._files.charge(used=count, unwritten=count)
        self.size += count
        self._unwritten = count
        await self._try(self._check_free)

    async def append(self, data: bytes) -> None:
        """Write ``data``, already reserved, at the end of the file."""
        await self._try(self._write, data)
        self.written()

    def written(self) -> None:
        """The free space now shows every byte reserved here."""
        self._files.charge(unwritten=-self._unwritten)
        self._unwritten = 0

    async def _try(
        self, function: Callable[..., None], *arguments: Any
    ) -> None:
        try:
            await _in_thread(function, *arguments)
        except _NoSpace:
            raise _busy(
                "the disk has less free space than long_file_min_free_bytes"
            ) from None
        except OSError as error:
            if error.errno not in _NO_SPACE:
                raise
            raise _busy("the disk of the long files is full") from None

    def _check_free(self) -> None:
        assert self.descriptor is not None
        # What other files may still write is as good as gone. It is read
        # first: a write that ends in between then counts twice, not never.
        unwritten = self._files.unwritten_bytes
        disk = os.fstatvfs(self.descriptor)
        free = disk.f_bavail * disk.f_frsize - unwritten
        if free < self._files.min_free:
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
        self.written()
        descriptor, self.descriptor = self.descriptor, None
        if descriptor is not None:
            threading.Thread(target=self._free, args=(descriptor,)).start()

    def _free(self, descriptor: int) -> None:
        os.close(descriptor)
        self._files.charge(used=-self.size)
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
            source, pcm = self._encoded.descriptor, self._pcm.descriptor
            assert source is not None and pcm is not None
            self.length = await self._files.run_decoder(
                source=source, pcm=pcm, grant=grant
            )
            self._pcm.written()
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
        gone = weakref.finalize(samples.base, self._pcm.close)
        # At the interpreter's exit the kernel closes the file. (``setattr``:
        # the type stubs do not let ``atexit`` be assigned.)
        setattr(gone, "atexit", False)  # noqa: B010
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
