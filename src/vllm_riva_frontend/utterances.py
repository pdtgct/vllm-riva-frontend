"""Per-utterance finals shared by both streaming surfaces.

The model plugin's session closes segments (a model end-of-utterance, a
forced one, the terminal flush) and reports each segment's own text. This
module holds what the two dialects share around that: the disposition of the
six end-of-utterance fields, the ``open`` options a surface resolves, and
``SegmentProjection``, which turns the session's reports into the dialect
events to send (an interim, a final, nothing) in the order the session
returned them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from . import errors
from .lease import EndpointingOptions, supports

#: The six end-of-utterance fields, by their dialect name (both dialects
#: use the protocol's names), with the ``EndpointingOptions`` attribute each
#: sets.
ENDPOINTING_FIELDS: Mapping[str, str] = {
    field: option for option, field in errors.ENDPOINTING_OPTION_FIELDS.items()
}

#: Fields accepted only at the documented build default, with that default.
_DEFAULT_ONLY: Mapping[str, float] = {
    "stop_threshold": 0.98,
    "start_history": 300,
    "start_threshold": 0.2,
}
#: Fields refused whenever non-zero: the second pass is not served.
_SECOND_PASS = ("stop_history_eou", "stop_threshold_eou")

#: The proto carries thresholds as 32-bit floats.
_FLOAT32_TOLERANCE = 1e-6
#: The proto carries ``stop_history`` as an ``int32``.
_INT32_MAX = 2**31 - 1


def _as_float(value: Any) -> float | None:
    """``value`` as a finite float, or ``None`` (too large, NaN, infinite)."""
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _rejection(code: str, name: str, detail: str) -> errors.FrontendError:
    return errors.FrontendError(code, f"{name}: {detail}", fields=(name,))


# @spec ING-EOU-008, ING-GRPC-023, ING-NIMWS-022
def resolve_endpointing(
    values: Mapping[str, Any],
    *,
    supported: bool,
    section: str,
    unsupported: str = (
        "end-of-utterance endpointing is not supported for this model"
    ),
) -> tuple[EndpointingOptions | None, list[errors.FrontendError]]:
    """The options of one ``endpointing_config``, or its field rejections.

    ``values`` maps each set field to its number; zero is absent. All six
    absent is the server default (``None``). A factory without endpointing
    refuses any set field as ``unsupported_capability`` naming ``section``.
    ``stop_history`` is accepted when a positive whole number of
    milliseconds within the protocol's ``int32`` range (the session refuses
    one that is not a whole number of frames); the thresholds and
    ``start_history`` only at their documented build defaults; the two
    second-pass fields only at zero.
    """
    present = {
        name: value
        for name in ENDPOINTING_FIELDS
        if (value := values.get(name)) is not None and value != 0
    }
    if not present:
        return None, []
    if not supported:
        return None, [
            _rejection(
                "unsupported_capability",
                section,
                unsupported,
            )
        ]
    found: list[errors.FrontendError] = []
    for name in _SECOND_PASS:
        if name in present:
            found.append(
                _rejection(
                    "unsupported_capability",
                    name,
                    "a second end-of-utterance pass is not supported "
                    "for this model",
                )
            )
    for name, default in _DEFAULT_ONLY.items():
        number = _as_float(present.get(name, default))
        if name in present and (
            number is None
            or not math.isclose(number, default, rel_tol=_FLOAT32_TOLERANCE)
        ):
            found.append(
                _rejection(
                    "unsupported_capability",
                    name,
                    f"only the default {default:g} is supported for this model",
                )
            )
    stop = present.get("stop_history")
    stop_number = None if stop is None else _as_float(stop)
    if stop is not None and (
        stop_number is None
        or not 0 < stop_number <= _INT32_MAX
        or stop_number != int(stop_number)
    ):
        found.append(
            _rejection(
                "invalid_config_field",
                "stop_history",
                "must be a positive whole number of milliseconds within int32",
            )
        )
    if found:
        return None, found
    # A default-only field carries its documented value, not the proto's
    # 32-bit rounding of it.
    options = {
        ENDPOINTING_FIELDS[name]: _DEFAULT_ONLY.get(name, value)
        for name, value in present.items()
    }
    if "stop_history" in present:
        options["stop_history_ms"] = int(present["stop_history"])
    if "start_history" in present:
        options["start_history_ms"] = int(_DEFAULT_ONLY["start_history"])
    return EndpointingOptions(**options), []


# @spec ING-EOU-007, ING-GRPC-022, ING-NIMWS-022
def open_options(
    factory: Any,
    *,
    endpointing: EndpointingOptions | None,
    word_time_offsets: bool,
) -> dict[str, Any]:
    """The ``open`` keywords beyond ``locale`` for one stream.

    An option is passed only when the factory declares it, so a factory
    without the flags is opened with ``locale`` alone. ``punctuation_cleanup``
    is the frontend's own choice, true wherever the factory supports it: no
    client field selects it.
    """
    options: dict[str, Any] = {}
    if endpointing is not None and supports(factory, "endpointing"):
        options["endpointing"] = endpointing
    if word_time_offsets and supports(factory, "word_time_offsets"):
        options["word_time_offsets"] = True
    if supports(factory, "punctuation_cleanup"):
        options["punctuation_cleanup"] = True
    return options


# @spec ING-GRPC-016, ING-NIMWS-023
def force_eou(
    runtime_config: Mapping[str, Any], *, field_name: str
) -> tuple[bool, list[errors.FrontendError]]:
    """Whether a ``runtime_config`` forces an end-of-utterance.

    The one accepted key is ``force_eou`` with the value ``"true"``; any
    other key or value is ``invalid_config_field`` naming ``field_name``.
    """
    found = [
        _rejection(
            "invalid_config_field",
            field_name,
            f"{key!r} is not a supported runtime_config key",
        )
        for key in runtime_config
        if key != "force_eou"
    ]
    value = runtime_config.get("force_eou")
    if "force_eou" in runtime_config and value != "true":
        found.append(
            _rejection(
                "invalid_config_field",
                field_name,
                'force_eou accepts only "true"',
            )
        )
    return ("force_eou" in runtime_config and not found), found


# --------------------------------------------------------------- projection


@dataclass(frozen=True)
class Interim:
    """An open segment's changed text.

    ``text`` is the segment's text so far; ``delta`` is the text new since
    the last interim of the same segment (the whole text when revised).
    """

    text: str
    delta: str


@dataclass(frozen=True)
class Final:
    """One final to send.

    ``seconds`` is the audio the model has processed (real samples only);
    ``words`` holds ``(word, start_ms, end_ms, confidence)`` per word, or
    ``None`` when the stream asked for none. ``last`` marks the terminal
    report's final.
    """

    text: str
    seconds: float
    words: tuple[tuple[str, int, int, float], ...] | None
    last: bool


def suffix(previous: str, current: str) -> str:
    """The incremental text between two hypotheses of one segment.

    A hypothesis that extends the previous one yields only the new text; a
    revised one is sent whole, since no suffix of it is true.
    """
    if current.startswith(previous):
        return current[len(previous) :]
    return current


def _words(report: Any) -> tuple[tuple[str, int, int, float], ...] | None:
    words = getattr(report, "words", None)
    if words is None:
        return None
    return tuple(
        (
            str(word.word),
            int(word.start_ms),
            int(word.end_ms),
            float(word.confidence),
        )
        for word in words
    )


# @spec ING-LIFE-002, ING-GRPC-002, ING-NIMWS-023
@dataclass
class SegmentProjection:
    """The dialect events of one stream's segment reports, in order.

    An open report whose text is new and not whitespace only is an
    ``Interim``. A closed ``model`` or ``forced`` report whose text is not
    whitespace only is a ``Final``; an empty one sends nothing. The terminal
    report is a ``Final`` when its text is not whitespace only, or when
    ``always_last`` is set (Realtime), or when the stream has sent no final
    yet (gRPC). ``finals`` counts the finals projected so far.
    """

    always_last: bool = False
    finals: int = 0
    #: The last interim text sent for the open segment.
    sent: str = ""

    def project(self, reports: Iterable[Any]) -> list[Interim | Final]:
        """The events of ``reports``, in the order the session returned."""
        events: list[Interim | Final] = []
        for report in reports:
            events.extend(self._one(report))
        return events

    def _one(self, report: Any) -> list[Interim | Final]:
        text = str(report.text)
        reason = report.reason
        if reason is None:
            if not text.strip() or text == self.sent:
                return []
            event = Interim(text=text, delta=suffix(self.sent, text))
            self.sent = text
            return [event]
        last = reason == "terminal"
        send = bool(text.strip()) or (
            last and (self.always_last or self.finals == 0)
        )
        self.sent = ""
        if not send:
            return []
        self.finals += 1
        return [
            Final(
                text=text,
                seconds=int(report.processed_samples) / 16_000,
                words=_words(report),
                last=last,
            )
        ]


__all__ = [
    "ENDPOINTING_FIELDS",
    "Final",
    "Interim",
    "SegmentProjection",
    "force_eou",
    "open_options",
    "resolve_endpointing",
    "suffix",
]
