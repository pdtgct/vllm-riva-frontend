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

#: The proto carries ``stop_history`` as an ``int32``.
_INT32_MAX = 2**31 - 1


def _as_float(value: Any) -> float | None:
    """``value`` as a finite float, or ``None`` (too large, NaN, infinite)."""
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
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
    """The options of one ``endpointing_config``, or its field rejection.

    ``values`` maps each set field to its number. Only ``stop_history``
    acts: zero or absent is the server default (``None``), whatever the
    other five fields hold; a positive whole number of milliseconds within
    the protocol's ``int32`` range becomes ``stop_history_ms``; any other
    value is ``invalid_config_field``. The session rounds it to whole
    frames and refuses one past its window's capacity. ``stop_threshold``,
    ``start_history``, ``start_threshold`` and the two ``*_eou`` fields are
    accepted and ignored, whatever their value. A factory without
    endpointing refuses a positive ``stop_history`` as
    ``unsupported_capability`` naming ``section``.
    """
    if "stop_history" not in values:
        return None, []
    stop = values["stop_history"]
    plain = isinstance(stop, int | float) and not isinstance(stop, bool)
    if plain and stop == 0:
        return None, []
    number = _as_float(stop)
    if (
        number is None
        or not plain
        or not 0 < number <= _INT32_MAX
        or number != int(number)
    ):
        return None, [
            _rejection(
                "invalid_config_field",
                "stop_history",
                "must be a positive whole number of milliseconds within int32",
            )
        ]
    if not supported:
        return None, [
            _rejection("unsupported_capability", section, unsupported)
        ]
    return EndpointingOptions(stop_history_ms=int(number)), []


# @spec ING-EOU-007, ING-EOU-009, ING-GRPC-022, ING-NIMWS-022
def open_options(
    factory: Any,
    *,
    endpointing: EndpointingOptions | None,
    word_time_offsets: bool,
    automatic_punctuation: bool,
) -> dict[str, Any]:
    """The ``open`` keywords beyond ``locale`` for one stream.

    An option is passed only when the factory declares it, so a factory
    without the flags is opened with ``locale`` alone. ``punctuation_cleanup``
    is the frontend's own choice, true wherever the factory supports it: no
    client field selects it. ``strip_punctuation`` is the inverse of the
    client's ``enable_automatic_punctuation``. ``leading_space`` is never
    passed, so the session keeps its default, ``True``.
    """
    options: dict[str, Any] = {}
    if endpointing is not None and supports(factory, "endpointing"):
        options["endpointing"] = endpointing
    if word_time_offsets and supports(factory, "word_time_offsets"):
        options["word_time_offsets"] = True
    if supports(factory, "punctuation_cleanup"):
        options["punctuation_cleanup"] = True
    if not automatic_punctuation and supports(factory, "strip_punctuation"):
        options["strip_punctuation"] = True
    return options


# @spec ING-GRPC-016, ING-NIMWS-023
def force_eou(
    runtime_config: Mapping[str, Any], *, field_name: str
) -> tuple[bool, list[errors.FrontendError]]:
    """Whether a ``runtime_config`` forces an end-of-utterance.

    The one accepted key is ``force_eou``: ``"true"`` forces, ``"false"``
    forces nothing; any other key or value is ``invalid_config_field``
    naming ``field_name``.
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
    if "force_eou" in runtime_config and value not in ("true", "false"):
        found.append(
            _rejection(
                "invalid_config_field",
                field_name,
                'force_eou accepts only "true" or "false"',
            )
        )
    return (value == "true" and not found), found


# --------------------------------------------------------------- projection


@dataclass(frozen=True)
class Interim:
    """An open segment's text after one unit.

    ``text`` is the segment's whole text so far, which may revise the
    previous interim's in any character; ``changed`` says whether it
    differs from the last interim of the same segment; ``seconds`` is the
    real audio processed so far.
    """

    text: str
    changed: bool
    seconds: float


@dataclass(frozen=True)
class Final:
    """One final to send.

    ``seconds`` is the audio the model has processed (real samples only);
    ``words`` holds ``(word, start_ms, end_ms, confidence)`` per word, or
    ``None`` when the stream asked for none. ``last`` marks the terminal
    report's final, whose text may be empty.
    """

    text: str
    seconds: float
    words: tuple[tuple[str, int, int, float], ...] | None
    last: bool

    @property
    def empty(self) -> bool:
        """Whether the text is empty or whitespace only."""
        return not self.text.strip()

    @property
    def confidence(self) -> float:
        """The alternative-level value: 1.0 with text, 0.0 without."""
        return 0.0 if self.empty else 1.0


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


def _seconds(report: Any) -> float:
    return int(report.processed_samples) / 16_000


# @spec ING-LIFE-002, ING-GRPC-002, ING-NIMWS-023
@dataclass
class SegmentProjection:
    """The dialect events of one stream's segment reports, in order.

    An open report whose text is not whitespace only is an ``Interim``,
    marked ``changed`` when its text differs from the segment's last
    interim. A closed ``model`` or ``forced`` report whose text is not
    whitespace only is a ``Final``; an empty one sends nothing. The
    terminal report is always a ``Final``, empty or not.
    """

    #: The last interim text of the open segment.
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
            if not text.strip():
                return []
            event = Interim(
                text=text, changed=text != self.sent, seconds=_seconds(report)
            )
            self.sent = text
            return [event]
        last = reason == "terminal"
        self.sent = ""
        if not last and not text.strip():
            return []
        return [
            Final(
                text=text,
                seconds=_seconds(report),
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
]
