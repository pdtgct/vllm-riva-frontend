"""The shared utterance-finals pieces: dispositions, riders, projection."""

from __future__ import annotations

import pytest
from support.fake_session import Report, Word

from vllm_riva_frontend import utterances
from vllm_riva_frontend.lease import EndpointingOptions, check_report


# @spec ING-EOU-008, ING-GRPC-023, ING-NIMWS-022
def test_all_zero_endpointing_is_the_server_default():
    zeros = dict.fromkeys(utterances.ENDPOINTING_FIELDS, 0)
    assert utterances.resolve_endpointing(
        zeros, supported=False, section="endpointing_config"
    ) == (None, [])
    assert utterances.resolve_endpointing(
        {}, supported=True, section="endpointing_config"
    ) == (None, [])


# @spec ING-EOU-008, ING-GRPC-023, ING-NIMWS-022
def test_accepted_endpointing_values_become_options():
    options, refused = utterances.resolve_endpointing(
        {
            "stop_history": 4480,
            "stop_threshold": 0.9800000190734863,
            "start_history": 300,
            "start_threshold": 0.2,
        },
        supported=True,
        section="endpointing_config",
    )
    assert refused == []
    assert options == EndpointingOptions(
        stop_history_ms=4480,
        stop_threshold=0.98,
        start_history_ms=300,
        start_threshold=0.2,
    )


# @spec ING-EOU-008, ING-GRPC-023, ING-NIMWS-022
def test_every_refused_endpointing_field_is_named():
    options, refused = utterances.resolve_endpointing(
        {
            "stop_history": 80.5,
            "stop_threshold": 0.9,
            "stop_history_eou": 160,
            "stop_threshold_eou": 0.5,
        },
        supported=True,
        section="endpointing_config",
    )
    assert options is None
    assert {(e.code, e.fields) for e in refused} == {
        ("invalid_config_field", ("stop_history",)),
        ("unsupported_capability", ("stop_threshold",)),
        ("unsupported_capability", ("stop_history_eou",)),
        ("unsupported_capability", ("stop_threshold_eou",)),
    }


# @spec ING-EOU-008
@pytest.mark.parametrize(
    "value", [-80, 80.5, float("inf"), float("nan"), 2**31, 10**400]
)
def test_a_stop_history_that_is_not_a_whole_number_is_invalid(value):
    options, refused = utterances.resolve_endpointing(
        {"stop_history": value}, supported=True, section="endpointing_config"
    )
    assert options is None
    assert [(e.code, e.fields) for e in refused] == [
        ("invalid_config_field", ("stop_history",))
    ]


# @spec ING-EOU-008
@pytest.mark.parametrize(
    "name", ["stop_threshold", "start_history", "start_threshold"]
)
def test_an_oversized_default_only_value_is_unsupported(name):
    options, refused = utterances.resolve_endpointing(
        {name: 10**400}, supported=True, section="endpointing_config"
    )
    assert options is None
    assert [(e.code, e.fields) for e in refused] == [
        ("unsupported_capability", (name,))
    ]


# @spec ING-GRPC-016, ING-NIMWS-023
@pytest.mark.parametrize(
    ("rider", "force", "refused"),
    [
        ({}, False, []),
        ({"force_eou": "true"}, True, ["runtime_config"]),
        ({"force_eou": "TRUE"}, False, ["runtime_config"]),
        ({"other": "x"}, False, ["runtime_config"]),
    ],
)
def test_force_eou_accepts_one_key_and_one_value(rider, force, refused):
    forced, errors = utterances.force_eou(rider, field_name="runtime_config")
    assert forced is force
    expected = [] if force or not rider else refused
    assert [e.fields[0] for e in errors] == expected
    assert all(e.code == "invalid_config_field" for e in errors)


# @spec ING-EOU-007
def test_open_options_pass_only_what_the_factory_declares():
    class Bare:
        pass

    class Full:
        supports_endpointing = True
        supports_word_time_offsets = True
        supports_punctuation_cleanup = True

    options = EndpointingOptions(stop_history_ms=800)
    assert (
        utterances.open_options(
            Bare(), endpointing=options, word_time_offsets=True
        )
        == {}
    )
    assert utterances.open_options(
        Full(), endpointing=options, word_time_offsets=True
    ) == {
        "endpointing": options,
        "word_time_offsets": True,
        "punctuation_cleanup": True,
    }
    assert utterances.open_options(
        Full(), endpointing=None, word_time_offsets=False
    ) == {"punctuation_cleanup": True}


# @spec ING-LIFE-002, ING-GRPC-002, ING-NIMWS-023
def test_projection_sends_new_text_once_and_one_final_per_segment():
    projection = utterances.SegmentProjection()
    events = projection.project(
        [
            Report(0, "", None, 0),
            Report(0, "we", None, 0),
            Report(0, "we", None, 0),
            Report(0, "we go", None, 0),
            Report(0, "we go.", "model", 1600),
            Report(1, " ", "forced", 3200),
            Report(2, "it", None, 3200),
            Report(2, "at", None, 3200),
            Report(2, "", "terminal", 4800),
        ]
    )
    assert [
        (type(e).__name__, e.text, getattr(e, "delta", None)) for e in events
    ] == [
        ("Interim", "we", "we"),
        ("Interim", "we go", " go"),
        ("Final", "we go.", None),
        ("Interim", "it", "it"),
        ("Interim", "at", "at"),
    ]
    assert projection.finals == 1


# @spec ING-LIFE-002
def test_the_terminal_is_a_final_when_nothing_else_was():
    grpc = utterances.SegmentProjection()
    (event,) = grpc.project([Report(0, "", "terminal", 0)])
    assert event.last and event.text == "" and event.seconds == 0
    realtime = utterances.SegmentProjection(always_last=True)
    events = realtime.project(
        [Report(0, "a", "model", 16000), Report(1, "", "terminal", 16000)]
    )
    assert [(e.text, e.last, e.seconds) for e in events] == [
        ("a", False, 1.0),
        ("", True, 1.0),
    ]


# @spec ING-CORE-033, ING-LIFE-017
@pytest.mark.parametrize(
    ("report", "terminal", "problem"),
    [
        (Report(0, "a", None, 0), False, None),
        (Report(0, "a", "terminal", 0, words=()), True, None),
        (Report(0, "a", None, 0), True, "flush returned no terminal report"),
        (Report(-1, "a", None, 0), False, "a report has no generation"),
        (Report(0, None, None, 0), False, "a report has no text"),  # type: ignore[arg-type]
        (
            Report(0, "a", "eou", 0),
            False,
            "a report has an unknown reason 'eou'",
        ),
        (Report(0, "a", None, -1), False, "a report has no processed_samples"),
        (
            Report(0, "a", None, 0, words=(Word("a", 0, 0, 1.0),)),
            False,
            "an open report carries words",
        ),
        (
            Report(0, "a", "model", 0, words=(Word("a", 0.5, 0, 1.0),)),  # type: ignore[arg-type]
            False,
            "a word has no times",
        ),
        ("a transcript", True, "a report has no generation"),
        (
            Report(0, "a", "terminal", 0),
            False,
            "feed returned a terminal report",
        ),
        (Report(True, "a", None, 0), False, "a report has no generation"),
        (
            Report(0, "a", "model", 0, words=7),  # type: ignore[arg-type]
            False,
            "a report's words are not a sequence",
        ),
        (
            Report(0, "a", "model", 0, words=(Word("a", 0, 0, float("nan")),)),
            False,
            "a word has no confidence",
        ),
    ],
)
def test_check_report_names_what_is_wrong(report, terminal, problem):
    assert check_report(report, terminal=terminal) == problem


# @spec ING-EOU-008
@pytest.mark.parametrize(
    ("named", "field"),
    [
        ("stop_history_ms", "stop_history"),
        ("stop_history", "stop_history"),
        ("early_stop_threshold", "stop_threshold_eou"),
        ("something_else", "endpointing_config"),
        (None, "endpointing_config"),
    ],
)
def test_a_refused_endpointing_option_is_named_by_its_dialect_field(
    named, field
):
    from vllm_riva_frontend import errors

    assert errors.endpointing_field(named) == field
