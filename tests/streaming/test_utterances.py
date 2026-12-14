"""The shared utterance-finals pieces: dispositions, riders, projection."""

from __future__ import annotations

import pytest
from support.fake_session import Report, Word

from vllm_riva_frontend import utterances
from vllm_riva_frontend.lease import EndpointingOptions, check_report


# @spec ING-EOU-008, ING-GRPC-023, ING-NIMWS-022
def test_a_zero_or_absent_stop_history_is_the_server_default():
    zeros = dict.fromkeys(utterances.ENDPOINTING_FIELDS, 0)
    assert utterances.resolve_endpointing(
        zeros, supported=False, section="endpointing_config"
    ) == (None, [])
    assert utterances.resolve_endpointing(
        {}, supported=True, section="endpointing_config"
    ) == (None, [])
    # A zero stop_history means the default whatever the other fields hold.
    others = {
        "stop_history": 0,
        "stop_threshold": 0.5,
        "start_history": 10,
        "start_threshold": float("nan"),
        "stop_history_eou": -1,
        "stop_threshold_eou": 7,
    }
    for supported in (True, False):
        assert utterances.resolve_endpointing(
            others, supported=supported, section="endpointing_config"
        ) == (None, [])


# @spec ING-EOU-008, ING-GRPC-023, ING-NIMWS-022
def test_only_stop_history_reaches_the_session():
    options, refused = utterances.resolve_endpointing(
        {
            "stop_history": 4500,
            "stop_threshold": 0.5,
            "start_history": 300,
            "start_threshold": float("nan"),
            "stop_history_eou": 160,
            "stop_threshold_eou": -3,
        },
        supported=True,
        section="endpointing_config",
    )
    assert refused == []
    assert options == EndpointingOptions(stop_history_ms=4500)


# @spec ING-EOU-008
@pytest.mark.parametrize(
    "value",
    [
        -80,
        80.5,
        float("inf"),
        float("nan"),
        2**31,
        10**400,
        True,
        False,
        "800",
        None,
    ],
)
def test_a_stop_history_outside_positive_int32_ms_is_invalid(value):
    for supported in (True, False):
        options, refused = utterances.resolve_endpointing(
            {"stop_history": value},
            supported=supported,
            section="endpointing_config",
        )
        assert options is None
        assert [(e.code, e.fields) for e in refused] == [
            ("invalid_config_field", ("stop_history",))
        ]


# @spec ING-EOU-008
def test_a_factory_without_endpointing_refuses_a_stop_history():
    options, refused = utterances.resolve_endpointing(
        {"stop_history": 800, "stop_threshold": 0.5},
        supported=False,
        section="endpointing_config",
    )
    assert options is None
    assert [(e.code, e.fields) for e in refused] == [
        ("unsupported_capability", ("endpointing_config",))
    ]
    assert utterances.resolve_endpointing(
        {"stop_threshold": 0.5}, supported=False, section="endpointing_config"
    ) == (None, [])


# @spec ING-GRPC-016, ING-NIMWS-023
@pytest.mark.parametrize(
    ("rider", "force", "refused"),
    [
        ({}, False, []),
        ({"force_eou": "true"}, True, []),
        ({"force_eou": "false"}, False, []),
        ({"force_eou": "TRUE"}, False, ["runtime_config"]),
        ({"force_eou": "1"}, False, ["runtime_config"]),
        ({"other": "x"}, False, ["runtime_config"]),
        ({"force_eou": "true", "other": "x"}, False, ["runtime_config"]),
    ],
)
def test_force_eou_accepts_one_key_and_two_values(rider, force, refused):
    forced, errors = utterances.force_eou(rider, field_name="runtime_config")
    assert forced is force
    assert [e.fields[0] for e in errors] == refused
    assert all(e.code == "invalid_config_field" for e in errors)


# @spec ING-EOU-007, ING-EOU-009
def test_open_options_pass_only_what_the_factory_declares():
    class Bare:
        pass

    class Full:
        supports_endpointing = True
        supports_word_time_offsets = True
        supports_punctuation_cleanup = True
        supports_strip_punctuation = True

    options = EndpointingOptions(stop_history_ms=800)
    assert (
        utterances.open_options(
            Bare(),
            endpointing=options,
            word_time_offsets=True,
            automatic_punctuation=False,
        )
        == {}
    )
    assert utterances.open_options(
        Full(),
        endpointing=options,
        word_time_offsets=True,
        automatic_punctuation=False,
    ) == {
        "endpointing": options,
        "word_time_offsets": True,
        "punctuation_cleanup": True,
        "strip_punctuation": True,
    }
    # ``leading_space`` is never passed: the session keeps its default.
    assert utterances.open_options(
        Full(),
        endpointing=None,
        word_time_offsets=False,
        automatic_punctuation=True,
    ) == {"punctuation_cleanup": True}


# @spec ING-LIFE-002, ING-GRPC-002, ING-NIMWS-023
def test_projection_reports_every_interim_and_one_final_per_segment():
    projection = utterances.SegmentProjection()
    events = projection.project(
        [
            Report(0, "", None, 0),
            Report(0, "we", None, 1280),
            Report(0, "we", None, 2560),
            Report(0, "we go", None, 3840),
            Report(0, "we go.", "model", 5120),
            Report(1, " ", "forced", 6400),
            Report(2, " it", None, 7680),
            Report(2, " at", None, 8960),
            Report(2, "", "terminal", 9600),
        ]
    )
    assert [
        (type(e).__name__, e.text, getattr(e, "changed", None), e.seconds)
        for e in events
    ] == [
        ("Interim", "we", True, 0.08),
        ("Interim", "we", False, 0.16),
        ("Interim", "we go", True, 0.24),
        ("Final", "we go.", None, 0.32),
        ("Interim", " it", True, 0.48),
        ("Interim", " at", True, 0.56),
        ("Final", "", None, 0.6),
    ]
    finals = [e for e in events if isinstance(e, utterances.Final)]
    assert [(f.last, f.empty, f.confidence) for f in finals] == [
        (False, False, 1.0),
        (True, True, 0.0),
    ]


# @spec ING-LIFE-002, ING-GRPC-026
def test_the_terminal_report_is_always_one_final():
    projection = utterances.SegmentProjection()
    (event,) = projection.project([Report(0, "", "terminal", 0)])
    assert event.last and event.text == "" and event.seconds == 0
    events = utterances.SegmentProjection().project(
        [Report(0, "a", "model", 16000), Report(1, " b", "terminal", 32000)]
    )
    assert [(e.text, e.last, e.seconds, e.confidence) for e in events] == [
        ("a", False, 1.0, 1.0),
        (" b", True, 2.0, 1.0),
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
