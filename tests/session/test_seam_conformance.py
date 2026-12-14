"""The seam conformance suite (vllm_riva_frontend_dev) against the fake factory.

The suite's tests live in ``vllm_riva_frontend_dev.seam_conformance``; this
module runs them in the frontend's CPU lane with ``seam`` returning
``support.seam.FakeSeam`` over ``FakeSessionFactory`` (the ``fake_seam``
fixture), on the plugin's ``FakeClock``. The model plugin's repository runs
the same suite against its real factory with its own ``seam``.
"""

import pytest
from vllm_riva_frontend_dev.seam_conformance import *  # noqa: F403


@pytest.fixture
def seam(fake_seam):
    # The suite's segment-report cases open streams with every session
    # option, as the model plugin's factory serves them.
    factory = fake_seam.factory
    factory.supports_endpointing = True
    factory.supports_word_time_offsets = True
    factory.supports_punctuation_cleanup = True
    factory.supports_strip_punctuation = True
    return fake_seam
