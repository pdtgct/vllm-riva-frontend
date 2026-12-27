"""The Riva and Speech NIM compatibility frontend, a vLLM endpoint plugin."""

import logging

from vllm_riva_frontend.lifecycle import RivaFrontendPlugin
from vllm_riva_frontend.version import __version__

__all__ = ["RivaFrontendPlugin", "__version__", "plugin"]


def _place_logger_under_vllm() -> None:
    """Make vLLM's ``vllm`` logger the parent of the package's root logger.

    Core's default logging configuration attaches its handler to ``vllm``
    alone, so without this the package's INFO lines have no handler under
    ``vllm serve``. A logger that the application configured itself (a handler
    of its own, or no propagation) stays as it is. Setting the root logger's
    own level again clears the level decisions that loggers cache, which
    assigning ``parent`` does not. Python documents ``Logger.parent`` as
    read-only; vLLM-Omni assigns it the same way for ``vllm_omni``.
    """
    root = logging.getLogger(__name__)
    if root.handlers or not root.propagate:
        return
    root.parent = logging.getLogger("vllm")
    root.setLevel(root.level)


# @spec ING-EP-001
def plugin() -> RivaFrontendPlugin:
    """Return the frontend plugin; the ``riva_frontend`` entry point.

    Core calls it in each API server process. Only then do the package's log
    records go to vLLM's handler; an import alone changes no logging.
    """
    _place_logger_under_vllm()
    return RivaFrontendPlugin()
