# SPDX-License-Identifier: Apache-2.0
"""Decode engine requests with vLLM's own decoder and summarize them.

Reads each file named on the command line as one msgpack-encoded add
request, decodes it as the engine core does, and prints one JSON line of
what the engine would read from it.
"""

import json
import sys

import numpy as np

from vllm.v1.engine import EngineCoreRequest
from vllm.v1.serial_utils import MsgpackDecoder


def summarize(request: EngineCoreRequest) -> dict:
    summary: dict = {
        "id": request.request_id.split("-")[0],
        "prompt": None
        if request.prompt_token_ids is None
        else np.asarray(request.prompt_token_ids).tolist(),
    }
    params = request.sampling_params
    if params is not None:
        summary["sampling"] = {
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
            "stop_token_ids": list(params.stop_token_ids or ()),
            "eos": params.eos_token_id,
            "output_kind": params.output_kind.name,
            "extra_args": params.extra_args,
        }
    for feature in request.mm_features or ():
        fields = feature.data.get_data() if feature.data is not None else {}
        row = fields["audio"]
        summary.setdefault("features", []).append(
            {
                "modality": feature.modality,
                "identifier": feature.identifier.split("-")[0],
                "hash_is_identifier": feature.mm_hash == feature.identifier,
                "position": [
                    feature.mm_position.offset,
                    feature.mm_position.length,
                ],
                "fields": sorted(fields),
                "dtype": str(row.dtype),
                "shape": list(row.shape),
                "header": [int(value) for value in row[:6]],
            }
        )
    return summary


def main() -> None:
    decoder = MsgpackDecoder(EngineCoreRequest)
    for path in sys.argv[1:]:
        with open(path, "rb") as payload:
            request = decoder.decode(payload.read())
        print(json.dumps(summarize(request), sort_keys=True))


if __name__ == "__main__":
    main()
