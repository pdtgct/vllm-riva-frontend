# SPDX-License-Identifier: Apache-2.0
"""Record `segments.json` from the model plugin's Python session modules.

    python3 generate_segments.py <plugin>/vllm_nemotron_asr_streaming/session segments.json

The modules need only the standard library. The recorded fixture was taken at
`pdtgct/vllm-nemotron-asr-streaming-plugin` commit `c1930c1`; the streams are
seeded, so a rerun at that commit reproduces the file.
"""
import importlib.util, json, random, struct, sys, types
from pathlib import Path

root = Path(sys.argv[1])
pkg = types.ModuleType("sess"); pkg.__path__ = [str(root)]; sys.modules["sess"] = pkg
def load(name):
    spec = importlib.util.spec_from_file_location(f"sess.{name}", root / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[f"sess.{name}"] = mod
    spec.loader.exec_module(mod); return mod
vocabulary = load("vocabulary"); segments = load("segments"); timebase = load("timebase")

PIECES = ["<unk>", "▁", "▁he", "llo", "▁wor", "ld", ",", ".", "?", "▁,", "▁.", "'s",
          "▁世", "界", "▁I", "<pad>", "s", "▁a", "!", "▁É", "é"]
SPECIAL = [0, 15]
vocab = vocabulary.Vocabulary.from_pieces(PIECES, special_ids=SPECIAL)
BLANK = len(PIECES); EOU = BLANK + 1
rng = random.Random(20261219)

def report(r):
    return {"generation": r.generation, "text": r.text, "reason": r.reason,
            "processed_samples": r.processed_samples,
            "words": None if r.words is None else [
                {"word": w.word, "start_ms": w.start_ms, "end_ms": w.end_ms,
                 "confidence": w.confidence} for w in r.words]}

def scenario(index):
    opts = {"words": rng.random() < 0.6, "cleanup": rng.random() < 0.5,
            "strip": rng.random() < 0.3, "leading_space": rng.random() < 0.8,
            "run_keep": rng.choice(["first", "last"])}
    limits = {"text": 1 << 20, "labels": 1 << 20}
    if index % 17 == 0: limits = {"text": rng.choice([6, 12]), "labels": 1 << 20}
    if index % 19 == 0: limits = {"text": 1 << 20, "labels": rng.choice([3, 7])}
    seg = segments.Segmenter(vocab, eou_id=EOU, frame_ms=80, frame_samples=1280,
                             text_limit=limits["text"], label_limit=limits["labels"], **opts)
    n_u = rng.choice([1, 2, 7]); steps = []
    for _ in range(rng.randint(3, 14)):
        roll = rng.random()
        if roll < 0.1:
            steps.append({"op": "force", "report": report(seg.force())}); continue
        padded = rng.random() < 0.12; final = False
        real = rng.randint(1, n_u * 1280 - 1) if padded else n_u * 1280
        b = -(-real // 1280) if padded else None
        ids, values = [], []
        frame = 0
        for _ in range(rng.choice([0, 0, 1, 2, 3, 5, 8])):
            if rng.random() < 0.08: ids.append(BLANK + rng.choice([0, 2, 3])); values.append([0.0, 0.0]); continue
            token = rng.randrange(BLANK)
            frame = min(n_u - 1, frame + rng.choice([0, 0, 1]))
            f = float(frame)
            bad = rng.random() < 0.01
            if bad: f = rng.choice([float(n_u), -1.0, 0.5])
            if token in SPECIAL and rng.random() < 0.3: f = rng.choice([float("nan"), 99.0, -3.0])
            conf = rng.choice([0.0, 1.0, 1.5, 1e-45]) if rng.random() < 0.1 else rng.random()
            conf = struct.unpack("f", struct.pack("f", conf))[0]
            ids.append(token); values.append([conf, f])
        if rng.random() < 0.3:
            ids.append(EOU); values.append([0.0, 0.0])
            if rng.random() < 0.3: ids.append(BLANK); values.append([0.0, 0.0])
            if rng.random() < 0.04: ids.append(2); values.append([0.5, 0.0])
        unit = segments.UnitFrames(n_u=n_u, real_samples=real, padded_b=b, final_tail=final)
        step = {"op": "take", "ids": ids,
                "values": [[c, None if f != f else f] for c, f in values],
                "unit": {"n_u": n_u, "real_samples": real, "padded_b": b, "final_tail": final}}
        try:
            out = seg.take(ids, values, unit)
            step["report"] = report(out[0]) if out else None
        except segments.ReportRejected as e:
            step["error"] = {"reason": e.reason, "message": str(e)}
            steps.append(step); return {"options": opts, "limits": limits, "steps": steps}
        steps.append(step)
    # The stream's close: the final tail, then the terminal report.
    real = rng.choice([0, 0, 500, 1280 * n_u - 1]); tail_n = max(1, n_u) if real else 0
    ids = [2, 3] if real and rng.random() < 0.7 else []
    values = [[0.9, 0.0], [0.8, float(tail_n - 1)]] if ids else []
    if ids and rng.random() < 0.5: ids.append(EOU); values.append([0.0, 0.0])
    unit = segments.UnitFrames(n_u=tail_n, real_samples=real, padded_b=None, final_tail=True)
    step = {"op": "take", "ids": ids, "values": values,
            "unit": {"n_u": tail_n, "real_samples": real, "padded_b": None, "final_tail": True}}
    try:
        out = seg.take(ids, values, unit); step["report"] = report(out[0]) if out else None
        steps.append(step)
        steps.append({"op": "terminal", "report": report(seg.terminal())})
    except segments.ReportRejected as e:
        step["error"] = {"reason": e.reason, "message": str(e)}; steps.append(step)
    return {"options": opts, "limits": limits, "steps": steps}

geoms = []
for right, prefix in [(0, 2), (1, 9), (6, 9), (13, 9), (6, 0), (3, 5)]:
    g = timebase.FrameGeometry(right_context=right, prefix_frames=prefix)
    tb = timebase.TimeBase(g)
    valid = [0, 1, 159, 160, 800, 1279, 1280, 1281, g.unit_samples - 1]
    geoms.append({"right_context": right, "prefix_frames": prefix, "frame_ms": g.frame_ms,
                  "cadence_frames": g.cadence_frames, "unit_samples": g.unit_samples,
                  "regular": tb.regular(),
                  "final_tail": [[v, tb.final_tail(v)] for v in valid],
                  "padded_frames": [[v, tb.padded_frames(v)] for v in valid if v]})

out = {"pieces": PIECES, "special_ids": SPECIAL, "eou": EOU,
       "vocabulary": {"kinds": [vocab.kind(i) for i in range(BLANK)],
                      "lead": list(vocab.lead), "follow": list(vocab.follow),
                      "marks": "".join(sorted(vocab.marks)), "space_id": vocab.space_id,
                      "cjk": [bool(c) for c in vocab.cjk]},
       "kind_names": {str(vocabulary.CONTENT): "content", str(vocabulary.SPACE): "space",
                      str(vocabulary.PUNCT): "punct", str(vocabulary.SPECIAL): "special"},
       "geometries": geoms,
       "scenarios": [scenario(i) for i in range(200)]}
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=None, separators=(",", ":"), allow_nan=False)
errs = sum(1 for s in out["scenarios"] if "error" in s["steps"][-1])
print(len(out["scenarios"]), "scenarios", errs, "ending in an error")
