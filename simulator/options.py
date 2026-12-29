"""What the visitor has chosen: keys, sounds, music and motion. It is kept in options.json beside this file"""
import json
from pathlib import Path

FILE = Path(__file__).resolve().parent / "options.json"
FIRST = dict(music=True, song="", volume=30, motion=True, keys="both", beeps=True)
KEYS = "both", "arrows", "letters"                                  # which keys drive in the simulator: all, only the arrows, only W A S D
_now = {}


def clean(q):
    """Choices that make sense, whatever is in the file"""
    q = q if isinstance(q, dict) else {}
    out = {k: q[k] if type(q.get(k)) is type(v) else v for k, v in FIRST.items()}
    out["keys"] = out["keys"] if out["keys"] in KEYS else "both"
    out["volume"] = min(max(out["volume"], 0), 100)
    return out


def get(key):
    if not _now:
        try:
            _now.update(clean(json.loads(FILE.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            _now.update(FIRST)
    return _now[key]


def put(**more):
    get("music")
    _now.update(clean(dict(_now, **more)))
    try:
        FILE.write_text(json.dumps(_now), encoding="utf-8")
    except OSError:
        pass                                                        # then it is only forgotten