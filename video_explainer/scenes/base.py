"""Audio-locked scene runner.

Each beat plays its narration from the measured duration file. Animation
steps keep their authored pace when they fit inside the clip, then the
scene holds. If a beat is authored longer than the clip, steps scale down
so the next clip cannot start early.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manim import MovingCameraScene

from theme import BG, audit_frame, make_breadcrumb, make_grid, snap_frame


def step(duration, builder):
    return ("play", float(duration), builder)


def hold(duration):
    return ("wait", float(duration), None)


def do(fn):
    return ("do", 0.0, fn)


def shot(name):
    return ("shot", 0.0, name)


def load_beats() -> dict:
    path = ROOT / "narration" / "audio" / "durations.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run narration/generate_audio.py first.")
    payload = json.loads(path.read_text())
    return {item["id"]: item for item in payload["beats"]}


class NarratedScene(MovingCameraScene):
    def prepare(self, *crumb_parts: str) -> None:
        self.camera.background_color = BG
        self.beats = load_beats()
        self.grid = make_grid()
        self.add(self.grid)
        self.crumb = make_breadcrumb(("ConTraSt DB",) + crumb_parts)
        self.add_foreground_mobject(self.crumb)

    def narrate(self, beat_id: str, steps) -> None:
        meta = self.beats[beat_id]
        audio = float(meta["duration"])
        pause_after = float(meta.get("pause_after", 0.4))
        print(f"BEAT {beat_id} audio={audio:.2f}s", flush=True)
        self.add_sound(meta["path"])
        raw = sum(item[1] for item in steps if item[0] in ("play", "wait"))
        scale = 1.0
        if raw > max(0.2, audio - 0.05):
            scale = (audio - 0.05) / raw
        used = 0.0
        try:
            for kind, timing, payload in steps:
                if kind == "do":
                    payload()
                    continue
                if kind == "shot":
                    snap_frame(self, payload)
                    continue
                run_time = timing * scale
                if kind == "wait":
                    if run_time >= 0.02:
                        self.wait(run_time)
                        used += run_time
                    continue
                produced = payload()
                if produced is None:
                    continue
                if not isinstance(produced, (list, tuple)):
                    produced = (produced,)
                play_time = max(run_time, 0.05)
                self.play(*produced, run_time=play_time)
                used += play_time
        except Exception:
            print(f"FAILED in beat {beat_id}", flush=True)
            raise
        hold_left = audio - used
        if hold_left > 0.02:
            self.wait(hold_left)
        elif hold_left < -0.12:
            print(f"DESYNC {beat_id} overrun={-hold_left:.2f}s", flush=True)
        if pause_after > 0:
            self.wait(pause_after)
        audit_frame(self, beat_id)
        print(
            f"BEAT {beat_id} done anim={raw:.2f} scale={scale:.2f} hold={max(hold_left, 0):.2f}",
            flush=True,
        )
