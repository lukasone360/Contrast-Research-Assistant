"""Color, type, and reusable picture-pieces for the ConTraSt explainer."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from manim import *

ROOT = Path(__file__).resolve().parent
FONT_DIR = ROOT / "fonts"
AUDIT_PATH = ROOT / "output" / "layout_audit.txt"
KEYFRAME_DIR = ROOT / "output" / "keyframes"

BG = "#0F1419"
TEXT = "#ECEFF4"
MUTED = "#8B949E"
SPINE = "#58C4DD"
TEAL = "#29ABCA"
LAVENDER = "#C77DFF"
MINT = "#50FA7B"
GOLD = "#F4D03F"
CORAL = "#FC6255"
AMBER = "#D4A373"
CARD = "#1A222C"
STROKE = "#2D3A4B"
GRID = "#243044"
INK = "#141A14"

SANS = "Helvetica Neue"
MONO = "Menlo"

SAFE_X = 6.40
SAFE_Y = 3.50

config.background_color = BG


def register_fonts() -> None:
    global SANS, MONO
    try:
        from manimpango import register_font
    except Exception as exc:
        print(f"font registration unavailable: {exc}", flush=True)
        return
    regular = FONT_DIR / "Inter-Regular.ttf"
    medium = FONT_DIR / "Inter-Medium.ttf"
    mono = FONT_DIR / "JetBrainsMono-Regular.ttf"
    if regular.exists() and register_font(str(regular)):
        SANS = "Inter"
    if medium.exists():
        register_font(str(medium))
    if mono.exists() and register_font(str(mono)):
        MONO = "JetBrains Mono"
    print(f"fonts sans={SANS} mono={MONO}", flush=True)


def fit_width(mob, max_w: float):
    if max_w > 0 and mob.width > max_w:
        mob.scale(max_w / mob.width)
    return mob


def pct_label(value: float) -> str:
    if float(value) >= 99.95:
        return "100%"
    return f"{float(value):.1f}%"


def comma(n) -> str:
    return f"{int(n):,}"


def make_grid() -> VGroup:
    lines = VGroup()
    for x in np.arange(-7, 7.01, 1.0):
        line = Line([x, -4.05, 0], [x, 4.05, 0], stroke_width=1)
        line.set_stroke(color=GRID, opacity=0.55, width=1)
        lines.add(line)
    for y in np.arange(-4, 4.01, 1.0):
        line = Line([-7.2, y, 0], [7.2, y, 0], stroke_width=1)
        line.set_stroke(color=GRID, opacity=0.45, width=1)
        lines.add(line)
    lines.set_z_index(-20)
    return lines


def make_breadcrumb(parts) -> Text:
    label = Text("   ▸   ".join(parts), font=SANS, font_size=18, color=MUTED)
    fit_width(label, 8.2)
    label.move_to([-6.25, 3.28, 0], aligned_edge=LEFT)
    label.set_z_index(40)
    return label


def heading(text: str, size: int = 40, color: str = TEXT) -> Text:
    mob = Text(text, font=SANS, font_size=size, color=color)
    return fit_width(mob, 12.2)


def wrapped(text, max_width, font_size=28, color=TEXT, font=None, line_spacing=0.85):
    font = font or SANS
    words = str(text).split()
    if not words:
        return Text("", font=font, font_size=font_size, color=color)
    lines = []
    current = []
    for word in words:
        trial = " ".join(current + [word])
        probe = Text(trial, font=font, font_size=font_size)
        if probe.width > max_width and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    mob = Text("\n".join(lines), font=font, font_size=font_size, color=color, line_spacing=line_spacing)
    return fit_width(mob, max_width)


def mono(text, size=20, color=TEXT) -> Text:
    return Text(str(text), font=MONO, font_size=size, color=color)


def sans(text, size=24, color=TEXT) -> Text:
    return Text(str(text), font=SANS, font_size=size, color=color)


def pill(text, color, size=20, text_color=None, fill_opacity=0.16) -> VGroup:
    label = Text(str(text), font=MONO, font_size=size, color=text_color or color)
    box = RoundedRectangle(
        corner_radius=0.10,
        width=label.width + 0.28,
        height=max(0.38, label.height + 0.16),
        stroke_color=color,
        stroke_width=1.6,
        fill_color=color,
        fill_opacity=fill_opacity,
    )
    label.move_to(box)
    return VGroup(box, label)


def card(title, subtitle=None, accent=SPINE, width=3.2, title_size=18, sub_size=18) -> VGroup:
    title_m = Text(str(title), font=MONO, font_size=title_size, color=accent)
    fit_width(title_m, width - 0.28)
    parts = [title_m]
    if subtitle:
        sub = Text(str(subtitle), font=SANS, font_size=sub_size, color=TEXT)
        fit_width(sub, width - 0.28)
        parts.append(sub)
    body = VGroup(*parts).arrange(DOWN, buff=0.05)
    box = RoundedRectangle(
        width=width,
        height=body.height + 0.22,
        corner_radius=0.10,
        stroke_color=accent,
        stroke_width=1.6,
        fill_color=CARD,
        fill_opacity=1.0,
    )
    body.move_to(box)
    return VGroup(box, body)


def banner(text, accent=GOLD, width=12.0, size=24) -> VGroup:
    label = wrapped(text, width - 0.55, font_size=size, color=TEXT)
    box = RoundedRectangle(
        width=width,
        height=label.height + 0.36,
        corner_radius=0.12,
        stroke_color=accent,
        stroke_width=1.8,
        fill_color=CARD,
        fill_opacity=1,
    )
    label.move_to(box)
    return VGroup(box, label)


def stacked_bar(segments, total, width=8.4, height=0.34) -> VGroup:
    rects = VGroup()
    x = 0.0
    for _label, value, color in segments:
        w = width * (value / total)
        rect = Rectangle(
            width=max(w, 0.004),
            height=height,
            stroke_width=0,
            fill_color=color,
            fill_opacity=0.95,
        )
        rect.move_to([x + rect.width / 2, 0, 0])
        rects.add(rect)
        x += rect.width
    rects.move_to(ORIGIN)
    return rects


def note_meter(name: str, pct: float, label_w=3.85, track_w=6.15) -> VGroup:
    label = Text(name, font=MONO, font_size=18, color=AMBER)
    fit_width(label, label_w)
    label.align_to([0, 0, 0], LEFT)
    track = Rectangle(
        width=track_w,
        height=0.12,
        stroke_width=0,
        fill_color=STROKE,
        fill_opacity=1,
    )
    track.move_to([label_w + 0.22 + track_w / 2, 0, 0])
    fill = Rectangle(
        width=max(0.06, track_w * float(pct) / 100.0),
        height=0.12,
        stroke_width=0,
        fill_color=AMBER,
        fill_opacity=1,
    )
    fill.align_to(track, LEFT)
    value = Text(pct_label(pct), font=SANS, font_size=18, color=TEXT)
    value.next_to(track, RIGHT, buff=0.14)
    return VGroup(label, track, fill, value)


def border_point(mob, toward) -> np.ndarray:
    center = np.array(mob.get_center(), dtype=float)
    target = np.array(toward, dtype=float)
    direction = target - center
    norm = float(np.linalg.norm(direction[:2]))
    if norm < 1e-6:
        return center
    direction = direction / norm
    half_w = max(mob.width / 2, 1e-3)
    half_h = max(mob.height / 2, 1e-3)
    dx = abs(float(direction[0]))
    dy = abs(float(direction[1]))
    tx = half_w / dx if dx > 1e-6 else 1e9
    ty = half_h / dy if dy > 1e-6 else 1e9
    return center + direction * min(tx, ty)


def connector(src, dst, color, stroke=2.2) -> Arrow | Line:
    start = border_point(src, dst.get_center())
    end = border_point(dst, src.get_center())
    if np.linalg.norm(end - start) < 0.18:
        line = Line(start, end, stroke_width=stroke, color=color)
        return line
    return Arrow(
        start,
        end,
        buff=0.05,
        color=color,
        stroke_width=stroke,
        max_tip_length_to_length_ratio=0.14,
        max_stroke_width_to_length_ratio=10,
    )


def _latex_plain(tex: str) -> str:
    import re

    text = tex
    for src, dst in (
        (r"\neq", "≠"),
        (r"\in", "∈"),
        (r"\,", " "),
        (r"\_", "_"),
        (r"\{", "{"),
        (r"\}", "}"),
    ):
        text = text.replace(src, dst)
    text = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", text)
    return text.replace("{", "").replace("}", "").replace("\\", "")


def formula(parts, size=42) -> Mobject:
    """parts: list of (latex, color). Uses MathTex when dvisvgm exists."""
    if shutil.which("dvisvgm"):
        try:
            mob = MathTex(*[part[0] for part in parts], font_size=size)
            for sub, (_tex, color) in zip(mob, parts):
                sub.set_color(color)
            return mob
        except Exception as exc:
            print(f"MathTex failed ({exc}); using text", flush=True)
    bits = VGroup(
        *[Text(_latex_plain(tex), font=SANS, font_size=size, color=color) for tex, color in parts]
    )
    if len(bits) == 0:
        return Text("", font=SANS, font_size=size)
    return bits.arrange(RIGHT, buff=0.1)


def lock_icon(color=MUTED) -> VGroup:
    body = RoundedRectangle(
        width=0.34,
        height=0.26,
        corner_radius=0.04,
        stroke_color=color,
        stroke_width=2.2,
        fill_color=CARD,
        fill_opacity=1,
    )
    shackle = Arc(radius=0.10, start_angle=0, angle=PI, stroke_color=color, stroke_width=2.2)
    shackle.next_to(body, UP, buff=-0.01)
    return VGroup(shackle, body)


def live_counter(tracker: ValueTracker, point, size=56, color=SPINE):
    def build():
        label = Text(comma(round(tracker.get_value())), font=SANS, font_size=size, color=color)
        label.move_to(point)
        return label

    return always_redraw(build)


def _fill_opacity(mob) -> float:
    try:
        value = mob.get_fill_opacity()
        return float(np.mean(value))
    except Exception:
        return 1.0


def _walk_text(mob, found):
    if isinstance(mob, (Text, MathTex, DecimalNumber)):
        found.append(mob)
        return
    for sub in list(getattr(mob, "submobjects", [])):
        _walk_text(sub, found)


def _local_point(scene, point):
    frame = getattr(scene.camera, "frame", None)
    if frame is None:
        return np.array(point, dtype=float)
    center = np.array(frame.get_center(), dtype=float)
    scale = float(frame.height) / 8.0
    if scale <= 1e-6:
        scale = 1.0
    return (np.array(point, dtype=float) - center) / scale


def audit_frame(scene, tag: str) -> None:
    try:
        texts = []
        pool = list(scene.mobjects) + list(getattr(scene, "foreground_mobjects", []))
        seen_ids = set()
        for mob in pool:
            if id(mob) in seen_ids:
                continue
            seen_ids.add(id(mob))
            _walk_text(mob, texts)
        visible = []
        seen_text = set()
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_PATH.open("a", encoding="utf-8") as handle:
            for mob in texts:
                if id(mob) in seen_text:
                    continue
                seen_text.add(id(mob))
                if _fill_opacity(mob) < 0.35:
                    continue
                corners = [_local_point(scene, mob.get_corner(d)) for d in (UL, UR, DL, DR)]
                xs = [c[0] for c in corners]
                ys = [c[1] for c in corners]
                left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)
                visible.append((mob, left, right, bottom, top))
                if left < -SAFE_X - 0.06 or right > SAFE_X + 0.06 or bottom < -SAFE_Y - 0.06 or top > SAFE_Y + 0.06:
                    snippet = mob.text[:48].replace("\n", " ") if isinstance(mob, Text) else "math"
                    line = f"CLIP {tag} '{snippet}' x=({left:.2f},{right:.2f}) y=({bottom:.2f},{top:.2f})"
                    print(line, flush=True)
                    handle.write(line + "\n")
            for i, a in enumerate(visible):
                _ma, al, ar, ab, at = a
                for b in visible[i + 1 :]:
                    _mb, bl, br, bb, bt = b
                    ol = min(ar, br) - max(al, bl)
                    oh = min(at, bt) - max(ab, bb)
                    if ol > 0.04 and oh > 0.04 and ol * oh > 0.012:
                        sa = _ma.text[:32].replace("\n", " ") if isinstance(_ma, Text) else "math"
                        sb = _mb.text[:32].replace("\n", " ") if isinstance(_mb, Text) else "math"
                        line = f"OVERLAP {tag} '{sa}' ∩ '{sb}' area={ol * oh:.3f}"
                        print(line, flush=True)
                        handle.write(line + "\n")
    except Exception as exc:
        print(f"audit failed {tag}: {exc}", flush=True)


def snap_frame(scene, name: str) -> None:
    KEYFRAME_DIR.mkdir(parents=True, exist_ok=True)
    dest = KEYFRAME_DIR / f"{name}.png"
    try:
        renderer = scene.renderer
        if hasattr(renderer, "update_frame"):
            try:
                renderer.update_frame(scene, dt=0)
            except TypeError:
                renderer.update_frame(scene)
        image = None
        camera = scene.camera
        if hasattr(camera, "get_image"):
            image = camera.get_image()
        if image is None and hasattr(camera, "cairo_camera"):
            image = camera.cairo_camera.get_image()
        if image is None:
            print(f"SNAP EMPTY {name}", flush=True)
            return
        image.save(dest)
        print(f"SNAP {dest}", flush=True)
    except Exception as exc:
        print(f"SNAP FAILED {name}: {exc}", flush=True)


register_fonts()
