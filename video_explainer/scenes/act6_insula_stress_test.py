import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manim import *

from data_snapshot import EX_552, EX_614, FILTER_SLOTS, INSULA_FMRI, INSULA_NCC, INSULA_TEXT
from scenes.base import NarratedScene, shot, step
from theme import (
    AMBER,
    CARD,
    CORAL,
    GOLD,
    INK,
    MUTED,
    SPINE,
    TEAL,
    TEXT,
    fit_width,
    pill,
    sans,
    wrapped,
)


def record_card(row: dict) -> VGroup:
    accent = GOLD if row["is_ncc"] else CORAL
    flag = "True" if row["is_ncc"] else "False"
    lines = [
        (f"Exp {row['id']}   ·   {row['year']}", TEXT),
        (f"{row['is_reporting']}   ·   {row['technique']}", TEAL),
        (f"type: {row['type']}", TEXT),
        (f"family: {row['family']}", TEXT),
        (f"is_NCC: {flag}", accent),
        (f"atlas_tags: {row['atlas']}", GOLD),
    ]
    body = VGroup(*[sans(text, size=20, color=color) for text, color in lines])
    body.arrange(DOWN, buff=0.08, aligned_edge=LEFT)
    box = RoundedRectangle(
        width=body.width + 0.42,
        height=body.height + 0.32,
        corner_radius=0.12,
        stroke_color=accent,
        stroke_width=1.8,
        fill_color=CARD,
        fill_opacity=1,
    )
    body.move_to(box)
    return VGroup(box, body)


def slot_row(name: str, allowed: bool) -> VGroup:
    color = TEAL if allowed else CORAL
    mark = pill("yes" if allowed else "not a filter", color, size=18, text_color=INK if not allowed else color)
    label = sans(name, size=20, color=TEXT if allowed else CORAL)
    if name == "finding_tags_types":
        label.set_color(GOLD)
    row = VGroup(label, mark).arrange(RIGHT, buff=0.16)
    return row


def legend_row(swatch_color, title, detail) -> VGroup:
    swatch = RoundedRectangle(
        width=0.28,
        height=0.28,
        corner_radius=0.04,
        stroke_width=0,
        fill_color=swatch_color,
        fill_opacity=0.95,
    )
    heading = sans(title, size=20, color=swatch_color)
    sub = sans(detail, size=18, color=MUTED)
    text = VGroup(heading, sub).arrange(DOWN, buff=0.04, aligned_edge=LEFT)
    return VGroup(swatch, text).arrange(RIGHT, buff=0.12)


class Act6InsulaStressTest(NarratedScene):
    def construct(self):
        self.prepare("Insula Stress Test")
        question = wrapped(
            "Which experiments reported insula activity, and how many used a no-report paradigm?",
            11.6,
            font_size=30,
            color=TEXT,
        )
        question.move_to([0, 0.4, 0])
        q_label = sans("Question", size=18, color=MUTED)
        q_label.next_to(question, UP, buff=0.16)

        slots = VGroup(*[slot_row(name, allowed) for name, allowed in FILTER_SLOTS])
        slots.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        slots.move_to([-3.35, -0.35, 0])
        wall_title = sans("parameters_distribution_free_queries", size=20, color=MUTED)
        fit_width(wall_title, 6.2)
        wall_title.next_to(slots, UP, buff=0.16)
        card_552 = record_card(EX_552)
        card_552.move_to([3.55, -0.2, 0])
        card_614 = record_card(EX_614)
        card_614.move_to([3.55, -0.2, 0])

        center = [-2.05, -0.35, 0]
        outer_r = 2.05
        mid_r = outer_r * math.sqrt(INSULA_FMRI["experiments"] / INSULA_TEXT["experiments"])
        inner_r = outer_r * math.sqrt(INSULA_NCC["experiments"] / INSULA_TEXT["experiments"])
        outer = Circle(radius=outer_r, color=AMBER, stroke_width=3)
        outer.set_stroke(color=AMBER, opacity=0.95, width=3)
        outer_fill = Circle(radius=outer_r, color=AMBER, fill_color=AMBER, fill_opacity=0.08, stroke_width=0)
        middle = Circle(radius=mid_r, color=CORAL, stroke_width=7)
        inner = Circle(radius=inner_r, color=GOLD, fill_color=GOLD, fill_opacity=0.38, stroke_width=0)
        rings = VGroup(outer_fill, outer, middle, inner)
        rings.move_to(center)
        inner_num = sans(str(INSULA_NCC["experiments"]), size=36, color=TEXT)
        inner_num.move_to(center)

        legend_rows = [
            legend_row(
                GOLD,
                f"{INSULA_NCC['experiments']} exp · {INSULA_NCC['papers']} papers",
                f"is_NCC true · {INSULA_NCC['report']} report · {INSULA_NCC['no_report']} no-report",
            ),
            legend_row(
                CORAL,
                f"{INSULA_FMRI['experiments']} exp · {INSULA_FMRI['papers']} papers",
                f"plus false · {INSULA_FMRI['report']} report · {INSULA_FMRI['no_report']} no-report",
            ),
            legend_row(
                AMBER,
                f"{INSULA_TEXT['experiments']} exp · {INSULA_TEXT['papers']} papers",
                f"text mention · {INSULA_TEXT['report']} report · {INSULA_TEXT['no_report']} no-report",
            ),
        ]
        for row in legend_rows:
            fit_width(row, 4.7)
        legend = VGroup(*legend_rows)
        legend.arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        legend.move_to([3.55, -0.35, 0])
        for row in legend_rows:
            legend.remove(row)
            row.parent = None

        summary = VGroup(
            sans(str(INSULA_NCC["experiments"]), size=54, color=GOLD),
            sans(str(INSULA_FMRI["experiments"]), size=54, color=CORAL),
            sans(str(INSULA_TEXT["experiments"]), size=54, color=AMBER),
        ).arrange(RIGHT, buff=1.1)
        captions = VGroup(
            sans(f"{INSULA_NCC['papers']} papers", size=18, color=MUTED),
            sans(f"{INSULA_FMRI['papers']} papers", size=18, color=MUTED),
            sans(f"{INSULA_TEXT['papers']} papers", size=18, color=MUTED),
        )
        for caption, number in zip(captions, summary):
            caption.next_to(number, DOWN, buff=0.08)
        summary_block = VGroup(summary, captions)
        summary_block.move_to([0, -0.2, 0])
        summary_note = sans("Say which boundary you queried.", size=26, color=TEXT)
        summary_note.next_to(summary_block, DOWN, buff=0.45)

        self.narrate(
            "act6_b1",
            [
                step(0.35, lambda: FadeIn(q_label)),
                step(0.6, lambda: FadeIn(question, shift=0.08 * UP)),
                shot("act6_question"),
            ],
        )
        self.narrate(
            "act6_b2",
            [
                step(0.45, lambda: question.animate.scale(0.62).move_to([0, 2.55, 0])),
                step(0.3, lambda: FadeOut(q_label)),
                step(0.35, lambda: FadeIn(wall_title)),
                step(0.7, lambda: FadeIn(slots, shift=0.06 * UP)),
                shot("act6_filter_wall"),
            ],
        )
        self.narrate(
            "act6_b3",
            [
                step(0.55, lambda: FadeIn(card_552, shift=0.08 * LEFT)),
                shot("act6_exp552"),
            ],
        )
        self.narrate(
            "act6_b4",
            [
                step(0.4, lambda: (FadeOut(slots), FadeOut(wall_title), FadeOut(card_552))),
                step(0.55, lambda: FadeIn(rings)),
                step(0.3, lambda: FadeIn(inner_num)),
                step(0.4, lambda: FadeIn(legend_rows[0])),
                shot("act6_inner"),
            ],
        )
        self.narrate(
            "act6_b5",
            [
                step(0.3, lambda: FadeOut(legend_rows[0])),
                step(0.45, lambda: FadeIn(card_614, shift=0.08 * LEFT)),
            ],
        )
        self.narrate(
            "act6_b6",
            [
                step(0.3, lambda: FadeOut(card_614)),
                step(0.45, lambda: (FadeIn(legend_rows[0]), FadeIn(legend_rows[1]), FadeIn(legend_rows[2]))),
                shot("act6_circles"),
            ],
        )
        self.narrate(
            "act6_b7",
            [
                step(
                    0.4,
                    lambda: (
                        FadeOut(rings),
                        FadeOut(inner_num),
                        FadeOut(legend_rows[0]),
                        FadeOut(legend_rows[1]),
                        FadeOut(legend_rows[2]),
                        FadeOut(question),
                    ),
                ),
                step(0.55, lambda: FadeIn(summary_block, shift=0.06 * UP)),
                step(0.4, lambda: FadeIn(summary_note)),
                shot("act6_summary"),
            ],
        )
