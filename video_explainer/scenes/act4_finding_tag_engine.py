import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from manim import *

from data_snapshot import (
    FAMILIES,
    IS_NCC_FALSE,
    IS_NCC_TRUE,
    N_AAL_REGIONS,
    N_ANALYSIS_TYPES,
    N_FINDING_TAGS,
    N_FINDING_TYPES,
)
from scenes.base import NarratedScene, shot, step
from theme import (
    AMBER,
    CARD,
    CORAL,
    GOLD,
    INK,
    LAVENDER,
    MUTED,
    SPINE,
    TEAL,
    TEXT,
    banner,
    comma,
    fit_width,
    heading,
    pill,
    sans,
)


def family_column(name: str, count: int, max_count: int, color: str) -> VGroup:
    height = max(0.35, 3.15 * count / max_count)
    bar = Rectangle(width=1.15, height=height, stroke_width=0, fill_color=color, fill_opacity=0.92)
    value = sans(comma(count), size=22, color=color)
    label = sans(name, size=18, color=TEXT)
    fit_width(label, 2.5)
    value.next_to(bar, UP, buff=0.1)
    label.next_to(bar, DOWN, buff=0.12)
    return VGroup(bar, value, label)


def header_pills(family: str, accent: str) -> VGroup:
    row_a = VGroup(
        pill("family", MUTED, size=18),
        pill(family, accent, size=18),
        pill(f"type · {N_FINDING_TYPES}", SPINE, size=18),
    ).arrange(RIGHT, buff=0.12)
    row_b = VGroup(
        pill("is_NCC", GOLD, size=18),
        pill("technique", TEAL, size=18),
        pill("notes", AMBER, size=18),
    ).arrange(RIGHT, buff=0.12)
    return VGroup(row_a, row_b).arrange(DOWN, buff=0.12)


def drawer_card(family: str, accent: str, lines: list[tuple[str, str]]) -> VGroup:
    header = header_pills(family, accent)
    rows = VGroup(*[sans(text, size=24, color=color) for text, color in lines]).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
    body = VGroup(header, rows).arrange(DOWN, buff=0.26)
    if body.width > 11.2:
        body.scale_to_fit_width(11.2)
    box = RoundedRectangle(
        width=max(body.width + 0.55, 8.5),
        height=body.height + 0.46,
        corner_radius=0.14,
        stroke_color=accent,
        stroke_width=1.8,
        fill_color=CARD,
        fill_opacity=1,
    )
    body.move_to(box)
    group = VGroup(box, body)
    group.move_to([0, -0.15, 0])
    return group


class Act4FindingTagEngine(NarratedScene):
    def construct(self):
        self.prepare("FindingTag")
        title = heading(f"{comma(N_FINDING_TAGS)} finding tags, four families", size=34)
        title.move_to([0, 2.6, 0])

        rng = np.random.default_rng(7)
        swarm = VGroup()
        for _ in range(42):
            point = rng.uniform(-1, 1, size=3) * np.array([3.2, 1.5, 0])
            swarm.add(Dot(point, radius=0.05, color=GOLD, fill_opacity=0.9, stroke_width=0))

        colors = [GOLD, LAVENDER, TEAL, CORAL]
        max_count = max(count for _, count in FAMILIES)
        columns = VGroup(
            *[
                family_column(name, count, max_count, color)
                for (name, count), color in zip(FAMILIES, colors)
            ]
        )
        columns.arrange(RIGHT, buff=0.7, aligned_edge=DOWN)
        columns.move_to([0, -0.15, 0])

        spatial = drawer_card(
            "Spatial Areas",
            GOLD,
            [
                ("AAL_atlas_tags", AMBER),
                (f"{N_AAL_REGIONS} regions", TEXT),
                ("Insula", GOLD),
            ],
        )
        temporal = drawer_card(
            "Temporal",
            TEAL,
            [
                ("onset (ms)", TEXT),
                ("offset (ms)", TEXT),
            ],
        )
        frequency = drawer_card(
            "Frequency",
            LAVENDER,
            [
                ("band lower – higher (Hz)", TEXT),
                (f"analysis_type · {N_ANALYSIS_TYPES}", LAVENDER),
                ("direction  +  /  −", TEXT),
            ],
        )

        true_w = 9.4 * IS_NCC_TRUE / N_FINDING_TAGS
        false_w = 9.4 * IS_NCC_FALSE / N_FINDING_TAGS
        true_bar = Rectangle(width=true_w, height=0.62, stroke_width=0, fill_color=GOLD, fill_opacity=0.95)
        false_bar = Rectangle(width=false_w, height=0.62, stroke_width=0, fill_color=CORAL, fill_opacity=0.95)
        true_bar.move_to([-(false_w) / 2, 0.35, 0])
        false_bar.next_to(true_bar, RIGHT, buff=0)
        split = VGroup(true_bar, false_bar)
        split.move_to([0, 0.45, 0])
        true_label = sans(f"is_NCC = True    {comma(IS_NCC_TRUE)}", size=24, color=INK)
        false_label = sans(str(IS_NCC_FALSE), size=22, color=CORAL)
        if true_label.width < true_bar.width - 0.2:
            true_label.move_to(true_bar)
        else:
            true_label.next_to(true_bar, UP, buff=0.15)
            true_label.set_color(GOLD)
        false_label.next_to(false_bar, UP, buff=0.12)
        takeaway = banner(
            "A row can be an explicit non-correlate. Check is_NCC before you count.",
            accent=CORAL,
            width=11.6,
            size=24,
        )
        takeaway.move_to([0, -2.15, 0])

        self.narrate(
            "act4_b1",
            [
                step(0.45, lambda: FadeIn(title, shift=0.08 * UP)),
                step(0.7, lambda: FadeIn(swarm)),
            ],
        )
        self.narrate(
            "act4_b2",
            [
                step(0.35, lambda: FadeOut(swarm)),
                step(0.8, lambda: FadeIn(columns, shift=0.08 * UP)),
                shot("act4_families"),
            ],
        )
        self.narrate(
            "act4_b3",
            [
                step(0.4, lambda: (FadeOut(title), FadeOut(columns))),
                step(0.7, lambda: FadeIn(spatial)),
                shot("act4_polymorphic"),
            ],
        )
        self.narrate(
            "act4_b4",
            [
                step(0.7, lambda: ReplacementTransform(spatial, temporal)),
                step(0.7, lambda: ReplacementTransform(temporal, frequency)),
            ],
        )
        self.narrate(
            "act4_b5",
            [
                step(0.4, lambda: FadeOut(frequency)),
                step(0.7, lambda: FadeIn(split, shift=0.06 * UP)),
                step(0.35, lambda: (FadeIn(true_label), FadeIn(false_label))),
                shot("act4_is_ncc"),
            ],
        )
        self.narrate(
            "act4_b6",
            [
                step(0.55, lambda: FadeIn(takeaway, shift=0.06 * UP)),
            ],
        )
