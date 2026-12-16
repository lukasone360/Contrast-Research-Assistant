import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import math

from manim import *

from data_snapshot import (
    EXAMPLE_PAPER,
    N_EXPERIMENTS,
    N_MULTI_PAPERS,
    N_STUDIES,
    YEAR_MAX,
    YEAR_MIN,
)
from scenes.base import NarratedScene, do, shot, step
from theme import (
    CARD,
    GOLD,
    INK,
    MINT,
    MUTED,
    SPINE,
    TEAL,
    TEXT,
    ValueTracker,
    comma,
    fit_width,
    heading,
    live_counter,
    mono,
    pill,
    sans,
)


def study_dots() -> VGroup:
    cols = 26
    rows = math.ceil(N_STUDIES / cols)
    x_gap = 0.20
    y_gap = 0.19
    dots = VGroup()
    index = 0
    for row in range(rows):
        count = min(cols, N_STUDIES - index)
        row_width = (count - 1) * x_gap
        for col in range(count):
            x = -row_width / 2 + col * x_gap
            y = (rows - 1) * y_gap / 2 - row * y_gap
            dots.add(Dot([x, y, 0], radius=0.042, color=SPINE, fill_opacity=0.95, stroke_width=0))
            index += 1
    return dots


def gold_indices() -> list[int]:
    chosen = []
    used = set()
    for i in range(N_MULTI_PAPERS):
        idx = min(N_STUDIES - 1, int((i + 0.5) * N_STUDIES / N_MULTI_PAPERS))
        while idx in used:
            idx += 1
        used.add(idx)
        chosen.append(idx)
    return chosen


def experiment_card(row: dict) -> VGroup:
    report_color = TEAL if row["is_reporting"] == "no_report" else SPINE
    title = sans(f"Exp {row['id']}", size=26, color=TEXT)
    report = pill(row["is_reporting"], report_color, size=18)
    tech = sans(row["technique"], size=20, color=TEAL)
    theory = sans(row["theory"], size=20, color=MINT)
    body = VGroup(title, report, tech, theory).arrange(DOWN, buff=0.09)
    box = RoundedRectangle(
        width=3.42,
        height=body.height + 0.30,
        corner_radius=0.12,
        stroke_color=report_color,
        stroke_width=1.8,
        fill_color=CARD,
        fill_opacity=1,
    )
    body.move_to(box)
    return VGroup(box, body)


class Act1UnitOfTruth(NarratedScene):
    def construct(self):
        self.prepare("Studies & Experiments")

        title = heading("Inside the ConTraSt Database", size=46)
        subtitle = sans("Architecture, labeling logic, and query mechanics", size=26, color=MUTED)
        fit_width(subtitle, 11.5)
        site = mono("contrastdb.tau.ac.il", size=20, color=SPINE)
        title.move_to([0, 0.85, 0])
        subtitle.next_to(title, DOWN, buff=0.18)
        site.next_to(subtitle, DOWN, buff=0.16)

        dots = study_dots()
        dots.move_to([-2.15, -0.15, 0])
        highlighted = gold_indices()
        gold_dots = [dots[i] for i in highlighted]
        assert len(gold_dots) == N_MULTI_PAPERS

        number_point = [4.15, 0.45, 0]
        tracker = ValueTracker(0)
        counter = live_counter(tracker, number_point, size=62, color=SPINE)
        studies_label = sans("Studies", size=30, color=SPINE)
        studies_label.move_to([4.15, 1.55, 0])
        years = sans(f"{YEAR_MIN} – {YEAR_MAX}", size=22, color=MUTED)
        years.move_to([4.15, -0.55, 0])
        doi_caption = sans("unique DOIs", size=20, color=MUTED)
        doi_caption.move_to([4.15, -1.05, 0])
        multi = sans("48 papers  ·  2–3 experiments", size=22, color=GOLD)
        multi.move_to([-2.15, -2.85, 0])
        experiments_label = sans("Experiments", size=30, color=SPINE).move_to(studies_label)
        final_num = sans(comma(N_EXPERIMENTS), size=62, color=SPINE).move_to(number_point)

        kicker = sans(f"{EXAMPLE_PAPER['journal']}    ·    {EXAMPLE_PAPER['year']}", size=22, color=SPINE)
        name = sans(EXAMPLE_PAPER["title"], size=24, color=TEXT)
        fit_width(name, 10.4)
        doi = mono(EXAMPLE_PAPER["doi"], size=18, color=MUTED)
        head_body = VGroup(kicker, name, doi).arrange(DOWN, buff=0.1)
        head_box = RoundedRectangle(
            width=11.0,
            height=head_body.height + 0.34,
            corner_radius=0.12,
            stroke_color=SPINE,
            stroke_width=1.8,
            fill_color=CARD,
            fill_opacity=1,
        )
        head_body.move_to(head_box)
        paper = VGroup(head_box, head_body)
        cards = VGroup(*[experiment_card(row) for row in EXAMPLE_PAPER["experiments"]]).arrange(RIGHT, buff=0.22)
        paper_block = VGroup(paper, cards).arrange(DOWN, buff=0.28)
        paper_block.move_to([0, 0.45, 0])

        line_one = sans("One paper can hold conflicting paradigms.", size=24, color=TEXT)
        emphasis = sans("Experiment", size=26, color=SPINE)
        line_rest = sans("is the atomic unit of evidence.", size=24, color=TEXT)
        line_two = VGroup(emphasis, line_rest).arrange(RIGHT, buff=0.12)
        take_body = VGroup(line_one, line_two).arrange(DOWN, buff=0.1)
        take_box = RoundedRectangle(
            width=max(11.4, take_body.width + 0.5),
            height=take_body.height + 0.34,
            corner_radius=0.12,
            stroke_color=GOLD,
            stroke_width=1.8,
            fill_color=CARD,
            fill_opacity=1,
        )
        take_body.move_to(take_box)
        takeaway = VGroup(take_box, take_body)
        takeaway.move_to([0, -2.75, 0])

        self.narrate(
            "act1_b1",
            [
                step(0.7, lambda: FadeIn(title, shift=0.12 * UP)),
                step(0.55, lambda: FadeIn(subtitle, shift=0.08 * UP)),
                step(0.4, lambda: FadeIn(site)),
                shot("act1_title"),
            ],
        )
        self.narrate(
            "act1_b2",
            [
                step(0.45, lambda: (FadeOut(title), FadeOut(subtitle), FadeOut(site))),
                step(0.8, lambda: FadeIn(dots)),
                do(lambda: self.add(counter)),
                step(1.25, lambda: tracker.animate.set_value(N_STUDIES)),
                do(lambda: counter.clear_updaters()),
                step(0.35, lambda: FadeIn(studies_label)),
                step(0.3, lambda: FadeIn(years)),
                step(0.25, lambda: FadeIn(doi_caption)),
                shot("act1_studies"),
            ],
        )
        self.narrate(
            "act1_b3",
            [
                step(0.7, lambda: AnimationGroup(*[dot.animate.set_color(GOLD).scale(1.45) for dot in gold_dots])),
                step(0.45, lambda: FadeIn(multi, shift=0.08 * UP)),
                step(
                    0.8,
                    lambda: (
                        ReplacementTransform(counter, final_num),
                        ReplacementTransform(studies_label, experiments_label),
                    ),
                ),
                shot("act1_experiments"),
            ],
        )
        self.narrate(
            "act1_b4",
            [
                step(0.45, lambda: (FadeOut(dots), FadeOut(multi), FadeOut(final_num), FadeOut(experiments_label), FadeOut(years), FadeOut(doi_caption))),
                step(0.7, lambda: FadeIn(paper, shift=0.1 * UP)),
                step(0.9, lambda: FadeIn(cards, shift=0.08 * UP)),
                shot("act1_paper"),
            ],
        )
        self.narrate(
            "act1_b5",
            [
                step(0.7, lambda: FadeIn(takeaway, shift=0.08 * UP)),
                shot("act1_takeaway"),
            ],
        )
