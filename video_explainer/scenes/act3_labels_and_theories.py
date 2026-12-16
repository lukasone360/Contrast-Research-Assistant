import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manim import *

from data_snapshot import (
    AGG_EXAMPLES,
    CONSCIOUSNESS,
    DRIVEN_BY_THEORIES_PCT,
    EXPERIMENT_TYPE,
    N_EXPERIMENTS,
    REPORTING,
    THEORIES,
    THEORY_DRIVEN,
)
from scenes.base import NarratedScene, shot, step
from theme import (
    CARD,
    CORAL,
    GOLD,
    INK,
    LAVENDER,
    MINT,
    MUTED,
    SPINE,
    TEAL,
    TEXT,
    comma,
    fit_width,
    heading,
    pill,
    sans,
    stacked_bar,
)


def legend_line(pairs) -> VGroup:
    items = VGroup(*[sans(f"{label}  {comma(value)}", size=18, color=color) for label, value, color in pairs])
    items.arrange(RIGHT, buff=0.28)
    return items


def label_block(name, pairs) -> VGroup:
    title = sans(name, size=22, color=TEXT)
    bar = stacked_bar(pairs, N_EXPERIMENTS, width=8.6, height=0.36)
    legend = legend_line(pairs)
    if legend.width > 8.6:
        legend.scale_to_fit_width(8.6)
    title.move_to([-5.35, 0.28, 0], aligned_edge=LEFT)
    bar.next_to(title, RIGHT, buff=0.22)
    bar.align_to(title, DOWN)
    legend.next_to(bar, DOWN, buff=0.08)
    legend.align_to(bar, LEFT)
    return VGroup(title, bar, legend)


def theory_column(spec, max_pro) -> tuple[VGroup, Mobject]:
    pro_h = max(0.08, 1.7 * spec["pro"] / max_pro)
    chal_h = max(0.08, 1.7 * spec["challenges"] / max_pro)
    baseline = Line(LEFT * 0.42, RIGHT * 0.42, stroke_width=2, color=MUTED)
    pro_rect = Rectangle(width=0.5, height=pro_h, stroke_width=0, fill_color=MINT, fill_opacity=0.95)
    chal_rect = Rectangle(width=0.5, height=chal_h, stroke_width=0, fill_color=CORAL, fill_opacity=0.95)
    pro_rect.next_to(baseline, UP, buff=0)
    chal_rect.next_to(baseline, DOWN, buff=0)
    pro_num = sans(comma(spec["pro"]), size=20, color=MINT)
    chal_num = sans(str(spec["challenges"]), size=20, color=CORAL)
    pro_num.next_to(pro_rect, UP, buff=0.06)
    chal_num.next_to(chal_rect, DOWN, buff=0.06)
    code = sans(spec["code"], size=28, color=LAVENDER)
    name = sans(spec["name"], size=18, color=MUTED)
    fit_width(name, 2.55)
    code.next_to(chal_num, DOWN, buff=0.12)
    name.next_to(code, DOWN, buff=0.05)
    group = VGroup(baseline, pro_rect, chal_rect, pro_num, chal_num, code, name)
    return group, baseline


class Act3LabelsAndTheories(NarratedScene):
    def construct(self):
        self.prepare("Labels & Theories")
        title = heading("Four labels, filled on every experiment", size=34)
        title.move_to([0, 2.62, 0])

        reporting = label_block(
            "is_reporting",
            (
                ("report", REPORTING["report"], SPINE),
                ("no_report", REPORTING["no_report"], TEAL),
                ("both", REPORTING["both"], GOLD),
            ),
        )
        consciousness = label_block(
            "consciousness",
            (
                ("content", CONSCIOUSNESS["content"], SPINE),
                ("state", CONSCIOUSNESS["state"], TEAL),
                ("both", CONSCIOUSNESS["both"], GOLD),
            ),
        )
        driven = label_block(
            "theory driven",
            (
                ("post-hoc", THEORY_DRIVEN["post-hoc"], GOLD),
                ("driven", THEORY_DRIVEN["driven"], LAVENDER),
                ("mentioning", THEORY_DRIVEN["mentioning"], MUTED),
            ),
        )
        modality = label_block(
            "experiment",
            (
                ("neuro", EXPERIMENT_TYPE["Neuroscientific"], SPINE),
                ("both", EXPERIMENT_TYPE["Both"], LAVENDER),
                ("behavioral", EXPERIMENT_TYPE["Behavioral"], TEAL),
            ),
        )
        blocks = [reporting, consciousness, driven, modality]
        laid_out = VGroup(*blocks)
        laid_out.arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        laid_out.next_to(title, DOWN, buff=0.18)
        laid_out.set_x(0)
        for block in blocks:
            laid_out.remove(block)
            block.parent = None

        yaron = sans("a priori test   vs   post hoc framing    ·    Yaron et al., 2022", size=20, color=GOLD)
        fit_width(yaron, 11.5)
        yaron.next_to(modality, DOWN, buff=0.16)
        fill_note = sans(f"Driven_by_theories filled on {DRIVEN_BY_THEORIES_PCT}%", size=18, color=MUTED)
        fill_note.next_to(yaron, DOWN, buff=0.08)

        max_pro = max(item["pro"] for item in THEORIES)
        columns = []
        baselines = []
        for spec in THEORIES:
            column, baseline = theory_column(spec, max_pro)
            columns.append(column)
            baselines.append(baseline)
        for column, baseline, x in zip(columns, baselines, (-4.7, -1.6, 1.55, 4.7)):
            column.shift(RIGHT * x + UP * (0.55 - baseline.get_center()[1]))
        column_group = VGroup(*columns)

        pills = VGroup(
            pill(f"{AGG_EXAMPLES[0][0]}   {AGG_EXAMPLES[0][1]}", MINT, size=18),
            pill(f"{AGG_EXAMPLES[1][0]}   {AGG_EXAMPLES[1][1]}", MINT, size=18),
            pill("neutral", MUTED, size=18),
        ).arrange(RIGHT, buff=0.16)
        if pills.width > 12.2:
            pills.scale_to_fit_width(12.2)
        pills.move_to([0, -2.55, 0])
        rollup = sans("CSV rollup keeps the combinations. It drops neutral.", size=20, color=MUTED)
        fit_width(rollup, 11.5)
        rollup.next_to(pills, DOWN, buff=0.14)

        self.narrate(
            "act3_b1",
            [
                step(0.5, lambda: FadeIn(title, shift=0.08 * UP)),
            ],
        )
        self.narrate(
            "act3_b2",
            [
                step(0.6, lambda: FadeIn(reporting, shift=0.06 * UP)),
                shot("act3_reporting"),
            ],
        )
        self.narrate("act3_b3", [step(0.55, lambda: FadeIn(consciousness, shift=0.06 * UP))])
        self.narrate(
            "act3_b4",
            [
                step(0.45, lambda: FadeIn(driven, shift=0.06 * UP)),
                step(0.7, lambda: Circumscribe(driven, color=GOLD, fade_out=True, buff=0.06)),
                step(0.4, lambda: FadeIn(yaron)),
                shot("act3_labels"),
            ],
        )
        self.narrate(
            "act3_b5",
            [
                step(0.45, lambda: FadeIn(modality, shift=0.06 * UP)),
                step(0.35, lambda: FadeIn(fill_note)),
            ],
        )
        self.narrate(
            "act3_b6",
            [
                step(
                    0.5,
                    lambda: (
                        FadeOut(title),
                        FadeOut(reporting),
                        FadeOut(consciousness),
                        FadeOut(driven),
                        FadeOut(modality),
                        FadeOut(yaron),
                        FadeOut(fill_note),
                    ),
                ),
                step(0.8, lambda: FadeIn(column_group, shift=0.08 * UP)),
                shot("act3_theories"),
            ],
        )
        self.narrate(
            "act3_b7",
            [
                step(0.6, lambda: FadeIn(pills, shift=0.06 * UP)),
                step(0.45, lambda: FadeOut(pills[2])),
                step(0.4, lambda: FadeIn(rollup)),
                shot("act3_rollup"),
            ],
        )
