import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manim import *

from data_snapshot import (
    DOUBLE_COUNTED_TOTAL,
    FIXED_VIEWS,
    FREE_QUERY,
    GLOBAL_FILTERS,
    N_CSV_COLUMNS,
    N_ENDPOINTS,
    N_EXPERIMENTS,
    NO_REPORT_WITH_BOTH,
    REPORTING,
    REPORT_WITH_BOTH,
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
    card,
    fit_width,
    formula,
    heading,
    pill,
    sans,
)


def horizontal_brace(left_x, right_x, y, direction, color):
    return BraceBetweenPoints(
        [left_x, y, 0],
        [right_x, y, 0],
        direction=direction,
        color=color,
    )


class Act5QueryPipeline(NarratedScene):
    def construct(self):
        self.prepare("Query Pipeline")
        title = heading("How a chart request actually moves", size=34)
        title.move_to([0, 2.7, 0])

        filters = VGroup(*[pill(name, TEAL, size=18) for name in GLOBAL_FILTERS])
        filters.arrange_in_grid(rows=2, cols=2, buff=(0.18, 0.1))
        filters.next_to(title, DOWN, buff=0.14)

        http = card("HTTP", "request", accent=MUTED, width=2.15)
        view = card("GraphsViewSet", "experiments", accent=SPINE, width=2.7)
        filt = card("ExperimentFilter", "4 globals", accent=TEAL, width=2.9)
        proc = card("GraphProcessor", f"1 of {N_ENDPOINTS}", accent=LAVENDER, width=2.7)
        boxes = [http, view, filt, proc]
        row = VGroup(*boxes)
        row.arrange(RIGHT, buff=0.32)
        row.next_to(filters, DOWN, buff=0.28)
        for box in boxes:
            row.remove(box)
            box.parent = None
        links = [
            Arrow(
                boxes[i].get_right(),
                boxes[i + 1].get_left(),
                buff=0.06,
                stroke_width=2.2,
                color=MUTED,
                max_tip_length_to_length_ratio=0.18,
            )
            for i in range(3)
        ]

        json_card = card("JSON chart", "for the page", accent=SPINE, width=3.2)
        csv_card = card("is_csv = true", f"{N_CSV_COLUMNS} columns", accent=GOLD, width=3.4)
        json_card.move_to([-2.3, -1.55, 0])
        csv_card.move_to([2.3, -1.55, 0])
        to_json = Arrow(
            proc.get_bottom(),
            json_card.get_top(),
            buff=0.08,
            stroke_width=2.2,
            color=SPINE,
            max_tip_length_to_length_ratio=0.1,
        )
        to_csv = Arrow(
            proc.get_bottom(),
            csv_card.get_top(),
            buff=0.08,
            stroke_width=2.2,
            color=GOLD,
            max_tip_length_to_length_ratio=0.1,
        )

        total_w = 10.0
        report_w = total_w * REPORTING["report"] / N_EXPERIMENTS
        both_w = total_w * REPORTING["both"] / N_EXPERIMENTS
        none_w = total_w * REPORTING["no_report"] / N_EXPERIMENTS
        report_rect = Rectangle(width=report_w, height=0.56, stroke_width=0, fill_color=SPINE, fill_opacity=0.95)
        both_rect = Rectangle(width=both_w, height=0.56, stroke_width=0, fill_color=GOLD, fill_opacity=1)
        none_rect = Rectangle(width=none_w, height=0.56, stroke_width=0, fill_color=TEAL, fill_opacity=0.95)
        report_rect.move_to([-total_w / 2 + report_w / 2, 0.15, 0])
        both_rect.next_to(report_rect, RIGHT, buff=0)
        none_rect.next_to(both_rect, RIGHT, buff=0)
        report_num = sans(str(REPORTING["report"]), size=24, color=INK).move_to(report_rect)
        none_num = sans(str(REPORTING["no_report"]), size=24, color=INK).move_to(none_rect)
        both_tag = pill(f"both · {REPORTING['both']}", GOLD, size=18)
        both_tag.next_to(both_rect, UP, buff=0.55)

        upper = horizontal_brace(report_rect.get_left()[0], both_rect.get_right()[0], report_rect.get_top()[1], UP, SPINE)
        lower = horizontal_brace(both_rect.get_left()[0], none_rect.get_right()[0], report_rect.get_bottom()[1], DOWN, TEAL)
        upper_label = sans(str(REPORT_WITH_BOTH), size=28, color=SPINE).next_to(upper, UP, buff=0.06)
        lower_label = sans(str(NO_REPORT_WITH_BOTH), size=28, color=TEAL).next_to(lower, DOWN, buff=0.06)
        filter_name = sans("BothSupportingChoiceFilter", size=22, color=GOLD)
        fit_width(filter_name, 8)
        filter_name.move_to([0, 2.55, 0])

        member_report = formula(
            [(r"\mathrm{is\_reporting} \in \{\mathrm{report}, \mathrm{both}\}", SPINE)],
            size=32,
        )
        member_none = formula(
            [(r"\mathrm{is\_reporting} \in \{\mathrm{no\_report}, \mathrm{both}\}", TEAL)],
            size=32,
        )
        equation = formula(
            [
                (str(REPORT_WITH_BOTH), SPINE),
                (r"+", TEXT),
                (str(NO_REPORT_WITH_BOTH), TEAL),
                (r"=", TEXT),
                (str(DOUBLE_COUNTED_TOTAL), CORAL),
                (r"\neq", CORAL),
                (str(N_EXPERIMENTS), SPINE),
            ],
            size=44,
        )
        member_report.next_to(lower_label, DOWN, buff=0.16)
        member_none.next_to(member_report, DOWN, buff=0.1)
        equation.next_to(member_none, DOWN, buff=0.14)

        names = VGroup(*[sans(name, size=20, color=TEXT) for name in FIXED_VIEWS])
        names.arrange_in_grid(rows=4, cols=3, buff=(0.45, 0.16), cell_alignment=LEFT)
        fixed_title = sans("12 fixed views", size=22, color=SPINE)
        fixed_title.next_to(names, UP, buff=0.12)
        fixed_box = RoundedRectangle(
            width=max(names.width, fixed_title.width) + 0.55,
            height=names.height + fixed_title.height + 0.4,
            corner_radius=0.12,
            stroke_color=SPINE,
            stroke_width=1.6,
            fill_color=CARD,
            fill_opacity=1,
        )
        fixed_box.move_to(VGroup(fixed_title, names))
        free = pill(FREE_QUERY, GOLD, size=18)
        chute = pill("?is_csv=true   ·   every endpoint", MINT, size=18)
        endpoints = VGroup(fixed_box, fixed_title, names, free, chute)
        free.next_to(fixed_box, DOWN, buff=0.18)
        chute.next_to(free, DOWN, buff=0.14)
        endpoints.move_to([0, -0.15, 0])

        self.narrate(
            "act5_b1",
            [
                step(0.4, lambda: FadeIn(title, shift=0.06 * UP)),
                step(0.35, lambda: FadeIn(filters)),
                step(0.6, lambda: (FadeIn(http), FadeIn(view), FadeIn(filt), FadeIn(proc))),
                step(0.4, lambda: (Create(links[0]), Create(links[1]), Create(links[2]))),
                shot("act5_pipeline"),
            ],
        )
        self.narrate(
            "act5_b2",
            [
                step(0.5, lambda: (FadeIn(json_card), FadeIn(csv_card))),
                step(0.45, lambda: (Create(to_json), Create(to_csv))),
            ],
        )
        self.narrate(
            "act5_b3",
            [
                step(
                    0.4,
                    lambda: (
                        FadeOut(title),
                        FadeOut(filters),
                        FadeOut(http),
                        FadeOut(view),
                        FadeOut(filt),
                        FadeOut(proc),
                        FadeOut(links[0]),
                        FadeOut(links[1]),
                        FadeOut(links[2]),
                        FadeOut(json_card),
                        FadeOut(csv_card),
                        FadeOut(to_json),
                        FadeOut(to_csv),
                    ),
                ),
                step(0.4, lambda: FadeIn(filter_name)),
                step(0.45, lambda: (FadeIn(report_rect), FadeIn(both_rect), FadeIn(none_rect))),
                step(0.3, lambda: (FadeIn(report_num), FadeIn(none_num), FadeIn(both_tag))),
            ],
        )
        self.narrate(
            "act5_b4",
            [
                step(0.5, lambda: (GrowFromCenter(upper), FadeIn(upper_label))),
                step(0.4, lambda: FadeIn(member_report)),
                shot("act5_report_bracket"),
            ],
        )
        self.narrate(
            "act5_b5",
            [
                step(0.5, lambda: (GrowFromCenter(lower), FadeIn(lower_label))),
                step(0.4, lambda: FadeIn(member_none)),
            ],
        )
        self.narrate(
            "act5_b6",
            [
                step(0.5, lambda: FadeIn(equation, shift=0.05 * UP)),
                step(0.45, lambda: Indicate(both_rect, color=GOLD, scale_factor=1.4)),
                shot("act5_overlap"),
            ],
        )
        self.narrate(
            "act5_b7",
            [
                step(
                    0.35,
                    lambda: (
                        FadeOut(filter_name),
                        FadeOut(report_rect),
                        FadeOut(both_rect),
                        FadeOut(none_rect),
                        FadeOut(report_num),
                        FadeOut(none_num),
                        FadeOut(both_tag),
                        FadeOut(upper),
                        FadeOut(upper_label),
                        FadeOut(lower),
                        FadeOut(lower_label),
                        FadeOut(member_report),
                        FadeOut(member_none),
                        FadeOut(equation),
                    ),
                ),
                step(0.6, lambda: FadeIn(endpoints, shift=0.08 * UP)),
                shot("act5_endpoints"),
            ],
        )
