import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manim import *

from data_snapshot import (
    N_AAL_REGIONS,
    N_CONSCIOUSNESS_MEASURE_PHASES,
    N_CONSCIOUSNESS_MEASURE_TYPES,
    N_EXPERIMENTS,
    N_FINDING_TAGS,
    N_MEASURE_TYPES,
    N_PARADIGM_FAMILIES,
    N_PARADIGM_SUBTYPES,
    N_SAMPLE_TYPES,
    N_STIMULUS_CATEGORIES,
    N_STIMULUS_MODALITIES,
    N_STIMULUS_SUBCATEGORIES,
    N_STUDIES,
    N_TASK_TYPES,
    N_TECHNIQUE_VALUES,
    NOTES,
)
from scenes.base import NarratedScene, do, shot, step
from theme import (
    AMBER,
    GOLD,
    LAVENDER,
    MUTED,
    SPINE,
    TEAL,
    TEXT,
    card,
    comma,
    connector,
    note_meter,
    sans,
)


class Act2RelationalSpine(NarratedScene):
    def construct(self):
        self.prepare("Schema")

        study = card("Study", f"{comma(N_STUDIES)} papers", accent=SPINE, width=2.7)
        hub = card("Experiment", f"{comma(N_EXPERIMENTS)} rows", accent=SPINE, width=2.7)
        study.move_to([0, 2.42, 0])
        hub.move_to([0, 0.62, 0])
        link = Arrow(
            study.get_bottom(),
            hub.get_top(),
            buff=0.08,
            color=SPINE,
            stroke_width=2.4,
            max_tip_length_to_length_ratio=0.18,
            max_stroke_width_to_length_ratio=8,
        )
        link_label = sans("1 : N", size=20, color=MUTED)
        link_label.next_to(link, RIGHT, buff=0.1)

        methods = VGroup(
            card("Technique", f"{N_TECHNIQUE_VALUES} values", accent=TEAL, width=3.35),
            card("Paradigm", f"{N_PARADIGM_FAMILIES} → {N_PARADIGM_SUBTYPES}", accent=TEAL, width=3.35),
            card("Sample", f"{N_SAMPLE_TYPES} populations", accent=TEAL, width=3.35),
            card("Task", f"{N_TASK_TYPES} types", accent=TEAL, width=3.35),
            card("Stimulus", f"{N_STIMULUS_MODALITIES} · {N_STIMULUS_CATEGORIES} · {N_STIMULUS_SUBCATEGORIES}", accent=TEAL, width=3.35),
            card("ConsciousnessMeasure", f"{N_CONSCIOUSNESS_MEASURE_TYPES} × {N_CONSCIOUSNESS_MEASURE_PHASES}", accent=TEAL, width=3.35),
            card("Measure", f"{N_MEASURE_TYPES} types", accent=TEAL, width=3.35),
        )
        methods.arrange(DOWN, buff=0.05, aligned_edge=RIGHT)
        methods.scale(0.86)
        methods.move_to([-4.55, 1.05, 0])

        rights = VGroup(
            card("Interpretation", "pro · challenges · neutral", accent=LAVENDER, width=3.45),
            card("Aggregated\nInterpretation", "parent-theory rollup", accent=LAVENDER, width=3.45),
            card("FindingTag", f"{comma(N_FINDING_TAGS)} tags", accent=GOLD, width=3.45),
            card("AALAtlasTag", f"{N_AAL_REGIONS} regions", accent=GOLD, width=3.45),
        )
        rights.arrange(DOWN, buff=0.12)
        rights.move_to([4.2, 0.48, 0])

        method_arrows = VGroup(*[connector(hub, item, TEAL) for item in methods])
        right_colors = [LAVENDER, LAVENDER, GOLD, GOLD]
        right_arrows = [connector(hub, item, color) for item, color in zip(rights, right_colors)]

        halo_shape = RoundedRectangle(
            width=hub.width + 0.48,
            height=hub.height + 0.42,
            corner_radius=0.14,
            color=AMBER,
        )
        halo = DashedVMobject(halo_shape, num_dashes=20, dashed_ratio=0.55)
        halo.move_to(hub)
        halo.set_stroke(color=AMBER, width=2.4, opacity=1)

        meters = VGroup(*[note_meter(name, pct) for name, pct in NOTES])
        meters.arrange(DOWN, buff=0.07, aligned_edge=LEFT)
        meters.move_to([0.2, -2.62, 0])
        notes_title = sans("Free-text notes", size=22, color=AMBER)
        notes_title.next_to(meters, UP, buff=0.08)

        for item in rights:
            item.set_opacity(0)

        self.narrate(
            "act2_b1",
            [
                step(0.55, lambda: FadeIn(study, shift=0.08 * DOWN)),
                step(0.45, lambda: (Create(link), FadeIn(link_label))),
                step(0.55, lambda: FadeIn(hub, shift=0.08 * UP)),
                shot("act2_hub"),
            ],
        )
        self.narrate(
            "act2_b2",
            [
                step(0.9, lambda: FadeIn(methods, shift=0.12 * RIGHT)),
                step(0.8, lambda: Create(method_arrows)),
                shot("act2_methods"),
            ],
        )
        self.narrate(
            "act2_b3",
            [
                do(lambda: self.add(rights)),
                step(0.7, lambda: (rights[0].animate.set_opacity(1), rights[1].animate.set_opacity(1))),
                step(0.55, lambda: (Create(right_arrows[0]), Create(right_arrows[1]))),
            ],
        )
        self.narrate(
            "act2_b4",
            [
                step(0.7, lambda: (rights[2].animate.set_opacity(1), rights[3].animate.set_opacity(1))),
                step(0.55, lambda: (Create(right_arrows[2]), Create(right_arrows[3]))),
                shot("act2_full_schema"),
            ],
        )
        self.narrate(
            "act2_b5",
            [
                step(0.45, lambda: Create(halo)),
                step(0.35, lambda: FadeIn(notes_title)),
                step(0.9, lambda: FadeIn(meters, shift=0.06 * UP)),
                shot("act2_notes"),
            ],
        )
        self.narrate(
            "act2_b6",
            [
                step(0.5, lambda: Indicate(notes_title, color=AMBER, scale_factor=1.04)),
            ],
        )
