import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manim import *

from data_snapshot import (
    CSV_PATH,
    N_AAL_REGIONS,
    N_CSV_COLUMNS,
    N_EXPERIMENTS,
    N_FINDING_TYPES,
    N_PARADIGM_FAMILIES,
    N_STUDIES,
    N_TECHNIQUE_VALUES,
    VOCAB_PATH,
)
from scenes.base import NarratedScene, shot, step
from theme import (
    CARD,
    GOLD,
    INK,
    MINT,
    MUTED,
    SPINE,
    TEAL,
    TEXT,
    card,
    comma,
    fit_width,
    lock_icon,
    mono,
    pill,
    sans,
)


class Act7OpenAccessBlueprint(NarratedScene):
    def construct(self):
        self.prepare("Open Access")
        private = card("PostgreSQL", "private credentials", accent=MUTED, width=3.6)
        private.move_to([0, 0.4, 0])
        private.set_opacity(0.4)
        lock = lock_icon(MUTED)
        lock.next_to(private, UP, buff=0.14)
        open_note = sans("Public API  ·  AllowAny  ·  no login", size=24, color=MINT)
        open_note.next_to(private, DOWN, buff=0.28)

        vocab_title = sans("Live vocabulary", size=24, color=MINT)
        vocab_bits = VGroup(
            pill(f"{N_PARADIGM_FAMILIES} paradigm families", MINT, size=18),
            pill(f"{N_AAL_REGIONS} AAL regions", MINT, size=18),
            pill(f"{N_FINDING_TYPES} finding types", MINT, size=18),
            pill(f"{N_TECHNIQUE_VALUES} techniques", MINT, size=18),
        ).arrange_in_grid(rows=2, cols=2, buff=(0.12, 0.1))
        vocab_url = mono(VOCAB_PATH, size=18, color=MUTED)
        fit_width(vocab_url, 11.4)
        vocab_body = VGroup(vocab_title, vocab_bits, vocab_url).arrange(DOWN, buff=0.14)
        vocab_box = RoundedRectangle(
            width=vocab_body.width + 0.5,
            height=vocab_body.height + 0.4,
            corner_radius=0.12,
            stroke_color=MINT,
            stroke_width=1.7,
            fill_color=CARD,
            fill_opacity=1,
        )
        vocab_body.move_to(vocab_box)
        vocab = VGroup(vocab_box, vocab_body)
        vocab.move_to([0, 0.85, 0])

        csv_title = sans(f"Full export  ·  {comma(N_EXPERIMENTS)} experiments  ·  {N_CSV_COLUMNS} columns", size=24, color=GOLD)
        fit_width(csv_title, 11.2)
        csv_line_a = mono("/api/studies/experiments_graphs/", size=18, color=GOLD)
        csv_line_b = mono("trends_over_years/?breakdown=reporting&is_csv=true", size=18, color=GOLD)
        fit_width(csv_line_b, 11.2)
        assert CSV_PATH == "/api/studies/experiments_graphs/trends_over_years/?breakdown=reporting&is_csv=true"
        csv_body = VGroup(csv_title, csv_line_a, csv_line_b).arrange(DOWN, buff=0.1)
        csv_box = RoundedRectangle(
            width=max(csv_body.width + 0.46, 8),
            height=csv_body.height + 0.36,
            corner_radius=0.12,
            stroke_color=GOLD,
            stroke_width=1.7,
            fill_color=CARD,
            fill_opacity=1,
        )
        csv_body.move_to(csv_box)
        csv = VGroup(csv_box, csv_body)
        csv.next_to(vocab, DOWN, buff=0.22)

        outputs = VGroup(
            pill("paper_count", SPINE, size=18),
            pill("experiment_count", SPINE, size=18),
            pill("matching_ids", GOLD, size=18),
            pill("exact_filters", GOLD, size=18),
        ).arrange(RIGHT, buff=0.12)
        if outputs.width > 11.5:
            outputs.scale_to_fit_width(11.5)
        local_title = sans("Local query layer", size=26, color=SPINE)
        stamp = sans(f"snapshot   ·   {comma(N_STUDIES)} papers   ·   {comma(N_EXPERIMENTS)} experiments", size=20, color=MUTED)
        local_body = VGroup(local_title, stamp, outputs).arrange(DOWN, buff=0.12)
        local_box = RoundedRectangle(
            width=local_body.width + 0.5,
            height=local_body.height + 0.38,
            corner_radius=0.12,
            stroke_color=SPINE,
            stroke_width=1.8,
            fill_color=CARD,
            fill_opacity=1,
        )
        local_body.move_to(local_box)
        local = VGroup(local_box, local_body)
        local.move_to([0, -0.2, 0])

        credits = VGroup(
            sans("ConTraSt   ·   contrastdb.tau.ac.il", size=26, color=TEXT),
            sans("Yaron et al., 2022   ·   Nature Human Behaviour", size=22, color=MUTED),
            sans("Data   ·   CC-BY-SA-4.0", size=22, color=MUTED),
            sans("Code   ·   Mudrik-Lab/Contrast2   ·   GPLv3", size=22, color=MUTED),
        ).arrange(DOWN, buff=0.16)
        credits.move_to([0, 0.1, 0])

        self.narrate(
            "act7_b1",
            [
                step(0.45, lambda: FadeIn(private)),
                step(0.4, lambda: FadeIn(lock, shift=0.06 * UP)),
                step(0.45, lambda: FadeIn(open_note, shift=0.06 * UP)),
                shot("act7_private"),
            ],
        )
        self.narrate(
            "act7_b2",
            [
                step(0.4, lambda: (FadeOut(private), FadeOut(lock), FadeOut(open_note))),
                step(0.55, lambda: FadeIn(vocab, shift=0.08 * UP)),
                step(0.5, lambda: FadeIn(csv, shift=0.08 * UP)),
                shot("act7_gateways"),
            ],
        )
        self.narrate(
            "act7_b3",
            [
                step(0.4, lambda: (FadeOut(vocab), FadeOut(csv))),
                step(0.6, lambda: FadeIn(local, shift=0.08 * UP)),
                shot("act7_local"),
            ],
        )
        self.narrate(
            "act7_b4",
            [
                step(0.4, lambda: FadeOut(local)),
                step(0.7, lambda: FadeIn(credits, shift=0.08 * UP)),
                shot("act7_credits"),
            ],
        )
