"""Unit tests verifying the synced ConTraSt snapshot and deterministic query engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contrast_assistant import ContrastDB, ValidationError
from video_explainer import data_snapshot as snap


class TestContrastQueryEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db = ContrastDB()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.db.close()

    def test_snapshot_totals_match_ground_truth(self) -> None:
        info = self.db.get_snapshot_info()
        self.assertEqual(info["experiment_count"], snap.N_EXPERIMENTS)
        self.assertEqual(info["paper_count"], snap.N_STUDIES)
        self.assertEqual(info["finding_tag_count"], snap.N_FINDING_TAGS)

        all_res = self.db.find_experiments()
        self.assertEqual(all_res["experiment_count"], snap.N_EXPERIMENTS)
        self.assertEqual(all_res["paper_count"], snap.N_STUDIES)

    def test_reporting_excludes_both_by_default_and_supports_opt_in(self) -> None:
        rep = self.db.find_experiments(is_reporting="report")
        no_rep = self.db.find_experiments(is_reporting="no_report")
        both = self.db.find_experiments(is_reporting="both")

        self.assertEqual(rep["experiment_count"], snap.REPORTING["report"])
        self.assertEqual(no_rep["experiment_count"], snap.REPORTING["no_report"])
        self.assertEqual(both["experiment_count"], snap.REPORTING["both"])
        self.assertEqual(
            rep["experiment_count"] + no_rep["experiment_count"] + both["experiment_count"],
            snap.N_EXPERIMENTS,
        )

        # Opt-in matches the website's double-counting toggle
        rep_with_both = self.db.find_experiments(is_reporting="report", include_both_in_reporting=True)
        no_rep_with_both = self.db.find_experiments(is_reporting="no_report", include_both_in_reporting=True)
        self.assertEqual(rep_with_both["experiment_count"], snap.REPORT_WITH_BOTH)
        self.assertEqual(no_rep_with_both["experiment_count"], snap.NO_REPORT_WITH_BOTH)

        # Filter-specific matching 'both' count & website-equivalent total (e.g. Content + Faces + No-Report)
        faces_nr = self.db.find_experiments(
            is_reporting="no_report",
            type_of_consciousness="content",
            stimulus_category="Faces",
        )
        self.assertEqual(faces_nr["experiment_count"], 8)
        self.assertEqual(faces_nr["matching_both_experiment_count"], 1)
        self.assertEqual(faces_nr["matching_both_experiment_ids"], [1058])
        self.assertEqual(faces_nr["website_equivalent_experiment_count"], 9)
        self.assertEqual(faces_nr["website_equivalent_paper_count"], 9)

    def test_consciousness_and_theory_driven_breakdowns(self) -> None:
        c_break = self.db.summarize_breakdown("type_of_consciousness")
        c_map = {b["value"]: b["experiment_count"] for b in c_break["buckets"]}
        self.assertEqual(c_map, snap.CONSCIOUSNESS)

        td_break = self.db.summarize_breakdown("theory_driven")
        td_map = {b["value"]: b["experiment_count"] for b in td_break["buckets"]}
        self.assertEqual(td_map, snap.THEORY_DRIVEN)

    def test_insula_three_boundaries_and_reporting_splits(self) -> None:
        ncc = self.db.find_experiments(atlas_tag="Insula", atlas_scope="ncc_only")
        self.assertEqual(ncc["experiment_count"], snap.INSULA_NCC["experiments"])
        self.assertEqual(ncc["paper_count"], snap.INSULA_NCC["papers"])
        self.assertIn(552, ncc["matching_experiment_ids"])
        self.assertNotIn(614, ncc["matching_experiment_ids"])

        fmri_any = self.db.find_experiments(atlas_tag="Insula", atlas_scope="any_fmri_tag")
        self.assertEqual(fmri_any["experiment_count"], snap.INSULA_FMRI["experiments"])
        self.assertEqual(fmri_any["paper_count"], snap.INSULA_FMRI["papers"])
        self.assertIn(552, fmri_any["matching_experiment_ids"])
        self.assertIn(614, fmri_any["matching_experiment_ids"])

        text_all = self.db.find_experiments(atlas_tag="Insula", atlas_scope="text_search")
        self.assertEqual(text_all["experiment_count"], snap.INSULA_TEXT["experiments"])
        self.assertEqual(text_all["paper_count"], snap.INSULA_TEXT["papers"])

        # Reporting splits for Insula ncc_only
        ncc_rep = self.db.find_experiments(atlas_tag="Insula", atlas_scope="ncc_only", is_reporting="report")
        ncc_norep = self.db.find_experiments(atlas_tag="Insula", atlas_scope="ncc_only", is_reporting="no_report")
        self.assertEqual(ncc_rep["experiment_count"], snap.INSULA_NCC["report"])
        self.assertEqual(ncc_norep["experiment_count"], snap.INSULA_NCC["no_report"])

    def test_multi_experiment_paper_plos_biology_2005(self) -> None:
        doi = snap.EXAMPLE_PAPER["doi"]
        study = self.db.get_study_details(doi)
        self.assertIsNotNone(study)
        assert study is not None
        self.assertEqual(study["experiment_count"], 3)
        ids = [e["experiment_id"] for e in study["experiments"]]
        self.assertEqual(ids, [829, 830, 831])
        reportings = {e["experiment_id"]: e["is_reporting"] for e in study["experiments"]}
        self.assertEqual(reportings, {829: "no_report", 830: "no_report", 831: "report"})

    def test_theory_comparison_and_aliases(self) -> None:
        comp = self.db.compare_groups("theory_interpretation")
        by_code = {row["theory"]: row for row in comp["comparison"]}
        for t in snap.THEORIES:
            code = t["code"]
            self.assertEqual(by_code[code]["pro"]["experiments"], t["pro"])
            self.assertEqual(by_code[code]["challenges"]["experiments"], t["challenges"])

        # Theory aliases (GWT / Global Workspace / GNW) return identical counts
        a = self.db.find_experiments(theory_interpretation="GNW", interpretation_relation="pro")
        b = self.db.find_experiments(theory_interpretation="GWT", interpretation_relation="pro")
        c = self.db.find_experiments(theory_interpretation="Global Workspace", interpretation_relation="pro")
        self.assertEqual(a["experiment_count"], 244)
        self.assertEqual(a["matching_experiment_ids"], b["matching_experiment_ids"])
        self.assertEqual(a["matching_experiment_ids"], c["matching_experiment_ids"])

        # Breakdown filtered by interpretation_relation must not leak opposite-relation buckets
        pro_bd = self.db.summarize_breakdown("theory_interpretation", interpretation_relation="pro", limit=4)
        self.assertEqual(
            {b["value"]: b["experiment_count"] for b in pro_bd["buckets"]},
            {"GNW - pro": 244, "FOT - pro": 145, "IIT - pro": 129, "HOT - pro": 14},
        )
        ch_bd = self.db.summarize_breakdown("theory_interpretation", interpretation_relation="challenges", limit=4)
        self.assertEqual(
            {b["value"]: b["experiment_count"] for b in ch_bd["buckets"]},
            {"GNW - challenges": 57, "FOT - challenges": 24, "HOT - challenges": 11, "IIT - challenges": 10},
        )

    def test_techniques_breakdown_matches_ground_truth(self) -> None:
        tech_break = self.db.summarize_breakdown("technique")
        counts = {b["value"]: b["experiment_count"] for b in tech_break["buckets"]}
        display_to_vocab = {"ECG": "Electrocardiogram (ECG)"}
        for name, expected in snap.TECHNIQUES:
            vocab_name = display_to_vocab.get(name, name)
            self.assertEqual(counts[vocab_name], expected)

    def test_experiment_details_552(self) -> None:
        d = self.db.get_experiment_details(552)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertEqual(d["study"]["year"], 2016)
        self.assertEqual(d["is_reporting"], "no_report")
        self.assertIn("fMRI", d["techniques"])
        self.assertTrue(any("Insula" in ft["atlas_tags"] and ft["is_ncc"] for ft in d["finding_tags"]))

    def test_zero_match_query(self) -> None:
        res = self.db.find_experiments(technique="Ca2 Imaging", is_reporting="report", atlas_tag="Insula")
        self.assertEqual(res["experiment_count"], 0)
        self.assertEqual(res["paper_count"], 0)
        self.assertEqual(res["matching_experiment_ids"], [])

    def test_validation_rejects_invalid_vocabulary(self) -> None:
        with self.assertRaises(ValidationError):
            self.db.find_experiments(technique="fMRi_invalid")
        with self.assertRaises(ValidationError):
            self.db.find_experiments(atlas_tag="NotARegion")
        with self.assertRaises(ValidationError):
            self.db.find_experiments(is_reporting="maybe")
        with self.assertRaises(ValidationError):
            self.db.summarize_breakdown("not_a_field")

    def test_vocabulary_and_excluded_studies(self) -> None:
        v = self.db.list_vocabulary("atlas_tags", search="ins")
        self.assertIn("Insula", v["values"])
        ex = self.db.list_excluded_studies()
        self.assertGreaterEqual(ex["count"], 1)

    def test_new_contrast_departments(self) -> None:
        # 1. Theories Comparison (2D cross-tab)
        comp = self.db.compare_theories_by_parameter("is_reporting")
        by_th = {r["theory"]: r for r in comp["theories"]}
        self.assertEqual(by_th["IIT"]["total_experiments"], 129)
        iit_nr = [b for b in by_th["IIT"]["breakdown"] if b["category"] == "no_report"][0]
        self.assertEqual(iit_nr["experiment_count"], 104)
        self.assertAlmostEqual(iit_nr["percentage"], 80.6, places=1)

        # 2. Trends Over Time (annual + cumulative)
        tr = self.db.get_trends_over_time(series_by="theory_interpretation", cumulative=True)
        self.assertEqual(tr["year_range"], [2001, 2025])
        s_map = {s["name"]: s for s in tr["series"]}
        self.assertEqual(s_map["GNW"]["total_experiments"], 244)
        self.assertEqual(s_map["GNW"]["cumulative"][-1], 244)

        # 3. Theory-Driven Trends Over Time
        td = self.db.get_trends_over_time(series_by="theory_driven")
        self.assertEqual({s["name"] for s in td["series"]}, {"post-hoc", "driven", "mentioning"})

        # 4. Timings (ms)
        tm = self.db.get_timings(group_by="theory_interpretation", is_ncc=True)
        self.assertEqual(tm["unit"], "ms")
        tm_map = {g["group"]: g for g in tm["groups"]}
        self.assertEqual(tm_map["FOT"]["start_median"], 180.0)
        self.assertEqual(tm_map["GNW"]["start_median"], 250.0)

        # 5. Frequencies (Hz)
        fr = self.db.get_frequencies(group_by="finding_type")
        self.assertEqual(fr["unit"], "Hz")
        fr_map = {g["group"]: g for g in fr["groups"]}
        self.assertEqual(fr_map["Alpha"]["experiment_count"], 65)
        self.assertEqual(fr_map["Gamma"]["experiment_count"], 48)

        # 6. Percentages on summarize_breakdown & 2-ring Sunburst exact website parity
        rep_bd = self.db.summarize_breakdown("is_reporting", chart_style="pie")
        self.assertEqual(rep_bd["chart_style"], "pie")
        self.assertAlmostEqual(sum(b["percentage"] for b in rep_bd["buckets"]), 100.0, delta=0.3)

        sb = self.db.get_parameter_sunburst(
            "technique",
            website_both_mode=True,
            type_of_consciousness="content",
            is_reporting="no_report",
        )
        by_tech = {it["label"]: {c["theory_combo"]: c["experiments"] for c in it["children"]} for it in sb["items"]}
        self.assertEqual(by_tech["fMRI"]["GWT"], 16)
        self.assertEqual(by_tech["fMRI"]["FOT"], 8)
        self.assertEqual(by_tech["fMRI"]["IIT"], 4)
        self.assertEqual(by_tech["Intracranial EEG"]["GWT"], 6)


if __name__ == "__main__":
    unittest.main()
