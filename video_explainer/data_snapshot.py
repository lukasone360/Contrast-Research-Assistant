"""Verified ConTraSt counts. Scenes read numbers from here and nowhere else.

Sources: Mudrik-Lab/Contrast2 (GPLv3) and the public contrastdb.tau.ac.il
snapshot of 518 approved experiments / 464 approved studies.
"""

N_STUDIES = 464
N_EXPERIMENTS = 518
N_MULTI_PAPERS = 48
YEAR_MIN = 2001
YEAR_MAX = 2025
N_JOURNALS = 133
N_AUTHORS = 2927

REPORTING = {"report": 283, "no_report": 223, "both": 12}
REPORT_WITH_BOTH = REPORTING["report"] + REPORTING["both"]  # 295
NO_REPORT_WITH_BOTH = REPORTING["no_report"] + REPORTING["both"]  # 235
DOUBLE_COUNTED_TOTAL = REPORT_WITH_BOTH + NO_REPORT_WITH_BOTH  # 530

CONSCIOUSNESS = {"content": 345, "state": 150, "both": 23}
THEORY_DRIVEN = {"post-hoc": 201, "driven": 183, "mentioning": 134}
EXPERIMENT_TYPE = {"Neuroscientific": 513, "Both": 4, "Behavioral": 1}
DRIVEN_BY_THEORIES_PCT = 84.9

N_TECHNIQUE_VALUES = 14
TECHNIQUES = (
    ("EEG", 231),
    ("fMRI", 167),
    ("TMS", 69),
    ("Intracranial EEG", 46),
    ("MEG", 42),
    ("PET", 7),
    ("MRI", 5),
    ("Computational Modelling", 5),
    ("tDCS", 4),
    ("Ca2 Imaging", 3),
    ("tACS", 3),
    ("Intracranial Stimulation", 2),
    ("ECG", 2),
    ("Behavioral", 2),
)

N_PARADIGM_FAMILIES = 55
N_PARADIGM_SUBTYPES = 364
# The source lists 531 paradigm rows. That figure is not 55 + 364, so it is
# kept here and not presented on screen as a sum.
N_PARADIGM_ROWS = 531
PARADIGM_FILL_PCT = 99.4

N_SAMPLE_TYPES = 7
N_TASK_TYPES = 29
N_STIMULUS_MODALITIES = 5
N_STIMULUS_CATEGORIES = 41
N_STIMULUS_SUBCATEGORIES = 57
N_CONSCIOUSNESS_MEASURE_TYPES = 6
N_CONSCIOUSNESS_MEASURE_PHASES = 6
N_MEASURE_TYPES = 61
MEASURE_FILL_PCT = 99.8

N_FINDING_TAGS = 2258
N_FINDING_TYPES = 102
IS_NCC_TRUE = 1973
IS_NCC_FALSE = 285
FAMILIES = (
    ("Spatial Areas", 1198),
    ("Miscellaneous", 447),
    ("Temporal", 364),
    ("Frequency", 249),
)
N_AAL_REGIONS = 78
N_AAL_TAGGED = 576
N_ANALYSIS_TYPES = 13

NOTES = (
    ("NCC_results_summary", 100.0),
    ("Consciousness_measures_notes", 98.3),
    ("Tasks_notes", 96.3),
    ("Stimuli_notes", 93.1),
    ("Sample_notes", 30.1),
    ("Paradigms_notes", 6.0),
)

THEORIES = (
    {"code": "GNW", "name": "Global Workspace", "pro": 244, "challenges": 57},
    {"code": "FOT", "name": "First-order & PP", "pro": 145, "challenges": 24},
    {"code": "IIT", "name": "Integrated Information", "pro": 129, "challenges": 10},
    {"code": "HOT", "name": "Higher-order", "pro": 14, "challenges": 11},
)

AGG_EXAMPLES = (
    ("FOT & GWT · pro", 38),
    ("GWT & IIT · pro", 31),
)
AGG_TOP = (
    ("GWT · pro", 166),
    ("FOT · pro", 95),
    ("IIT · pro", 82),
    ("GWT · challenges", 46),
)

EXAMPLE_PAPER = {
    "title": "Primary visual cortex activity along the apparent-motion trace",
    "year": 2005,
    "journal": "PLOS Biology",
    "doi": "10.1371/journal.pbio.0030265",
    "experiments": (
        {"id": 829, "is_reporting": "no_report", "technique": "fMRI", "theory": "FOT · pro"},
        {"id": 830, "is_reporting": "no_report", "technique": "fMRI", "theory": "FOT · pro"},
        {"id": 831, "is_reporting": "report", "technique": "fMRI", "theory": "FOT · pro"},
    ),
}

EX_552 = {
    "id": 552,
    "year": 2016,
    "is_reporting": "no_report",
    "technique": "fMRI",
    "type": "Frontal",
    "family": "Spatial Areas",
    "is_ncc": True,
    "atlas": "Insula",
}
EX_614 = {
    "id": 614,
    "year": 2018,
    "is_reporting": "no_report",
    "technique": "fMRI",
    "type": "Frontal",
    "family": "Spatial Areas",
    "is_ncc": False,
    "atlas": "Insula",
}

INSULA_NCC = {"experiments": 21, "papers": 20, "report": 12, "no_report": 9}
INSULA_FMRI = {"experiments": 25, "papers": 23, "report": 14, "no_report": 11}
INSULA_TEXT = {"experiments": 52, "papers": 50, "report": 21, "no_report": 31}

N_CSV_COLUMNS = 28
N_ENDPOINTS = 13
N_FIXED_VIEWS = 12
GLOBAL_FILTERS = (
    "is_reporting",
    "type_of_consciousness",
    "theory_driven",
    "min_number_of_experiments",
)
FIXED_VIEWS = (
    "theory overview",
    "driven pie",
    "parameter pie",
    "parameter bar",
    "theory comparison",
    "trends",
    "across years",
    "journals",
    "nations",
    "timings",
    "frequencies",
    "brain images",
)
FREE_QUERY = "parameters_distribution_free_queries"
VOCAB_PATH = "/api/configuration/configuration/studies_form/"
CSV_PATH = "/api/studies/experiments_graphs/trends_over_years/?breakdown=reporting&is_csv=true"

FILTER_SLOTS = (
    ("techniques", True),
    ("paradigms", True),
    ("stimuli", True),
    ("populations", True),
    ("measures", True),
    ("finding_tags_types", True),
    ("tasks", True),
    ("AAL_atlas_tags", False),
)


def _check() -> None:
    assert REPORTING["report"] + REPORTING["no_report"] + REPORTING["both"] == N_EXPERIMENTS
    assert CONSCIOUSNESS["content"] + CONSCIOUSNESS["state"] + CONSCIOUSNESS["both"] == N_EXPERIMENTS
    assert sum(THEORY_DRIVEN.values()) == N_EXPERIMENTS
    assert sum(EXPERIMENT_TYPE.values()) == N_EXPERIMENTS
    assert sum(count for _, count in FAMILIES) == N_FINDING_TAGS
    assert IS_NCC_TRUE + IS_NCC_FALSE == N_FINDING_TAGS
    assert len(TECHNIQUES) == N_TECHNIQUE_VALUES
    assert REPORT_WITH_BOTH == 295
    assert NO_REPORT_WITH_BOTH == 235
    assert DOUBLE_COUNTED_TOTAL == 530
    assert DOUBLE_COUNTED_TOTAL != N_EXPERIMENTS
    assert INSULA_NCC["experiments"] + 4 == INSULA_FMRI["experiments"]
    assert INSULA_FMRI["experiments"] + 27 == INSULA_TEXT["experiments"]
    assert INSULA_NCC["report"] + INSULA_NCC["no_report"] == INSULA_NCC["experiments"]
    assert INSULA_FMRI["report"] + INSULA_FMRI["no_report"] == INSULA_FMRI["experiments"]
    assert INSULA_TEXT["report"] + INSULA_TEXT["no_report"] == INSULA_TEXT["experiments"]
    assert len(FIXED_VIEWS) == N_FIXED_VIEWS
    assert N_FIXED_VIEWS + 1 == N_ENDPOINTS
    assert len(EXAMPLE_PAPER["experiments"]) == 3
    assert {row["is_reporting"] for row in EXAMPLE_PAPER["experiments"]} == {"no_report", "report"}


_check()
