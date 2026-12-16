# Master Agent Prompt: 3Blue1Brown-Style Video Explaining the ConTraSt Database Architecture & Logic

> **How to use this prompt:** Copy everything below the horizontal rule and give it to a coding/video-generation agent (with Python, Manim Community Edition, FFmpeg, and a TTS engine available). Everything is self-contained, grounded in the real [Mudrik-Lab/Contrast2](https://github.com/Mudrik-Lab/Contrast2) backend and live `contrastdb.tau.ac.il` data (snapshot: 518 experiments / 464 papers).

---

## ROLE & OBJECTIVE

You are an expert technical animator, science communicator, and Manim engineer. Your task is to **design, script, narrate, animate, verify, and render a complete 3Blue1Brown-style explainer video** (1080p, 60 fps, ~5.5–7 minutes, `.mp4` with synced voiceover and clean audio mastering) explaining the **architecture, data model, labeling logic, query pipeline, and blind spots of the ConTraSt consciousness research database** (`https://contrastdb.tau.ac.il/`).

The viewer is a researcher/developer building an AI research assistant on top of ConTraSt without private backend access. By the end of the video, they should have a **deep, intuitive, visual mental model** of:
1. How the Django + PostgreSQL relational schema is organized around `Study → Experiment`.
2. Every labeled property, controlled vocabulary, hierarchy, and free-text note field — and what the real data looks like across all 518 experiments.
3. How the polymorphic `FindingTag` + `AALAtlasTag` + `is_NCC` design works (and why naive queries get wrong answers).
4. How queries actually travel through the live website's 13 API endpoints, including the subtle `BothSupportingChoiceFilter` overlap logic.
5. Where the website's built-in query filters hit a wall (illustrated with a live **Insula × no-report** stress test), and how public endpoints expose everything needed to build a superior local query layer.

---

## VISUAL IDENTITY & 3BLUE1BROWN CRAFT STANDARDS

Follow Grant Sanderson's (3Blue1Brown) core visual grammar strictly:

### 1. Canvas & Color System (Semantic, Consistent Across All Scenes)
Never use harsh pure black (`#000000`) or bright white backgrounds. Use a dark mathematical slate canvas and assign **strict semantic meaning** to every color:
- **Canvas Background:** `#0F1419` (deep slate-navy)
- **Primary Text:** `#ECEFF4` (soft off-white); **Secondary / Muted Text:** `#8B949E`
- **Spine (`Study` / `Experiment` nodes & borders):** 3B1B Blue `#58C4DD`
- **Methods & Experimental Design (`Technique`, `Paradigm`, `Task`, `Stimulus`, `Sample`, `Measure`):** Teal `#29ABCA`
- **Theories & Interpretations (`GNW`, `IIT`, `FOT`, `HOT`, `pro`):** Lavender `#C77DFF` (with Mint `#50FA7B` for `pro` when contrasting stances)
- **Positive NCC / Highlighted Evidence (`FindingTag`, `is_NCC=True`, key insights):** Warm Gold `#F4D03F`
- **Null Findings / Challenges / Filter Traps (`is_NCC=False`, `challenges`, blind spots):** Soft Coral `#FC6255`
- **Free-Text Notes Halo (`*_notes`, `NCC_results_summary`):** Soft Amber-Gray `#D4A373` (translucent dashed borders or glowing rings)
- **Card / Table Fill:** `#1A222C` with subtle `#2D3A4B` strokes

### 2. Typography & Layout Hygiene
- **Headings & Concepts:** Clean sans-serif (`Inter`, `Helvetica Neue`, or `CMU Sans Serif`), crisp hierarchy.
- **Database Models, Columns, Endpoints, Enums:** Monospace (`JetBrains Mono`, `Fira Code`, or `Menlo`), rendered inside subtle pill badges (e.g., `is_reporting = "no_report"`).
- **Set Logic & Counts:** `MathTex` only where math genuinely clarifies (e.g., `is_reporting \in \{\text{no\_report}, \text{both}\}`, set cardinality `|S| = 21`, paper vs. experiment ratios).
- **Safe Margins & Zero Overlap:** Keep all elements inside `[-6.4, 6.4] × [-3.5, 3.5]` in Manim coordinates (`16:9` frame is `14.22 × 8.0`). Minimum readable font size at 1080p: `18pt` equivalent for labels, `24–32pt` for primary text, `40–48pt` for scene titles. Never let arrows cross through text labels.

### 3. Motion & Pacing Principles
- **Transform, don't cut:** Prefer `Transform`, `ReplacementTransform`, `TransformMatchingShapes`, `LaggedStart`, and smooth `MovingCameraScene` pans/zooms over abrupt fade-outs/fade-ins. When zooming into a child table (like `FindingTag`), smoothly zoom the camera in while dimming unrelated nodes to `0.15` opacity so the viewer never loses spatial orientation.
- **One idea per visual beat:** Introduce one visual object at a time, synchronized tightly to the spoken phrase that names it.
- **Persistent spatial anchor:** Keep a subtle top-left breadcrumb (e.g., `ConTraSt DB ▸ Schema ▸ FindingTag`) in muted gray so the viewer always knows where in the architecture they are.
- **Breathing room:** Leave `0.4–0.8s` pauses after major visual reveals or surprising numbers so insights land.

---

## GROUND-TRUTH DOMAIN DATA (DO NOT HALLUCINATE — USE THESE EXACT FACTS)

All facts below are verified against the open-source backend (`https://github.com/Mudrik-Lab/Contrast2`, GNU GPLv3) and live public data (`https://contrastdb.tau.ac.il/`, CC-BY-SA-4.0):

### Global Scale
- **Approved ConTraSt Studies (unique DOIs):** `464` (spanning **2001–2025**)
- **Approved ConTraSt Experiments:** `518`
- **Multi-experiment papers:** `48` papers contain 2–3 experiments (max `3`).
  - **Real concrete example to animate:** *Primary visual cortex activity along the apparent-motion trace...* (2005, `DOI: 10.1371/journal.pbio.0030265`) contains **3 experiments**:
    - `Exp 829`: `is_reporting = no_report`, `fMRI`, `FOT - pro`
    - `Exp 830`: `is_reporting = no_report`, `fMRI`, `FOT - pro`
    - `Exp 831`: `is_reporting = report`, `fMRI`, `FOT - pro`
  - *(Notice: the same single paper mixes `no_report` and `report` across its experiments — the cleanest possible proof of why coding lives on `Experiment`, not `Study`!)*

### Relational Architecture (Django + PostgreSQL)
- **`Study` (parent, 1:N to `Experiment`):** `DOI`, `Title`, `Year`, `Journal` (133 journals), `Authors` (2,927 M2M), `Countries_of_affiliation`, `Is_the_author_the_submitter` (9.1% filled), `approval_status` (approved vs. excluded). *(Postgres-only via `/api/studies/studies/`: `authors_key_words`, `funding`, `affiliations`, `corresponding_author_email`.)*
- **`Experiment` (core hub, 518 rows):**
  - **Core categorical fields (100% populated):**
    - `Type_of_experiment`: `Neuroscientific` (`513`), `Both` (`4`), `Behavioral` (`1`)
    - `is_reporting`: `report` (`283`), `no_report` (`223`), `both` (`12`)
    - `Type_of_consciousness`: `content` (`345`), `state` (`150`), `both` (`23`)
    - `Is_the_experiment_theory_driven`: `post-hoc` (`201`), `driven` (`183`), `mentioning` (`134`)
    - `Driven_by_theories` (84.9% filled): M2M to `Theory`
  - **Connected method/design tables:**
    - `Technique` (M2M, 100% filled, 14 controlled values): `EEG` (`231`), `fMRI` (`167`), `TMS` (`69`), `Intracranial EEG` (`46`), `MEG` (`42`), `PET` (`7`), `MRI` (`5`), `Computational Modelling` (`5`), `tDCS` (`4`), `Ca2 Imaging` (`3`), `tACS` (`3`), `Intracranial Stimulation` (`2`), `ECG` (`2`), `Behavioral` (`2`).
    - `Paradigm` (M2M, 99.4% filled): 2-level hierarchy — **55 parent families** → **364 sub-types** (`531` total rows).
    - `Sample` (1:N, 100% filled): 7 population types (`healthy_adults`, `Healthy_college_students`, `patients`, `non_human`, `children`, `computer`, `Young_patients_(children)`) + `total_size` + `size_included`.
    - `Task` (1:N, 100% filled): 29 task types (`Detection`, `Discrimination`, `No task`, etc.).
    - `Stimulus` (1:N, 100% filled): 5 modalities × 41 categories × 57 optional sub-categories.
    - `ConsciousnessMeasure` (1:N, 100% filled): 6 types (`Objective`, `Subjective`, etc.) × 6 phases (`Trial by trial`, `Post Experiment`, etc.).
    - `Measure` (1:N, 99.8% filled): 61 measure types (`ERP`, `Frequencies`, `BOLD`, etc.) + per-measure `notes`.
  - **Theories & Interpretations:**
    - 4 parent theory families:
      1. `Global Workspace` (`GNW` / `GWT`) — `244` pro / `57` challenges
      2. `First Order & Predictive Processing` (`FOT`, includes RPT) — `145` pro / `24` challenges
      3. `Integrated Information` (`IIT`) — `129` pro / `10` challenges
      4. `Higher Order` (`HOT`) — `14` pro / `11` challenges
    - Two-layer representation:
      - `Interpretation` (experiment × child `Theory` × `pro | challenges | neutral`)
      - `AggregatedInterpretation` (precomputed parent-theory rollups exported in CSV, 92.9% filled — supports multi-theory combos like `GWT - pro` (166), `FOT - pro` (95), `IIT - pro` (82), `GWT - challenges` (46), `FOT & GWT - pro` (38), `GWT & IIT - pro` (31); omits `neutral` and sub-theory granularity).
  - **Findings (`FindingTag`, 1:N, `2,258` tags across 518 experiments — polymorphic by `family`):**
    - Common fields on every tag: `family` (4), `type` (102 controlled types, each belonging to a family), `is_NCC` (`True`: **1,973** vs `False`: **285**), `technique`, `notes`.
    - Family breakdown & polymorphic slots:
      1. **`Spatial Areas`** (`1,198` tags) → unlocks `AAL_atlas_tags` (M2M to **78** anatomical regions, e.g. `Insula`; `576` tags have AAL tags; CSV exporter only prints `atlas_tags:` when `family == "Spatial Areas"` **and** `technique == "fMRI"`).
      2. **`Miscellaneous`** (`447` tags) → base fields + `notes`.
      3. **`Temporal`** (`364` tags) → unlocks `onset`, `offset` (ms).
      4. **`Frequency`** (`249` tags) → unlocks `onset`, `offset`, `band_lower_bound`, `band_higher_bound` (Hz), `analysis_type` (13 choices: `power`, `connectivity`, `phi`, `complexity`, etc.), `direction` (`positive` / `negative`).
  - **Free-text notes halo (fill rates across 518 experiments):**
    - `NCC_results_summary`: **100.0%**
    - `Consciousness_measures_notes`: **98.3%**
    - `Tasks_notes`: **96.3%**
    - `Stimuli_notes`: **93.1%**
    - `Sample_notes`: **30.1%**
    - `Paradigms_notes`: **6.0%**

### Live Website Query Architecture (`ExperimentsGraphsViewSet`, all public `AllowAny`)
- **4 Global Filters (`ExperimentFilter`) on every graph:** `is_reporting`, `type_of_consciousness`, `theory_driven`, `min_number_of_experiments`.
- **The `BothSupportingChoiceFilter` rule (`contrast_api/filters.py`):**
  - Filtering `is_reporting=no_report` actually runs `is_reporting IN ('no_report', 'both')` → `223 + 12 = 235` experiments.
  - Filtering `is_reporting=report` actually runs `is_reporting IN ('report', 'both')` → `283 + 12 = 295` experiments.
  - Same logic for `type_of_consciousness` (`content` + `both`, `state` + `both`).
  - Sum of `report` (295) + `no_report` (235) = `530`, double-counting the `12` `both` experiments!
- **13 Public Endpoints under `/api/studies/experiments_graphs/`:**
  - **12 fixed visualizations:** `theory_grand_overview_bar`, `theory_driven_distribution_pie`, `parameters_distribution_pie`, `parameters_distribution_bar`, `parameters_distribution_theories_comparison`, `trends_over_years` / `across_the_years`, `journals`, `nations_of_consciousness`, `timings`, `frequencies`, `brain_images`.
  - **1 multi-filter query builder:** `parameters_distribution_free_queries` (AND-combines multi-select filters across techniques, paradigms, paradigm families, stimuli, populations, measures, consciousness measures, finding tag families/types, tasks, experiment types, theory-driven, interpretations — grouped by one `breakdown`).
  - **Universal CSV export:** Any of the 13 endpoints accepts `?is_csv=true`, triggering `FullExperimentResource` to return flattened rows with 28 columns (`||` between items, `|` within items).
- **Two key public entry points for external builders (no auth required):**
  1. Controlled vocabulary / data dictionary: `GET /api/configuration/configuration/studies_form/`
  2. Full live 518-experiment export: `GET /api/studies/experiments_graphs/trends_over_years/?breakdown=reporting&is_csv=true`
  *(Plus live OpenAPI spec at `/api/schema/` and study metadata at `/api/studies/studies/`.)*

### The Insula Stress Test (Live Ground Truth)
Student question: *"Which experiments reported insula activity, and how many used a no-report paradigm?"*
- **Why the website fails:** `parameters_distribution_free_queries` can filter by `finding_tags_types` (where the tag type is `Frontal`), **not** by `AAL_atlas_tags` (`Insula`). `AAL_atlas_tags` only feeds the 3D `brain_images` visualization filtered by theory.
- **Three concentric truth sets in the live data:**
  1. **fMRI `AAL_atlas_tags = Insula` (all tags):** **25 experiments / 23 papers** (`14` report, `11` no_report).
  2. **fMRI `AAL_atlas_tags = Insula` with `is_NCC = True` only:** **21 experiments / 20 papers** (`12` report, `9` no_report).
     - Real `is_NCC=True` example: `Exp 552` (2016, `no_report`, fMRI) — `type: Frontal | family: Spatial Areas | is_NCC: True | atlas_tags: Insula`.
     - Real `is_NCC=False` example (excluded!): `Exp 614` (2018, `no_report`, fMRI) — `type: Frontal | family: Spatial Areas | is_NCC: False | atlas_tags: Insula` (4 such experiments!).
  3. **`insula` mentioned anywhere in `NCC_findings` (incl. non-fMRI/notes) or `NCC_results_summary`:** **52 experiments / 50 papers** (`21` report, `31` no_report) — more than double the structured fMRI count!

---

## DETAILED 7-ACT STORYBOARD & CHOREOGRAPHY (~6 MINUTES)

Build **7 modular Manim scenes** (one class per act, rendered cleanly and concatenated with seamless visual/audio transitions). Follow the exact conceptual arc below:

### Act 1 — The Unit of Truth: Studies vs. Experiments (`~40s`)
- **Hook:** Open on a subtle dark grid. Title card fades in cleanly: *"Inside the ConTraSt Database"* / subtitle: *"Architecture, Labeling Logic, and Query Mechanics"*.
- **Visual:** Spawn a cluster of `464` glowing blue dots (`Study` — unique DOIs, 2001–2025). Animate a live counter `Studies: 464`.
- **Key Twist:** Pull out the `48` multi-experiment papers in gold and smoothly split them into `2` or `3` child nodes while the counter morphs into `Experiments: 518`.
- **Concrete Zoom:** Zoom into one real paper card — *PLOS Biology (2005), DOI 10.1371/journal.pbio.0030265* — branching into 3 cards:
  - `Exp 829` (`no_report`)
  - `Exp 830` (`no_report`)
  - `Exp 831` (`report`)
- **Takeaway on screen:** *"One paper can contain conflicting paradigms. In ConTraSt, **Experiment** is the atomic unit of evidence."*

### Act 2 — The Relational Spine & The Free-Text Halo (`~65s`)
- **Visual:** Morph `Exp 829` into the central glowing `Experiment` hub node (`#58C4DD`). Keep `Study` tethered above with a `1:N` connector.
- **Radial Fan-Out (`LaggedStart`):** Smoothly extend edges outward to the 9 connected tables, color-coded by role:
  - Left arc (Methods, Teal `#29ABCA`): `Technique (14)`, `Paradigm (55 families → 364 sub-types)`, `Sample (7 types + N)`, `Task (29)`, `Stimulus (5×41×57)`, `ConsciousnessMeasure (6×6)`, `Measure (61)`.
  - Right-top (Theory, Lavender `#C77DFF`): `Interpretation` → `AggregatedInterpretation`.
  - Right-bottom (Evidence, Gold `#F4D03F`): `FindingTag (2,258)` → `AALAtlasTag (78)`.
- **The Hidden Layer Reveal:** Draw a luminous dashed amber ring around `Experiment` — the **Free-Text Notes Halo** — animating tiny horizontal fill-rate bars:
  - `NCC_results_summary`: `100%`
  - `Consciousness_measures_notes`: `98.3%`
  - `Tasks_notes`: `96.3%`
  - `Stimuli_notes`: `93.1%`
  - `Sample_notes`: `30.1%` | `Paradigms_notes`: `6.0%`
- **Narration insight:** Structured tags give exact counts; the nearly 100%-populated notes carry the scientific nuance.

### Act 3 — Core Labels & Theory Logic (`~65s`)
- **Visual:** Zoom smoothly onto the `Experiment` hub, expanding it into 4 stacked proportional bar/dot strips (all summing cleanly to `518`):
  1. `is_reporting`: `report` (`283`) | `no_report` (`223`) | `both` (`12`)
  2. `Type_of_consciousness`: `content` (`345`) | `state` (`150`) | `both` (`23`)
  3. `theory_driven`: `post-hoc` (`201`) | `driven` (`183`) | `mentioning` (`134`) — **highlight** `post-hoc` vs `driven` with a gentle `Circumscribe` (echoing Yaron et al., 2022: a priori test vs post hoc framing!).
  4. `Type_of_experiment`: `Neuroscientific` (`513`), `Both` (`4`), `Behavioral` (`1`).
- **Transition to Theories:** Pan right to the 4 theory columns (`GNW`, `FOT`, `IIT`, `HOT`), animating twin diverging bars (`pro` in Mint/Lavender vs `challenges` in Coral):
  - `GNW`: `244` pro / `57` challenges
  - `FOT` *(incl. RPT)*: `145` pro / `24` challenges
  - `IIT`: `129` pro / `10` challenges
  - `HOT`: `14` pro / `11` challenges
- **Subtle Compression Animation:** Show `Interpretation` rows (`pro | challenges | neutral` on child theories) compressing into `AggregatedInterpretation` pills (`FOT & GWT - pro: 38`, `GWT & IIT - pro: 31`), while a tiny ghosted `neutral` pill fades out — clearly marking what the CSV rollup simplifies.

### Act 4 — The Polymorphic Engine: `FindingTag` (`~75s`)
- **Visual:** Pan down-right into `FindingTag`. Spawn a swarm of tiny glowing particles representing all `2,258` finding tags, then sort them smoothly into 4 columns by `family`:
  - `Spatial Areas` (`1,198`)
  - `Miscellaneous` (`447`)
  - `Temporal` (`364`)
  - `Frequency` (`249`)
- **Polymorphic Slot Machine:** Animate a single `FindingTag` record card morphing between families, showing its shared header (`family`, `type (102)`, `is_NCC`, `technique`, `notes`) staying fixed while the bottom schema drawer slides open with family-specific fields:
  - `Spatial Areas (fMRI)` → `AAL_atlas_tags` (78 regions — highlight `Insula`)
  - `Temporal` → `onset (ms)`, `offset (ms)`
  - `Frequency` → `band_lower–higher (Hz)`, `onset/offset`, `analysis_type (13)`, `direction (+/-)`
- **The `is_NCC` Flip (Crucial Beat):** Highlight the 2,258 tags again and split them by `is_NCC`:
  - `1,973` turn Warm Gold (`is_NCC = True`)
  - `285` turn Soft Coral (`is_NCC = False`)
- **Narration insight:** A brain region or ERP appearing in `FindingTag` might be coded as **explicitly NOT an NCC**. Counting rows without checking `is_NCC` silently corrupts your answer.

### Act 5 — How Website Queries Actually Flow (`~75s`)
- **Visual:** Build a clean left-to-right dataflow pipeline:
  `HTTP Request` → `ExperimentsGraphsViewSet` → `ExperimentFilter` → `GraphProcessor (1 of 13)` → fork into `JSON Chart` vs `?is_csv=true (FullExperimentResource)`
- **The `BothSupportingChoiceFilter` Trap (Signature 3B1B Visual Moment):**
  - Show 3 contiguous blocks of experiments: `report` (`283`), `both` (`12`, glowing center), `no_report` (`223`).
  - Animate a glowing bracket selecting `is_reporting = report` → the bracket **stretches** over `both` (`283 + 12 = 295`) with `MathTex`: `is\_reporting \in \{\text{report}, \text{both}\}`.
  - Animate a second bracket from the right selecting `is_reporting = no_report` → it **also stretches** over `both` (`223 + 12 = 235`).
  - Show `295 + 235 = 530 \neq 518`, highlighting the 12 overlapping `both` experiments pulsing in the middle!
- **The 13 Endpoints Map:** Briefly show a compact 2-group card grid: **12 fixed graph views** (overview, pie/bar breakdowns, trends, timings, frequencies, brain_images) + **1 flexible `parameters_distribution_free_queries`** multi-filter builder, with a glowing `?is_csv=true` exit chute at the bottom.

### Act 6 — The Insula Stress Test: Where Website Queries Break (`~75s`)
- **Visual:** Display the student's question at the top:
  *"Which experiments reported insula activity, and how many used a no-report paradigm?"*
- **The Filter Wall:** Animate the query traveling into `parameters_distribution_free_queries`. Its checklist of filter slots lights up (`techniques`, `paradigms`, `finding_tags_types`...), and a Coral `X` flashes on **`AAL_atlas_tags`**: *"Not filterable here!"* Show a real card (`Exp 552`) proving `type` is just `Frontal`, while `Insula` hides inside `atlas_tags` (and only exports for `fMRI`!).
- **Three Concentric Circles (Set Visualization — Peak 3B1B Clarity):**
  Smoothly draw three nested/expanding circles on the live numbers:
  1. **Inner Core (Gold, `21` exps / `20` papers):** fMRI `AAL_atlas_tags = Insula` **AND** `is_NCC = True` (`12` report, `9` no_report). Show snippet of `Exp 552` (`is_NCC=True`).
  2. **Middle Ring (Coral edge, `+4` → `25` exps / `23` papers):** Adding `is_NCC = False` tags (`14` report, `11` no_report). Show snippet of `Exp 614` (`is_NCC=False`, anterior Insula).
  3. **Outer Ring (Amber-Gray dashed, `+27` → `52` exps / `50` papers):** Mentioning `insula` anywhere in `NCC_findings` (non-fMRI like iEEG/MEG/PET, or notes) or `NCC_results_summary` (`21` report, `31` no_report).
- **Side-by-side Summary:** `21` vs `25` vs `52` — and distinct **papers** (`20`, `23`, `50`) beside **experiments**. Explain why a real research assistant must disclose *which* boundary it queried.

### Act 7 — The Public Backdoor (Sanctioned Open-Access Blueprint) (`~35s`)
- **Visual:** Zoom back out to the full ConTraSt system diagram. Fade out private Postgres credentials with a clean lock icon, then illuminate two bright public `AllowAny` gateways:
  1. `/api/configuration/configuration/studies_form/` → **Live Controlled Vocabulary** (55 paradigm families, 78 AAL tags, 102 finding types, 14 techniques...)
  2. `/api/studies/experiments_graphs/trends_over_years/?breakdown=reporting&is_csv=true` → **Full 518-Row Live Export (28 columns)**
- **Final Morph:** Watch those two streams flow into a clean local **Normalized SQLite / Python Query Layer** stamped with a snapshot date, outputting reproducible `{paper_count, experiment_count, matching_ids, exact_filters}` — seamlessly bridging into the ConTraSt Research Assistant.
- **Outro:** Clean fade to subtle credits citing `ConTraSt (contrastdb.tau.ac.il)` · `Yaron et al., 2022 (Nature Human Behaviour)` · `Data: CC-BY-SA-4.0` · `Code: Mudrik-Lab/Contrast2 (GPLv3)`.

---

## TECHNICAL EXECUTION & ENGINEERING PIPELINE

Follow this exact engineering workflow to ensure broadcast-quality output with zero audio/visual drift:

### 1. Project Structure
Organize all files cleanly in a dedicated directory (e.g., `video_explainer/`):
```text
video_explainer/
├── theme.py                 # Color constants, typography helpers, card/pill/arrow builders, breadcrumb helper
├── data_snapshot.py         # All verified counts & example records (centralized single source of truth)
├── narration/
│   ├── script.json          # Beat-by-beat narration text with scene_id and beat_id
│   ├── generate_audio.py    # TTS synthesis + silence trimming + ffprobe exact duration manifest (durations.json)
│   └── audio/               # Generated per-beat .wav/.mp3 files + durations.json
├── scenes/
│   ├── act1_unit_of_truth.py
│   ├── act2_relational_spine.py
│   ├── act3_labels_and_theories.py
│   ├── act4_finding_tag_engine.py
│   ├── act5_query_pipeline.py
│   ├── act6_insula_stress_test.py
│   └── act7_open_access_blueprint.py
├── build_video.py           # End-to-end orchestrator: TTS -> Manim render -> audio mux -> concat -> loudness norm
└── output/
    ├── keyframes/           # Representative PNG frames for automated visual QA
    └── contrast_db_explainer_1080p60.mp4
```

### 2. Audio-First Synchronization (Mandatory)
**Never guess narration timings.**
1. Write the complete, natural, conversational 3Blue1Brown-style voiceover script in `narration/script.json`, broken into numbered **beats** (each 1–3 sentences, ~5–15 seconds). Avoid robotic bullet-list reading; write curious, clear, story-driven prose ("Now, here is the subtle part...", "Watch what happens when you click no-report...").
2. Synthesize each beat using a high-quality neural TTS voice (prefer `edge-tts` with a warm, clear voice like `en-US-AndrewNeural` or `en-US-BrianNeural`, or OpenAI/Kokoro/ElevenLabs TTS if an API key/local model is installed).
3. Measure each audio clip's exact duration via `ffprobe` and write `narration/audio/durations.json`.
4. Inside each Manim scene, load `durations.json` and call `self.add_sound(clip_path)` at the start of each beat, pacing animations so `sum(run_times) + wait_time == beat_duration + inter_beat_pause` (typically `0.4s` pause between beats, `0.9s` between acts).

### 3. Rendering & Mastering
- **Draft iteration:** Render at `-ql` (`480p15`) while building choreography and verifying timing.
- **Visual QA Gate (Mandatory before final 1080p render):**
  - Export 3–5 representative PNG frames per act (including peak-density moments like the Act 2 radial ER graph, Act 4 polymorphic card, Act 5 Venn overlap, and Act 6 concentric Insula circles).
  - **Visually inspect every keyframe image** (open/read the PNGs) and fix ANY:
    - overlapping text or arrows crossing labels,
    - text clipped past frame edges,
    - unreadable tiny fonts,
    - misaligned bars/numbers,
    - stale objects left behind from earlier beats.
- **Final render:** Render all 7 acts at `-qh --fps 60` (`1920×1080`, `60 fps`), concatenate cleanly with FFmpeg (`-c:v libx264 -crf 18 -pix_fmt yuv420p`), normalize voice loudness to `-16 LUFS` (`loudnorm`), and optionally layer a very subtle, non-distracting ambient synth pad ducked at `-26 dB` below narration.

### 4. Final Verification Checklist
Before declaring done, verify and report:
- [ ] Final MP4 exists, plays cleanly (`ffprobe` confirms `1920x1080`, `60 fps`, H.264 + AAC stereo, ~5.5–7 min).
- [ ] Zero audio/visual desync across all 7 acts (every beat audio duration matches its Manim scene duration).
- [ ] Every number on screen matches the Ground-Truth Domain Data section (`464` studies, `518` experiments, `2,258` finding tags, `1,973`/`285` `is_NCC`, `283`/`223`/`12` reporting, `295 + 235 = 530`, `21`/`25`/`52` Insula).
- [ ] Every act's peak-density keyframes were visually inspected with zero overlap/clipping issues.
- [ ] Deliver the final video path and a concise summary of any assumptions or tradeoffs made.
