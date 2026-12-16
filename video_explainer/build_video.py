"""Render the seven acts and master the final 1080p60 film."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_BIN = Path.home() / ".local/micromamba/envs/contrast-video/bin"
PYTHON = ENV_BIN / "python"
FFMPEG = ENV_BIN / "ffmpeg"
FFPROBE = ENV_BIN / "ffprobe"
OUTPUT = ROOT / "output"
SCENES = (
    {
        "file": "scenes/act1_unit_of_truth.py",
        "class": "Act1UnitOfTruth",
        "beats": ["act1_b1", "act1_b2", "act1_b3", "act1_b4", "act1_b5"],
    },
    {
        "file": "scenes/act2_relational_spine.py",
        "class": "Act2RelationalSpine",
        "beats": ["act2_b1", "act2_b2", "act2_b3", "act2_b4", "act2_b5", "act2_b6"],
    },
    {
        "file": "scenes/act3_labels_and_theories.py",
        "class": "Act3LabelsAndTheories",
        "beats": ["act3_b1", "act3_b2", "act3_b3", "act3_b4", "act3_b5", "act3_b6", "act3_b7"],
    },
    {
        "file": "scenes/act4_finding_tag_engine.py",
        "class": "Act4FindingTagEngine",
        "beats": ["act4_b1", "act4_b2", "act4_b3", "act4_b4", "act4_b5", "act4_b6"],
    },
    {
        "file": "scenes/act5_query_pipeline.py",
        "class": "Act5QueryPipeline",
        "beats": ["act5_b1", "act5_b2", "act5_b3", "act5_b4", "act5_b5", "act5_b6", "act5_b7"],
    },
    {
        "file": "scenes/act6_insula_stress_test.py",
        "class": "Act6InsulaStressTest",
        "beats": ["act6_b1", "act6_b2", "act6_b3", "act6_b4", "act6_b5", "act6_b6", "act6_b7"],
    },
    {
        "file": "scenes/act7_open_access_blueprint.py",
        "class": "Act7OpenAccessBlueprint",
        "beats": ["act7_b1", "act7_b2", "act7_b3", "act7_b4"],
    },
)
QUALITY_DIR = {"l": "480p15", "m": "720p30", "h": "1080p60"}


def tool(path: Path, fallback: str) -> str:
    return str(path if path.exists() else fallback)


def run(cmd: list[str], env: dict | None = None) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def env_with_tools() -> dict:
    env = os.environ.copy()
    bin_dir = str(ENV_BIN)
    env["PATH"] = f"{bin_dir}:/Library/TeX/texbin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MPLCONFIGDIR", "/tmp/contrast-mpl")
    return env


def generate_audio(force: bool) -> dict:
    cmd = [tool(PYTHON, sys.executable), str(ROOT / "narration" / "generate_audio.py")]
    if force:
        cmd.append("--force")
    run(cmd, env_with_tools())
    return json.loads((ROOT / "narration" / "audio" / "durations.json").read_text())


def expected_seconds(spec: dict, manifest: dict) -> float:
    by_id = {item["id"]: item for item in manifest["beats"]}
    return sum(by_id[beat]["duration"] + by_id[beat]["pause_after"] for beat in spec["beats"])


def render_scene(spec: dict, quality: str, env: dict) -> Path:
    flag = {"l": "-ql", "m": "-qm", "h": "-qh"}[quality]
    cmd = [
        tool(PYTHON, sys.executable),
        "-m",
        "manim",
        flag,
        "--media_dir",
        str(ROOT / "media"),
        "--progress_bar",
        "display",
        str(ROOT / spec["file"]),
        spec["class"],
    ]
    if quality == "h":
        cmd[4:4] = ["--fps", "60"]
    log_dir = OUTPUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{spec['class']}_{quality}.log"
    print(" ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-4000:]
        raise RuntimeError(f"{spec['class']} failed. See {log_path}\n{tail}")
    matches = [
        path
        for path in (ROOT / "media" / "videos").rglob(f"{spec['class']}.mp4")
        if path.parent.name == QUALITY_DIR[quality]
    ]
    if not matches:
        raise FileNotFoundError(f"no render for {spec['class']} at {quality}")
    dest_dir = OUTPUT / "scenes"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{spec['class']}_{quality}.mp4"
    shutil.copy2(matches[0], dest)
    return dest


def probe(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            tool(FFPROBE, "ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_name,width,height,avg_frame_rate,channels,codec_type",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return json.loads(raw)


def duration_of(path: Path) -> float:
    return float(probe(path)["format"]["duration"])


def concat_and_master(parts: list[Path]) -> Path:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    listing = OUTPUT / "concat.txt"
    listing.write_text("".join(f"file '{path.resolve()}'\n" for path in parts))
    ffmpeg = tool(FFMPEG, "ffmpeg")
    pre = OUTPUT / "concat_pre_loudnorm.mp4"
    run(
        [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "60",
            "-fps_mode",
            "cfr",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(pre),
        ]
    )
    measure = subprocess.run(
        [
            ffmpeg,
            "-i",
            str(pre),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    final = OUTPUT / "contrast_db_explainer_1080p60.mp4"
    stderr = measure.stderr
    start = stderr.rfind("{")
    end = stderr.rfind("}")
    if start == -1 or end == -1:
        print("loudnorm measurement failed; keeping the unnormalized master", flush=True)
        shutil.copy2(pre, final)
        return final
    stats = json.loads(stderr[start : end + 1])
    audio_filter = (
        "loudnorm=I=-16:TP=-1.5:LRA=11:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true:print_format=summary"
    )
    run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(pre),
            "-af",
            audio_filter,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(final),
        ]
    )
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", choices=("l", "m", "h"), default="l")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--force-audio", action="store_true")
    parser.add_argument("--master-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    import data_snapshot  # noqa: F401  (asserts ground-truth arithmetic)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "keyframes").mkdir(parents=True, exist_ok=True)
    audit = OUTPUT / "layout_audit.txt"
    if not args.master_only:
        audit.write_text("")
    manifest = generate_audio(force=args.force_audio) if not args.skip_audio else json.loads(
        (ROOT / "narration" / "audio" / "durations.json").read_text()
    )
    print(
        f"planned video {manifest['estimated_video_seconds']:.1f}s "
        f"({manifest['estimated_video_seconds'] / 60:.2f} min)",
        flush=True,
    )
    quality = "h" if args.final else args.quality
    selected = [spec for spec in SCENES if not args.only or spec["class"] in args.only]
    rendered = []
    if not args.master_only:
        env = env_with_tools()
        for spec in selected:
            path = render_scene(spec, quality, env)
            actual = duration_of(path)
            target = expected_seconds(spec, manifest)
            delta = actual - target
            print(f"{spec['class']} {actual:.2f}s expected {target:.2f}s delta {delta:+.2f}s", flush=True)
            if abs(delta) > 0.8:
                print(f"WARNING timing drift in {spec['class']}", flush=True)
            rendered.append(path)
    else:
        rendered = [OUTPUT / "scenes" / f"{spec['class']}_h.mp4" for spec in SCENES]
    if args.final or args.master_only:
        final = concat_and_master(rendered)
        info = probe(final)
        print(json.dumps(info, indent=2))
        print(f"FINAL {final}", flush=True)


if __name__ == "__main__":
    main()
