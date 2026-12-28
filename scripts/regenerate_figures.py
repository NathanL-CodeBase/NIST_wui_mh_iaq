"""
Regenerate the instrument-paper (ES&T Air, v6) figures and tables.

Purpose:
    Runs the figure scripts in dependency order, each in its own process with
    the current Python, and prints a pass/fail summary. Machine-specific paths
    come from data_config.json in the repo root; nothing here is
    machine-specific. Output files carry today's ISO date, so a run on a new
    day writes new files. Without --overwrite, a script that finds today's
    files already present stops with FileExistsError and the batch moves on.

    Order matters:
      1. aerotrak_coincidence writes the per-burn coincidence CSV that the
         SMPS crosscheck, the coincidence fit, the MODULAIR scripts,
         spatial_variation_analysis and bracketing read.
      2. modulair_5sec_peak_window writes the saturation and QA/QC tables
         that bracketing reads.
      3. spatial_variation_analysis writes the workbook that
         spatial_variation_analysis_plot reads.

Usage (from any folder, with the project environment active):
    conda activate wui
    python scripts/regenerate_figures.py              # all steps
    python scripts/regenerate_figures.py --overwrite  # replace today's files
    python scripts/regenerate_figures.py --only bracketing toc_visual_abstract
    python scripts/regenerate_figures.py --list       # show the steps

Author: Nathan Lima
Created: 2026-12-27
Update log:
    2026-12-27: Replaces regenerate_figures.ps1 (same steps and checks). Runs
        the same way on Windows and Linux, needs no execution-policy change,
        and writes a log to the system temp folder.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# (name, script, accepts --overwrite, what it makes)
STEPS = [
    ("aerotrak_coincidence", "src/aerotrak_coincidence.py", True,
     "3.2.2 AeroTrak coincidence (per-burn CSV, overlay)"),
    ("smps_reversal_crosscheck", "src/smps_reversal_crosscheck.py", False,
     "3.2.2 SMPS crosscheck grid"),
    ("aerotrak_smps_coincidence_fit", "src/aerotrak_smps_coincidence_fit.py", True,
     "3.2.2 Figure 3 panels and SI per-record figure"),
    ("modulair_5sec_peak_window", "src/modulair_5sec_peak_window.py", True,
     "3.2.3 MODULAIR saturation and QA/QC"),
    ("modulair_5sec_post_peak", "src/modulair_5sec_post_peak.py", True,
     "3.2.3 MODULAIR post-peak"),
    ("bracketing", "src/bracketing.py", True,
     "3.2.4 DustTrak upper bound"),
    ("peak_concentration_script", "src/peak_concentration_script.py", True,
     "Figure 2 Burn 9 PM2.5 comparison"),
    ("spatial_variation_analysis", "src/spatial_variation_analysis.py", False,
     "3.3 spatial variation workbook"),
    ("spatial_variation_analysis_plot", "src/spatial_variation_analysis_plot.py", True,
     "3.3 arrival lag and R_sub"),
    ("decay_window_sensitivity", "src/decay_window_sensitivity.py", True,
     "SI decay-window sensitivity"),
    ("smps_heatmap", "src/smps_heatmap.py", False,
     "SI SMPS heatmaps, Burn 10"),
    ("smps_size_distribution_comparison", "src/smps_size_distribution_comparison.py", False,
     "SI SMPS size distributions"),
    ("toc_visual_abstract", "src/toc_visual_abstract.py", True,
     "Visual abstract (TOC graphic)"),
]

# Keys the scripts above read from data_config.json
NEED_COMMON = [
    "burn_log", "burn_calcs", "output_figures", "peak_concentrations",
    "spatial_variation", "coincidence_analysis", "coincidence_figures",
    "quantaq_analysis", "quantaq_figures", "bracketing_analysis",
    "bracketing_figures", "kcl_cadr_smps",
]
NEED_INSTRUMENTS = [
    "aerotrak_bedroom", "aerotrak_kitchen", "dusttrak", "miniams",
    "purpleair", "quantaq_bedroom", "quantaq_kitchen", "smps",
]


def project_env_name() -> str | None:
    """Return the 'name:' field of environment.yaml, or None if absent."""
    path = REPO / "environment.yaml"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("name:"):
            return line.split(":", 1)[1].strip()
    return None


def check_environment() -> None:
    """Refuse to run in conda 'base'; warn if not in the project environment."""
    active = os.environ.get("CONDA_DEFAULT_ENV")
    wanted = project_env_name()
    if active == "base":
        sys.exit(f"Conda 'base' is active. Run 'conda activate {wanted or 'wui'}' first.")
    if wanted and active != wanted:
        print(f"[warn] Active conda environment is {active!r}; environment.yaml names {wanted!r}.")


def check_config() -> None:
    """Stop before any long run if data_config.json is missing a key the scripts read."""
    path = REPO / "data_config.json"
    if not path.exists():
        sys.exit(f"{path} not found. Copy data_config.template.json and set the paths for this machine.")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in NEED_COMMON if k not in cfg.get("common_folders", {})]
    missing += [k for k in NEED_INSTRUMENTS if k not in cfg.get("instruments", {})]
    if missing:
        sys.exit("data_config.json is missing: " + ", ".join(missing)
                 + ". Copy them from data_config.template.json.")
    print("data_config.json has every key the figure scripts read.")


def run_step(script: str, args: list[str], env: dict, log) -> int:
    """Run one script, echoing its output to the console and the log; return the exit code."""
    cmd = [sys.executable, script, *args]
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    return proc.wait()


def main() -> None:
    """Run the selected steps and print a summary."""
    names = [s[0] for s in STEPS]
    parser = argparse.ArgumentParser(description="Regenerate the instrument-paper figures.")
    parser.add_argument("--overwrite", action="store_true",
                        help="pass --overwrite to every script that accepts it")
    parser.add_argument("--only", nargs="+", choices=names, metavar="STEP",
                        help="run only these steps (in the standard order)")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args()

    if args.list:
        for name, script, flag, note in STEPS:
            print(f"{name:36s} {'--overwrite' if flag else '           '}  {note}")
        return

    # Python prints units such as µg/m³ and cm⁻³; force UTF-8 so a cp1252
    # console does not raise UnicodeEncodeError. Agg keeps any plt.show()
    # from opening windows; unbuffered output keeps the console current.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")

    print(f"Machine: {platform.node()}")
    print(f"Repo:    {REPO}")
    print(f"Python:  {sys.executable}")
    check_environment()
    check_config()

    selected = [s for s in STEPS if not args.only or s[0] in args.only]
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    log_path = Path(tempfile.gettempdir()) / f"wui_regenerate_figures_{stamp}.log"
    results = []
    with open(log_path, "w", encoding="utf-8") as log:
        for name, script, flag, note in selected:
            extra = ["--overwrite"] if (args.overwrite and flag) else []
            banner = f"\n{'=' * 78}\n{script}  ({note})\n{'=' * 78}\n"
            sys.stdout.write(banner)
            log.write(banner)
            t0 = time.time()
            code = run_step(script, extra, env, log)
            results.append((name, code, (time.time() - t0) / 60.0))

    print("\nSummary (exit code 0 = finished):")
    print(f"{'step':36s} {'exit':>4s} {'min':>6s}")
    for name, code, mins in results:
        print(f"{name:36s} {code:4d} {mins:6.1f}")
    failed = [r for r in results if r[1] != 0]
    if failed:
        print(f"\n{len(failed)} step(s) failed. If the error is FileExistsError, today's "
              "files already exist: rerun with --overwrite.")
    print(f"Log: {log_path}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
