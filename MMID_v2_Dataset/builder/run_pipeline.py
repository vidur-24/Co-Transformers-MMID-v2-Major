"""Convenience orchestrator for running MMID-v2 stages 01 through 05 sequentially."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BUILDER_DIR = Path(__file__).resolve().parent


def run_stage(script_name: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(BUILDER_DIR / script_name), *extra_args]
    print(f"\n>>> Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"Stage {script_name} failed with exit code {proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MMID-v2 Phase 1/3 dataset build pipeline.")
    parser.add_argument("--profile", type=str, default="pilot", choices=["pilot", "production"])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--force-fetch", action="store_true")
    parser.add_argument("--use-live-ai-inpaint", action="store_true")
    args = parser.parse_args()

    cfg_args = ["--config", args.config] if args.config else []
    prof_args = ["--profile", args.profile] + cfg_args
    fetch_args = prof_args + (["--force"] if args.force_fetch else [])
    synth_args = prof_args + (["--use-live-ai-inpaint"] if args.use_live_ai_inpaint else [])

    run_stage("01_fetch_sources.py", fetch_args)
    run_stage("02_extract_objects.py", prof_args)
    run_stage("03_synthesize_edits.py", synth_args)
    run_stage("04_postproc_and_qa.py", prof_args)
    run_stage("05_compile_splits.py", cfg_args)
    print("\n=== MMID-v2 Pipeline Completed Successfully ===")


if __name__ == "__main__":
    main()
