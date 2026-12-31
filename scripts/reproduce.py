"""Rebuild the published model from a fresh clone: download data, train, calibrate, then check the scores.

Runs, in order:
  1. download_data.py       fetches and verifies the training data
  2. train_autoencoder.py   with the exact settings behind the README results
  3. train_detector.py      fits the behavior and context models and the three alert channels
  4. run_benchmarks.py      scores the result on Baltic ships the model never saw
and prints the new scores next to the published ones.

A step whose output already exists is skipped, so an interrupted run can simply be started again.
Use --force to retrain from scratch.

Usage:  python scripts/reproduce.py            # full model
        python scripts/reproduce.py --quick    # small trial, kept apart from the full model
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maritime_ad import config

TRAIN_ARGS = ["--thin-step-s", "600", "--gru-units", "16", "--batch-size", "4096", "--lr", "2e-3", "--epochs", "45"]
QUICK_ARGS = ["--sample-vessels", "0.2", "--epochs", "5"]  # later flags override TRAIN_ARGS
EVAL_ARGS = ["--eval-samples", "100000"]

# Published scores (README "Results"): PR-AUC, ROC-AUC, recall at 0.5% false alarms
PUBLISHED = {
    ("baltic_suite1_spoofing", "spoofing_v2"): (0.845, 0.987, 0.855),
    ("baltic_suite2_behavior", "behavior_v2"): (0.191, 0.911, 0.120),
    ("baltic_suite3_dark_ship", "dark_ship_v2"): (0.067, 0.796, 0.138),
}
PUBLISHED_VAL_LOSS = 0.00942


def run(script, *args, env=None):
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True, env=env)


def is_published_setup(training: dict, quick: bool) -> bool:
    """True if a saved training_config.json came from this script's settings."""
    return (
        training.get("gru_units") == 16
        and training.get("thin_step_s") == 600
        and training.get("sample_vessels") == (0.2 if quick else 1.0)
        and not training.get("extra_csvs")
        and "finetune" not in training
    )


def summarize(report: dict) -> list[str]:
    """One line per detector channel: rebuilt score next to the published one."""
    lines = [f"{'':14}{'PR-AUC':>18}{'ROC-AUC':>18}{'Recall@0.5% FAR':>18}",
             f"{'channel':14}" + f"{'rebuilt / README':>18}" * 3]
    for (suite, name), published in PUBLISHED.items():
        scores = report.get(suite, {}).get(name)
        if scores is None:
            continue
        rebuilt = (scores["pr_auc"], scores["roc_auc"], scores["recall_at_far"]["0.5%"]["recall"])
        cells = "".join(f"{f'{r:.3f} / {p:.3f}' if r is not None else 'n/a':>18}" for r, p in zip(rebuilt, published))
        lines.append(f"{name.removesuffix('_v2'):14}{cells}")
    return lines


def main():
    parser = argparse.ArgumentParser(description="Rebuild the published model from a fresh clone.")
    parser.add_argument("--quick", action="store_true",
                        help="train on 20%% of ships for 5 epochs to check the setup; its scores are not comparable")
    parser.add_argument("--force", action="store_true", help="retrain even if a trained model is already there")
    args = parser.parse_args()

    model_dir, results_dir = config.MODEL_DIR, config.RESULTS_DIR
    if args.quick:
        model_dir, results_dir = model_dir.with_name("quick-trial"), results_dir / "quick-trial"
    env = {**os.environ, "MARITIME_MODEL_DIR": str(model_dir), "MARITIME_RESULTS_DIR": str(results_dir)}

    run("download_data.py", env=env)

    training_config = model_dir / config.TRAINING_CONFIG_FILE  # the last file train_autoencoder.py writes
    detector_config = model_dir / config.DETECTOR_CONFIG_FILE  # the last model file train_detector.py writes
    if args.force:
        training_config.unlink(missing_ok=True)
        detector_config.unlink(missing_ok=True)

    if not training_config.exists():
        run("train_autoencoder.py", *TRAIN_ARGS, *(QUICK_ARGS if args.quick else []), env=env)
    elif is_published_setup(json.loads(training_config.read_text()), args.quick):
        print("\nKeeping the autoencoder already in", model_dir)
    else:
        sys.exit(f"{model_dir} holds a model trained with other settings (for example a fine-tuned one). "
                 "Move it away, set MARITIME_MODEL_DIR to another folder, or pass --force to replace it.")

    if not detector_config.exists() or detector_config.stat().st_mtime < training_config.stat().st_mtime:
        run("train_detector.py", env=env)
    else:
        print("Keeping the detector already in", model_dir)

    out_json = results_dir / "benchmarks.json"
    run("run_benchmarks.py", *EVAL_ARGS, "--model-dir", str(model_dir), "--out-json", str(out_json), env=env)

    val_loss = json.loads(training_config.read_text())["best_val_loss"]
    print(f"\nTrained model: {model_dir}")
    print(f"Best val_loss: {val_loss:.5f} (README {PUBLISHED_VAL_LOSS})")
    print("\n".join(summarize(json.loads(out_json.read_text()))))
    if args.quick:
        print("This was a quick trial, scored on fewer ships, so do not compare it with the README. Run without --quick for the real model.")


if __name__ == "__main__":
    main()
