"""Fine-tune the pretrained GRU autoencoder on local AIS traffic (with optional Baltic replay).

Updated for v2:
  - Targets SCORE_FEATURES only (log_dt, has_heading, is_moving are conditioning inputs).
  - Filters local training windows using all-step trapezoidal + hard physics error.
  - Respects thin_step_s from the base training_config.json so spacing matches.
"""

# %% Setup
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (ROOT / "maritime_ad").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

INTERACTIVE = "ipykernel" in sys.modules

from maritime_ad import config

parser = argparse.ArgumentParser(description="Fine-tune the GRU autoencoder on local AIS traffic.")
parser.add_argument("local_csv", type=Path, help="local AIS CSV in the training format")
parser.add_argument("--base-model-dir", type=Path, default=config.REPO_ROOT / "models" / "baltic-base",
                    help="folder containing the pretrained Baltic model (default: models/baltic-base)")
parser.add_argument("--out-model-dir", type=Path, default=config.MODEL_DIR,
                    help="folder where the fine-tuned model will be written")
parser.add_argument("--epochs", type=int, default=40, help="maximum fine-tuning epochs")
parser.add_argument("--batch-size", type=int, default=512)
parser.add_argument("--lr", type=float, default=2e-4, help="Adam learning rate")
parser.add_argument("--replay-ratio", type=float, default=0.0,
                    help="Baltic training windows replayed per local training window (default 0)")
parser.add_argument("--physics-cap", type=float, default=None,
                    help="drop local training windows whose max per-step physics error reaches this cap in m/s "
                         "(default: base detector glitch_cap or physics_threshold; 0 disables)")
parser.add_argument("--seed", type=int, default=config.SEED, help="seed for local vessel split and sampling")
parser.add_argument("--overwrite-base", action="store_true",
                    help="allow writing fine-tuned artifacts back into --base-model-dir")
args = parser.parse_args([str(config.REPO_ROOT / "data" / "indian_ocean.csv")] if INTERACTIVE else None)

if args.base_model_dir.resolve() == args.out_model_dir.resolve() and not args.overwrite_base:
    sys.exit(
        f"Refusing to overwrite base model in place ({args.base_model_dir}). "
        "Pass a different --base-model-dir / --out-model-dir, or --overwrite-base."
    )

import joblib
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from maritime_ad.data import (
    load_ais,
    make_windows,
    motion_features,
    sample_vessels,
    scale_windows,
    split_by_vessel,
    thin_tracks,
)
from maritime_ad.scoring import max_spoofing_in_windows

np.random.seed(args.seed)
tf.random.set_seed(args.seed)
rng = np.random.default_rng(args.seed)
args.out_model_dir.mkdir(parents=True, exist_ok=True)
config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

base_train_cfg = json.loads((args.base_model_dir / config.TRAINING_CONFIG_FILE).read_text())
det_cfg_path = args.base_model_dir / config.DETECTOR_CONFIG_FILE
base_det_cfg = json.loads(det_cfg_path.read_text()) if det_cfg_path.exists() else {}
if args.physics_cap is None:
    physics_cap = base_det_cfg.get("glitch_cap", base_det_cfg.get("physics_threshold", 0.0))
    if not physics_cap:
        print(f"WARNING: {det_cfg_path} missing glitch_cap/physics_threshold; glitch filtering disabled.", file=sys.stderr)
else:
    physics_cap = args.physics_cap

thin_step_s = float(base_train_cfg.get("thin_step_s", 0.0))
scaler = joblib.load(args.base_model_dir / config.SCALER_FILE)
autoencoder = tf.keras.models.load_model(args.base_model_dir / config.AUTOENCODER_FILE)
SCORE_IDX = list(config.SCORE_FEATURE_INDICES)
targets_only = autoencoder.output_shape[-1] == len(SCORE_IDX)


def _targets(S):
    return S[:, :, SCORE_IDX] if targets_only else S


print("Base model:", args.base_model_dir)
print("Out model: ", args.out_model_dir)
print("Local CSV: ", args.local_csv)

# %% Load local traffic and split strictly by vessel
local_df = load_ais(args.local_csv)
if thin_step_s > 0:
    local_df = thin_tracks(local_df, thin_step_s)
loc_train, loc_val, loc_test = split_by_vessel(local_df, seed=args.seed)
del local_df

tr_feats = motion_features(loc_train)
va_feats = motion_features(loc_val)
X_loc_train, _, tr_end = make_windows(tr_feats, return_end_indices=True)
X_loc_val, _ = make_windows(va_feats)
if len(X_loc_train) == 0 or len(X_loc_val) == 0:
    sys.exit(f"Not enough local windows to fine-tune (train={len(X_loc_train)}, val={len(X_loc_val)})")

raw_loc_train = len(X_loc_train)
dropped_glitches = 0
if physics_cap and physics_cap > 0:
    clean = max_spoofing_in_windows(tr_feats, tr_end) < physics_cap
    dropped_glitches = int((~clean).sum())
    X_loc_train = X_loc_train[clean]
    if len(X_loc_train) == 0:
        sys.exit(f"All {raw_loc_train} local training windows exceeded physics_cap={physics_cap}")

print(f"Local vessels: train {loc_train['mmsi'].nunique()}, val {loc_val['mmsi'].nunique()}, "
      f"held-out test {loc_test['mmsi'].nunique()}")
print(f"Local windows: train {len(X_loc_train)} (dropped {dropped_glitches} physics glitches >= {physics_cap:.2f} m/s), "
      f"val {len(X_loc_val)}")

S_loc_train = scale_windows(X_loc_train, scaler)
S_loc_val = scale_windows(X_loc_val, scaler)
del X_loc_train, X_loc_val

# %% Mix with Baltic replay windows (optional)
S_bal_val = None
replay_windows = 0
if args.replay_ratio > 0:
    bal_df = sample_vessels(load_ais(config.DATA_CSV), base_train_cfg["sample_vessels"], seed=base_train_cfg["seed"])
    if thin_step_s > 0:
        bal_df = thin_tracks(bal_df, thin_step_s)
    bal_train, bal_val, _ = split_by_vessel(bal_df, seed=base_train_cfg["seed"])
    del bal_df

    X_bal_train, _ = make_windows(motion_features(bal_train))
    X_bal_val, _ = make_windows(motion_features(bal_val))
    n_replay = min(len(X_bal_train), max(1, round(len(S_loc_train) * args.replay_ratio)))
    n_bal_val = min(len(X_bal_val), len(S_loc_val))
    S_bal_train = scale_windows(X_bal_train[rng.choice(len(X_bal_train), size=n_replay, replace=False)], scaler)
    S_bal_val = scale_windows(X_bal_val[rng.choice(len(X_bal_val), size=n_bal_val, replace=False)], scaler)
    del X_bal_train, X_bal_val

    replay_windows = len(S_bal_train)
    S_train = np.concatenate([S_loc_train, S_bal_train], axis=0)
    S_train = S_train[rng.permutation(len(S_train))]
    S_val = np.concatenate([S_loc_val, S_bal_val], axis=0)
    del S_bal_train
    print(f"Baltic replay: train {replay_windows} windows (ratio {args.replay_ratio}), val {len(S_bal_val)} windows")
else:
    S_train = S_loc_train[rng.permutation(len(S_loc_train))]
    S_val = S_loc_val
    print("Baltic replay: disabled (--replay-ratio 0)")

# %% Fine-tune
autoencoder.compile(optimizer=Adam(learning_rate=args.lr), loss="mean_squared_error")

local_val_before = float(autoencoder.evaluate(S_loc_val, _targets(S_loc_val), batch_size=4096, verbose=0))
baltic_val_before = (float(autoencoder.evaluate(S_bal_val, _targets(S_bal_val), batch_size=4096, verbose=0))
                     if S_bal_val is not None else None)

history = autoencoder.fit(
    S_train,
    _targets(S_train),
    epochs=args.epochs,
    batch_size=args.batch_size,
    validation_data=(S_val, _targets(S_val)),
    callbacks=[
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
    ],
    verbose=1 if INTERACTIVE else 2,
)

local_val_after = float(autoencoder.evaluate(S_loc_val, _targets(S_loc_val), batch_size=4096, verbose=0))
baltic_val_after = (float(autoencoder.evaluate(S_bal_val, _targets(S_bal_val), batch_size=4096, verbose=0))
                    if S_bal_val is not None else None)

# %% Save fine-tuned models, unchanged scaler, and updated training config
try:
    enc_out = autoencoder.get_layer("encoder").output
except ValueError:
    h2 = autoencoder.get_layer("decoder").output
    enc_out = tf.keras.layers.Reshape((int(h2.shape[-1]),), name="encoder")(
        tf.keras.layers.Cropping1D((config.SEQ_LEN - 1, 0), name="last_step")(h2)
    )
encoder = Model(autoencoder.input, enc_out, name="gru_encoder")
autoencoder.save(args.out_model_dir / config.AUTOENCODER_FILE)
encoder.save(args.out_model_dir / config.ENCODER_FILE)
joblib.dump(scaler, args.out_model_dir / config.SCALER_FILE)

val_loss = history.history["val_loss"]
best_epoch = int(np.argmin(val_loss)) + 1
updated_cfg = dict(base_train_cfg)
updated_cfg["finetune"] = {
    "local_csv": args.local_csv.name,
    "local_seed": args.seed,
    "local_train_vessels": int(loc_train["mmsi"].nunique()),
    "local_val_vessels": int(loc_val["mmsi"].nunique()),
    "local_test_vessels": int(loc_test["mmsi"].nunique()),
    "local_train_mmsis": sorted(int(m) for m in loc_train["mmsi"].unique()),
    "local_val_mmsis": sorted(int(m) for m in loc_val["mmsi"].unique()),
    "local_train_windows": int(len(S_loc_train)),
    "local_val_windows": int(len(S_loc_val)),
    "dropped_physics_glitches": dropped_glitches,
    "physics_cap": float(physics_cap) if physics_cap else 0.0,
    "physics_filter_scope": "all_steps",
    "replay_ratio": float(args.replay_ratio),
    "replay_windows": int(replay_windows),
    "lr": float(args.lr),
    "batch_size": int(args.batch_size),
    "epochs_run": len(val_loss),
    "best_epoch": best_epoch,
    "best_val_loss": float(min(val_loss)),
    "local_val_mse_before": local_val_before,
    "local_val_mse_after": local_val_after,
    "baltic_val_mse_before": baltic_val_before,
    "baltic_val_mse_after": baltic_val_after,
}
(args.out_model_dir / config.TRAINING_CONFIG_FILE).write_text(json.dumps(updated_cfg, indent=2))
print(f"Best epoch {best_epoch} of {len(val_loss)}, val_loss {min(val_loss):.5f}")

# %% Plot the fine-tuning curve
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="train")
plt.plot(val_loss, label="validation")
plt.axvline(best_epoch - 1, color="grey", linestyle="--", label=f"best (epoch {best_epoch})")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Autoencoder fine-tuning loss")
plt.legend()
plt.savefig(config.RESULTS_DIR / "finetune_loss.png", bbox_inches="tight")
if INTERACTIVE:
    plt.show()
plt.close()
