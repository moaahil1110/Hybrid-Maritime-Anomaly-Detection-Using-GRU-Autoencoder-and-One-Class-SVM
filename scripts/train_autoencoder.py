"""Train the GRU autoencoder (or causal GRU forecaster) and FeatureScaler.

Upgrades over v1:
  - Uses FeatureScaler: scales continuous kinematics only; keeps angles in [-1, 1]
    and binary flags (has_heading, is_moving) in [0, 1].
  - Conditioning-only inputs: log_dt, has_heading, and is_moving are passed as inputs
    but excluded from the reconstruction target (SCORE_FEATURES only), so reception
    jitter or missing heading never inflate behavioral anomaly scores.
  - All-step trapezoidal physics glitch filter cleans training windows before fitting.
  - Optional live-style track thinning (--thin-step-s 600) to align training cadence
    with app/live_client.py, and repeatable --extra-csv for pooled multi-region training.
  - Supports --gru-units (16/32/64) and --arch {ae,causal} for clean ablations.

Input:  AIS CSV at MARITIME_DATA_CSV (default data/training_set.csv) + optional --extra-csv
Output, in MARITIME_MODEL_DIR (default models/latest-model/):
  final_data_scaler.pkl          FeatureScaler fitted on clean training windows
  final_autoencoder_model.keras  full model (window -> target SCORE_FEATURES)
  gru_encoder.keras              encoder half (window -> latent vector)
  training_config.json           settings, vessel sample, and extra CSVs reused by train_detector.py

Usage:  python scripts/train_autoencoder.py [--epochs N] [--sample-vessels F] [--gru-units 32]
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

parser = argparse.ArgumentParser(description="Train the GRU autoencoder or causal forecaster.")
parser.add_argument("--epochs", type=int, default=150, help="maximum epochs; early stopping usually ends sooner")
parser.add_argument("--batch-size", type=int, default=1024)
parser.add_argument("--sample-vessels", type=float, default=1.0,
                    help="fraction of base Baltic vessels to use, e.g. 0.2 for a quicker run")
parser.add_argument("--extra-csv", action="append", default=[],
                    help="additional regional AIS CSV(s) to pool into training & validation")
parser.add_argument("--gru-units", type=int, default=32, help="GRU units per direction (16, 32, or 64)")
parser.add_argument("--arch", choices=("ae", "causal"), default="ae",
                    help="model architecture: Bidirectional GRU autoencoder (ae) or causal GRU (causal)")
parser.add_argument("--thin-step-s", type=float, default=0.0,
                    help="optional live-style min spacing in seconds (e.g. 600; 0 keeps original spacing)")
parser.add_argument("--glitch-cap", type=float, default=6.0,
                    help="drop training windows with max trapezoidal physics error >= cap m/s (0 disables)")
parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
parser.add_argument("--seed", type=int, default=None, help="random seed (default: config.SEED)")
args = parser.parse_args([] if INTERACTIVE else None)

import joblib
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    GRU, Bidirectional, Cropping1D, Dense, GaussianNoise, Input, RepeatVector, Reshape, TimeDistributed, ZeroPadding1D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from maritime_ad import config
from maritime_ad.data import (
    FeatureScaler,
    load_ais,
    make_windows,
    motion_features,
    sample_vessels,
    scale_windows,
    split_by_vessel,
    thin_tracks,
)
from maritime_ad.scoring import max_spoofing_in_windows

SEED = config.SEED if args.seed is None else int(args.seed)
np.random.seed(SEED)
tf.random.set_seed(SEED)
config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NOISE_FACTOR = 0.05     # denoising: noisy input during training, clean target
SCORE_IDX = list(config.SCORE_FEATURE_INDICES)

print("Data:  ", config.DATA_CSV)
print("Models:", config.MODEL_DIR)


def _prepare_windows(csv_path, sample_frac, seed, glitch_cap, thin_step_s):
    df = sample_vessels(load_ais(csv_path), sample_frac, seed=seed)
    if thin_step_s > 0:
        df = thin_tracks(df, min_step_s=thin_step_s)
    df_train, df_val, _ = split_by_vessel(df, seed=seed)
    del df

    tr_feats = motion_features(df_train)
    va_feats = motion_features(df_val)
    X_tr, _, tr_end = make_windows(tr_feats, return_end_indices=True)
    X_va, _, va_end = make_windows(va_feats, return_end_indices=True)

    dropped = 0
    if glitch_cap > 0 and len(X_tr) > 0:
        clean = max_spoofing_in_windows(tr_feats, tr_end) < glitch_cap
        dropped = int((~clean).sum())
        X_tr = X_tr[clean]
    if glitch_cap > 0 and len(X_va) > 0:
        X_va = X_va[max_spoofing_in_windows(va_feats, va_end) < glitch_cap]

    return X_tr, X_va, df_train["mmsi"].nunique(), df_val["mmsi"].nunique(), dropped


# %% Load base dataset + optional extra regional datasets (each split strictly by vessel)
X_train_parts, X_val_parts = [], []
total_tr_vessels, total_va_vessels, total_dropped = 0, 0, 0

X_tr, X_va, n_tr, n_va, n_drop = _prepare_windows(
    config.DATA_CSV, args.sample_vessels, SEED, args.glitch_cap, args.thin_step_s
)
X_train_parts.append(X_tr)
X_val_parts.append(X_va)
total_tr_vessels += n_tr
total_va_vessels += n_va
total_dropped += n_drop

for extra in args.extra_csv:
    ep = Path(extra)
    ex_tr, ex_va, en_tr, en_va, en_drop = _prepare_windows(ep, 1.0, SEED, args.glitch_cap, args.thin_step_s)
    if len(ex_tr) > 0:
        X_train_parts.append(ex_tr)
    if len(ex_va) > 0:
        X_val_parts.append(ex_va)
    total_tr_vessels += en_tr
    total_va_vessels += en_va
    total_dropped += en_drop
    print(f"Pooled {ep.name}: train {len(ex_tr)} windows ({en_tr} vessels, dropped {en_drop} glitches), val {len(ex_va)}")

X_train = np.concatenate(X_train_parts, axis=0)
X_val = np.concatenate(X_val_parts, axis=0)
del X_train_parts, X_val_parts
print(f"Total vessels: train {total_tr_vessels}, val {total_va_vessels}")
print(f"Total windows: train {X_train.shape} (dropped {total_dropped} glitches), val {X_val.shape}")

# %% Fit FeatureScaler on training windows only (continuous features scaled; angles/flags fixed)
scaler = FeatureScaler().fit(X_train.reshape(-1, X_train.shape[-1]))
joblib.dump(scaler, config.MODEL_DIR / config.SCALER_FILE)

X_train_scaled = scale_windows(X_train, scaler)
del X_train
X_val_scaled = scale_windows(X_val, scaler)
del X_val
print("Scaler saved to", config.MODEL_DIR / config.SCALER_FILE)


class WindowBatches(tf.keras.utils.PyDataset):
    """Serve (window, kinematic target) batches straight from one array.

    Passing full arrays to fit() makes TensorFlow copy them, which needs more than 15 GB on the
    full Baltic data. Reading batches by index keeps a single copy of the windows in memory.
    """

    def __init__(self, windows, batch_size, shuffle_seed=None):
        super().__init__()
        self.windows = windows
        self.batch_size = batch_size
        self.rng = None if shuffle_seed is None else np.random.default_rng(shuffle_seed)
        self.order = np.arange(len(windows))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.windows) / self.batch_size))

    def __getitem__(self, i):
        rows = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        batch = self.windows[rows]
        return batch, batch[:, :, SCORE_IDX]

    def on_epoch_end(self):
        if self.rng is not None:  # reshuffle every epoch, which also mixes pooled regions
            self.rng.shuffle(self.order)


# %% Build and train the model (output predicts SCORE_FEATURES only — log_dt/flags are conditioning inputs)
inputs = Input(shape=(config.SEQ_LEN, len(config.FEATURES)), name="window")
noisy = GaussianNoise(NOISE_FACTOR)(inputs)
if args.arch == "ae":
    latent = Bidirectional(GRU(args.gru_units), name="encoder")(noisy)
    repeated = RepeatVector(config.SEQ_LEN)(latent)
    decoded = Bidirectional(GRU(args.gru_units, return_sequences=True), name="decoder")(repeated)
    outputs = TimeDistributed(Dense(len(SCORE_IDX), activation="linear"), name="target_out")(decoded)
else:
    # True causal next-step forecaster: shift input right by 1 step so step t NEVER sees target step t
    shifted = Cropping1D((0, 1), name="causal_crop")(ZeroPadding1D((1, 0), name="causal_pad")(noisy))
    h1 = GRU(args.gru_units, return_sequences=True, name="causal_gru_1")(shifted)
    h2 = GRU(args.gru_units, return_sequences=True, name="decoder")(h1)
    # Extract the final trained hidden state as the encoder latent vector
    latent = Reshape((args.gru_units,), name="encoder")(Cropping1D((config.SEQ_LEN - 1, 0), name="last_step")(h2))
    outputs = TimeDistributed(Dense(len(SCORE_IDX), activation="linear"), name="target_out")(h2)

autoencoder = Model(inputs, outputs, name=f"gru_{args.arch}")
autoencoder.compile(optimizer=Adam(learning_rate=args.lr), loss="mean_squared_error")
autoencoder.summary()

history = autoencoder.fit(
    WindowBatches(X_train_scaled, args.batch_size, shuffle_seed=SEED),
    epochs=args.epochs,
    validation_data=WindowBatches(X_val_scaled, args.batch_size),
    callbacks=[
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1),
    ],
    verbose=1 if INTERACTIVE else 2,
)

# %% Save the models (EarlyStopping restored the best weights) and the training settings
encoder = Model(inputs, latent, name="gru_encoder")
autoencoder.save(config.MODEL_DIR / config.AUTOENCODER_FILE)
encoder.save(config.MODEL_DIR / config.ENCODER_FILE)

val_loss = history.history["val_loss"]
best_epoch = int(np.argmin(val_loss)) + 1
training_config = {
    "seed": SEED,
    "sample_vessels": args.sample_vessels,
    "extra_csvs": [str(Path(p)) for p in args.extra_csv],
    "arch": args.arch,
    "gru_units": args.gru_units,
    "thin_step_s": args.thin_step_s,
    "glitch_cap": args.glitch_cap,
    "epochs_run": len(val_loss),
    "best_epoch": best_epoch,
    "best_val_loss": float(min(val_loss)),
    "batch_size": args.batch_size,
    "learning_rate": args.lr,
    "features": config.FEATURES,
    "score_features": list(config.SCORE_FEATURES),
    "dropped_glitches": total_dropped,
}
(config.MODEL_DIR / config.TRAINING_CONFIG_FILE).write_text(json.dumps(training_config, indent=2))
print(f"Best epoch {best_epoch} of {len(val_loss)}, val_loss {min(val_loss):.5f}")
print("Models saved to", config.MODEL_DIR)

# %% Plot the training curve
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="train")
plt.plot(val_loss, label="validation")
plt.axvline(best_epoch - 1, color="grey", linestyle="--", label=f"best (epoch {best_epoch})")
plt.xlabel("Epoch")
plt.ylabel("MSE (kinematic target features)")
plt.title(f"Autoencoder training loss ({args.arch}, units={args.gru_units})")
plt.legend()
plt.savefig(config.RESULTS_DIR / "autoencoder_loss.png", bbox_inches="tight")
if INTERACTIVE:
    plt.show()
plt.close()
print("Plot saved to", config.RESULTS_DIR / "autoencoder_loss.png")
