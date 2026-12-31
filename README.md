# 🚢 Hybrid Maritime Anomaly Detection Using GRU Autoencoder and One-Class SVM

> Detecting unusual vessel movement patterns from AIS trajectory data using a lightweight hybrid deep learning pipeline.

---

## 📄 Paper

**Title:** [Hybrid Maritime Anomaly Detection Using GRU Autoencoder and One-Class SVM](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6347558)  
**Authors:** Mohammed Aahil Parson, Divyaprabha K N  
**Affiliation:** PES University, Bangalore, India  
📖 [Read the paper on SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6347558)

---

## 📦 Dataset

This project uses **Baltic Sea AIS trajectory data (2017–2019)** sourced from [GitHub – Marine Traffic Modelling](https://github.com/hakola/marine-traffic-modelling?tab=readme-ov-file).

---

## 🔍 Project Overview

Detecting anomalous vessel behavior is challenging — real-world anomaly labels are scarce and AIS data is often noisy or incomplete.

This project tackles the problem with a **three-channel maritime anomaly detection pipeline** (equal 1/3 false-alarm budget per channel):

- 📡 **Channel 1 — Spoofing (reporting faults):** Trapezoidal vector dead-reckoning residual + uncapped hard-physics checks (teleports, extreme speeds, moored-while-moving contradictions) + sustained-drift windowing. Runs immediately on every 2 consecutive points (zero 100-minute cold start).
- 🧠 **Channel 2 — Behavior (suspicious movement):** All-step Bidirectional GRU Autoencoder on kinematic targets (excluding `log_dt` and metadata flags) paired with directed multi-hour behavioral kinematics (1 h / 3 h / 6 h turn energy, loitering tortuosity, offshore sudden stops), a 10-step turn-energy score, and unsupervised learned port/anchorage context.
- 🌑 **Channel 3 — Dark Ships (AIS-off gaps):** Detects tactical 1–24 h underway silences inside AIS coverage by duration, dead-reckoning reappearance offset, and maneuver across the gap — both offline and via a live silence watchdog.
- 🎯 **One-Class SVM** — the paper's original detector on the latent space, kept as a benchmark in `train_detector.py`.

Each channel is mapped onto a common empirical rarity scale (`-log10(p)`) fitted on glitch-filtered validation data, so a heavy-tailed channel can never blind another channel. Consecutive detections on the same vessel are grouped into discrete events to cut alert spam.

This makes the approach practical for anomaly detection in **low-label environments**.

---

## ✨ Key Highlights

- 📡 Uses **AIS trajectory data** from the Baltic Sea
- 🪟 Works on **fixed 10-step trajectory windows**
- 📐 Learns **normal vessel movement patterns**
- 🚨 Detects anomalies **without relying on labeled abnormal data**
- 🧪 Evaluated using realistic synthetic anomaly scenarios
- ⚡ Achieves strong results with a **lightweight pipeline**

---

## ⚙️ Environment Setup

Requires Python 3.10+ (tested on Python 3.13 with TensorFlow 2.21).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements-lock.txt` pins the exact versions the published model was rebuilt with (Python 3.13). Use it in place of `requirements.txt` if a newer package release causes trouble.

---

## 🗂️ Repository Layout

```
scripts/
  reproduce.py                 # one command: download data, train, calibrate, compare with the published scores
  download_model.py            # downloads the trained model from the GitHub release
  download_data.py             # downloads and verifies the Baltic training data
  train_autoencoder.py         # trains the GRU autoencoder (or causal forecaster) & pure-NumPy FeatureScaler
  finetune_autoencoder.py      # fine-tunes the autoencoder on local traffic (optional Baltic replay)
  train_detector.py            # fits context + multi-hour behavior model + 3-channel rarity calibrators
  run_benchmarks.py            # runs the frozen benchmark suite (DTU Danish raw/interp, Svalbard, 3 synthetic suites)
  replay_live.py               # shadow-replays recorded CSV or raw Open Waters JSONL and audits top events
  fetch_openwaters.py          # downloads local tracks from Open Waters (with vessel_type & nav_status)
  calibrate_region.py          # calibrates glitch-filtered regional 3-channel tables + local port/corridor context
  evaluate_region.py           # evaluates a model on held-out regional vessels across all 3 suites
maritime_ad/                   # shared code: config, data/features, 3-channel scoring, context, events, benchmarks
app/
  api.py                       # Flask API: /predict (3-channel), /predict/step (2-pt spoofing), /predict/gap (port 5002)
  live_client.py               # non-blocking live Open Waters AIS client with watchdog, event grouping & JSONL logging (port 5003)
  demo.html                    # live map showing per-channel alerts; open it in a browser
tests/                         # unit tests + end-to-end integration tests
docs/
  Maritime-Anomaly-Detection-For-Port-Security.pptx   # project presentation slides
data/  models/  results/       # created locally, not committed
```

---

## 🔁 Reproducing the Model

The trained weights are not stored in this repository. After the environment setup above, either download them or rebuild them.

**Download the trained model** (1.7 MB, from the [model release](https://github.com/moaahil1110/Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM/releases/tag/model-2026-12-31)):

```bash
python scripts/download_model.py
```

**Or train it yourself:**

```bash
python scripts/reproduce.py
```

This downloads the training data (290 MB, checked against a checksum), trains the autoencoder with the settings behind the results below, fits the three-channel detector, and prints your scores next to the published ones. If it is interrupted, run it again and finished steps are skipped.

- **Time:** about 90 minutes on a 4-core machine without a GPU (measured), after the download.
- **Memory:** peaks at about 9 GB, so use a machine with at least 12 GB free.
- **Disk:** about 2.5 GB free.
- **Quick check:** `python scripts/reproduce.py --quick` trains on 20% of the ships for 5 epochs to confirm the setup works. It is scored on fewer ships, so its scores can't be compared with the published ones. It saves to `models/quick-trial/` so it never replaces the full model.

Scores land close to the published ones, not exactly on them, because training differs slightly between machines and GPUs. A rebuild on 31 December 2026 (CPU only, `requirements-lock.txt`) gave:

| Channel | PR-AUC (rebuilt / published) | ROC-AUC | Recall @ 0.5% FAR |
|---|---|---|---|
| Spoofing | 0.845 / 0.845 | 0.987 / 0.987 | 85.5% / 85.5% |
| Behavior | 0.188 / 0.191 | 0.911 / 0.911 | 11.6% / 12.0% |
| Dark ships | 0.067 / 0.067 | 0.796 / 0.796 | 13.8% / 13.8% |

Its best `val_loss` was 0.00937 (published: 0.00942). The two DTU sets were not rerun.

<details>
<summary>Run the steps one at a time</summary>

```bash
python scripts/download_data.py
python scripts/train_autoencoder.py --thin-step-s 600 --gru-units 16 --batch-size 4096 --lr 2e-3 --epochs 45
python scripts/train_detector.py
python scripts/run_benchmarks.py --eval-samples 100000
```

The defaults in `train_autoencoder.py` are different (`--gru-units 32 --batch-size 1024 --epochs 150 --thin-step-s 0`), so pass the exact flags above to rebuild the published model.

</details>

`run_benchmarks.py` also scores the two real-world DTU sets if their files are in `data/benchmarks/`, and skips them if not. They are not downloaded automatically: get them from [DTU Data (Danish waters)](https://data.dtu.dk/articles/dataset/Labelled_evaluation_datasets_of_AIS_Trajectories_from_Danish_Waters_for_Abnormal_Behavior_Detection/21511815) and [DTU Data (Svalbard)](https://doi.org/10.11583/dtu.28553462), and save them as `dtu_danish/{raw,raw_info,interp600,interp600_info}.pkl` and `dtu_svalbard/{formatted_trajectories.pkl,df_ships.json}`.

The scripts write the trained files to `models/latest-model/`, which is where `app/api.py` reads them:

| File | Written by | Contents |
|---|---|---|
| `final_data_scaler.pkl` | `train_autoencoder.py` | Pure-NumPy `FeatureScaler` (scales continuous kinematics only; keeps angles in `[-1, 1]` and flags in `[0, 1]`) |
| `final_autoencoder_model.keras` | `train_autoencoder.py` | Full GRU autoencoder (`10 × 12` input → `10 × 9` kinematic target output) |
| `gru_encoder.keras` | `train_autoencoder.py` | Encoder half (`10 × 12` window → latent vector) |
| `behavior_model.pkl` | `train_detector.py` | Directed pure-NumPy multi-hour behavioral scorer (`maneuver`, `loiter`, `stop`, `corridor`) |
| `context_model.pkl` | `train_detector.py` | Unsupervised `MaritimeContext` (learned port/anchorage hubs & shipping corridor density) |
| `detector_config.json` | `train_detector.py` | Per-channel empirical rarity calibrators (`-log10(p)`), equal 1/3 FAR thresholds, and legacy thresholds |

`train_detector.py` also writes `results/detector_metrics.json` and its plots. Run either script with `--help` to see its options. Other hyperparameters are set near the top of each script, and window length, features and paths live in `maritime_ad/config.py`. To use other locations, set `MARITIME_DATA_CSV`, `MARITIME_MODEL_DIR` or `MARITIME_RESULTS_DIR`.

The scripts are split into sections with `# %%` markers, so editors such as VS Code can also run them section by section with plots shown inline.

Run the tests with `pytest`.

### Training on Google Colab

Pick a **GPU** runtime, then run these cells. The trained files go to Google Drive, so they survive the runtime.

```python
from google.colab import drive; drive.mount("/content/drive")
!git clone https://github.com/moaahil1110/Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM.git repo
%cd repo
!pip -q install -r requirements.txt
%env MARITIME_MODEL_DIR=/content/drive/MyDrive/maritime/models/latest-model
%env MARITIME_RESULTS_DIR=/content/drive/MyDrive/maritime/results
!python scripts/reproduce.py
```

---

## 🛰️ Running the Live Demo

Requires a trained model in `models/latest-model/` (see [Reproducing the Model](#-reproducing-the-model)). Live AIS comes from [Open Waters AIS](https://openwaters.io/api/ais/), free for personal and non-commercial use, and readable without a token. (aisstream.io, used before, shuts down on 31 December 2026.)

```bash
python app/api.py                                   # terminal 1: API on port 5002
export MARITIME_BBOX="5,72,15,82"                   # optional: minLat,minLon,maxLat,maxLon (default: south India and Sri Lanka)
export OPENWATERS_TOKEN="your-token"                # optional: raises the anonymous limits
python app/live_client.py                           # terminal 2: live stream on port 5003
```

Anonymous access allows one box of up to 100 square degrees. The client runs fast 60-second-spaced spoofing & reappearance checks (`/predict/step`, plus immediate hard-physics checks for >30 m/s or moored-while-moving contradictions) with no 100-minute cold start, maintains up to 48 10-minute points (~8 h) for full 3-channel `/predict` scoring, runs a feed-health-aware background underway dark-ship watchdog (`/predict/gap`, re-checking every 15 min up to 24 h), captures `ShipStaticData` (`vessel_type`) and `NavigationalStatus`, groups repeat alerts into events, and optionally records raw AIS + alerts via `MARITIME_LIVE_LOG` and `MARITIME_ALERT_LOG` for offline replay (`scripts/replay_live.py`). Coverage comes from shore receivers, so it reaches about 40 nautical miles from the coast.

Then open `app/demo.html` in a browser.

### Regional calibration & context

The base thresholds are calibrated on Baltic traffic. To adapt to another sea area, fetch local traffic and run `calibrate_region.py`:

```bash
python scripts/fetch_openwaters.py data/south_india.csv --bbox 5,72,15,82   # about 30 minutes without a token
python scripts/calibrate_region.py south-india data/south_india.csv --flag-rate 0.006
MARITIME_REGION=south-india python app/api.py
```

`calibrate_region.py` filters hard physics glitches (`>= 6 m/s`, excluding 5-step rolling-mean bleed-over) before fitting independent empirical rarity tables (`-log10(p)`) for Spoofing, Behavior, and Dark Ship — splitting `--flag-rate` equally (1/3 each) — and saves a regional `MaritimeContext` (`context_<region>.pkl`) of learned local port/anchorage hubs and traffic corridors. When a region has fewer than 500 dark-ship gap events, `calibrate_region.py` automatically falls back to the well-sampled base (Baltic) dark-ship calibrators so slower underway ships (`8–10 kn`) remain alertable. `/health` shows the active mode, region, and per-channel rarity thresholds.

### Pooled multi-region training & fine-tuning

You can train from scratch with live-style spacing (`--thin-step-s 600`) and pool extra regional CSVs directly (`--extra-csv data/indian_ocean.csv`), or fine-tune an existing model on local traffic (keeping the base `FeatureScaler` fixed and dropping local training windows that contain a physics-breaking glitch at any step):

```bash
cp -r models/latest-model models/baltic-base
python scripts/fetch_openwaters.py data/indian_ocean.csv \
  --bbox 5,72,15,82 --bbox 15,66,25,76 --bbox=-2,97,8,107 --max-per-box 600 --resume
python scripts/finetune_autoencoder.py data/indian_ocean.csv --base-model-dir models/baltic-base
python scripts/train_detector.py
python scripts/calibrate_region.py indian-ocean data/indian_ocean.csv --split val
python scripts/evaluate_region.py data/indian_ocean.csv
python scripts/replay_live.py data/indian_ocean.csv --region indian-ocean
```

Use `--bbox=-2,97,8,107` (with `=`) for boxes starting with a negative coordinate so Python's argument parser does not treat it as a flag. Pass `--replay-ratio 1.0` or `2.0` to mix Baltic training windows back into each epoch if preserving Baltic/European ranking matters more than local adaptation. Use `--split val` with `calibrate_region.py` to calibrate on the held-out validation vessels.

---

## 🛠️ Method

### 1. Data Preparation
Each vessel's AIS track is sorted by time and optionally thinned to live-style 10-minute spacing (`--thin-step-s 600`). Silences longer than 1 hour (`TRACK_GAP_S`) start a new kinematic segment and are routed to the Dark-Ship channel rather than discarded. Each step computes 12 location-invariant features: `log_dt` (conditioning only), `speed`, rate-normalized `d_speed`, `moved_speed`, speed-gated `turn_sin/cos`, `drift_sin/cos`, midpoint-course `track_sin/cos`, plus `has_heading` and `is_moving` flags (conditioning only). Stationary/moored vessels (`speed < 0.5 m/s`) have noisy GPS angles gated to neutral, and `FeatureScaler` standardizes only continuous kinematics while leaving angles in `[-1, 1]` and flags in `[0, 1]`.

### 2. Feature Learning & Multi-Hour Behavior
A **Bidirectional GRU Autoencoder** learns to rebuild the 9 kinematic target features (excluding `log_dt`, `has_heading`, and `is_moving`) on glitch-filtered training windows. A directed multi-hour scorer tracks 1 h / 3 h / 6 h turn energy, loitering tortuosity, and offshore speed drops relative to unsupervised port/anchorage hubs (`MaritimeContext`).

### 3. Three-Channel Detection & Calibration
Instead of combining incompatible units with one `max(rec/rec_t, phys/phys_t)` threshold, the v2 API serves three independent channels with an equal 1/3 share of the false-alarm budget (default `0.6%` total → `0.2%` per channel, rarity threshold `2.70`):
- **Spoofing (`/predict/step` on 2+ points & `/predict`):** Trapezoidal dead-reckoning residual + uncapped hard-physics checks (`> 30 m/s` speed/teleport, moored-while-moving contradiction) + 5-step sustained drift mean.
- **Behavior (`/predict` on 11+ points):** All-step autoencoder MSE, directed multi-hour kinematics, and 10-step turn energy, blended as rarities. Configs saved before turn energy was added need `train_detector.py` (and `calibrate_region.py` for each region) rerun.
- **Dark Ships (`/predict/gap` watchdog & reappearance):** Tactical 1–24 h underway silences (`1.5–30 m/s` implied dark transit speed inside AIS coverage, suppressing port visits and duplicate-MMSI teleports).

---

## 🧪 Evaluation

In v2, synthetic testing is split into **three strictly separated suites** (injected on raw tracks before 600 s thinning, never averaged together) and reported with operational metrics (`PR-AUC`, `ROC-AUC`, `Recall @ fixed FAR`, event recall, time-to-detect, and false alarms per vessel-day):

| Suite | Anomalies Tested | What It Measures |
|---|---|---|
| **Suite 1 — Spoofing** | Subtle & strong speed spoofs, subtle (45°–90°) & 180° course spoofs, subtle (1.5–3.5 km) & large (5–20 km) jumps, gradual GPS drift (1.2–2.5 m/s) | Channel 1 reporting-fault sensitivity without threshold collapse |
| **Suite 2 — Physics-Valid Behavior** | Sudden mid-voyage stop/drift, loitering/circling, erratic maneuvers, smooth U-turns (coordinates integrated cleanly so physics error ≈ 0) | What the neural net + multi-hour behavior model catch beyond physics |
| **Suite 3 — Dark Ships** | 1.5–5 h underway AIS shutoffs (with and without off-course reappearance shifts) | Channel 3 tactical dark-transit detection vs natural gaps |

---

## 📊 Results (v2 3-Channel Pipeline)

Trained on the full Baltic dataset (`--thin-step-s 600 --gru-units 16 --batch-size 4096 --lr 2e-3 --epochs 45`, all-step glitch filtering: 5,495,696 clean train windows; Colab T4 High-RAM; best `val_loss 0.00942`), then calibrated locally with glitch-shadow-filtered empirical rarity tables and equal 1/3 channel budgets (`total_far = 0.6%` → rarity threshold `2.70` per channel). All benchmark numbers below are reproduced by `python scripts/run_benchmarks.py --eval-samples 100000`, `scripts/evaluate_region.py`, and `scripts/replay_live.py` (which write JSON reports into the local gitignored `results/` directory).

### Separated Baltic synthetic suites (whole-vessel sampled unseen test vessels)

| Suite | Legacy Baselines | v2 3-Channel Detector | Recall @ Shipped `2.70` Cutoff & Per-Pattern Caveats |
|---|---|---|---|
| **Suite 1 — Spoofing** | Legacy physics: PR `0.758` / Rec@0.5% `58.9%` / FA/VD `0.103`<br>Legacy hybrid: PR `0.691` / Rec@0.5% `46.3%` / FA/VD `0.096` | **PR `0.845` / ROC `0.987` / Rec@0.5% `85.5%` / FA/VD `0.048`** | **@ shipped `2.70` (`0.10%` FAR): `70.9%` overall** (course reverse `98.5%`, subtle course `89.0%`, subtle speed `77.8%`, gradual drift `14.1%`). @0.5% FAR: course reverse **98.9%** (vs 82.1% physics / 71.1% hybrid), subtle course **97.8%** (vs 3.5% / 0.4%), subtle speed **88.6%** (vs 78.5% / 34.3%), gradual drift **59.0%** (vs 1.0% / 1.2%). |
| **Suite 2 — Physics-Valid Behavior** | Legacy physics: PR `0.042` / ROC `0.714` / Rec@0.5% `0.2%` / Rec@5% `18.1%` | **Behavior v2: PR `0.191` / ROC `0.911` / Rec@0.5% `12.0%` / Rec@5% `40.7%`**<br>Multi-hour directed: PR `0.134` / ROC `0.901` / Rec@0.5% `6.5%` / Rec@5% `43.3%`<br>`turn_energy`: PR `0.202` / ROC `0.874` / Rec@0.5% `13.5%` / Rec@5% `36.7%` | **@ shipped `2.70` (`0.003%` FAR on this sample, `0.085%` across all 360 test ships without injected anomalies): `5.1%` overall.** @5% FAR: sudden stop/drift **50.0%** (`77.5%` multi-hour), loitering/circling **48.0%** (`63.4%` multi-hour), erratic maneuvers **66.2%** (`75.3%` `turn_energy`), smooth U-turns **7.0%** (`21.2%` `turn_energy`). On each single pattern one input beats the blend; the blend covers all four with one score. The previous blend without turn energy scored PR `0.098` (stops `73.6%`, erratic `39.5%`), so the new blend trades some stop recall for turns. The shipped cutoff is stricter than its `0.2%` budget because about 3 unusual validation ships dominate the calibration tail. |
| **Suite 3 — Dark Ships** | `0%` (v1 discarded >1 h gaps) | **PR `0.067` / ROC `0.796` / Rec@0.5% `13.8%` / Rec@5% `60.1%`** | **@ shipped `2.70` (`0.21%` FAR): `3.7%` overall.** Injected before 600 s thinning (`218` gaps, `FA/VD 0.003` @ 0.5% FAR); filters duplicate-MMSI teleports (`>30 m/s`) and port visits (`<1.5 m/s`), catching **62.4%** of underway dark gaps and **57.4%** of dark-gap-with-shift events @ 5% FAR. |

### Real-world labelled benchmarks: DTU Danish Waters (zero-shot, no context) & DTU Svalbard

DTU Danish Waters is evaluated **zero-shot (`context=None`)** on both raw live-thinned tracks (`289` tracks, `21` abnormal, `12` service vessels) and the 600 s interpolated file (`335` tracks, `24` abnormal, `14` service vessels), reporting **all tracks** and **non-service tracks** (excluding AIS ship types `50–59`).

| Real Benchmark | Legacy Hybrid (v1) | v2 `ae_all_step` | v2 `behavior_v2` | v2 `v2_combined` | Multi-Hour Directed | Simple Baseline |
|---|---|---|---|---|---|---|
| **DTU Danish Raw (all, 21 abn)** — PR / ROC / Rec@5% | `0.591` / `0.903` / `61.9%` | `0.653` / `0.915` / `76.2%` | **`0.679`** / **`0.927`** / **`85.7%`** | `0.535` / `0.919` / `71.4%` | `0.560` / `0.906` / `61.9%` | `turn_energy`: `0.742` / `0.937` / `85.7%` |
| **DTU Danish Raw (non-service, 9 abn)** — PR / ROC / Rec@5% | `0.317` / `0.813` / `22.2%` | **`0.362`** / `0.825` / `55.6%` | `0.306` / **`0.847`** / **`66.7%`** | `0.252` / `0.840` / `55.6%` | `0.199` / `0.814` / `44.4%` | `turn_energy`: `0.455` / `0.876` / `77.8%` |
| **DTU Danish Interp 600 s (all, 24 abn)** — PR / ROC / Rec@5% | `0.506` / `0.839` / `54.2%` *(README v1: `0.486`)* | **`0.593`** / `0.856` / `54.2%` | `0.529` / **`0.876`** / `54.2%` | `0.276` / `0.825` / `41.7%` | `0.426` / `0.861` / `54.2%` | `turn_energy`: `0.530` / `0.879` / `62.5%` |
| **DTU Danish Interp 600 s (non-service, 10 abn)** — PR / ROC / Rec@5% | `0.259` / `0.751` / `30.0%` | **`0.282`** / `0.775` / `30.0%` | `0.249` / `0.838` / `30.0%` | `0.127` / `0.770` / `20.0%` | `0.136` / `0.820` / `40.0%` | `turn_energy`: `0.264` / `0.847` / `60.0%` |
| **DTU Svalbard Cable Breach (16 abn / 1,197)** — ROC (no ctx → w/ ctx) | `0.680` | `0.675` | `0.674 → 0.714` | `0.650 → 0.671` | `0.673 → 0.755` | `track_length`: `0.771` |

*Honest findings on real data:*
- **DTU Danish:** `ae_all_step` beats v1 on every split (`0.653` vs `0.591` raw-all; `0.593` vs `0.506` interp-all; `55.6%` vs `22.2%` non-service recall @ 5% FAR). Combining spoofing + behavior (`v2_combined`) drops PR on every Danish split (`0.276` on the 600 s interpolated file) because there are no spoofing anomalies in DTU, so taking `max(spoofing, behavior)` adds spoofing noise to a behavior-only test; keep channel alerts separated in production. On raw DTU, the 1-line `turn_energy` baseline (`0.742` all / `0.455` non-service) still sets the bar to beat. `behavior_v2` now includes it, with blend weights chosen on Baltic validation ships only. The gain is not fully blind, because `turn_energy` was already known to do well on these test sets. On validation a blend without the autoencoder scored about the same, so this does not show that the autoencoder helps the blend. PR rose on three of four Danish splits and fell on raw non-service (`0.345 → 0.306`, only 9 abnormal tracks).
- **DTU Svalbard:** Held-out unsupervised spatial context adds `+4` to `+8` ROC points to the behavior scores (`0.673 → 0.755`), but recall at 5% FAR remains `0%` because the two abnormal trawlers sailed normal-looking trawling speeds repeatedly over a subsea cable — catching infrastructure tampering at low FAR requires explicit cable/zone geofences.

### Indian Ocean regional calibration & live AIS verification

Tested on a 7-day Open Waters sample across South India, Mumbai/Arabian Sea, and Malacca/Singapore Strait (`110` vessels fetched, `14,967` points with `vessel_type` and `nav_status`; `22` validation vessels / `1,275` windows used for regional calibration, `22` held-out test vessels / `732` windows):
- **Held-out Indian Ocean spoofing (`evaluate_region.py`, `28` positive windows across 3 injected patterns — `speed_spoof_subtle`, `speed_spoof_strong`, `position_jump_large`; no course spoofs landed in this small 22-vessel split):** **PR-AUC `0.988`**, **ROC-AUC `0.999`**, **92.9% recall @ 0.1% FAR** (`threshold 3.10`, near the deployed `2.70` rarity cutoff) and **0.27%** normal spoofing flag rate. Caveats on this small sample: normal `v2_behavior_flag_rate` was `1.78%` (above the `0.2%` target due to 22-vessel sample variance), `suite2_behavior` had `0` eligible underway segments, and `suite3_dark_ship` (`3` positives) had `0%` recall @ 0.5% FAR (`33.3%` @ 5% FAR).
- **Shadow replay (`108` vessels, `458.9` vessel-days):** **0.170 alert events/vessel-day** (`78` grouped events), **0** reappearance dark-ship alerts (using the base Baltic dark-ship fallback because regional calibration had `163 < 500` gaps — note that low regional corridor density scales down the offline reappearance score on this sparse sample, whereas the active silence watchdog still alerts cleanly); overall window flag rate `4.3%` (`1.37%` spoofing, `3.43%` behavior; `19.5%` underway vs `2.1%` moored/slow — of the `168` flagged underway windows, `57` broadcast `nav_status` At Anchor/Moored and `97` were flagged by the behavior channel alone).
- **Live 65-second Singapore Strait stream test (`-2,97,8,107`, run before the turn-energy blend was added):** Tracked **333 ships**, ran **25** 60-second-spaced `/predict/step` checks with **0 API errors / 0 queue drops / 0 fast-ferry false alarms**, and caught **1 deduplicated live event** (`MMSI 566726000` broadcasting `nav_status=5` Moored while moving at `8.9` knots; 2 alerts grouped into 1 event). Active dark-ship watchdog (`/predict/gap`) alerts at **`6.5 h+`** (12–15 kn), **`9.5 h+`** (10 kn), and **`17.5 h+`** (8 kn) on both Baltic and Indian Ocean (base fallback), while feed-outage duration is excluded from both the watchdog and post-outage `/predict/step` reappearance checks.

<details>
<summary>Previous v1 baseline results (archived for comparison)</summary>

Full Baltic v1 (150 epochs, 11 features, coupled `max()` score): Hybrid PR-AUC `0.908`, F1 `0.855` (physics alone `0.891`, OCSVM `0.609`). DTU interp600 Hybrid PR-AUC `0.486`, ROC-AUC `0.856`, Recall `0.83`, Precision `0.30`. Indian Ocean v1 fine-tuning (`replay=0`, 40 epochs): cut Indian Ocean flag rate `3.38% → 2.63%`, synthetic PR-AUC `0.827 → 0.872`, with `0%` course-spoof recall at the un-filtered regional threshold (`3.30`).

</details>

---

## 🌍 Why This Matters

This work is designed for real-world maritime monitoring systems where anomaly labels are scarce and fast, lightweight detection is critical.

**Potential applications include:**
- 🛳️ Maritime surveillance
- 🏗️ Port and coastal security
- 🔎 Suspicious trajectory detection
- 📡 AIS-based vessel behavior monitoring

---

## 🎞️ Presentation

The project slides are in [`docs/Maritime-Anomaly-Detection-For-Port-Security.pptx`](docs/Maritime-Anomaly-Detection-For-Port-Security.pptx). They cover the problem, system architecture, training, detector tuning, results and the live demo.

---

## 📝 Citation

If you use this repository or build upon this work, please cite:

**Mohammed Aahil Parson, Divyaprabha K N**  
[*Hybrid Maritime Anomaly Detection Using GRU Autoencoder and One-Class SVM*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6347558)  
SSRN

---

## 🏆 Conference Certificate

This paper was presented at the **7th Doctoral Symposium on Computational Intelligence (DoSCI-2026)**.

![Conference Certificate](Certificate.png)

---


## 🙏 Acknowledgment

This repository is based on published research on maritime anomaly detection using AIS trajectory data, with a focus on building a practical and efficient anomaly detection pipeline.
