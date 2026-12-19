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

This project tackles the problem with a simple hybrid pipeline:

- 🧠 **GRU Autoencoder** — learns to rebuild normal vessel movement; a large rebuild error marks a window as unusual
- 📐 **Physics rule** — flags reports whose speed or course disagree with the movement between positions
- 🎯 **One-Class SVM** — the paper's original detector on the latent space, now kept as a benchmark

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

---

## 🗂️ Repository Layout

```
scripts/
  train_autoencoder.py         # trains the Bidirectional GRU autoencoder and the scaler
  finetune_autoencoder.py      # fine-tunes the autoencoder on local traffic (optional Baltic replay)
  train_detector.py            # sets the detection thresholds and evaluates every score
  fetch_openwaters.py          # downloads a week of local vessel tracks from Open Waters
  calibrate_region.py          # sets a regional alert threshold from those tracks
  evaluate_region.py           # evaluates a model on held-out regional vessels and synthetic anomalies
maritime_ad/                   # shared code: paths, data loading, windowing, anomaly injection
app/
  api.py                       # Flask API: hybrid of reconstruction error and the physics rule (port 5002)
  live_client.py               # streams live AIS from Open Waters to the API and the map (port 5003)
  demo.html                    # live map; open it in a browser
tests/                         # unit tests, plus an end-to-end run of both scripts
docs/
  Maritime-Anomaly-Detection-For-Port-Security.pptx   # project presentation slides
data/  models/  results/       # created locally, not committed
```

---

## 🔁 Reproducing the Model

1. Download `data/datasets.zip` from the dataset repository above (about 290 MB) and extract `datasets/training_set.csv` to `data/training_set.csv`.
2. Train the autoencoder, then the detector:

```bash
python scripts/train_autoencoder.py      # add --sample-vessels 0.2 --epochs 5 for a quick trial run
python scripts/train_detector.py
```

The scripts write the trained files to `models/latest-model/`, which is where `app/api.py` reads them:

| File | Written by | Contents |
|---|---|---|
| `final_data_scaler.pkl` | `train_autoencoder.py` | StandardScaler for the 11 motion features |
| `final_autoencoder_model.keras` | `train_autoencoder.py` | Full autoencoder |
| `gru_encoder.keras` | `train_autoencoder.py` | Encoder half: 10 × 11 window → 32-d latent vector |
| `detector_config.json` | `train_detector.py` | Thresholds for reconstruction error, the physics rule and the hybrid score |

`train_detector.py` also writes `results/detector_metrics.json` and its plots. Run either script with `--help` to see its options. Other hyperparameters are set near the top of each script, and window length, features and paths live in `maritime_ad/config.py`. To use other locations, set `MARITIME_DATA_CSV`, `MARITIME_MODEL_DIR` or `MARITIME_RESULTS_DIR`.

The scripts are split into sections with `# %%` markers, so editors such as VS Code can also run them section by section with plots shown inline.

Run the tests with `pytest`.

### Training on Google Colab

Pick an **L4 GPU** runtime with High RAM, then run these cells. The trained files go to Google Drive, so they survive the runtime.

```python
from google.colab import drive; drive.mount("/content/drive")
!git clone https://github.com/moaahil1110/Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM.git repo
%cd repo
!pip -q install -r requirements.txt
!mkdir -p data && curl -sL -o data/datasets.zip https://media.githubusercontent.com/media/hakola/marine-traffic-modelling/master/data/datasets.zip
!unzip -o -j -q data/datasets.zip datasets/training_set.csv -d data
%env MARITIME_MODEL_DIR=/content/drive/MyDrive/maritime/models/latest-model
%env MARITIME_RESULTS_DIR=/content/drive/MyDrive/maritime/results
!python scripts/train_autoencoder.py
!python scripts/train_detector.py
```

---

## 🛰️ Running the Live Demo

Requires a trained model in `models/latest-model/`. Live AIS comes from [Open Waters AIS](https://openwaters.io/api/ais/), free for personal and non-commercial use, and readable without a token. (aisstream.io, used before, shuts down on 31 December 2026.)

```bash
python app/api.py                                   # terminal 1: API on port 5002
export MARITIME_BBOX="5,72,15,82"                   # optional: minLat,minLon,maxLat,maxLon (default: south India and Sri Lanka)
export OPENWATERS_TOKEN="your-token"                # optional: raises the anonymous limits
python app/live_client.py                           # terminal 2: live stream on port 5003
```

Anonymous access allows one box of up to 100 square degrees. The client keeps one point per vessel every 10 minutes or more, to match the spacing of the training data, and sends the last 11 points to the API. Coverage comes from shore receivers, so it reaches about 40 nautical miles from the coast.

Then open `app/demo.html` in a browser.

### Regional thresholds

The alert threshold is set on Baltic traffic, and it flags more elsewhere. Set one from a week of local traffic instead:

```bash
python scripts/fetch_openwaters.py data/south_india.csv --bbox 5,72,15,82   # about 30 minutes without a token
python scripts/calibrate_region.py south-india data/south_india.csv
MARITIME_REGION=south-india python app/api.py
```

`calibrate_region.py` scores every local window and sets the threshold so the same share of windows is flagged as on the Baltic validation set (0.6%), assuming nearly all local traffic is normal. Pass `--flag-rate` to choose another share. The model and the two score thresholds stay as trained. `/health` shows the region and threshold in use.

With the Baltic model, for south India and Sri Lanka (box `5,72,15,82`, a week to 15 December 2026, 343 ships, 10,503 windows), the Baltic threshold flags 1.9% of windows and the regional threshold is 1.85. Calibrated on half the ships and checked on the other half (20 random splits), it flags 0.65% of the held-out windows, against 1.75% at the Baltic threshold. There are no labelled anomalies for this area, so its effect on recall is unmeasured; the DTU results below show the usual trade-off.

### Fine-tuning on local traffic

Raising the threshold alone can hurt recall severely in regions with slower coastal traffic. Instead, you can fine-tune all 7,947 autoencoder weights on a larger local sample (keeping the base `StandardScaler` fixed and dropping local training windows that contain a physics-breaking GPS glitch at any step):

```bash
cp -r models/latest-model models/baltic-base
python scripts/fetch_openwaters.py data/indian_ocean.csv \
  --bbox 5,72,15,82 --bbox 15,66,25,76 --bbox=-2,97,8,107 --max-per-box 600 --resume
python scripts/finetune_autoencoder.py data/indian_ocean.csv --base-model-dir models/baltic-base
python scripts/train_detector.py
python scripts/calibrate_region.py indian-ocean data/indian_ocean.csv --split val
python scripts/evaluate_region.py data/indian_ocean.csv
```

Use `--bbox=-2,97,8,107` (with `=`) for boxes starting with a negative coordinate so Python's argument parser does not treat it as a flag. Pass `--replay-ratio 1.0` or `2.0` to mix Baltic training windows back into each epoch if preserving Baltic/European ranking matters more than Indian Ocean adaptation. Use `--split val` with `calibrate_region.py` to calibrate on the held-out validation vessels (excluded from gradient updates, though used for early stopping).

---

## 🛠️ Method

### 1. Data Preparation
Each vessel's AIS track is sorted by time and split wherever the vessel goes silent for more than an hour. Each point is then compared with the one before it, giving 11 motion features: time since the last point, reported speed, change in speed, speed implied by the two positions, turn, heading minus course, and the direction actually moved minus the reported course (angles as sine and cosine). None of these depend on where the ship is or which way it points, so a model trained in the Baltic can be applied to other seas. Windows are 10 consecutive points, standardized with statistics from the training vessels only. Vessels are split into train, validation and test sets, so no vessel appears in more than one set. Speeds in the training data are in m/s; live AIS reports knots, and the API converts them.

### 2. Feature Learning
A **Bidirectional GRU Autoencoder** (32-d latent vector) learns to rebuild windows of normal ship movement.

### 3. Anomaly Detection
The served score is a hybrid: the larger of the autoencoder's reconstruction error on a window's last point and a physics rule (m/s by which the reported speed and course disagree with the movement between positions), each divided by its own threshold. All thresholds are the ones with the best F1 on the validation vessels. A **One-Class SVM** on the latent vectors, the paper's original detector, is scored as a benchmark.

---

## 🧪 Evaluation

The model was tested against the following synthetic anomaly patterns:

| Anomaly Type | Description |
|---|---|
| Speed spoof | Reported speed raised by 8-15 m/s over 10 points, while the positions stay as they were |
| Course spoof | Reported course and heading reversed over 10 points of a moving ship |
| Position jump | One position moved 5-20 km off the track |

A window is labelled by its last point, the point the live API judges. Windows that hold an injected point but end on a normal one are left out of the scores, since they are neither clearly normal nor anomalous.

---

## 📊 Results

Full Baltic dataset, 150 epochs on a Colab T4 (the L4 had no free capacity). Test set: 200,000 windows sampled from the 367 test vessels, which were never used for training or thresholds, 3.1% of them anomalous.

| Score | PR-AUC | Precision | Recall | F1 | False alarms on normal windows |
|---|---|---|---|---|---|
| **Hybrid (served by the API)** | **0.908** | 0.775 | **0.955** | 0.855 | 0.9% |
| Physics rule alone | 0.898 | 0.849 | 0.937 | **0.891** | 0.5% |
| Reconstruction error alone | 0.888 | 0.776 | 0.915 | 0.840 | 0.8% |
| One-Class SVM (benchmark) | 0.609 | 0.559 | 0.648 | 0.600 | 1.6% |

The hybrid ranks anomalies best (highest PR-AUC) and catches the most (recall 95.5%), but the physics rule alone has the best F1. All three injected patterns are disagreements between reported and actual motion, which is exactly what the physics rule measures, so this benchmark cannot show what the autoencoder adds beyond it: catching unusual movement that breaks no physical rule. The original paper reported 84.79% F1 (99.20% precision, 74.04% recall) with an earlier version of the code; the numbers above come from the corrected pipeline and are not directly comparable.

### Real anomalies: DTU Danish waters

The [DTU labelled set](https://data.dtu.dk/) (CC BY 4.0) has one day of Danish traffic around a collision on 13 December 2021, with 24 tracks labelled abnormal: the colliding ships, search-and-rescue and law-enforcement boats, and ships forced off course. 335 of its 423 tracks are long enough to score (11 points or more), including all 24 abnormal ones. A track's score is its highest window score.

| Score, Baltic threshold | ROC-AUC | PR-AUC | Recall | Precision | Normal tracks flagged |
|---|---|---|---|---|---|
| Hybrid (served) | 0.856 | 0.486 | 0.83 | 0.30 | 14.8% |
| Reconstruction alone | 0.881 | 0.477 | 0.83 | 0.32 | 13.8% |
| Physics rule alone | 0.839 | 0.455 | 0.50 | 0.46 | 4.5% |

A random guess scores 0.072 PR-AUC. Here the autoencoder matters: it catches 83% of abnormal tracks against 50% for the physics rule, mostly rescue and police boats whose movement is unusual but breaks no physics. The cost is false alarms.

A regional threshold trades some of that recall for fewer false alarms. Averaged over 50 random half splits, calibrating on one half and scoring the other:

| Threshold | Normal tracks flagged | Recall | Precision |
|---|---|---|---|
| Baltic (1.13) | 14.8% | 0.83 | 0.31 |
| Regional, 1% of windows flagged (1.35) | 9.6% | 0.75 | 0.38 |
| Regional, 0.5% of windows flagged (1.61) | 5.7% | 0.68 | 0.49 |
| Regional, 0.2% of windows flagged (2.02) | 2.3% | 0.44 | 0.60 |

With 24 abnormal tracks from one day, each one moves recall by about 4 points.

### Indian Ocean fine-tuning

We downloaded a week of Open Waters tracks (12–19 December 2026) across three boxes — South India/Sri Lanka (`5,72,15,82`), Mumbai/Arabian Sea (`15,66,25,76`), and Malacca/Singapore Strait (`-2,97,8,107`) — giving 1,461 clean vessels split 60/20/20 by vessel (876 train / 93,835 windows after dropping 1,004 last-step physics glitches, 292 validation / 30,676 windows, 293 held-out test / 28,741 windows).

Four 40-epoch fine-tuning variants were compared on Colab T4 High-RAM (`lr=2e-4` with Baltic replay ratios `0`, `1`, `2`, plus `lr=5e-5` with `1:1` replay) and selected strictly on validation metrics. Local-only fine-tuning (`--replay-ratio 0`, `lr=2e-4`) won on validation (Indian Ocean synthetic hybrid PR-AUC 0.707 → 0.776 and Baltic validation F1 0.889 → 0.894, with a small dip in Baltic validation PR-AUC 0.935 → 0.932 and Indian Ocean course-spoof recall 81.1% → 79.7%). Held-out test results across all four datasets:

| Evaluation (Hybrid score, Baltic threshold unless noted) | Baltic base | Fine-tuned (`replay=0`, `lr=2e-4`) | Fine-tuned (`replay=2`, `lr=2e-4`) |
|---|---|---|---|
| **Indian Ocean test** (293 ships) — normal windows flagged | 3.38% | **2.63%** | 3.37% |
| **Indian Ocean test** — synthetic PR-AUC / F1 / course-spoof recall | 0.827 / 0.634 / 59.4% | **0.872 / 0.683** / 52.6% | 0.840 / 0.636 / **60.9%** |
| **Indian Ocean test** (regional val threshold) — F1 / Recall / course-spoof | 0.674 / 54.4% / 0.0% | **0.737 / 62.4%** / 0.0% | 0.730 / 61.9% / 0.0% |
| **South India** (143 ships unseen in train/val*) — normal flagged / F1 | 1.35% / 0.866 | **0.93% / 0.905** | 1.52% / 0.854 |
| **Baltic test** (367 ships) — PR-AUC / F1 / FAR | **0.908** / 0.855 / **0.89%** | 0.890 / **0.856** / 0.92% | 0.907 / 0.853 / 0.96% |
| **DTU Danish waters** (24 real abnormal) — PR-AUC / Caught / Flagged / F1 | 0.486 / **20/24** / 14.8% / 0.44 | 0.447 / 18/24 / **10.9%** / **0.47** | **0.491** / **20/24** / 14.8% / 0.44 |

*\*53 of the 143 South India ships also appear in the Indian Ocean test split (90 are outside `indian_ocean.csv` completely), so those two rows are not independent.*

**Trade-offs and caveats:**
- **Adaptation vs. forgetting:** Local-only fine-tuning (`replay=0`) cuts held-out Indian Ocean false alarms by 22% (31% on the 143 South India ships) and raises synthetic Indian Ocean PR-AUC (+4.4 points) and F1 (+5.0 points) while keeping Baltic F1 unchanged (0.856). The cost is forgetting in European waters: Baltic PR-AUC drops 1.8 points (0.908 → 0.890) and DTU real-label PR-AUC drops 3.9 points (0.486 → 0.447; ROC-AUC 0.856 → 0.852; 18/24 caught vs 20/24, even though DTU F1 rises 0.44 → 0.47 from fewer false alarms).
- **Replay variants:** `2:1` replay (`lr=2e-4`) matches the base on DTU (20/24, PR-AUC 0.491) and nearly matches Baltic PR-AUC (0.907), while giving smaller Indian Ocean gains (PR-AUC 0.827 → 0.840, regional F1 0.674 → 0.730, Baltic-threshold flag rate flat at 3.37%). `1:1` replay (`lr=2e-4`) drops to 19/24 on DTU (Baltic F1 0.851), and `1:1` at `lr=5e-5` lowers Baltic F1 to 0.836.
- **Physics rule and regional threshold:** On Indian Ocean synthetic anomalies, the physics rule alone still achieves a higher F1 (0.780, 1.22% normal flagged) than the fine-tuned hybrid (0.683, 2.63%), but catches only 27.8% of course spoofs vs 52.6% for the fine-tuned hybrid. At the validation-calibrated regional threshold (`3.30` fine-tuned, `3.77` base), course-spoof recall falls to 0% for every model.
- **Experimental limits:** There are no real labelled Indian Ocean anomalies, results come from a single training and injection seed, and `ft_r0_lr2e4` reached its best validation loss at epoch 40 of 40 (so it may not have fully converged). The Colab runs above filtered last-step physics glitches (1,004 windows); `finetune_autoencoder.py` was subsequently tightened to drop windows with a physics glitch at *any* of the 10 steps (5,441 windows on the same split).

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
