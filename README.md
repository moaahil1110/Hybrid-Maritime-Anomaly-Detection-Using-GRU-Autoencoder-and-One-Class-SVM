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
  train_detector.py            # sets the detection thresholds and evaluates every score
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
