# 🤟 Real-Time Sign Language Recognition System

> **Advanced AI-powered ASL alphabet translator with MediaPipe 3D hand tracking, XGBoost classification, real-time HUD telemetry, smart autocomplete, and text-to-speech engine.**

---

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Accuracy 98.63%](https://img.shields.io/badge/Accuracy-98.63%25-brightgreen.svg)
![MediaPipe 3D](https://img.shields.io/badge/Landmarks-63D%20MediaPipe-orange.svg)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-success.svg)
![OpenCV HUD](https://img.shields.io/badge/UI-Futuristic%20HUD-purple.svg)

---

## 📌 Executive Overview

The **Real-Time Sign Language Recognition System** captures live hand gestures via webcam, extracts 63-dimensional 3D landmark coordinates using **Google MediaPipe**, and classifies ASL alphabet signs (`A` through `Z`) in real time using a high-precision **XGBoost** machine learning model.

> [!TIP]
> **Key Highlight**: Achieving **98.63% overall accuracy** across 26 alphabet classes with real-time motion-smoothed target tracking ($128 \times 128$ EMA tracking window) and sub-35ms frame latency.

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    A[📹 Webcam Stream] --> B[🖐️ MediaPipe 3D Hand Tracking]
    B --> C[📐 63D Landmark Normalization]
    C --> D[🎯 128x128 EMA Motion Smoother]
    D --> E[🤖 XGBoost ML Classifier]
    E --> F[📊 Top-5 Probability Engine]
    F --> G[🖥️ Dark-Mode HUD Overlay]
    G --> H[🔤 Smart Autocomplete & Text Buffer]
    H --> I[🔊 Text-to-Speech Voice Output]
```

---

## ⚡ 1. System Requirements & Setup

### Prerequisites

| Requirement | Specification |
| :--- | :--- |
| **Operating System** | Windows 10/11, macOS, or Linux |
| **Python Version** | Python 3.10+ |
| **Hardware** | Standard USB webcam or built-in camera |
| **Key Libraries** | OpenCV, MediaPipe, XGBoost, Scikit-Learn, PyTTSx3 |

### Quick Start Installation

```bash
# Clone or navigate to the project directory
cd project

# Install required dependencies inside virtual environment
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> [!NOTE]
> All primary Python dependencies are pre-configured in `requirements.txt`.

---

## 🖥️ 2. Real-Time Recognition Interface (`inference.py`)

The real-time recognition interface features a futuristic dark-mode **Heads-Up Display (HUD)** overlay, smooth exponential motion tracking, floating toast notifications, top-5 probability gauges, word autocomplete suggestions, text-to-speech output, and custom neon hand skeleton visualization.

### Execution Commands

```bash
# 1. Standard mode (1280x720 window with HD HUD)
.venv\Scripts\python.exe inference.py

# 2. Custom window dimensions and gesture frame size
.venv\Scripts\python.exe inference.py --target-frame-size 128 --window-width 1280 --window-height 720

# 3. Silent mode (Disable Text-to-Speech audio)
.venv\Scripts\python.exe inference.py --no-tts
```

---

### On-Screen Display (HUD) Interface Layout

```
+-----------------------------------------------------------------------------------------------------+
| [⚡ STATUS: Auto-stored sign 'H' (95%)]  (Floating HUD Toast Notification Banner - Center Top)       |
+---------------------------+-----------------------------------+-------------------------------------+
| LIVE RECOGNITION ENGINE   | TOP-5 CANDIDATE DISTRIBUTION      | TELEMETRY & SYSTEM PERFORMANCE      |
| Sign: [ H ]               | #1  H: 95.4% [============      ] | FPS: 32.4 | Latency: 30.8 ms        |
| Confidence: 95.4% [==== ] | #2  E:  3.1% [==             ] | Voice TTS: ENABLED (Press V)        |
| Auto-Store Meter: [====]  | #3  N:  0.8% [=              ] | Tracking : DETECTED (128x128 px)    |
+---------------------------+-----------------------------------+-------------------------------------+
|                                                                                                     |
|                                    ( WEBCAM VIDEO FEED )                                            |
|                                                                                                     |
|                   +-------------------------------------------------------+                         |
|                   |  [ NEON SKELETON, RETICLE CROSSHAIR & 128x128 FRAME ] |                         |
|                   +-------------------------------------------------------+                         |
|                                                                                                     |
+-----------------------------------------------------------------------------------------------------+
| ADVANCED OUTPUT DATA CONSOLE & SPEECH ENGINE                          Length: 11 chars | 2 words    |
| Stored Output: [ H E L L O  W O R L | ] (Dynamic Blinking Cursor)                                  |
| Word Suggestions (Press 1-3 to insert): [1] WORLD  [2] WORK  [3] WORD                               |
| Controls: [SPACE] Space | [BKSP] Delete | [X] Clear | [V] Speak | [1-3] Select | [T] Top5 | [Q] Quit |
+-----------------------------------------------------------------------------------------------------+
```

#### HUD Component Breakdown

1. **Floating HUD Toast Banner**: Displays animated notification alerts (e.g. `[STATUS: Completed word: 'WORLD']`) at the top center.
2. **Live Recognition Engine**: Shows real-time letter prediction (`A`–`Z`), confidence gauge, and auto-store hold progress.
3. **Top-5 Candidate Distribution Panel**: Displays live probability distribution charts (toggle with `T`).
4. **System Telemetry Panel**: Monitors live FPS, frame latency (ms), voice engine state, and tracking status.
5. **Dynamic 128x128 Gesture Target Frame**:
   - **EMA Target Tracking**: Exponential Moving Average filter eliminates jitter for smooth hand tracking.
   - **Reticle Crosshair & Radial Ring**: Center target crosshairs with radial hold gauge and capture pulse animation.
   - **Perimeter Progress Gauge**: Border progress gauge ($0\% \rightarrow 100\%$) indicating auto-store progress.
6. **Console & Speech Engine**: Displays accumulated text buffer with blinking cursor (`|`), autocomplete word chips (`[1]`, `[2]`, `[3]`), and voice readout status.

---

### Interactive Keyboard Controls

| Key | Control | Function / Description |
| :---: | :--- | :--- |
| <kbd>SPACE</kbd> | **Append Space** | Inserts a space character into the output text buffer. |
| <kbd>BACKSPACE</kbd> / <kbd>C</kbd> | **Delete Character** | Removes the last typed character from the text buffer. |
| <kbd>X</kbd> | **Clear Buffer** | Clears the entire output text console. |
| <kbd>V</kbd> / <kbd>ENTER</kbd> | **Speak Text (TTS)** | Triggers Windows text-to-speech engine to read text aloud. |
| <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> | **Autocomplete** | Selects word candidate #1, #2, or #3 to auto-complete current word. |
| <kbd>T</kbd> | **Toggle Top-5 Panel** | Shows or hides the Top-5 probability distribution HUD box. |
| <kbd>K</kbd> | **Toggle Neon Mesh** | Switches between futuristic multi-color neon finger mesh and standard rendering. |
| <kbd>Q</kbd> | **Quit App** | Gracefully closes video capture and terminates the HUD interface. |

---

## 🤖 3. Model Training & Pipeline (`train.py`)

The machine learning pipeline trains an **XGBoost Classifier** tuned via **RandomizedSearchCV** and validated with **5-Fold Stratified Cross-Validation**.

```bash
# Execute training with 3D landmarks (x, y, z) and 20 randomized search iterations
.venv\Scripts\python.exe train.py --use-z --search-iterations 20
```

### Command Line Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--data` | `landmarks.csv` | Path to dataset CSV containing normalized landmark features. |
| `--model` | `xgboost` | Classifier architecture (`xgboost`, `gradient_boosting`, `random_forest`, `mlp`). |
| `--use-z` | `False` | Enables 63-dimensional 3D features `(x, y, z)` instead of 2D `(x, y)`. |
| `--augment` | `2` | Number of synthetic augmented variants per sample (rotation/jitter). |
| `--cv-splits` | `5` | Stratified K-Fold cross-validation split count. |
| `--search-iterations` | `20` | Randomized hyperparameter tuning trials. |
| `--output-model` | `sign_language_model.joblib` | Target export path for binary model artifact. |
| `--confusion-matrix` | `confusion_matrix.png` | Output path for confusion matrix visualization plot. |

---

## 📸 4. Custom Data Collection (`data_collection.py`)

Collect custom landmark dataset samples directly via webcam to train new signs or adapt to new users:

```bash
# Capture custom landmark dataset for sign 'A' with 3D coordinate support
.venv\Scripts\python.exe data_collection.py --label A --use-z --output landmarks.csv
```

### Collection Controls

> [!IMPORTANT]
> * Press <kbd>R</kbd> to toggle sample recording **ON / OFF** (captures 1 landmark frame every 3 camera ticks).
> * Press <kbd>Q</kbd> to quit capture mode and automatically append features to the dataset CSV file.

---

## 📊 5. Performance & Accuracy Metrics

Evaluation results across **26 ASL Alphabet Classes (`A`–`Z`)**:

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Overall Accuracy** | **`98.63%`** | Evaluated on out-of-fold stratified test sets |
| **Macro F1-Score** | **`98.27%`** | Balanced evaluation across all 26 classes |
| **Weighted F1-Score** | **`98.63%`** | Class-weighted average F1 performance |
| **Perfect Classes (100% F1)** | `G`, `L`, `P` | Zero misclassifications recorded |

---

### Confusion Matrix Plot

![Confusion Matrix](file:///D:/OneDrive/Desktop/project/confusion_matrix.png)

---

## 📁 6. Project Artifacts & Resources

* 🧠 **Trained Model Artifact**: [sign_language_model.joblib](file:///D:/OneDrive/Desktop/project/sign_language_model.joblib)
* 📈 **Confusion Matrix Plot**: [confusion_matrix.png](file:///D:/OneDrive/Desktop/project/confusion_matrix.png)
* 📑 **Landmark Feature Dataset**: [landmarks.csv](file:///D:/OneDrive/Desktop/project/landmarks.csv)
* 💻 **Inference Engine**: [inference.py](file:///D:/OneDrive/Desktop/project/inference.py)
* 🏋️ **Model Trainer**: [train.py](file:///D:/OneDrive/Desktop/project/train.py)
* 📷 **Data Recorder**: [data_collection.py](file:///D:/OneDrive/Desktop/project/data_collection.py)
* ⚙️ **Utilities & HUD Engine**: [sign_language_utils.py](file:///D:/OneDrive/Desktop/project/sign_language_utils.py)

