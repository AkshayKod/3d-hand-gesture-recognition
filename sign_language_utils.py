from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - exercised only when xgboost is absent
    XGBClassifier = None
    HAS_XGBOOST = False


LANDMARK_COUNT = 21
LANDMARK_COLUMNS_2D = [f"{axis}{idx}" for idx in range(LANDMARK_COUNT) for axis in ("x", "y")]
LANDMARK_COLUMNS_3D = [f"{axis}{idx}" for idx in range(LANDMARK_COUNT) for axis in ("x", "y", "z")]


@dataclass
class TrainingArtifacts:
    model: BaseEstimator
    label_encoder: LabelEncoder
    use_z: bool
    feature_columns: List[str]
    model_name: str


def landmarks_to_array(hand_landmarks, use_z: bool = True) -> np.ndarray:
    dims = 3 if use_z else 2
    points = []
    for landmark in hand_landmarks.landmark:
        coords = [landmark.x, landmark.y]
        if use_z:
            coords.append(landmark.z)
        points.append(coords)
    return np.asarray(points, dtype=np.float32).reshape(LANDMARK_COUNT, dims)


def normalize_landmarks(landmarks: np.ndarray, use_z: bool = True) -> np.ndarray:
    normalized = np.asarray(landmarks, dtype=np.float32).copy()
    wrist = normalized[0].copy()
    normalized[:, :2] -= wrist[:2]
    if use_z and normalized.shape[1] > 2:
        normalized[:, 2] -= wrist[2]

    xy = normalized[:, :2]
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    bbox_scale = float(np.linalg.norm(max_xy - min_xy))
    hand_scale = float(np.linalg.norm(normalized[9, :2] - normalized[0, :2]))
    scale = max(bbox_scale, hand_scale, 1e-6)
    normalized /= scale
    return normalized.reshape(-1)


def augment_landmarks(
    landmarks: np.ndarray,
    use_z: bool = True,
    num_augments: int = 3,
    rotation_range: Tuple[float, float] = (-12.0, 12.0),
    scale_range: Tuple[float, float] = (0.92, 1.08),
    noise_std: float = 0.01,
) -> List[np.ndarray]:
    augmented = []
    dims = landmarks.shape[1]

    for _ in range(num_augments):
        sample = landmarks.copy()
        angle = np.deg2rad(np.random.uniform(*rotation_range))
        scale = np.random.uniform(*scale_range)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
            dtype=np.float32,
        )
        sample[:, :2] = (sample[:, :2] @ rotation.T) * scale
        sample[:, :2] += np.random.normal(0.0, noise_std, size=(LANDMARK_COUNT, 2)).astype(np.float32)
        if use_z and dims > 2:
            sample[:, 2] = (sample[:, 2] * scale) + np.random.normal(
                0.0,
                noise_std * 0.5,
                size=(LANDMARK_COUNT,),
            ).astype(np.float32)
        augmented.append(sample)
    return augmented


def get_feature_columns(use_z: bool) -> List[str]:
    return LANDMARK_COLUMNS_3D if use_z else LANDMARK_COLUMNS_2D


def build_estimator(name: str, random_state: int = 42) -> Tuple[BaseEstimator, Dict[str, Sequence]]:
    if name == "xgboost":
        if not HAS_XGBOOST:
            raise ImportError("xgboost is not installed. Install it or choose another model.")
        estimator = XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
        param_grid = {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [3, 5, 7],
            "classifier__learning_rate": [0.03, 0.1, 0.2],
            "classifier__subsample": [0.8, 0.9, 1.0],
            "classifier__colsample_bytree": [0.8, 0.9, 1.0],
        }
    elif name == "gradient_boosting":
        estimator = GradientBoostingClassifier(random_state=random_state)
        param_grid = {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__learning_rate": [0.03, 0.1, 0.2],
            "classifier__max_depth": [2, 3, 4],
            "classifier__subsample": [0.8, 0.9, 1.0],
        }
    elif name == "random_forest":
        estimator = RandomForestClassifier(random_state=random_state, n_jobs=-1)
        param_grid = {
            "classifier__n_estimators": [200, 400, 600],
            "classifier__max_depth": [None, 10, 20, 30],
            "classifier__min_samples_split": [2, 4, 8],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", "log2", None],
        }
    elif name == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            early_stopping=True,
            random_state=random_state,
        )
        param_grid = {
            "classifier__hidden_layer_sizes": [(128, 64), (256, 128), (128,)],
            "classifier__alpha": [1e-5, 1e-4, 1e-3],
            "classifier__learning_rate_init": [1e-4, 1e-3, 1e-2],
            "classifier__batch_size": [16, 32, 64],
        }
    else:
        raise ValueError(f"Unsupported model: {name}")

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )
    return pipeline, param_grid


def load_dataset(csv_path: str | Path, use_z: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(csv_path)
    if data.empty:
        raise ValueError(
            f"Dataset at '{csv_path}' contains no data rows. "
            "Please collect samples using data_collection.py or provide a populated CSV file."
        )
    feature_columns = get_feature_columns(use_z)
    required_columns = set(feature_columns + ["label"])
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    features = data[feature_columns].to_numpy(dtype=np.float32)
    labels = data["label"].to_numpy()
    return features, labels


def maybe_augment_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    use_z: bool = True,
    num_augments: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    if num_augments <= 0:
        return features, labels

    dims = 3 if use_z else 2
    augmented_features = [features]
    augmented_labels = [labels]

    for feature, label in zip(features, labels):
        reshaped = feature.reshape(LANDMARK_COUNT, dims)
        # Double augmentation for sensitive gestures like K, V, U, P
        extra_aug = (num_augments * 2) if label in {"K", "V", "U", "P", "R"} else num_augments
        variants = augment_landmarks(
            reshaped,
            use_z=use_z,
            num_augments=extra_aug,
            rotation_range=(-20.0, 20.0),
            scale_range=(0.88, 1.12),
            noise_std=0.012,
        )
        flattened = [normalize_landmarks(sample, use_z=use_z) for sample in variants]
        augmented_features.append(np.asarray(flattened, dtype=np.float32))
        augmented_labels.append(np.asarray([label] * len(flattened)))

    return np.vstack(augmented_features), np.concatenate(augmented_labels)


def train_model(
    features: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    search_iterations: int = 20,
    cv_splits: int = 5,
    random_state: int = 42,
) -> Tuple[BaseEstimator, LabelEncoder, Dict[str, object]]:
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    estimator, param_distributions = build_estimator(model_name, random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=search_iterations,
        scoring="f1_macro",
        n_jobs=-1,
        cv=cv,
        random_state=random_state,
        refit=True,
    )
    search.fit(features, encoded_labels)

    best_model = search.best_estimator_
    predictions = cross_val_predict(best_model, features, encoded_labels, cv=cv, n_jobs=-1)
    report = classification_report(
        encoded_labels,
        predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    summary = {
        "best_params": search.best_params_,
        "best_score": float(search.best_score_),
        "classification_report": report,
        "cv_predictions": predictions,
        "encoded_labels": encoded_labels,
    }
    return best_model, label_encoder, summary


def save_artifacts(artifacts: TrainingArtifacts, output_path: str | Path) -> None:
    payload = {
        "model": artifacts.model,
        "label_encoder": artifacts.label_encoder,
        "use_z": artifacts.use_z,
        "feature_columns": artifacts.feature_columns,
        "model_name": artifacts.model_name,
    }
    joblib.dump(payload, output_path)


def load_artifacts(model_path: str | Path) -> TrainingArtifacts:
    payload = joblib.load(model_path)
    return TrainingArtifacts(
        model=payload["model"],
        label_encoder=payload["label_encoder"],
        use_z=payload["use_z"],
        feature_columns=payload["feature_columns"],
        model_name=payload["model_name"],
    )


class PredictionSmoother:
    def __init__(self, window_size: int = 7) -> None:
        self.window_size = window_size
        self.labels: Deque[str] = deque(maxlen=window_size)
        self.confidences: Deque[float] = deque(maxlen=window_size)

    def update(self, label: str, confidence: float) -> Tuple[str, float]:
        self.labels.append(label)
        self.confidences.append(confidence)
        counts = Counter(self.labels)
        stable_label = counts.most_common(1)[0][0]
        stable_confidences = [
            conf for pred_label, conf in zip(self.labels, self.confidences) if pred_label == stable_label
        ]
        stable_confidence = float(np.mean(stable_confidences)) if stable_confidences else float(confidence)
        return stable_label, stable_confidence


# Hand skeleton color mapping (BGR tuples for OpenCV)
HAND_FINGER_CONNECTIONS = {
    "THUMB": ([(0, 1), (1, 2), (2, 3), (3, 4)], (255, 255, 0)),        # Cyan
    "INDEX": ([(0, 5), (5, 6), (6, 7), (7, 8)], (0, 255, 128)),        # Neon Green
    "MIDDLE": ([(0, 9), (9, 10), (10, 11), (11, 12)], (0, 220, 255)),   # Bright Gold/Yellow
    "RING": ([(0, 13), (13, 14), (14, 15), (15, 16)], (255, 100, 220)), # Purple
    "PINKY": ([(0, 17), (17, 18), (18, 19), (19, 20)], (255, 50, 150)),# Magenta
    "PALM": ([(5, 9), (9, 13), (13, 17)], (180, 180, 180)),             # Light Gray
}


def speak_text(text: str) -> None:
    """Asynchronously speaks text using Windows System.Speech synthesizer."""
    import subprocess
    import threading

    def _speak_worker(msg: str):
        if not msg.strip():
            return
        # Clean text for powershell execution
        clean_msg = msg.replace('"', '').replace("'", "").strip()
        ps_script = f'Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak("{clean_msg}");'
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                creationflags=0x08000000 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
                timeout=5,
            )
        except Exception:
            pass

    threading.Thread(target=_speak_worker, args=(text,), daemon=True).start()


class WordAutoComplete:
    """Intelligent dictionary autocomplete engine for sign language output."""

    DEFAULT_WORDS = [
        "A", "ABOUT", "ALL", "ALSO", "AND", "ANY", "ARE", "AS", "AT", "BACK",
        "BE", "BECAUSE", "BEFORE", "BEST", "BETTER", "BIG", "BOY", "BUT", "BY",
        "CAN", "COME", "COMPUTER", "DATA", "DAY", "DO", "DREAM", "EACH", "EVEN",
        "FAST", "FEEL", "FIRST", "FOR", "FRIEND", "FROM", "GET", "GIVE", "GO",
        "GOOD", "GREAT", "HAND", "HAPPY", "HARD", "HAVE", "HE", "HELLO", "HELP",
        "HER", "HERE", "HIGH", "HIM", "HIS", "HOME", "HOW", "I", "IF", "IN",
        "INTO", "IS", "IT", "ITS", "JUST", "KNOW", "LANGUAGE", "LEARN", "LIKE",
        "LOOK", "LOVE", "MAKE", "MAN", "MANY", "ME", "MORE", "MORNING", "MOST",
        "MY", "NAME", "NEW", "NIGHT", "NO", "NOT", "NOW", "OF", "ON", "ONE",
        "ONLY", "OR", "OTHER", "OUR", "OUT", "OVER", "PEOPLE", "PLEASE", "PROJECT",
        "PYTHON", "QUICK", "READ", "REAL", "RIGHT", "SAY", "SEE", "SHE", "SIGN",
        "SO", "SOME", "SPEED", "STOP", "SYSTEM", "TAKE", "TELL", "THAN", "THANK",
        "THAT", "THE", "THEIR", "THEM", "THEN", "THERE", "THESE", "THEY", "THINK",
        "THIS", "TIME", "TO", "TWO", "UP", "US", "USE", "VERY", "WANT", "WAY",
        "WE", "WELL", "WHAT", "WHEN", "WHERE", "WHICH", "WHO", "WILL", "WITH",
        "WORD", "WORK", "WORLD", "WOULD", "WRITE", "YES", "YOU", "YOUR", "ZERO"
    ]

    def __init__(self, custom_words: List[str] | None = None) -> None:
        words = set(self.DEFAULT_WORDS)
        if custom_words:
            words.update([w.upper() for w in custom_words])
        self.words = sorted(list(words))

    def suggest(self, text_buffer: str, top_k: int = 3) -> List[str]:
        if not text_buffer.strip():
            return []

        tokens = text_buffer.upper().split(" ")
        current_prefix = tokens[-1]
        if not current_prefix:
            return []

        # Find prefix matches
        prefix_matches = [w for w in self.words if w.startswith(current_prefix) and w != current_prefix]
        
        # Prioritize shorter words closer to prefix length
        prefix_matches.sort(key=lambda w: (len(w), w))
        return prefix_matches[:top_k]

    def apply_completion(self, text_buffer: str, completion_word: str) -> str:
        tokens = text_buffer.split(" ")
        tokens[-1] = completion_word
        return " ".join(tokens) + " "

