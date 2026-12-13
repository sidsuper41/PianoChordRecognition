import numpy as np

from .common import CLASSES


def classification_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or len(y_true) == 0:
        raise ValueError("Metrics need equally sized nonempty label vectors.")
    n_classes = len(CLASSES)
    if np.any((y_true < 0) | (y_true >= n_classes) | (y_pred < 0) | (y_pred >= n_classes)):
        raise ValueError("Label outside the six-class range.")
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    predicted = cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(n_classes), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(n_classes), where=support > 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(n_classes), where=precision+recall > 0)
    return {
        "accuracy": float(tp.sum()/len(y_true)), "macro_f1": float(f1.mean()),
        "confusion_matrix": cm.tolist(), "images": len(y_true),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(CLASSES)},
    }


def select_threshold(y_true, probs, target_accuracy=0.90, min_coverage=0.50):
    y_true = np.asarray(y_true, int)
    probs = np.asarray(probs, float)
    prediction = probs.argmax(1)
    confidence = probs.max(1)
    thresholds = sorted(set([0.0, *confidence.tolist()]))
    rows = []
    for threshold in thresholds:
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        accuracy = float((prediction[accepted] == y_true[accepted]).mean()) if accepted.any() else None
        rows.append({"threshold": float(threshold), "coverage": coverage, "accuracy": accuracy})
    valid_thresholds = [r for r in rows if r["coverage"] >= min_coverage and r["accuracy"] >= target_accuracy]
    if valid_thresholds:
        best = max(valid_thresholds, key=lambda r: (r["coverage"], -r["threshold"]))
        status = "validation_target_met"
    else:
        best = {"threshold": 1.000001, "coverage": 0.0, "accuracy": None}
        status = "validation_target_not_met"
    return {**best, "status": status, "target_accuracy": target_accuracy,
            "min_coverage": min_coverage,
            "note": "This is a validation operating point, not a guarantee or probability calibration."}


def selective_metrics(y_true, probs, threshold):
    y_true = np.asarray(y_true, int)
    probs = np.asarray(probs, float)
    accepted = probs.max(1) >= threshold
    return {
        "coverage": float(accepted.mean()), "accepted": int(accepted.sum()), "uncertain": int((~accepted).sum()),
        "accepted_accuracy": float((probs[accepted].argmax(1) == y_true[accepted]).mean()) if accepted.any() else None,
    }


def grouped_metrics(rows, probs):
    y_true = np.array([r["label"] for r in rows])
    probs = np.asarray(probs)
    sessions = {}
    for name in sorted({r["session"] for r in rows}):
        mask = np.array([r["session"] == name for r in rows])
        sessions[name] = classification_metrics(y_true[mask], probs[mask].argmax(1))
    clips = sorted({r["clip_id"] for r in rows})
    clip_labels, clip_preds = [], []
    for name in clips:
        mask = np.array([r["clip_id"] == name for r in rows])
        labels = np.unique(y_true[mask])
        if len(labels) != 1:
            raise ValueError("A clip contains more than one ground-truth chord.")
        clip_labels.append(int(labels[0]))
        clip_preds.append(int(probs[mask].mean(0).argmax()))
    return {"per_session": sessions, "clip_level": classification_metrics(clip_labels, clip_preds),
            "note": "Frames within a clip/session are correlated; frame count is not an independent sample count."}
