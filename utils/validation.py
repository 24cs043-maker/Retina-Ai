import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score, roc_auc_score

TARGETS = {
    "sensitivity": 0.95,
    "specificity": 0.90,
    "roc_auc": 0.95,
    "quadratic_kappa": 0.85,
}


def evaluate(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if (
        y.ndim != 1
        or not np.isin(y, range(5)).all()
        or p.shape != (len(y), 5)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1, atol=1e-4)
        or len(set(y >= 2)) != 2
    ):
        raise ValueError(
            "Supply valid grades, normalized probabilities and both referral classes."
        )
    s = p[:, 2:].sum(axis=1)
    tn, fp, fn, tp = confusion_matrix(y >= 2, s >= 0.5, labels=[False, True]).ravel()
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(np.sum((conf - correct)[bins == i])) for i in range(10)) / len(y)
    cm = confusion_matrix(y, p.argmax(axis=1), labels=list(range(5)))
    recalls = [
        float(row[i] / row.sum()) if row.sum() else None for i, row in enumerate(cm)
    ]
    precisions = [
        float(row[i] / row.sum()) if row.sum() else None for i, row in enumerate(cm.T)
    ]
    return dict(
        n=len(y),
        grade_recall=recalls,
        grade_precision=precisions,
        mild_correct=int(cm[1, 1]),
        mild_total=int(cm[1].sum()),
        normal_to_mild=int(cm[0, 1]),
        mild_to_normal=int(cm[1, 0]),
        sensitivity=float(tp / (tp + fn)),
        specificity=float(tn / (tn + fp)),
        roc_auc=float(roc_auc_score(y >= 2, s)),
        quadratic_kappa=float(
            cohen_kappa_score(
                y, p.argmax(axis=1), weights="quadratic", labels=list(range(5))
            )
        ),
        accuracy=float(correct.mean()),
        ece=float(ece),
        brier=float(np.mean((s - (y >= 2)) ** 2)),
        confusion_matrix=cm.tolist(),
    )
