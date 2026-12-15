"""
AAMI-style evaluation metrics for heartbeat classification.

Follows the reporting used in inter-patient MIT-BIH papers
(de Chazal et al. 2004, AAMI EC57):

- Se  (sensitivity)            = TP / (TP + FN)
- +P  (positive predictivity)  = TP / (TP + FP)
- Spec (specificity)           = TN / (TN + FP)
- FPR (false positive rate)    = FP / (FP + TN)
- F1                           = 2 * Se * +P / (Se + +P)

S is reported as SVEB and V as VEB.
Q is never part of the macro averages.
"""

import numpy as np
import pandas as pd


AAMI_NAMES = {
    "N": "Normal",
    "S": "SVEB",
    "V": "VEB",
    "F": "Fusion",
    "Q": "Unknown",
}


def safe_divide(numerator, denominator):

    if denominator == 0:
        return 0.0

    return float(numerator) / float(denominator)


def confusion_counts(y_true, y_pred, num_classes):

    """
    Confusion matrix: rows = true class, columns = predicted.
    """

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred have different lengths."
        )

    cm = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    np.add.at(cm, (y_true, y_pred), 1)

    return cm


def aami_class_metrics(y_true, y_pred, class_names):

    """
    Per-class AAMI metrics as a DataFrame (one row per class).
    """

    num_classes = len(class_names)

    cm = confusion_counts(y_true, y_pred, num_classes)

    total = int(cm.sum())

    rows = []

    for index, class_name in enumerate(class_names):

        tp = int(cm[index, index])
        fn = int(cm[index, :].sum() - tp)
        fp = int(cm[:, index].sum() - tp)
        tn = total - tp - fn - fp

        sensitivity = safe_divide(tp, tp + fn)
        positive_predictivity = safe_divide(tp, tp + fp)

        rows.append({
            "class": class_name,
            "aami_name": AAMI_NAMES.get(class_name, class_name),
            "support": tp + fn,
            "TP": tp,
            "FN": fn,
            "FP": fp,
            "TN": tn,
            "Se": sensitivity,
            "+P": positive_predictivity,
            "Spec": safe_divide(tn, tn + fp),
            "FPR": safe_divide(fp, fp + tn),
            "F1": safe_divide(
                2 * sensitivity * positive_predictivity,
                sensitivity + positive_predictivity
            ),
        })

    return pd.DataFrame(rows)


def aami_summary(y_true, y_pred, class_names):

    """
    Overall metrics. Macro averages use N, S, V and F only.
    """

    class_metrics = aami_class_metrics(
        y_true,
        y_pred,
        class_names
    )

    eval_rows = class_metrics[
        class_metrics["class"] != "Q"
    ]

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    by_class = class_metrics.set_index("class")

    summary = {
        "samples": int(len(y_true)),
        "accuracy": safe_divide(
            int((y_true == y_pred).sum()),
            len(y_true)
        ),
        "macro_se_without_q": float(eval_rows["Se"].mean()),
        "macro_ppv_without_q": float(eval_rows["+P"].mean()),
        "macro_f1_without_q": float(eval_rows["F1"].mean()),
    }

    for class_name in ["S", "V"]:

        if class_name in by_class.index:

            prefix = AAMI_NAMES[class_name].lower()

            summary[f"{prefix}_se"] = float(
                by_class.loc[class_name, "Se"]
            )

            summary[f"{prefix}_ppv"] = float(
                by_class.loc[class_name, "+P"]
            )

            summary[f"{prefix}_fpr"] = float(
                by_class.loc[class_name, "FPR"]
            )

            summary[f"{prefix}_f1"] = float(
                by_class.loc[class_name, "F1"]
            )

    return summary, class_metrics


def errors_by_record(predictions_df, class_names):

    """
    Per-record table of support, correct beats and errors
    for each true class. predictions_df needs the columns
    record, true_label and predicted_label.
    """

    rows = []

    for record, group in predictions_df.groupby("record"):

        row = {
            "record": record,
            "beats": len(group),
            "errors": int(
                (group["true_label"] != group["predicted_label"]).sum()
            ),
        }

        for class_name in class_names:

            subset = group[group["true_label"] == class_name]

            row[f"{class_name}_beats"] = len(subset)

            row[f"{class_name}_correct"] = int(
                (subset["predicted_label"] == class_name).sum()
            )

            row[f"predicted_as_{class_name}_wrongly"] = int(
                (
                    (group["predicted_label"] == class_name)
                    & (group["true_label"] != class_name)
                ).sum()
            )

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values("errors", ascending=False)
        .reset_index(drop=True)
    )
