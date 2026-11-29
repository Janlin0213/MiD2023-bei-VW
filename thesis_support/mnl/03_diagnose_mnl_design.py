"""Diagnose support, VIF, and generic-parameter rank of four saved MNL designs."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / "output" / "mnl"
DESIGN_DIR = ROOT / "design" / "log_time"
OUTPUT_DIR = ROOT / "diagnostics" / "log_time"
MODELS = [
    ("WEEKDAY", "V1", "weekday_v1.csv"),
    ("WEEKDAY", "V2", "weekday_v2.csv"),
    ("WEEKEND", "V1", "weekend_v1.csv"),
    ("WEEKEND", "V2", "weekend_v2.csv"),
]
SUPPORT_TOLERANCE = 1e-12
VIF_SINGULAR_TOLERANCE = 1e-12  # Relative to the largest correlation singular value.


def diagnose(day: str, model: str, path: Path, terms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    names = terms["TERM"].tolist()
    d21_names = [f"D21__{name}" for name in names]
    d31_names = [f"D31__{name}" for name in names]
    required = {"CHOICE_ID", "H_ID", "AV_3", *d21_names, *d31_names}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    if frame["CHOICE_ID"].eq("").any() or not frame["CHOICE_ID"].is_unique:
        raise ValueError(f"{path.name} has missing or duplicate CHOICE_ID")
    if frame["H_ID"].eq("").any() or not frame["AV_3"].isin(["0", "1"]).all():
        raise ValueError(f"{path.name} has invalid H_ID or AV_3 metadata")

    d21 = frame[d21_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    d31 = frame[d31_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(d21).all() or not np.isfinite(d31).all():
        raise ValueError(f"{path.name} has missing or nonfinite contrasts")
    available_3 = frame["AV_3"].eq("1").to_numpy()
    if not (d31[~available_3] == 0).all():
        raise ValueError(f"{path.name} has nonzero D31 contrasts for unavailable Car 3")

    # One column per generic coefficient; two-car observations contribute no D31 row.
    x = np.vstack([d21, d31[available_3]])
    if x.shape != (len(frame) + int(available_3.sum()), len(names)):
        raise AssertionError("Incorrect stacked generic-parameter matrix dimensions")
    informative = (np.abs(d21) > SUPPORT_TOLERANCE) | (
        available_3[:, None] & (np.abs(d31) > SUPPORT_TOLERANCE)
    )
    support_counts = informative.sum(axis=0)
    household_ids = frame["H_ID"].to_numpy()
    household_counts = [pd.Index(household_ids[informative[:, i]]).nunique()
                        for i in range(len(names))]
    support = terms.copy()
    support.insert(1, "DAY_TYPE", day)
    support["N_SUPPORT_OCCASIONS"] = support_counts
    support["N_SUPPORT_HOUSEHOLDS"] = household_counts
    support["SUPPORT_PERCENT"] = 100 * support_counts / len(frame)
    support["SUPPORT_FLAG"] = np.where(support_counts < 30, "LOW", "OK")

    means = x.mean(axis=0)
    deviations = x - means
    standard_deviations = np.sqrt(np.mean(deviations * deviations, axis=0))
    nonconstant = standard_deviations > 0
    vif_values = np.full(len(names), np.nan)
    if nonconstant.any():
        standardized = deviations[:, nonconstant] / standard_deviations[nonconstant]
        correlation = (standardized.T @ standardized) / len(x)
        singular_values = np.linalg.svd(correlation, compute_uv=False)
        stable = (singular_values[-1]
                  > VIF_SINGULAR_TOLERANCE * singular_values[0])
        if stable:
            try:
                diagonal = np.diag(np.linalg.inv(correlation))
                if np.isfinite(diagonal).all() and (diagonal >= 1 - 1e-8).all():
                    vif_values[nonconstant] = diagonal
            except np.linalg.LinAlgError:
                pass
    vif_flags = np.where(np.isnan(vif_values), "UNDEFINED",
                         np.where(vif_values >= 10, "HIGH",
                                  np.where(vif_values >= 5, "MODERATE", "LOW")))
    vif = terms.copy()
    vif.insert(1, "DAY_TYPE", day)
    vif["VIF"] = vif_values
    vif["VIF_FLAG"] = vif_flags

    # Scale columns for rank only. NumPy's standard relative SVD tolerance is used.
    norms = np.linalg.norm(x, axis=0)
    scaled = x / np.where(norms > 0, norms, 1)
    singular_values = np.linalg.svd(scaled, compute_uv=False)
    rank_tolerance = singular_values[0] * max(scaled.shape) * np.finfo(float).eps
    rank = int((singular_values > rank_tolerance).sum())
    summary = {
        "MODEL": model, "DAY_TYPE": day,
        "N_OCCASIONS": len(frame), "N_HOUSEHOLDS": frame["H_ID"].nunique(),
        "N_PARAMETERS": len(names), "MATRIX_RANK": rank,
        "FULL_RANK": rank == len(names),
        "N_ZERO_SUPPORT_TERMS": int((support_counts == 0).sum()),
        "N_LOW_SUPPORT_TERMS": int(support["SUPPORT_FLAG"].eq("LOW").sum()),
        "N_VIF_GE_5": int(np.sum(vif_values >= 5)),
        "N_VIF_GE_10": int(np.sum(vif_values >= 10)),
        "N_VIF_UNDEFINED": int(np.isnan(vif_values).sum()),
        "MAX_VIF": float(np.nanmax(vif_values)) if np.isfinite(vif_values).any() else np.nan,
    }
    return support, vif, summary


def main() -> None:
    dictionary = pd.read_csv(DESIGN_DIR / "design_terms.csv",
                             dtype=str, keep_default_na=False)
    required = {"MODEL", "TERM", "TERM_TYPE", "CONTEXT", "VEHICLE"}
    if not required <= set(dictionary):
        raise ValueError(f"design_terms.csv is missing columns: {sorted(required - set(dictionary))}")
    if dictionary.duplicated(["MODEL", "TERM"]).any():
        raise ValueError("design_terms.csv has duplicate generic model terms")
    if not dictionary["TERM_TYPE"].isin(["VEHICLE_MAIN", "CONTEXT_INTERACTION"]).all():
        raise ValueError("design_terms.csv has an unknown TERM_TYPE")

    support_tables, vif_tables, summary_rows = [], [], []
    for day, model, filename in MODELS:
        terms = dictionary.loc[dictionary["MODEL"].eq(model), list(required)].copy()
        terms = terms[["MODEL", "TERM", "TERM_TYPE", "CONTEXT", "VEHICLE"]]
        expected = 114 if model == "V1" else 76
        if len(terms) != expected:
            raise ValueError(f"{model} has {len(terms)} generic terms; expected {expected}")
        support, vif, summary = diagnose(day, model, DESIGN_DIR / filename, terms)
        support_tables.append(support)
        vif_tables.append(vif)
        summary_rows.append(summary)

    support_output = pd.concat(support_tables, ignore_index=True)
    vif_output = pd.concat(vif_tables, ignore_index=True)
    summary_output = pd.DataFrame(summary_rows)
    if len(summary_output) != 4 or len(support_output) != 380 or len(vif_output) != 380:
        raise AssertionError("Diagnostics do not cover all four complete models")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    support_output.to_csv(OUTPUT_DIR / "interaction_support.csv", index=False)
    vif_output.to_csv(OUTPUT_DIR / "vif.csv", index=False)
    summary_output.to_csv(OUTPUT_DIR / "diagnostics_summary.csv", index=False)
    print(summary_output.to_string(index=False))
    for (day, model), group in support_output.groupby(["DAY_TYPE", "MODEL"], sort=False):
        interactions = group.loc[group["TERM_TYPE"].eq("CONTEXT_INTERACTION")]
        least = interactions.nsmallest(1, "N_SUPPORT_OCCASIONS").iloc[0]
        print(f"{day} {model}: least-supported interaction "
              f"{least['TERM']} ({least['N_SUPPORT_OCCASIONS']} occasions)")
    print(f"Saved diagnostics to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
