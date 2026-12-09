"""Prepare four full-interaction RQ2/RQ3 MNL designs from the encoded master."""

from pathlib import Path

import numpy as np
import pandas as pd


TIME_FORM = "LOG"  # Change to "LINEAR" to write only the linear-time variant.
CONTEXT_TERMS = [
    "TOUR_TIME_LOG_C",
    "PURPOSE_WORK_BUSINESS",
    "PURPOSE_SHOPPING_ERRAND",
    "PURPOSE_LEISURE",
    "ACCOMPANIED",
    "N_TRIPS_C",
    "FEMALE",
    "AGE_18_29",
    "AGE_50_PLUS",
    "EMPLOYED",
    "FAMILY_HH",
    "OEK_STATUS_C",
    "HH_SIZE_SCORE_C",
    "REGIO_12",
    "REGIO_21",
    "REGIO_22",
    "PT_QUALITY_C",
    "XMSTADT_C",
]
V1_VEHICLE_TERMS = [
    "PT_PHEV", "PT_BEV", "SEG_COMPACT", "SEG_MEDIUM", "SEG_LARGE",
    "VEHICLE_AGE_C",
]
V2_VEHICLE_TERMS = ["PT_PHEV", "PT_BEV", "STATUS_LOW", "STATUS_HIGH"]
METADATA_COLUMNS = [
    "CHOICE_ID", "TRIP_UID", "TOUR_ID", "H_ID", "HP_ID", "P_ID",
    "DAY_TYPE", "CELL_ID", "H_ANZAUTO", "TOUR_CLOSED", "CHOICE",
    "AV_1", "AV_2", "AV_3", "W_GEW",
]
CONTINUOUS_CONTEXT = {
    "TOUR_TIME_LOG_C", "TOUR_TIME_LINEAR_C", "N_TRIPS_C", "OEK_STATUS_C",
    "HH_SIZE_SCORE_C", "PT_QUALITY_C", "XMSTADT_C",
}
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output" / "mnl"


def term_rows(model: str, contexts: list[str], vehicles: list[str]) -> list[dict]:
    """Define generic terms once for the dictionary and both contrast columns."""
    rows = [dict(MODEL=model, TERM=vehicle, TERM_TYPE="VEHICLE_MAIN",
                 CONTEXT="", VEHICLE=vehicle) for vehicle in vehicles]
    rows.extend(dict(MODEL=model, TERM=f"{context}__X__{vehicle}",
                     TERM_TYPE="CONTEXT_INTERACTION", CONTEXT=context,
                     VEHICLE=vehicle)
                for context in contexts for vehicle in vehicles)
    return rows


def vehicle_complete(frame: pd.DataFrame, vehicles: list[str]) -> pd.Series:
    complete = pd.Series(True, index=frame.index)
    for i in (1, 2, 3):
        available = frame[f"AV_{i}"].eq("1")
        for vehicle in vehicles:
            value = pd.to_numeric(frame[f"{vehicle}_{i}"], errors="coerce")
            valid = np.isfinite(value)
            if vehicle != "VEHICLE_AGE_C":
                valid &= value.isin([0, 1])
            complete &= ~available | valid
    return complete


def build_model_design(sample: pd.DataFrame, contexts: list[str],
                       vehicles: list[str], terms: list[dict]) -> pd.DataFrame:
    other_time = "TOUR_TIME_LINEAR_C" if TIME_FORM == "LOG" else "TOUR_TIME_LOG_C"
    metadata = sample[[*METADATA_COLUMNS, *contexts, other_time]].copy()
    for context in [*contexts, other_time]:
        metadata[context] = pd.to_numeric(metadata[context], errors="coerce")

    available_3 = sample["AV_3"].eq("1")
    differences = {}
    for vehicle in vehicles:
        first = pd.to_numeric(sample[f"{vehicle}_1"], errors="coerce")
        second = pd.to_numeric(sample[f"{vehicle}_2"], errors="coerce")
        third = pd.to_numeric(sample[f"{vehicle}_3"], errors="coerce")
        differences[vehicle] = (second - first, (third - first).where(available_3, 0.0))

    columns = {}
    for row in terms:
        factor = metadata[row["CONTEXT"]] if row["CONTEXT"] else 1.0
        d21, d31 = differences[row["VEHICLE"]]
        columns[f"D21__{row['TERM']}"] = factor * d21
        columns[f"D31__{row['TERM']}"] = factor * d31
    design = pd.DataFrame(columns, index=sample.index)
    if len(design.columns) != 2 * len(terms) or not np.isfinite(design.to_numpy()).all():
        raise AssertionError("A design has missing, nonfinite, or duplicate contrast columns")
    if not design.loc[~available_3, design.columns[1::2]].eq(0).all().all():
        raise AssertionError("Unavailable Alternative 3 must have zero D31 contrasts")
    result = pd.concat([metadata, design], axis=1)
    if not result["CHOICE_ID"].equals(sample["CHOICE_ID"]):
        raise AssertionError("Design construction changed candidate order")
    return result


def audit_row(stage: str, basis: str, frame: pd.DataFrame,
              parent: pd.DataFrame | None = None,
              same_zero: int | None = None, same_other: int | None = None) -> dict:
    day_counts = frame["DAY_TYPE"].value_counts()
    return {
        "STAGE": stage, "BASIS": basis, "REMAINING_OCCASIONS": len(frame),
        "EXCLUDED_FROM_BASIS": len(parent) - len(frame) if parent is not None else pd.NA,
        "DISTINCT_HOUSEHOLDS": frame["H_ID"].nunique(),
        "DAY_TYPE_0": int(day_counts.get("0", 0)),
        "DAY_TYPE_1": int(day_counts.get("1", 0)),
        "DAY_TYPE_MISSING_OR_INVALID": int(len(frame) - frame["DAY_TYPE"].isin(["0", "1"]).sum()),
        "TWO_ALTERNATIVES": int(frame["AV_3"].eq("0").sum()),
        "THREE_ALTERNATIVES": int(frame["AV_3"].eq("1").sum()),
        "EXCLUDED_SAME_CAR_0": same_zero,
        "EXCLUDED_SAME_CAR_OTHER": same_other,
    }


def main() -> None:
    if TIME_FORM not in {"LOG", "LINEAR"}:
        raise ValueError("TIME_FORM must be LOG or LINEAR")
    contexts = (["TOUR_TIME_LINEAR_C", *CONTEXT_TERMS[1:]]
                if TIME_FORM == "LINEAR" else CONTEXT_TERMS)
    master = pd.read_csv(OUTPUT_ROOT / "encoded_master.csv", dtype=str, keep_default_na=False)
    needed = set(METADATA_COLUMNS + contexts + ["SAME_RECORDED_CAR",
                   "TOUR_TIME_LINEAR_C", "TOUR_TIME_LOG_C"])
    needed.update(f"{vehicle}_{i}" for vehicle in set(V1_VEHICLE_TERMS + V2_VEHICLE_TERMS)
                  for i in (1, 2, 3))
    missing = needed - set(master)
    if missing:
        raise ValueError(f"encoded_master.csv is missing columns: {sorted(missing)}")
    if master["CHOICE_ID"].eq("").any() or not master["CHOICE_ID"].is_unique:
        raise ValueError("Encoded Master CHOICE_ID must be nonblank and unique")

    cells = master.loc[master["CELL_ID"].isin(["1", "2"])]
    valid_day = cells.loc[cells["DAY_TYPE"].isin(["0", "1"])]
    same_car = pd.to_numeric(valid_day["SAME_RECORDED_CAR"], errors="coerce")
    level1 = valid_day.loc[same_car.eq(1)]
    same_zero = int(same_car.eq(0).sum())
    same_other = int((~same_car.isin([0, 1])).sum())

    valid_ids = (level1["H_ID"].str.fullmatch(r"[1-9][0-9]*")
                 & level1["CHOICE_ID"].str.fullmatch(r"C[1-9][0-9]*"))
    valid_fleet = (level1["AV_1"].eq("1") & level1["AV_2"].eq("1")
                   & level1["AV_3"].isin(["0", "1"])
                   & level1["CHOICE"].isin(["1", "2", "3"]))
    chosen_available = pd.Series(False, index=level1.index)
    for i in (1, 2, 3):
        chosen_available |= level1["CHOICE"].eq(str(i)) & level1[f"AV_{i}"].eq("1")
    weights = pd.to_numeric(level1["W_GEW"], errors="coerce")
    if not (valid_ids & valid_fleet & chosen_available
            & np.isfinite(weights) & weights.gt(0)).all():
        raise ValueError("Level-1 pool has invalid IDs, fleet/choice availability, or weight")

    numeric_context = level1[contexts].apply(pd.to_numeric, errors="coerce")
    context_ok = pd.Series(np.isfinite(numeric_context.to_numpy()).all(axis=1),
                           index=level1.index)
    for context in contexts:
        if context not in CONTINUOUS_CONTEXT:
            context_ok &= numeric_context[context].isin([0, 1])
    context_complete = level1.loc[context_ok]
    v1_ok = vehicle_complete(context_complete, V1_VEHICLE_TERMS)
    v2_ok = vehicle_complete(context_complete, V2_VEHICLE_TERMS)
    v1_complete = context_complete.loc[v1_ok]
    v2_complete = context_complete.loc[v2_ok]
    common = context_complete.loc[v1_ok & v2_ok]
    weekday = common.loc[common["DAY_TYPE"].eq("0")]
    weekend = common.loc[common["DAY_TYPE"].eq("1")]
    if set(weekday["CHOICE_ID"]) & set(weekend["CHOICE_ID"]):
        raise AssertionError("A choice occasion occurs in both day types")
    if len(weekday) + len(weekend) != len(common):
        raise AssertionError("Day-type samples do not partition the common sample")

    terms = {
        "V1": term_rows("V1", contexts, V1_VEHICLE_TERMS),
        "V2": term_rows("V2", contexts, V2_VEHICLE_TERMS),
    }
    if len(terms["V1"]) != 114 or len(terms["V2"]) != 76:
        raise AssertionError("Unexpected number of generic model terms")
    designs = {
        "weekday_v1": build_model_design(weekday, contexts, V1_VEHICLE_TERMS, terms["V1"]),
        "weekday_v2": build_model_design(weekday, contexts, V2_VEHICLE_TERMS, terms["V2"]),
        "weekend_v1": build_model_design(weekend, contexts, V1_VEHICLE_TERMS, terms["V1"]),
        "weekend_v2": build_model_design(weekend, contexts, V2_VEHICLE_TERMS, terms["V2"]),
    }
    if (not designs["weekday_v1"]["CHOICE_ID"].equals(designs["weekday_v2"]["CHOICE_ID"])
            or not designs["weekend_v1"]["CHOICE_ID"].equals(designs["weekend_v2"]["CHOICE_ID"])):
        raise AssertionError("V1 and V2 do not share identical day-type observations")
    if set(pd.concat([weekday["CHOICE_ID"], weekend["CHOICE_ID"]])) != set(common["CHOICE_ID"]):
        raise AssertionError("The day-type designs do not cover the common sample")
    for name, frame in designs.items():
        if not frame["CHOICE_ID"].is_unique or frame["CHOICE_ID"].eq("").any():
            raise AssertionError(f"{name} has duplicate or missing choice IDs")
        if not np.isfinite(frame[contexts].to_numpy(dtype=float)).all():
            raise AssertionError(f"{name} has missing Context metadata")

    audit = pd.DataFrame([
        audit_row("ALL_ENCODED_MASTER", "START", master),
        audit_row("CELLS_1_2", "SEQUENTIAL", cells, master),
        audit_row("VALID_DAY_TYPE", "SEQUENTIAL", valid_day, cells),
        audit_row("SAME_RECORDED_CAR_1", "SEQUENTIAL", level1, valid_day,
                  same_zero, same_other),
        audit_row("COMPLETE_CONTEXT", "SEQUENTIAL", context_complete, level1),
        audit_row("COMPLETE_V1_VEHICLE", "FROM_CONTEXT_COMPLETE", v1_complete,
                  context_complete),
        audit_row("COMPLETE_V2_VEHICLE", "FROM_CONTEXT_COMPLETE", v2_complete,
                  context_complete),
        audit_row("COMMON_V1_V2", "FROM_CONTEXT_COMPLETE", common, context_complete),
        audit_row("WEEKDAY", "SPLIT_FROM_COMMON", weekday, common),
        audit_row("WEEKEND_HOLIDAY", "SPLIT_FROM_COMMON", weekend, common),
    ])
    dictionary = pd.DataFrame([*terms["V1"], *terms["V2"]],
                              columns=["MODEL", "TERM", "TERM_TYPE", "CONTEXT", "VEHICLE"])
    if dictionary.duplicated(["MODEL", "TERM"]).any():
        raise AssertionError("Duplicate generic term in design dictionary")

    output_dir = OUTPUT_ROOT / "design" / ("log_time" if TIME_FORM == "LOG" else "linear_time")
    output_dir.mkdir(parents=True, exist_ok=True)
    common.to_csv(output_dir / "common_sample.csv", index=False)
    for name, frame in designs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    audit.to_csv(output_dir / "preparation_audit.csv", index=False)
    dictionary.to_csv(output_dir / "design_terms.csv", index=False)

    print(audit[["STAGE", "BASIS", "REMAINING_OCCASIONS", "EXCLUDED_FROM_BASIS",
                 "DISTINCT_HOUSEHOLDS", "TWO_ALTERNATIVES", "THREE_ALTERNATIVES"]]
          .to_string(index=False))
    print(f"SAME_RECORDED_CAR exclusions: 0 = {same_zero:,}; missing/other = {same_other:,}")
    print(f"Generic terms: V1 {len(terms['V1'])} (228 contrasts); "
          f"V2 {len(terms['V2'])} (152 contrasts); Context terms {len(contexts)}")
    print(f"Saved common sample, four designs, preparation audit, and term dictionary to {output_dir}")


if __name__ == "__main__":
    main()
