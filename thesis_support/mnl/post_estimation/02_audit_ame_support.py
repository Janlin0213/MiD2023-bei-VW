"""Audit choice-set support for planned AME targets, without predictions."""

from pathlib import Path

import numpy as np
import pandas as pd


MNL_ROOT = Path(__file__).resolve().parents[2] / "output" / "mnl"
PLAN_PATH = MNL_ROOT / "post_estimation" / "ame_analysis_plan.csv"
OUTPUT_PATH = MNL_ROOT / "post_estimation" / "ame_choice_set_support.csv"
DESIGN_DIR = MNL_ROOT / "design" / "log_time"
ESTIMATION_DIR = MNL_ROOT / "estimation" / "log_time"
MODEL_FILES = {
    ("V1", "WEEKDAY"): "weekday_v1",
    ("V1", "WEEKEND"): "weekend_v1",
    ("V2", "WEEKDAY"): "weekday_v2",
    ("V2", "WEEKEND"): "weekend_v2",
}
TARGET_INDICATORS = {
    "CHOOSE_PHEV": "PT_PHEV",
    "CHOOSE_BEV": "PT_BEV",
    "CHOOSE_COMPACT": "SEG_COMPACT",
    "CHOOSE_MEDIUM": "SEG_MEDIUM",
    "CHOOSE_LARGE": "SEG_LARGE",
    "CHOOSE_STATUS_LOW": "STATUS_LOW",
    "CHOOSE_STATUS_HIGH": "STATUS_HIGH",
}
SAMPLE_COLUMNS = ["CHOICE_ID", "H_ID", "DAY_TYPE", "AV_1", "AV_2", "AV_3",
                  "W_GEW", "FEMALE"]
PLAN_COLUMNS = ["MODEL", "DAY_TYPE", "TARGET_EVENT", "ELIGIBILITY_RULE"]
OUTPUT_COLUMNS = [*PLAN_COLUMNS, "N_TOTAL", "N_ELIGIBLE", "N_HOUSEHOLDS",
                  "N_TWO_ALT", "N_THREE_ALT", "SUM_W_TOTAL", "SUM_W_ELIGIBLE",
                  "WEIGHTED_SHARE", "N_MALE", "N_FEMALE"]
SUPPORT_COLUMNS = ["N_TOTAL", "N_ELIGIBLE", "N_HOUSEHOLDS", "N_TWO_ALT",
                   "N_THREE_ALT", "SUM_W_TOTAL", "SUM_W_ELIGIBLE",
                   "WEIGHTED_SHARE", "N_MALE", "N_FEMALE"]
COUNT_COLUMNS = ["N_TOTAL", "N_ELIGIBLE", "N_HOUSEHOLDS", "N_TWO_ALT",
                 "N_THREE_ALT", "N_MALE", "N_FEMALE"]


def read_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)


def load_samples(summary: pd.DataFrame, manifest: pd.DataFrame,
                 master: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    if master["CHOICE_ID"].eq("").any() or not master["CHOICE_ID"].is_unique:
        raise ValueError("encoded_master.csv has missing or duplicate CHOICE_ID")
    if manifest["CHOICE_ID"].eq("").any() or not manifest["CHOICE_ID"].is_unique:
        raise ValueError("estimation_sample_ids.csv has missing or duplicate CHOICE_ID")
    if summary.duplicated(["MODEL", "DAY_TYPE"]).any():
        raise ValueError("model_summary.csv has duplicate model/day groups")
    summaries = summary.set_index(["MODEL", "DAY_TYPE"])
    master = master.set_index("CHOICE_ID", verify_integrity=True)
    samples = {}
    for (model, day), filename in MODEL_FILES.items():
        design = read_columns(DESIGN_DIR / f"{filename}.csv", SAMPLE_COLUMNS)
        if design["CHOICE_ID"].eq("").any() or not design["CHOICE_ID"].is_unique:
            raise ValueError(f"{filename}: missing or duplicate CHOICE_ID")
        expected_day = "0" if day == "WEEKDAY" else "1"
        if not design["DAY_TYPE"].eq(expected_day).all():
            raise ValueError(f"{filename}: unexpected DAY_TYPE")
        recorded = manifest.loc[manifest["DAY_TYPE"].eq(expected_day),
                                ["CHOICE_ID", "H_ID", "DAY_TYPE"]].reset_index(drop=True)
        if not design[["CHOICE_ID", "H_ID", "DAY_TYPE"]].reset_index(drop=True).equals(recorded):
            raise ValueError(f"{filename}: disagrees with estimation_sample_ids.csv")
        if not design["CHOICE_ID"].isin(master.index).all():
            raise ValueError(f"{filename}: CHOICE_ID missing from encoded_master.csv")
        sample = design.join(master, on="CHOICE_ID", rsuffix="_MASTER", validate="one_to_one")
        for field in SAMPLE_COLUMNS[1:]:
            if not sample[field].equals(sample[f"{field}_MASTER"]):
                raise ValueError(f"{filename}: {field} disagrees with encoded_master.csv")
        if (not sample["AV_1"].eq("1").all() or not sample["AV_2"].eq("1").all()
                or not sample["AV_3"].isin(["0", "1"]).all()
                or not sample["FEMALE"].isin(["0", "1"]).all()):
            raise ValueError(f"{filename}: invalid availability or FEMALE coding")
        weights = pd.to_numeric(sample["W_GEW"], errors="coerce").to_numpy(dtype=float)
        if not (np.isfinite(weights) & (weights > 0)).all():
            raise ValueError(f"{filename}: nonfinite or nonpositive W_GEW")
        sample["_WEIGHT"] = weights
        if (model, day) not in summaries.index:
            raise ValueError(f"{filename}: missing model summary")
        fit = summaries.loc[(model, day)]
        n_two = int(sample["AV_3"].eq("0").sum())
        n_three = int(sample["AV_3"].eq("1").sum())
        if (fit["STATUS"] != "SUCCESS" or fit["TIME_FORM"] != "LOG"
                or len(sample) != int(fit["N_OCCASIONS"])
                or sample["H_ID"].nunique() != int(fit["N_HOUSEHOLDS"])
                or n_two != int(fit["N_TWO_ALTERNATIVES"])
                or n_three != int(fit["N_THREE_ALTERNATIVES"])
                or n_two + n_three != len(sample)
                or not np.isclose(weights.sum(), float(fit["SUM_W_GEW"]),
                                  rtol=1e-12, atol=1e-8)):
            raise ValueError(f"{filename}: sample statistics disagree with model_summary.csv")
        samples[(model, day)] = sample

    for day in ("WEEKDAY", "WEEKEND"):
        left, right = samples[("V1", day)], samples[("V2", day)]
        if not left[[*SAMPLE_COLUMNS, "_WEIGHT"]].equals(right[[*SAMPLE_COLUMNS, "_WEIGHT"]]):
            raise ValueError(f"{day}: V1 and V2 do not share identical estimation occasions")
    return samples


def support_row(sample: pd.DataFrame, target: str, rule: str) -> dict:
    weights = sample["_WEIGHT"].to_numpy(dtype=float)
    row = {"N_TOTAL": len(sample), "SUM_W_TOTAL": float(weights.sum())}
    if target == "TO_DEFINE" or rule == "TO_DEFINE":
        return row  # Undefined support fields remain blank, rather than false zeros.
    if rule != "TARGET_VS_NON_TARGET" or target not in TARGET_INDICATORS:
        raise ValueError(f"Unknown target/eligibility definition: {target}, {rule}")

    indicator = TARGET_INDICATORS[target]
    n_target = np.zeros(len(sample), dtype=np.int8)
    n_other = np.zeros(len(sample), dtype=np.int8)
    n_available = np.zeros(len(sample), dtype=np.int8)
    for slot in (1, 2, 3):
        available = sample[f"AV_{slot}"].eq("1").to_numpy()
        values = sample[f"{indicator}_{slot}"].to_numpy()
        if not np.isin(values[available], ["0", "1"]).all():
            raise ValueError(f"{target}: invalid available-alternative indicator in slot {slot}")
        n_target += available & (values == "1")
        n_other += available & (values == "0")
        n_available += available
    if not np.array_equal(n_target + n_other, n_available):
        raise ValueError(f"{target}: unavailable alternatives contributed to target counts")
    eligible = (n_target >= 1) & (n_other >= 1)
    if not ((n_target[eligible] > 0) & (n_other[eligible] > 0)).all():
        raise ValueError(f"{target}: eligible choice set lacks a target or non-target")
    n_two = int((eligible & (n_available == 2)).sum())
    n_three = int((eligible & (n_available == 3)).sum())
    n_eligible = int(eligible.sum())
    eligible_weight = float(weights[eligible].sum())
    share = eligible_weight / row["SUM_W_TOTAL"]
    male = int((eligible & sample["FEMALE"].eq("0").to_numpy()).sum())
    female = int((eligible & sample["FEMALE"].eq("1").to_numpy()).sum())
    if n_two + n_three != n_eligible or male + female != n_eligible or not 0 <= share <= 1:
        raise ValueError(f"{target}: inconsistent support totals")
    row.update(N_ELIGIBLE=n_eligible,
               N_HOUSEHOLDS=sample.loc[eligible, "H_ID"].nunique(),
               N_TWO_ALT=n_two, N_THREE_ALT=n_three,
               SUM_W_ELIGIBLE=eligible_weight, WEIGHTED_SHARE=share,
               N_MALE=male, N_FEMALE=female)
    return row


def audit_covariance(filename: str, summary: pd.DataFrame,
                     coefficients: pd.DataFrame) -> str:
    path = ESTIMATION_DIR / f"clustered_vcov_{filename}.csv"
    if not path.is_file():
        return "MISSING: covariance file absent; AME uncertainty estimation blocked"
    day, model = filename.rsplit("_", 1)
    model, day = model.upper(), day.upper()
    try:
        fit = summary.loc[(summary["MODEL"] == model) & (summary["DAY_TYPE"] == day)].squeeze()
        terms = coefficients.loc[(coefficients["MODEL"] == model)
                                 & (coefficients["DAY_TYPE"] == day)]
        names = terms["TERM"].tolist()
        size = int(fit["N_PARAMETERS"])
        if len(names) != size or len(set(names)) != size:
            raise ValueError("coefficient vector does not match N_PARAMETERS")
        matrix = pd.read_csv(path, index_col=0)
        if (matrix.shape != (size, size) or not matrix.index.is_unique
                or not matrix.columns.is_unique or set(matrix.index) != set(names)
                or set(matrix.columns) != set(names)):
            raise ValueError("matrix labels or dimensions differ from full coefficient vector")
        values = matrix.loc[names, names].to_numpy(dtype=float)
        se = pd.to_numeric(terms["CLUSTER_SE_HC0"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(se).all():
            raise ValueError("nonfinite matrix value or coefficient standard error")
        if not np.allclose(values, values.T, rtol=1e-8, atol=1e-8):
            raise ValueError("matrix is not symmetric")
        if (np.diag(values) < 0).any() or not np.allclose(np.sqrt(np.diag(values)), se,
                                                          rtol=1e-7, atol=1e-9):
            raise ValueError("diagonal disagrees with clustered coefficient SE")
        return f"PASS: {size} complete, label-aligned parameters"
    except (OSError, ValueError, TypeError, KeyError) as error:
        return f"INVALID: {error}; AME uncertainty estimation blocked"


def main() -> None:
    plan = read_columns(PLAN_PATH, PLAN_COLUMNS).drop_duplicates()
    if set(zip(plan["MODEL"], plan["DAY_TYPE"])) != set(MODEL_FILES):
        raise ValueError("AME plan does not contain the four current model/day groups")
    summary = read_columns(ESTIMATION_DIR / "model_summary.csv", [
        "MODEL", "DAY_TYPE", "STATUS", "TIME_FORM", "N_OCCASIONS", "N_HOUSEHOLDS",
        "N_TWO_ALTERNATIVES", "N_THREE_ALTERNATIVES", "SUM_W_GEW", "N_PARAMETERS"])
    manifest = read_columns(ESTIMATION_DIR / "estimation_sample_ids.csv",
                            ["CHOICE_ID", "H_ID", "DAY_TYPE"])
    needed_targets = set(plan.loc[plan["TARGET_EVENT"].ne("TO_DEFINE"), "TARGET_EVENT"])
    unknown = needed_targets - set(TARGET_INDICATORS)
    if unknown:
        raise ValueError(f"Unmapped plan targets: {sorted(unknown)}")
    indicator_columns = [f"{TARGET_INDICATORS[target]}_{slot}"
                         for target in sorted(needed_targets) for slot in (1, 2, 3)]
    master = read_columns(MNL_ROOT / "encoded_master.csv",
                          [*SAMPLE_COLUMNS, *indicator_columns])
    samples = load_samples(summary, manifest, master)

    rows = []
    for item in plan.itertuples(index=False):
        sample = samples[(item.MODEL, item.DAY_TYPE)]
        rows.append(dict(zip(PLAN_COLUMNS, item))
                    | support_row(sample, item.TARGET_EVENT, item.ELIGIBILITY_RULE))
    output = pd.DataFrame(rows, columns=OUTPUT_COLUMNS).sort_values(
        ["MODEL", "DAY_TYPE", "TARGET_EVENT"], kind="stable").reset_index(drop=True)
    for column in COUNT_COLUMNS:
        output[column] = output[column].astype("Int64")
    if output.duplicated(PLAN_COLUMNS).any():
        raise ValueError("Duplicate model/day/target/eligibility support row")
    for day in ("WEEKDAY", "WEEKEND"):
        v1 = output.loc[(output["MODEL"] == "V1") & (output["DAY_TYPE"] == day)]
        v2 = output.loc[(output["MODEL"] == "V2") & (output["DAY_TYPE"] == day)]
        for target in set(v1["TARGET_EVENT"]) & set(v2["TARGET_EVENT"]) - {"TO_DEFINE"}:
            left = v1.loc[v1["TARGET_EVENT"] == target, SUPPORT_COLUMNS].iloc[0]
            right = v2.loc[v2["TARGET_EVENT"] == target, SUPPORT_COLUMNS].iloc[0]
            if not left.equals(right):
                raise ValueError(f"{day} {target}: V1/V2 support differs")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False, na_rep="")
    for (model, day), sample in samples.items():
        print(f"{model} {day}: {len(sample):,} estimation occasions")
    resolved = output.loc[output["ELIGIBILITY_RULE"].eq("TARGET_VS_NON_TARGET")
                          & output["TARGET_EVENT"].ne("TO_DEFINE")]
    print(f"Audited {resolved['TARGET_EVENT'].nunique()} unique categorical targets")
    for row in resolved.itertuples(index=False):
        print(f"{row.MODEL} {row.DAY_TYPE} {row.TARGET_EVENT}: "
              f"{row.N_ELIGIBLE:,} eligible ({row.WEIGHTED_SHARE:.6%} weighted); "
              f"2/3 alternatives {row.N_TWO_ALT:,}/{row.N_THREE_ALT:,}; "
              f"male/female {row.N_MALE:,}/{row.N_FEMALE:,}")
    unresolved = len(output) - len(resolved)
    print(f"Unresolved target/eligibility definitions: {unresolved}")
    lowest = resolved.loc[resolved["WEIGHTED_SHARE"].idxmin()]
    print(f"Lowest mixed-set coverage: {lowest['TARGET_EVENT']} in "
          f"{lowest['MODEL']} {lowest['DAY_TYPE']} "
          f"({lowest['WEIGHTED_SHARE']:.6%} weighted)")
    coefficients = read_columns(ESTIMATION_DIR / "coefficients.csv",
                                ["MODEL", "DAY_TYPE", "TERM", "CLUSTER_SE_HC0"])
    for filename in MODEL_FILES.values():
        print(f"Covariance {filename}: {audit_covariance(filename, summary, coefficients)}")
    print(f"Saved {len(output)} distinct support rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
