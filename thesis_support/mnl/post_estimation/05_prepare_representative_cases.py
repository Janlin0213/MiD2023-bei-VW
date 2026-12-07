"""Prepare common V1 representative cases and descriptive estimation-sample support."""

from pathlib import Path

import numpy as np
import pandas as pd


THESIS_ROOT = Path(__file__).resolve().parents[2]
MNL_ROOT = THESIS_ROOT / "output" / "mnl"
DESIGN_DIR = MNL_ROOT / "design" / "log_time"
ESTIMATION_DIR = MNL_ROOT / "estimation" / "log_time"
POST_DIR = MNL_ROOT / "post_estimation"

# SUPPORTED describes local vehicle-configuration/time or joint-spatial support only.
# Age-neighborhood and exact-profile counts are supplementary, not status inputs.
SUPPORT_HOUSEHOLDS = 10
TIME_WINDOW_MIN = 10
TIME_GRID_MIN = (10, 20, 30, 40, 50, 60, 70)
FIXED_TOUR_TIME_MIN = 40

# Car A is the focal vehicle. ICE is the model's combined ICE/HEV reference.
CONFIGS = {
    "E1": (("BEV", "MEDIUM", 5), ("ICE", "MEDIUM", 5), "CONTROLLED_SCENARIO"),
    "E2": (("BEV", "MEDIUM", 2), ("ICE", "MEDIUM", 7), "DATA_INFORMED_SCENARIO"),
    "E3": (("BEV", "SMALL", 2), ("ICE", "MEDIUM", 8), "DATA_INFORMED_SCENARIO"),
    "L1": (("ICE", "LARGE", 8), ("ICE", "MEDIUM", 8), "CONTROLLED_SCENARIO"),
}
PROFILE = {
    "FEMALE": "0", "AGE_18_29": "0", "AGE_50_PLUS": "0", "EMPLOYED": "1",
    "household_type": "FAMILY", "hhgr_gr": "3", "oek_status": "4",
    "RegioStaR4": "11", "quali_opnv": "2", "XMStadt": "2",
    "PURPOSE_GROUP": "SHOPPING_ERRAND", "ACCOMPANIED": "0", "N_TRIPS": "2",
}
# Historical candidate: keep independent of later edits to the final PROFILE.
INITIAL_PROFILE = {
    "FEMALE": "0", "AGE_18_29": "0", "AGE_50_PLUS": "0", "EMPLOYED": "1",
    "household_type": "FAMILY", "hhgr_gr": "3", "oek_status": "4",
    "RegioStaR4": "12", "quali_opnv": "2", "XMStadt": "3",
    "PURPOSE_GROUP": "SHOPPING_ERRAND", "ACCOMPANIED": "0", "N_TRIPS": "2",
}

VEHICLE_TERMS = ("PT_PHEV", "PT_BEV", "SEG_COMPACT", "SEG_MEDIUM",
                 "SEG_LARGE", "VEHICLE_AGE_C")
CONTEXT_TERMS = (
    "TOUR_TIME_LOG_C", "PURPOSE_WORK_BUSINESS", "PURPOSE_SHOPPING_ERRAND",
    "PURPOSE_LEISURE", "ACCOMPANIED", "N_TRIPS_C", "FEMALE", "AGE_18_29",
    "AGE_50_PLUS", "EMPLOYED", "FAMILY_HH", "OEK_STATUS_C", "HH_SIZE_SCORE_C",
    "REGIO_12", "REGIO_21", "REGIO_22", "PT_QUALITY_C", "XMSTADT_C",
)
DAYS = {"WEEKDAY": "0", "WEEKEND": "1"}
SUPPORT_ORDER = {"NO_OBSERVED_SUPPORT": 0, "SPARSE_SUPPORT": 1, "SUPPORTED": 2}
AUDIT_COLUMNS = [
    "STUDY", "CONFIG_ID", "SCENARIO_ID", "AUDIT_TYPE", "DAY_TYPE",
    "VARIABLE", "VALUE_OR_RANGE", "STATISTIC", "STATISTIC_VALUE",
    "N_OCCASIONS", "N_HOUSEHOLDS", "SUM_W_GEW", "WEIGHTED_SHARE",
    "SHARE_DENOMINATOR", "SUPPORT_STATUS", "NOTES",
]


def read_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)


def load_estimation_samples() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    master = read_csv(MNL_ROOT / "encoded_master.csv")
    ids = read_csv(ESTIMATION_DIR / "estimation_sample_ids.csv")
    summary = read_csv(ESTIMATION_DIR / "model_summary.csv")
    terms = read_csv(DESIGN_DIR / "design_terms.csv")
    if (not master["CHOICE_ID"].is_unique or master["CHOICE_ID"].eq("").any()
            or not ids["CHOICE_ID"].is_unique or ids["CHOICE_ID"].eq("").any()):
        raise ValueError("Master or estimation manifest has duplicate/blank CHOICE_ID")
    if set(ids["DAY_TYPE"]) != {"0", "1"}:
        raise ValueError("Manifest day types must be 0=Weekday and 1=Weekend/Holiday")
    expected_terms = set(VEHICLE_TERMS) | {
        f"{context}__X__{vehicle}"
        for context in CONTEXT_TERMS for vehicle in VEHICLE_TERMS
    }
    v1 = terms.loc[terms["MODEL"].eq("V1")]
    if (not v1["TERM"].is_unique or set(v1["TERM"]) != expected_terms
            or set(v1.loc[v1["TERM_TYPE"].eq("VEHICLE_MAIN"), "TERM"]) != set(VEHICLE_TERMS)
            or set(v1.loc[v1["TERM_TYPE"].eq("CONTEXT_INTERACTION"), "TERM"])
            != expected_terms - set(VEHICLE_TERMS)):
        raise ValueError("design_terms.csv differs from the required V1 LOG specification")
    for item in v1.itertuples(index=False):
        expected = (("CONTEXT_INTERACTION", *item.TERM.split("__X__", 1))
                    if "__X__" in item.TERM else ("VEHICLE_MAIN", "", item.TERM))
        if (item.TERM_TYPE, item.CONTEXT, item.VEHICLE) != expected:
            raise ValueError(f"V1 term definition is inconsistent: {item.TERM}")
    if summary.duplicated(["MODEL", "DAY_TYPE"]).any():
        raise ValueError("Duplicate model summaries")
    samples = {}
    joined = ids.merge(master, on="CHOICE_ID", how="left", validate="one_to_one",
                       suffixes=("", "_MASTER"), indicator=True)
    if len(joined) != len(ids) or not joined["_merge"].eq("both").all():
        raise ValueError("Estimation manifest lost observations in encoded-master join")
    for field in ("H_ID", "DAY_TYPE"):
        if not joined[field].equals(joined[f"{field}_MASTER"]):
            raise ValueError(f"Manifest {field} disagrees with encoded master")
    joined = joined.drop(columns=["H_ID_MASTER", "DAY_TYPE_MASTER", "_merge"])
    for day, code in DAYS.items():
        fit = summary.loc[summary["MODEL"].eq("V1") & summary["DAY_TYPE"].eq(day)]
        if len(fit) != 1 or fit.iloc[0]["STATUS"] != "SUCCESS" or fit.iloc[0]["TIME_FORM"] != "LOG":
            raise ValueError(f"{day}: V1 LOG fit not successful")
        fit = fit.iloc[0]
        path = DESIGN_DIR / f"{'weekday' if day == 'WEEKDAY' else 'weekend'}_v1.csv"
        design_columns = set(pd.read_csv(path, nrows=0).columns)
        expected_design = {f"D{pair}__{term}" for pair in ("21", "31")
                           for term in expected_terms}
        actual_design = {column for column in design_columns
                         if column.startswith(("D21__", "D31__"))}
        if actual_design != expected_design:
            raise ValueError(f"{day}: saved design differs from V1 term definitions")
        design = read_csv(path, ["CHOICE_ID", "H_ID", "DAY_TYPE", "AV_1", "AV_2",
                                 "AV_3", "W_GEW"])
        recorded = ids.loc[ids["DAY_TYPE"].eq(code),
                           ["CHOICE_ID", "H_ID", "DAY_TYPE"]].reset_index(drop=True)
        if (not design[["CHOICE_ID", "H_ID", "DAY_TYPE"]].reset_index(drop=True).equals(recorded)
                or not design["DAY_TYPE"].eq(code).all()):
            raise ValueError(f"{day}: design does not match the estimation manifest")
        sample = joined.loc[joined["DAY_TYPE"].eq(code)].copy()
        if not sample["CHOICE_ID"].reset_index(drop=True).equals(recorded["CHOICE_ID"]):
            raise ValueError(f"{day}: recovered sample order differs from manifest")
        for field in ("AV_1", "AV_2", "AV_3", "W_GEW"):
            if not sample[field].reset_index(drop=True).equals(design[field].reset_index(drop=True)):
                raise ValueError(f"{day}: {field} differs from saved V1 design")
        sample["_WEIGHT"] = pd.to_numeric(sample["W_GEW"], errors="coerce")
        weights = sample["_WEIGHT"].to_numpy(dtype=float)
        if not (np.isfinite(weights) & (weights > 0)).all():
            raise ValueError(f"{day}: estimation weights must be positive and finite")
        n_two = int(sample["AV_3"].eq("0").sum())
        n_three = int(sample["AV_3"].eq("1").sum())
        if (not sample["AV_1"].eq("1").all() or not sample["AV_2"].eq("1").all()
                or n_two + n_three != len(sample)
                or int(fit["N_PARAMETERS"]) != len(expected_terms)
                or int(fit["N_OCCASIONS"]) != len(sample)
                or int(fit["N_HOUSEHOLDS"]) != sample["H_ID"].nunique()
                or int(fit["N_TWO_ALTERNATIVES"]) != n_two
                or int(fit["N_THREE_ALTERNATIVES"]) != n_three
                or not np.isclose(weights.sum(), float(fit["SUM_W_GEW"]),
                                  rtol=1e-12, atol=1e-8)):
            raise ValueError(f"{day}: recovered sample disagrees with V1 model summary")
        samples[day] = sample
    return master, samples


def recover_centering_constants(master: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    definitions = [
        ("VEHICLE_AGE_C", "VEHICLE_AGE", "years", None),
        ("TOUR_TIME_LINEAR_C", "TOUR_ON_THE_WAY_TIME_MIN", "minutes / 60", None),
        ("TOUR_TIME_LOG_C", "TOUR_ON_THE_WAY_TIME_MIN", "log1p(minutes / 60)", None),
        ("N_TRIPS_C", "N_TRIPS", "trip count", None),
        ("OEK_STATUS_C", "oek_status", "ordinal code", range(1, 6)),
        ("HH_SIZE_SCORE_C", "hhgr_gr", "ordinal code", range(1, 6)),
        ("PT_QUALITY_C", "quali_opnv", "ordinal code", range(1, 5)),
        ("XMSTADT_C", "XMStadt", "ordinal code", range(1, 7)),
    ]
    constants, rows = {}, []
    for encoded, raw_name, transformation, valid_codes in definitions:
        if encoded == "VEHICLE_AGE_C":
            raw_parts, centered_parts = [], []
            for slot in (1, 2, 3):
                raw = pd.to_numeric(master[f"VEHICLE_AGE_{slot}"], errors="coerce")
                centered = pd.to_numeric(master[f"VEHICLE_AGE_C_{slot}"], errors="coerce")
                source_valid = master[f"AV_{slot}"].eq("1") & raw.ge(0) & np.isfinite(raw)
                valid = source_valid & np.isfinite(centered)
                if int(source_valid.sum()) != int(valid.sum()):
                    raise ValueError(f"{encoded}_{slot}: valid raw age lacks centered value")
                raw_parts.append(raw.loc[valid])
                centered_parts.append(centered.loc[valid])
            original = pd.concat(raw_parts, ignore_index=True).to_numpy(dtype=float)
            encoded_values = pd.concat(centered_parts, ignore_index=True).to_numpy(dtype=float)
        else:
            raw = pd.to_numeric(master[raw_name], errors="coerce")
            centered = pd.to_numeric(master[encoded], errors="coerce")
            source_valid = np.isfinite(raw)
            if valid_codes is not None:
                source_valid &= raw.isin(valid_codes)
            elif encoded in ("TOUR_TIME_LINEAR_C", "TOUR_TIME_LOG_C"):
                source_valid &= raw.ge(0)
            elif encoded == "N_TRIPS_C":
                source_valid &= raw.gt(0) & raw.mod(1).eq(0)
            valid = source_valid & np.isfinite(centered)
            if int(source_valid.sum()) != int(valid.sum()):
                raise ValueError(f"{encoded}: valid raw value lacks centered value")
            original = raw.loc[valid].to_numpy(dtype=float)
            encoded_values = centered.loc[valid].to_numpy(dtype=float)
            if encoded == "TOUR_TIME_LINEAR_C":
                original /= 60
            elif encoded == "TOUR_TIME_LOG_C":
                original = np.log1p(original / 60)
        if len(original) == 0:
            raise ValueError(f"{encoded}: no valid master values for centering recovery")
        constant = float(np.median(original - encoded_values))
        error = float(np.max(np.abs(original - constant - encoded_values)))
        if error > 1e-9 or not np.isclose(constant, original.mean(), rtol=0, atol=1e-9):
            raise ValueError(f"{encoded}: original centering is inconsistent (max error {error})")
        constants[encoded] = constant
        rows.append(dict(ENCODED_VARIABLE=encoded, RAW_VARIABLE=raw_name,
                         TRANSFORMATION=transformation, CENTERING_CONSTANT=constant,
                         N_VALID_VALUES=len(original), MAX_RECONSTRUCTION_ERROR=error,
                         VALIDATION_STATUS="PASS"))
    return constants, pd.DataFrame(rows)


def status(households: int) -> str:
    if households == 0:
        return "NO_OBSERVED_SUPPORT"
    return "SUPPORTED" if households >= SUPPORT_HOUSEHOLDS else "SPARSE_SUPPORT"


def weaker(*labels: str) -> str:
    return min(labels, key=SUPPORT_ORDER.__getitem__)


def audit_subset(rows: list[dict], subset: pd.DataFrame, *, study: str = "",
                 config: str = "", scenario: str = "", kind: str,
                 day: str, variable: str = "", value: str = "",
                 statistic: str = "COUNT", statistic_value: float | int | str = "",
                 denominator: pd.DataFrame | None = None, denominator_label: str = "",
                 local: bool = False, notes: str = "") -> None:
    weight = float(subset["_WEIGHT"].sum())
    households = int(subset["H_ID"].nunique())
    share = (weight / float(denominator["_WEIGHT"].sum())
             if denominator is not None and len(denominator) else "")
    rows.append(dict(STUDY=study, CONFIG_ID=config, SCENARIO_ID=scenario,
                     AUDIT_TYPE=kind, DAY_TYPE=day, VARIABLE=variable,
                     VALUE_OR_RANGE=value, STATISTIC=statistic,
                     STATISTIC_VALUE=statistic_value, N_OCCASIONS=len(subset),
                     N_HOUSEHOLDS=households, SUM_W_GEW=weight,
                     WEIGHTED_SHARE=share, SHARE_DENOMINATOR=denominator_label,
                     SUPPORT_STATUS=status(households) if local else "", NOTES=notes))


def weighted_quantiles(values: pd.Series, weights: pd.Series,
                       probabilities: tuple[float, ...]) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    valid = np.isfinite(numeric) & np.isfinite(w) & (w > 0)
    if not valid.any():
        raise ValueError("No valid values for weighted quantiles")
    order = np.argsort(numeric[valid], kind="stable")
    x, sorted_weights = numeric[valid][order], w[valid][order]
    return np.interp(probabilities, np.cumsum(sorted_weights) / sorted_weights.sum(), x)


def vehicle_subset(sample: pd.DataFrame, config: str) -> pd.DataFrame:
    (power_a, segment_a, _), (power_b, segment_b, _), _ = CONFIGS[config]
    two = sample.loc[sample["AV_1"].eq("1") & sample["AV_2"].eq("1")
                     & sample["AV_3"].eq("0")]
    forward = (two["POWERTRAIN_MNL_1"].eq(power_a) & two["SEGMENT_1"].eq(segment_a)
               & two["POWERTRAIN_MNL_2"].eq(power_b) & two["SEGMENT_2"].eq(segment_b))
    reverse = (two["POWERTRAIN_MNL_2"].eq(power_a) & two["SEGMENT_2"].eq(segment_a)
               & two["POWERTRAIN_MNL_1"].eq(power_b) & two["SEGMENT_1"].eq(segment_b))
    return two.loc[forward | reverse].copy()


def oriented_ages(subset: pd.DataFrame, config: str) -> tuple[pd.Series, pd.Series]:
    power_a, segment_a, _ = CONFIGS[config][0]
    first_is_a = (subset["POWERTRAIN_MNL_1"].eq(power_a)
                  & subset["SEGMENT_1"].eq(segment_a))
    age_a = pd.to_numeric(subset["VEHICLE_AGE_1"].where(first_is_a,
                                                        subset["VEHICLE_AGE_2"]))
    age_b = pd.to_numeric(subset["VEHICLE_AGE_2"].where(first_is_a,
                                                        subset["VEHICLE_AGE_1"]))
    return age_a, age_b


def target_subset(sample: pd.DataFrame, indicator: str) -> pd.DataFrame:
    target = pd.Series(False, index=sample.index)
    other = pd.Series(False, index=sample.index)
    for slot in (1, 2, 3):
        available = sample[f"AV_{slot}"].eq("1")
        target |= available & sample[f"{indicator}_{slot}"].eq("1")
        other |= available & sample[f"{indicator}_{slot}"].eq("0")
    return sample.loc[target & other]


def profile_subset(sample: pd.DataFrame, profile: dict[str, str]) -> pd.DataFrame:
    mask = pd.Series(True, index=sample.index)
    for field, value in profile.items():
        mask &= sample[field].eq(value)
    return sample.loc[mask]


def audit_empirical_basis(samples: dict[str, pd.DataFrame]) -> tuple[list[dict],
                                                                      dict[str, dict[str, pd.DataFrame]]]:
    rows: list[dict] = []
    subsets: dict[str, dict[str, pd.DataFrame]] = {}
    profile_blocks = {
        "HOUSEHOLD": ("household_type", "hhgr_gr", "oek_status"),
        "PERSON": ("FEMALE", "AGE_18_29", "AGE_50_PLUS", "EMPLOYED"),
        "TOUR": ("PURPOSE_GROUP", "ACCOMPANIED", "N_TRIPS"),
        "SPATIAL": ("RegioStaR4", "quali_opnv", "XMStadt"),
        "COMPLETE_CONTEXT": tuple(PROFILE),
    }
    distribution_fields = ("FEMALE", "AGE_GROUP", "EMPLOYED", "household_type",
                           "hhgr_gr", "oek_status", "RegioStaR4", "quali_opnv",
                           "XMStadt", "PURPOSE_GROUP", "ACCOMPANIED", "N_TRIPS")
    for day, sample in samples.items():
        groups = {"SAMPLE": sample, "BEV_ELIGIBLE": target_subset(sample, "PT_BEV"),
                  "LARGE_ELIGIBLE": target_subset(sample, "SEG_LARGE")}
        groups.update({config: vehicle_subset(sample, config) for config in CONFIGS})
        subsets[day] = groups
        audit_subset(rows, sample, kind="ESTIMATION_SAMPLE", day=day,
                     notes="Actual V1 LOG estimation occasions; W_GEW preserved")
        for target in ("BEV_ELIGIBLE", "LARGE_ELIGIBLE"):
            audit_subset(rows, groups[target], kind="TARGET_ELIGIBILITY", day=day,
                         variable=target, denominator=sample,
                         denominator_label="FULL_DAY_ESTIMATION_WEIGHT")
        for config in CONFIGS:
            group = groups[config]
            study = "PT_QUALITY_LARGE" if config == "L1" else "TOUR_TIME_BEV;XMSTADT_BEV"
            audit_subset(rows, group, study=study, config=config, kind="VEHICLE_CONFIGURATION",
                         day=day, variable="POWERTRAIN_MNL+SEGMENT", value=config,
                         denominator=sample, denominator_label="FULL_DAY_ESTIMATION_WEIGHT",
                         notes=f"Slot-order independent; {CONFIGS[config][2]}")
            age_a, age_b = oriented_ages(group, config)
            for label, ages in (("CAR_A", age_a), ("CAR_B", age_b)):
                quartiles = weighted_quantiles(ages, group["_WEIGHT"], (.25, .5, .75))
                for percentile, amount in zip((25, 50, 75), quartiles):
                    audit_subset(rows, group, study=study, config=config,
                                 kind="VEHICLE_AGE_DISTRIBUTION", day=day,
                                 variable=f"{label}_VEHICLE_AGE", statistic=f"WEIGHTED_P{percentile}",
                                 statistic_value=float(amount))
            proposed_a, proposed_b = CONFIGS[config][0][2], CONFIGS[config][1][2]
            exact = group.loc[age_a.eq(proposed_a) & age_b.eq(proposed_b)]
            nearby = group.loc[age_a.sub(proposed_a).abs().le(2)
                               & age_b.sub(proposed_b).abs().le(2)]
            for kind, selected in (("VEHICLE_AGE_PAIR_EXACT", exact),
                                   ("VEHICLE_AGE_PAIR_PM2", nearby)):
                audit_subset(rows, selected, study=study, config=config, kind=kind,
                             day=day, variable="CAR_A_AGE;CAR_B_AGE",
                             value=f"{proposed_a};{proposed_b}", denominator=group,
                             denominator_label="CONFIGURATION_WEIGHT")
            candidates = ([(PROFILE["RegioStaR4"], PROFILE["quali_opnv"]),
                           ('12', '2'), ('21', '2')]
                          if config != "L1" else
                          [(PROFILE["RegioStaR4"], PROFILE["XMStadt"]),
                           ('12', '2'), ('11', '3')])
            for first, second in candidates:
                anchored = (group.loc[group["RegioStaR4"].eq(first)
                                      & group["quali_opnv"].eq(second)]
                            if config != "L1" else
                            group.loc[group["RegioStaR4"].eq(first)
                                      & group["XMStadt"].eq(second)])
                audit_subset(rows, anchored, study=("XMSTADT_BEV" if config != "L1"
                                                   else "PT_QUALITY_LARGE"),
                             config=config, kind="SPATIAL_ANCHOR_CANDIDATE", day=day,
                             variable=("RegioStaR4;quali_opnv" if config != "L1"
                                       else "RegioStaR4;XMStadt"),
                             value=f"{first};{second}", denominator=group,
                             denominator_label="CONFIGURATION_WEIGHT",
                             notes="Simple candidate-anchor comparison; focal spatial category pooled")
        view = sample.copy()
        view["AGE_GROUP"] = np.select(
            [view["AGE_18_29"].eq("1"), view["AGE_50_PLUS"].eq("1")],
            ["18-29", "50+"], default="30-49")
        for field in distribution_fields:
            grouped = view.groupby(field, dropna=False)["_WEIGHT"].sum().sort_values(
                ascending=False)
            values = list(grouped.head(5).index)
            if len(grouped) > 5:
                values.append("OTHER_VALUES")
            for value in values:
                selected = (view.loc[view[field].eq(value)] if value != "OTHER_VALUES"
                            else view.loc[~view[field].isin(grouped.head(5).index)])
                audit_subset(rows, selected, kind="CONTEXT_DISTRIBUTION", day=day,
                             variable=field, value=value, statistic="WEIGHTED_SHARE",
                             statistic_value=float(selected["_WEIGHT"].sum()
                                                   / sample["_WEIGHT"].sum()),
                             denominator=sample,
                             denominator_label="FULL_DAY_ESTIMATION_WEIGHT")
        for profile_name, profile in (("INITIAL", INITIAL_PROFILE), ("FINAL", PROFILE)):
            for group_name, parent in groups.items():
                for block, fields in profile_blocks.items():
                    selected = profile_subset(parent, {field: profile[field] for field in fields})
                    audit_subset(rows, selected, config=group_name if group_name in CONFIGS else "",
                                 kind="PROFILE_JOINT", day=day, variable=block,
                                 value=f"{profile_name};{group_name}", denominator=parent,
                                 denominator_label=f"{group_name}_WEIGHT",
                                 notes="Tour time and vehicle ages excluded")
        for name in ("BEV_ELIGIBLE", "E1", "E2", "E3"):
            group = groups[name]
            minutes = pd.to_numeric(group["TOUR_ON_THE_WAY_TIME_MIN"], errors="coerce")
            if not np.isfinite(minutes.to_numpy(dtype=float)).all():
                raise ValueError(f"{day} {name}: invalid original tour minutes")
            quantiles = (.05, .10, .25, .50, .75, .90, .95)
            weighted = weighted_quantiles(minutes, group["_WEIGHT"], quantiles)
            unweighted = np.quantile(minutes, quantiles)
            statistics = [(f"WEIGHTED_P{int(q * 100):02d}", float(v))
                          for q, v in zip(quantiles, weighted)]
            statistics += [(f"UNWEIGHTED_P{int(q * 100):02d}", float(v))
                           for q, v in zip(quantiles, unweighted)]
            statistics += [("OBSERVED_MIN", float(minutes.min())),
                           ("OBSERVED_MAX", float(minutes.max()))]
            for label, value in statistics:
                audit_subset(rows, group, study="TOUR_TIME_BEV", config=name if name in CONFIGS else "",
                             kind="TOUR_TIME_DISTRIBUTION", day=day,
                             variable="TOUR_ON_THE_WAY_TIME_MIN", value=name,
                             statistic=label, statistic_value=value,
                             notes="Weighted quantiles use cumulative-weight interpolation")
    return rows, subsets


def encoded_case(study: str, config: str, focal: int,
                 constants: dict[str, float]) -> dict:
    (power_a, segment_a, age_a), (power_b, segment_b, age_b), scenario_type = CONFIGS[config]
    female = int(PROFILE["FEMALE"])
    age_18_29 = int(PROFILE["AGE_18_29"])
    age_50_plus = int(PROFILE["AGE_50_PLUS"])
    employed = int(PROFILE["EMPLOYED"])
    household_type = PROFILE["household_type"]
    household_size = int(PROFILE["hhgr_gr"])
    economic_status = int(PROFILE["oek_status"])
    region = PROFILE["RegioStaR4"]
    purpose = PROFILE["PURPOSE_GROUP"]
    accompanied = int(PROFILE["ACCOMPANIED"])
    n_trips = int(PROFILE["N_TRIPS"])
    time_min = focal if study == "TOUR_TIME_BEV" else FIXED_TOUR_TIME_MIN
    xmstadt = focal if study == "XMSTADT_BEV" else int(PROFILE["XMStadt"])
    pt_quality = focal if study == "PT_QUALITY_LARGE" else int(PROFILE["quali_opnv"])
    suffix = f"T{focal:03d}" if study == "TOUR_TIME_BEV" else f"C{focal}"
    label = (f"{focal} minutes" if study == "TOUR_TIME_BEV"
             else ("5-minute city", "10-minute city", "15-minute city", "20-minute city",
                   "30-minute city", "60-minute city and other residential areas")[focal - 1]
             if study == "XMSTADT_BEV"
             else ("Very poor", "Poor", "Good", "Very good")[focal - 1])
    row = dict(
        SCENARIO_ID=f"{study}_{config}_{suffix}", STUDY=study, CONFIG_ID=config,
        SCENARIO_TYPE=scenario_type,
        TARGET_EVENT="CHOOSE_LARGE" if study == "PT_QUALITY_LARGE" else "CHOOSE_BEV",
        FOCAL_CONTEXT={"TOUR_TIME_BEV": "TOUR_TIME_LOG_C",
                       "XMSTADT_BEV": "XMSTADT_C",
                       "PT_QUALITY_LARGE": "PT_QUALITY_C"}[study],
        FOCAL_RAW_VALUE=focal, FOCAL_LABEL=label,
        CONTRAST_TO_RAW_VALUE="", CONTRAST_TO_SCENARIO_ID="",
        SUPPORT_WEEKDAY="", SUPPORT_WEEKEND="", SUPPORT_COMMON="",
        CONTRAST_SUPPORT_STATUS="",
        HP_SEX="2" if female else "1",
        DRIVER_AGE_GROUP=("18-29" if age_18_29 else "50+" if age_50_plus else "30-49"),
        erwerb=PROFILE["EMPLOYED"],
        household_type=household_type, hhgr_gr=household_size,
        oek_status=economic_status, RegioStaR4=region,
        quali_opnv=pt_quality, XMStadt=xmstadt,
        PURPOSE_GROUP=purpose, ANY_ACCOMPANIMENT=accompanied,
        N_TRIPS=n_trips, TOUR_ON_THE_WAY_TIME_MIN=time_min,
        AV_1=1, AV_2=1, AV_3=0,
        TOUR_TIME_LOG_C=float(np.log1p(time_min / 60) - constants["TOUR_TIME_LOG_C"]),
        PURPOSE_WORK_BUSINESS=int(purpose == "WORK_BUSINESS"),
        PURPOSE_SHOPPING_ERRAND=int(purpose == "SHOPPING_ERRAND"),
        PURPOSE_LEISURE=int(purpose == "LEISURE"),
        ACCOMPANIED=accompanied, N_TRIPS_C=float(n_trips - constants["N_TRIPS_C"]),
        FEMALE=female, AGE_18_29=age_18_29, AGE_50_PLUS=age_50_plus,
        EMPLOYED=employed, FAMILY_HH=int(household_type == "FAMILY"),
        OEK_STATUS_C=float(economic_status - constants["OEK_STATUS_C"]),
        HH_SIZE_SCORE_C=float(household_size - constants["HH_SIZE_SCORE_C"]),
        REGIO_12=int(region == "12"), REGIO_21=int(region == "21"),
        REGIO_22=int(region == "22"),
        PT_QUALITY_C=float(pt_quality - constants["PT_QUALITY_C"]),
        XMSTADT_C=float(xmstadt - constants["XMSTADT_C"]),
    )
    for slot, (power, segment, age) in enumerate(((power_a, segment_a, age_a),
                                                   (power_b, segment_b, age_b)), start=1):
        row.update({f"POWERTRAIN_MNL_{slot}": power, f"SEGMENT_{slot}": segment,
                    f"VEHICLE_AGE_{slot}": age,
                    f"PT_PHEV_{slot}": int(power == "PHEV"),
                    f"PT_BEV_{slot}": int(power == "BEV"),
                    f"SEG_COMPACT_{slot}": int(segment == "COMPACT"),
                    f"SEG_MEDIUM_{slot}": int(segment == "MEDIUM"),
                    f"SEG_LARGE_{slot}": int(segment == "LARGE"),
                    f"VEHICLE_AGE_C_{slot}": float(age - constants["VEHICLE_AGE_C"])})
    for field in ("POWERTRAIN_MNL", "SEGMENT", "VEHICLE_AGE", *VEHICLE_TERMS):
        row[f"{field}_3"] = ""
    return row


def local_subset(group: pd.DataFrame, row: dict) -> pd.DataFrame:
    if row["STUDY"] == "TOUR_TIME_BEV":
        minutes = pd.to_numeric(group["TOUR_ON_THE_WAY_TIME_MIN"], errors="coerce")
        return group.loc[minutes.between(row["FOCAL_RAW_VALUE"] - TIME_WINDOW_MIN,
                                         row["FOCAL_RAW_VALUE"] + TIME_WINDOW_MIN)]
    if row["STUDY"] == "XMSTADT_BEV":
        return group.loc[group["RegioStaR4"].eq(str(row["RegioStaR4"]))
                         & group["quali_opnv"].eq(str(row["quali_opnv"]))
                         & group["XMStadt"].eq(str(row["XMStadt"]))]
    return group.loc[group["RegioStaR4"].eq(str(row["RegioStaR4"]))
                     & group["XMStadt"].eq(str(row["XMStadt"]))
                     & group["quali_opnv"].eq(str(row["quali_opnv"]))]


def build_representative_cases(constants: dict[str, float],
                               subsets: dict[str, dict[str, pd.DataFrame]],
                               audit: list[dict]) -> pd.DataFrame:
    definitions = [("TOUR_TIME_BEV", config, TIME_GRID_MIN)
                   for config in ("E1", "E2", "E3")]
    definitions += [("XMSTADT_BEV", config, range(1, 7))
                    for config in ("E1", "E2", "E3")]
    definitions.append(("PT_QUALITY_LARGE", "L1", range(1, 5)))
    cases = []
    for study, config, points in definitions:
        for focal in points:
            row = encoded_case(study, config, focal, constants)
            for day in DAYS:
                group = subsets[day][config]
                local = local_subset(group, row)
                row[f"SUPPORT_{day}"] = status(local["H_ID"].nunique())
                cell_note = (f"Local +/-{TIME_WINDOW_MIN} minutes; denominator is same-day "
                             "configuration weight" if study == "TOUR_TIME_BEV" else
                             "Fixed joint spatial anchor; denominator is same-day configuration weight")
                audit_subset(audit, local, study=study, config=config,
                             scenario=row["SCENARIO_ID"], kind="SCENARIO_LOCAL", day=day,
                             variable=row["FOCAL_CONTEXT"], value=str(focal),
                             denominator=group, denominator_label="CONFIGURATION_WEIGHT",
                             local=True, notes=cell_note)
                age_a, age_b = oriented_ages(local, config)
                near_age = local.loc[age_a.sub(CONFIGS[config][0][2]).abs().le(2)
                                     & age_b.sub(CONFIGS[config][1][2]).abs().le(2)]
                audit_subset(audit, near_age, study=study, config=config,
                             scenario=row["SCENARIO_ID"], kind="SCENARIO_AGE_PAIR_PM2",
                             day=day, variable="CAR_A_AGE;CAR_B_AGE", value="+/-2 years",
                             denominator=local, denominator_label="LOCAL_CELL_WEIGHT",
                             notes="Supplementary age-neighborhood support; not the local status rule")
                profile = {**PROFILE, "XMStadt": str(row["XMStadt"]),
                           "quali_opnv": str(row["quali_opnv"])}
                matched = profile_subset(local, profile)
                matched = matched.loc[matched["TOUR_ON_THE_WAY_TIME_MIN"].eq(
                    str(row["TOUR_ON_THE_WAY_TIME_MIN"]))]
                exact_a, exact_b = oriented_ages(matched, config)
                matched = matched.loc[exact_a.eq(CONFIGS[config][0][2])
                                      & exact_b.eq(CONFIGS[config][1][2])]
                audit_subset(audit, matched, study=study, config=config,
                             scenario=row["SCENARIO_ID"], kind="SCENARIO_FULL_PROFILE_EXACT",
                             day=day, variable="ALL_FIXED_ATTRIBUTES", value="exact",
                             denominator=local, denominator_label="LOCAL_CELL_WEIGHT",
                             notes="Supplementary complete context, time, and age-pair match; "
                                   "synthetic cases need not occur exactly")
            row["SUPPORT_COMMON"] = weaker(row["SUPPORT_WEEKDAY"], row["SUPPORT_WEEKEND"])
            cases.append(row)
    case_by_id = {row["SCENARIO_ID"]: row for row in cases}
    if len(case_by_id) != len(cases):
        raise ValueError("Duplicate representative scenario ID")
    for row in cases:
        next_raw = row["FOCAL_RAW_VALUE"] + (10 if row["STUDY"] == "TOUR_TIME_BEV" else 1)
        max_raw = (TIME_GRID_MIN[-1] if row["STUDY"] == "TOUR_TIME_BEV" else
                   6 if row["STUDY"] == "XMSTADT_BEV" else 4)
        if next_raw > max_raw:
            continue
        suffix = (f"T{next_raw:03d}" if row["STUDY"] == "TOUR_TIME_BEV"
                  else f"C{next_raw}")
        endpoint_id = f"{row['STUDY']}_{row['CONFIG_ID']}_{suffix}"
        if endpoint_id not in case_by_id:
            raise ValueError(f"Missing endpoint for {row['SCENARIO_ID']}")
        endpoint = case_by_id[endpoint_id]
        row["CONTRAST_TO_RAW_VALUE"] = next_raw
        row["CONTRAST_TO_SCENARIO_ID"] = endpoint_id
        row["CONTRAST_SUPPORT_STATUS"] = weaker(
            row["SUPPORT_WEEKDAY"], row["SUPPORT_WEEKEND"],
            endpoint["SUPPORT_WEEKDAY"], endpoint["SUPPORT_WEEKEND"])
    return pd.DataFrame(cases)


def validate_and_save(cases: pd.DataFrame, audit: list[dict],
                      centering: pd.DataFrame, constants: dict[str, float]) -> None:
    if cases["SCENARIO_ID"].duplicated().any():
        raise ValueError("Scenario IDs must be unique")
    if any(field in cases for field in ("CHOICE", "CHOICE_ID", "H_ID", "TRIP_UID", "W_GEW")):
        raise ValueError("Synthetic scenarios must not contain observed IDs, choices, or weights")
    if (not cases["AV_1"].eq(1).all() or not cases["AV_2"].eq(1).all()
            or not cases["AV_3"].eq(0).all()):
        raise ValueError("Every scenario must contain exactly two available alternatives")
    alt3 = [f"{field}_3" for field in ("POWERTRAIN_MNL", "SEGMENT", "VEHICLE_AGE",
                                        *VEHICLE_TERMS)]
    if not cases[alt3].eq("").all().all():
        raise ValueError("Unavailable third-vehicle attributes must remain blank")
    if (not cases["XMStadt"].isin(range(1, 7)).all()
            or not cases["quali_opnv"].isin(range(1, 5)).all()
            or cases["TOUR_ON_THE_WAY_TIME_MIN"].le(0).any()):
        raise ValueError("Invalid original-scale focal category or tour minutes")
    for row in cases.itertuples(index=False):
        expected_profile = {**PROFILE}
        if row.STUDY == "XMSTADT_BEV":
            expected_profile["XMStadt"] = str(row.FOCAL_RAW_VALUE)
        elif row.STUDY == "PT_QUALITY_LARGE":
            expected_profile["quali_opnv"] = str(row.FOCAL_RAW_VALUE)
        if any(str(getattr(row, field)) != value
               for field, value in expected_profile.items()):
            raise ValueError(f"{row.SCENARIO_ID}: scenario differs from configured profile")
        if (row.TOUR_ON_THE_WAY_TIME_MIN !=
                (row.FOCAL_RAW_VALUE if row.STUDY == "TOUR_TIME_BEV"
                 else FIXED_TOUR_TIME_MIN)):
            raise ValueError(f"{row.SCENARIO_ID}: tour minutes differ from frozen study setting")
        if not np.isclose(row.TOUR_TIME_LOG_C,
                          np.log1p(row.TOUR_ON_THE_WAY_TIME_MIN / 60)
                          - constants["TOUR_TIME_LOG_C"], rtol=0, atol=1e-12):
            raise ValueError(f"{row.SCENARIO_ID}: incorrect log-time encoding")
        for raw, encoded in (("N_TRIPS", "N_TRIPS_C"), ("oek_status", "OEK_STATUS_C"),
                             ("hhgr_gr", "HH_SIZE_SCORE_C"),
                             ("quali_opnv", "PT_QUALITY_C"), ("XMStadt", "XMSTADT_C")):
            if not np.isclose(getattr(row, encoded), getattr(row, raw) - constants[encoded],
                              rtol=0, atol=1e-12):
                raise ValueError(f"{row.SCENARIO_ID}: incorrect {encoded}")
        binary_context = (row.FEMALE, row.AGE_18_29, row.AGE_50_PLUS,
                          row.EMPLOYED, row.FAMILY_HH, row.ACCOMPANIED)
        purpose_dummies = (row.PURPOSE_WORK_BUSINESS,
                           row.PURPOSE_SHOPPING_ERRAND, row.PURPOSE_LEISURE)
        region_dummies = (row.REGIO_12, row.REGIO_21, row.REGIO_22)
        if (any(value not in (0, 1) for value in (*binary_context, *purpose_dummies,
                                                   *region_dummies))
                or row.AGE_18_29 + row.AGE_50_PLUS > 1
                or sum(purpose_dummies) > 1 or sum(region_dummies) > 1
                or row.PURPOSE_GROUP not in ("WORK_BUSINESS", "SHOPPING_ERRAND",
                                             "LEISURE", "EDUCATION_ESCORT_REF")
                or row.household_type not in ("FAMILY", "YOUNG", "ADULT", "SENIOR")
                or row.RegioStaR4 not in ("11", "12", "21", "22")):
            raise ValueError(f"{row.SCENARIO_ID}: inconsistent grouped context dummies")
        if (row.FEMALE != int(row.HP_SEX == "2")
                or (row.AGE_18_29, row.AGE_50_PLUS) !=
                (int(row.DRIVER_AGE_GROUP == "18-29"),
                 int(row.DRIVER_AGE_GROUP == "50+"))
                or row.EMPLOYED != int(row.erwerb)
                or row.FAMILY_HH != int(row.household_type == "FAMILY")
                or row.ACCOMPANIED != row.ANY_ACCOMPANIMENT
                or (row.PURPOSE_WORK_BUSINESS, row.PURPOSE_SHOPPING_ERRAND,
                    row.PURPOSE_LEISURE) !=
                (int(row.PURPOSE_GROUP == "WORK_BUSINESS"),
                 int(row.PURPOSE_GROUP == "SHOPPING_ERRAND"),
                 int(row.PURPOSE_GROUP == "LEISURE"))
                or (row.REGIO_12, row.REGIO_21, row.REGIO_22) !=
                (int(row.RegioStaR4 == "12"), int(row.RegioStaR4 == "21"),
                 int(row.RegioStaR4 == "22"))):
            raise ValueError(f"{row.SCENARIO_ID}: raw and encoded context disagree")
        for slot in (1, 2):
            power = getattr(row, f"POWERTRAIN_MNL_{slot}")
            segment = getattr(row, f"SEGMENT_{slot}")
            age = getattr(row, f"VEHICLE_AGE_{slot}")
            expected = {
                "PT_PHEV": int(power == "PHEV"), "PT_BEV": int(power == "BEV"),
                "SEG_COMPACT": int(segment == "COMPACT"),
                "SEG_MEDIUM": int(segment == "MEDIUM"),
                "SEG_LARGE": int(segment == "LARGE"),
            }
            if power not in ("ICE", "BEV") or segment not in ("SMALL", "MEDIUM", "LARGE"):
                raise ValueError(f"{row.SCENARIO_ID}: invalid model vehicle category")
            if any(getattr(row, f"{name}_{slot}") != value for name, value in expected.items()):
                raise ValueError(f"{row.SCENARIO_ID}: inconsistent vehicle dummies")
            if not np.isclose(getattr(row, f"VEHICLE_AGE_C_{slot}"),
                              age - constants["VEHICLE_AGE_C"], rtol=0, atol=1e-12):
                raise ValueError(f"{row.SCENARIO_ID}: incorrect vehicle-age centering")
        config = CONFIGS[row.CONFIG_ID]
        for slot in (1, 2):
            observed = (getattr(row, f"POWERTRAIN_MNL_{slot}"),
                        getattr(row, f"SEGMENT_{slot}"), getattr(row, f"VEHICLE_AGE_{slot}"))
            if observed != config[slot - 1]:
                raise ValueError(f"{row.SCENARIO_ID}: vehicle configuration drift")
        if row.STUDY == "TOUR_TIME_BEV" and row.TOUR_ON_THE_WAY_TIME_MIN != row.FOCAL_RAW_VALUE:
            raise ValueError(f"{row.SCENARIO_ID}: incorrect tour-time focal value")
        if row.STUDY == "XMSTADT_BEV" and row.XMStadt != row.FOCAL_RAW_VALUE:
            raise ValueError(f"{row.SCENARIO_ID}: incorrect XMStadt focal value")
        if row.STUDY == "PT_QUALITY_LARGE" and row.quali_opnv != row.FOCAL_RAW_VALUE:
            raise ValueError(f"{row.SCENARIO_ID}: incorrect PT-quality focal value")
    for (study, config), group in cases.groupby(["STUDY", "CONFIG_ID"]):
        changing = ({"TOUR_ON_THE_WAY_TIME_MIN", "TOUR_TIME_LOG_C"}
                    if study == "TOUR_TIME_BEV" else
                    {"XMStadt", "XMSTADT_C"} if study == "XMSTADT_BEV" else
                    {"quali_opnv", "PT_QUALITY_C"})
        model_inputs = [*CONTEXT_TERMS, *(f"{term}_{slot}"
                                           for slot in (1, 2) for term in VEHICLE_TERMS)]
        raw_inputs = ["HP_SEX", "DRIVER_AGE_GROUP", "erwerb", "household_type",
                      "hhgr_gr", "oek_status", "RegioStaR4", "quali_opnv",
                      "XMStadt", "PURPOSE_GROUP", "ANY_ACCOMPANIMENT", "N_TRIPS",
                      "TOUR_ON_THE_WAY_TIME_MIN", *(f"{field}_{slot}"
                                                  for slot in (1, 2)
                                                  for field in ("POWERTRAIN_MNL", "SEGMENT",
                                                                "VEHICLE_AGE"))]
        if set(model_inputs + raw_inputs) - set(cases):
            raise ValueError("Cases omit a required V1 model input or original-scale value")
        for field in set(model_inputs + raw_inputs) - changing:
            if group[field].nunique(dropna=False) != 1:
                raise ValueError(f"{study}/{config}: nonfocal input {field} changes")
        if (group[model_inputs].apply(pd.to_numeric, errors="coerce")
                .loc[:, [name for name in model_inputs if name not in changing]]
                .isna().any().any()):
            raise ValueError(f"{study}/{config}: invalid numeric V1 inputs")
    lookup = cases.set_index("SCENARIO_ID", verify_integrity=True)
    for row in cases.itertuples(index=False):
        if row.CONTRAST_TO_SCENARIO_ID == "":
            if row.CONTRAST_TO_RAW_VALUE != "" or row.CONTRAST_SUPPORT_STATUS != "":
                raise ValueError(f"{row.SCENARIO_ID}: partial contrast endpoint")
            continue
        if row.CONTRAST_TO_SCENARIO_ID not in lookup.index:
            raise ValueError(f"{row.SCENARIO_ID}: missing contrast endpoint")
        end = lookup.loc[row.CONTRAST_TO_SCENARIO_ID]
        step = 10 if row.STUDY == "TOUR_TIME_BEV" else 1
        if (end["STUDY"] != row.STUDY or end["CONFIG_ID"] != row.CONFIG_ID
                or end["FOCAL_RAW_VALUE"] != row.FOCAL_RAW_VALUE + step
                or row.CONTRAST_TO_RAW_VALUE != end["FOCAL_RAW_VALUE"]
                or row.CONTRAST_SUPPORT_STATUS != weaker(
                    row.SUPPORT_WEEKDAY, row.SUPPORT_WEEKEND,
                    end["SUPPORT_WEEKDAY"], end["SUPPORT_WEEKEND"])):
            raise ValueError(f"{row.SCENARIO_ID}: incorrect contrast or support status")
    if not centering["VALIDATION_STATUS"].eq("PASS").all():
        raise ValueError("Centering constants failed reconstruction")
    POST_DIR.mkdir(parents=True, exist_ok=True)
    cases.to_csv(POST_DIR / "representative_cases.csv", index=False, float_format="%.17g")
    pd.DataFrame(audit, columns=AUDIT_COLUMNS).to_csv(
        POST_DIR / "representative_case_support.csv", index=False, float_format="%.17g")
    centering.to_csv(POST_DIR / "mer_centering_constants.csv", index=False,
                     float_format="%.17g")


def main() -> None:
    master, samples = load_estimation_samples()
    constants, centering = recover_centering_constants(master)
    audit, subsets = audit_empirical_basis(samples)
    cases = build_representative_cases(constants, subsets, audit)
    validate_and_save(cases, audit, centering, constants)
    overlap = len(set(samples["WEEKDAY"]["H_ID"]) & set(samples["WEEKEND"]["H_ID"]))
    for day, sample in samples.items():
        print(f"{day} V1 LOG: {len(sample)} occasions; {sample['H_ID'].nunique()} households; "
              f"W_GEW sum {sample['_WEIGHT'].sum():.9f}")
    print(f"Households in both day-type samples: {overlap}")
    print(f"Representative cases: {len(cases)}; support audit rows: {len(audit)}")
    print("Common case support:", cases["SUPPORT_COMMON"].value_counts().to_dict())
    print("Contrast support:", cases.loc[cases["CONTRAST_TO_SCENARIO_ID"].ne(""),
                                          "CONTRAST_SUPPORT_STATUS"].value_counts().to_dict())
    print("Saved representative_cases.csv, representative_case_support.csv, "
          "mer_centering_constants.csv to", POST_DIR)


if __name__ == "__main__":
    main()
