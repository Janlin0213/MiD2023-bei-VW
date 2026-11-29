"""Plan selected weighted AME contrasts without calculating predictions.

Each row proposes a full-model context intervention, not an effect of one
interaction coefficient. A later calculation must update every utility term
affected by the context change, sum choice probabilities over all available
alternatives with the target characteristic, and weight eligible occasions.
"""

from math import isfinite
from pathlib import Path

import pandas as pd


SIGNIFICANCE_THRESHOLD = 0.10
MNL_ROOT = Path(__file__).resolve().parents[2] / "output" / "mnl"
DESIGN_PATH = MNL_ROOT / "design" / "log_time" / "design_terms.csv"
ESTIMATION_DIR = MNL_ROOT / "estimation" / "log_time"
OUTPUT_PATH = MNL_ROOT / "post_estimation" / "ame_analysis_plan.csv"

MODEL_VEHICLES = {
    "V1": {"PT_PHEV", "PT_BEV", "SEG_COMPACT", "SEG_MEDIUM", "SEG_LARGE",
           "VEHICLE_AGE_C"},
    "V2": {"PT_PHEV", "PT_BEV", "STATUS_LOW", "STATUS_HIGH"},
}
EXPECTED_GROUPS = {(model, day) for model in MODEL_VEHICLES
                   for day in ("WEEKDAY", "WEEKEND")}
TARGET_EVENTS = {
    "PT_PHEV": "CHOOSE_PHEV",
    "PT_BEV": "CHOOSE_BEV",
    "SEG_COMPACT": "CHOOSE_COMPACT",
    "SEG_MEDIUM": "CHOOSE_MEDIUM",
    "SEG_LARGE": "CHOOSE_LARGE",
    "VEHICLE_AGE_C": "TO_DEFINE",
    "STATUS_LOW": "CHOOSE_STATUS_LOW",
    "STATUS_HIGH": "CHOOSE_STATUS_HIGH",
}
CONTEXT_CONTRASTS = {
    "TOUR_TIME_LOG_C": "TO_DEFINE",
    "PURPOSE_WORK_BUSINESS": "EDUCATION_ESCORT_TO_WORK_BUSINESS",
    "PURPOSE_SHOPPING_ERRAND": "EDUCATION_ESCORT_TO_SHOPPING_ERRAND",
    "PURPOSE_LEISURE": "EDUCATION_ESCORT_TO_LEISURE",
    "ACCOMPANIED": "NO_TO_YES",
    "N_TRIPS_C": "TO_DEFINE",
    "FEMALE": "MALE_TO_FEMALE",
    "AGE_18_29": "AGE_30_49_TO_18_29",
    "AGE_50_PLUS": "AGE_30_49_TO_50_PLUS",
    "EMPLOYED": "NOT_EMPLOYED_TO_EMPLOYED",
    "FAMILY_HH": "NON_FAMILY_TO_FAMILY",
    "OEK_STATUS_C": "TO_DEFINE",
    "HH_SIZE_SCORE_C": "TO_DEFINE",
    "REGIO_12": "REGIO_11_TO_12",
    "REGIO_21": "REGIO_11_TO_21",
    "REGIO_22": "REGIO_11_TO_22",
    "PT_QUALITY_C": "TO_DEFINE",
    "XMSTADT_C": "TO_DEFINE",
}
CONTEXT_NOTES = {
    "TOUR_TIME_LOG_C": "Centred log1p(tour travel hours); define a comparison on the original time scale.",
    "N_TRIPS_C": "Centred trip count; define the comparison magnitude.",
    "AGE_18_29": "Reference: age 30-49; update both age dummies together.",
    "AGE_50_PLUS": "Reference: age 30-49; update both age dummies together.",
    "PURPOSE_WORK_BUSINESS": "Reference: education/escort; update all purpose dummies together.",
    "PURPOSE_SHOPPING_ERRAND": "Reference: education/escort; update all purpose dummies together.",
    "PURPOSE_LEISURE": "Reference: education/escort; update all purpose dummies together.",
    "FAMILY_HH": "Non-family reference pools YOUNG, ADULT and SENIOR households.",
    "OEK_STATUS_C": "Centred ordinal economic-status score; define the comparison magnitude.",
    "HH_SIZE_SCORE_C": "Centred ordinal household-size score; define the comparison magnitude.",
    "REGIO_12": "Reference: RegioStaR4=11; update all region dummies together.",
    "REGIO_21": "Reference: RegioStaR4=11; update all region dummies together.",
    "REGIO_22": "Reference: RegioStaR4=11; update all region dummies together.",
    "PT_QUALITY_C": "Centred ordinal public-transport-quality score; define the comparison magnitude.",
    "XMSTADT_C": "Centred ordinal XMStadt score; define the comparison magnitude.",
}
VEHICLE_NOTES = {
    "PT_PHEV": "HEV is recoded into the ICE reference group.",
    "PT_BEV": "HEV is recoded into the ICE reference group.",
    "VEHICLE_AGE_C": "Centred continuous vehicle age; define a target event and eligibility rule.",
}
SOURCE_COLUMNS = ["MODEL", "DAY_TYPE", "TERM", "CONTEXT", "VEHICLE",
                  "COEFFICIENT", "CLUSTER_SE_HC0", "P_CLUSTER"]
PLAN_COLUMNS = [*SOURCE_COLUMNS, "TARGET_EVENT", "CONTEXT_CONTRAST",
                "ELIGIBILITY_RULE", "NOTES"]


def read_csv(path: Path, required: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def prepare_plan() -> pd.DataFrame:
    coefficients = read_csv(ESTIMATION_DIR / "coefficients.csv",
                            set(SOURCE_COLUMNS) | {"TERM_TYPE"})
    dictionary = read_csv(DESIGN_PATH,
                          {"MODEL", "TERM", "TERM_TYPE", "CONTEXT", "VEHICLE"})
    summary = read_csv(ESTIMATION_DIR / "model_summary.csv",
                       {"MODEL", "DAY_TYPE", "STATUS", "TIME_FORM"})

    if dictionary.duplicated(["MODEL", "TERM"]).any():
        raise ValueError("design_terms.csv has duplicate MODEL + TERM entries")
    for model, expected in MODEL_VEHICLES.items():
        actual = set(dictionary.loc[(dictionary["MODEL"] == model)
                                    & (dictionary["TERM_TYPE"] == "VEHICLE_MAIN"), "VEHICLE"])
        if actual != expected:
            raise ValueError(f"{model} vehicle terms differ from the current model definition")

    p_values = pd.to_numeric(coefficients["P_CLUSTER"], errors="coerce")
    selected = coefficients.loc[
        coefficients["TERM_TYPE"].eq("CONTEXT_INTERACTION")
        & p_values.map(isfinite) & p_values.lt(SIGNIFICANCE_THRESHOLD)
    ].copy()
    if selected.empty or selected.duplicated(["MODEL", "DAY_TYPE", "TERM"]).any():
        raise ValueError("Selected interactions are empty or have duplicate model/day/term keys")
    groups = set(zip(selected["MODEL"], selected["DAY_TYPE"]))
    if groups != EXPECTED_GROUPS:
        raise ValueError(f"Selected model/day groups differ from expected four: {groups}")

    checked = selected.merge(dictionary, on=["MODEL", "TERM"], how="left",
                             suffixes=("", "_DESIGN"), indicator=True,
                             validate="many_to_one")
    if (checked["_merge"].ne("both").any()
            or any(checked[field].ne(checked[f"{field}_DESIGN"]).any()
                   for field in ("TERM_TYPE", "CONTEXT", "VEHICLE"))):
        raise ValueError("Selected terms disagree with design_terms.csv")
    if summary.duplicated(["MODEL", "DAY_TYPE"]).any():
        raise ValueError("model_summary.csv has duplicate model/day groups")
    fitted = summary.set_index(["MODEL", "DAY_TYPE"])
    if (not groups <= set(fitted.index)
            or not fitted.loc[list(groups), "STATUS"].eq("SUCCESS").all()
            or not fitted.loc[list(groups), "TIME_FORM"].eq("LOG").all()):
        raise ValueError("Selected groups lack successful LOG model summaries")

    unknown_vehicles = set(selected["VEHICLE"]) - set(TARGET_EVENTS)
    unknown_contexts = set(selected["CONTEXT"]) - set(CONTEXT_CONTRASTS)
    if unknown_vehicles or unknown_contexts:
        raise ValueError(f"Unmapped vehicles {sorted(unknown_vehicles)} or contexts {sorted(unknown_contexts)}")
    if any(vehicle not in MODEL_VEHICLES[model]
           for model, vehicle in selected[["MODEL", "VEHICLE"]].itertuples(index=False, name=None)):
        raise ValueError("A selected interaction uses a vehicle term outside its model")

    plan = selected[SOURCE_COLUMNS].copy()
    plan["TARGET_EVENT"] = plan["VEHICLE"].map(TARGET_EVENTS)
    plan["CONTEXT_CONTRAST"] = plan["CONTEXT"].map(CONTEXT_CONTRASTS)
    plan["ELIGIBILITY_RULE"] = plan["TARGET_EVENT"].map(
        lambda event: "TO_DEFINE" if event == "TO_DEFINE" else "TARGET_VS_NON_TARGET")
    plan["NOTES"] = ["; ".join(filter(None, (CONTEXT_NOTES.get(context, ""),
                                             VEHICLE_NOTES.get(vehicle, ""))))
                     for context, vehicle in zip(plan["CONTEXT"], plan["VEHICLE"])]
    return plan[PLAN_COLUMNS].sort_values(["MODEL", "DAY_TYPE", "TERM"],
                                          kind="stable").reset_index(drop=True)


def main() -> None:
    plan = prepare_plan()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(plan)} selected interactions to {OUTPUT_PATH}")
    print("Selected by model/day:", plan.groupby(["MODEL", "DAY_TYPE"]).size().to_dict())
    print("Undefined targets:", int(plan["TARGET_EVENT"].eq("TO_DEFINE").sum()))
    print("Undefined context contrasts:", int(plan["CONTEXT_CONTRAST"].eq("TO_DEFINE").sum()))


if __name__ == "__main__":
    main()
