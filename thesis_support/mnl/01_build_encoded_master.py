"""Build the unfiltered, encoded RQ2/RQ3 vehicle-choice master table."""

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"
TOUR_FIELDS = [
    "TOUR_CLOSED", "TOUR_MAIN_PURPOSE", "TOUR_ON_THE_WAY_TIME_MIN",
    "ANY_ACCOMPANIMENT", "N_TRIPS", "TOUR_DISTANCE_KM",
    "TOUR_ELAPSED_TIME_MIN", "N_DISTINCT_RECORDED_CARS", "SAME_RECORDED_CAR",
]
PERSON_FIELDS = ["HP_SEX", "alter_gr5", "erwerb"]
HOUSEHOLD_FIELDS = [
    "H_ANZAUTO", "household_type", "oek_status", "hhgr_gr",
    "RegioStaR4", "quali_opnv", "XMStadt",
]


def checked_merge(left: pd.DataFrame, right: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Keep each candidate in its original position through a left join."""
    joined = left.merge(right, how="left", **kwargs)
    if len(joined) != len(left) or not joined["CHOICE_ID"].equals(left["CHOICE_ID"]):
        raise AssertionError("A feature join changed candidate rows or order")
    return joined


def add_dummies(table: pd.DataFrame, source: pd.Series, valid: pd.Series,
                columns: dict[str, str]) -> None:
    """Use zero for valid references and NA for invalid sources."""
    for code, column in columns.items():
        table[column] = source.eq(code).where(valid).astype("Int8")


def main() -> None:
    candidates = pd.read_csv(OUTPUT_DIR / "model_candidates.csv", dtype=str, keep_default_na=False)
    if "DAY_TYPE" not in candidates:
        raise ValueError("model_candidates.csv must contain DAY_TYPE; run the updated Phase 5 first")
    if candidates["CHOICE_ID"].eq("").any() or not candidates["CHOICE_ID"].is_unique:
        raise ValueError("Phase 5 CHOICE_ID must be nonblank and unique")
    if candidates["TRIP_UID"].eq("").any() or not candidates["TRIP_UID"].is_unique:
        raise ValueError("Phase 5 TRIP_UID must be nonblank and unique")
    original = candidates.drop(columns=["arbwo", "feiertag"])
    master = original.copy()

    tours = pd.read_csv(OUTPUT_DIR / "tour_registry.csv",
                        usecols=["TOUR_ID", *TOUR_FIELDS], dtype=str, keep_default_na=False)
    if tours["TOUR_ID"].eq("").any() or not tours["TOUR_ID"].is_unique:
        raise ValueError("tour_registry TOUR_ID must be nonblank and unique")
    master = checked_merge(master, tours, on="TOUR_ID", validate="many_to_one",
                           indicator="_TOUR_JOIN")
    unmatched_tour = int(master["_TOUR_JOIN"].ne("both").sum())
    master.drop(columns="_TOUR_JOIN", inplace=True)

    persons = pd.read_csv(OUTPUT_DIR / "person_features.csv",
                          usecols=["HP_ID", "H_ID", "P_ID", *PERSON_FIELDS],
                          dtype=str, keep_default_na=False)
    if persons["HP_ID"].eq("").any() or not persons["HP_ID"].is_unique:
        raise ValueError("person_features HP_ID must be nonblank and unique")
    primary = persons.rename(columns={"H_ID": "_PERSON_H_ID", "P_ID": "_PERSON_P_ID"})
    master = checked_merge(master, primary, on="HP_ID", validate="many_to_one",
                           indicator="_PERSON_JOIN")
    primary_match = master["_PERSON_JOIN"].eq("both")
    identity_conflict = primary_match & (
        (master["H_ID"].ne("") & master["_PERSON_H_ID"].ne("")
         & master["H_ID"].ne(master["_PERSON_H_ID"]))
        | (master["P_ID"].ne("") & master["_PERSON_P_ID"].ne("")
           & master["P_ID"].ne(master["_PERSON_P_ID"]))
    )
    primary_ok = primary_match & ~identity_conflict

    # Only a unique person pair can resolve a missing or invalid HP_ID.
    unique_pairs = persons.drop_duplicates(["H_ID", "P_ID"], keep=False)
    unique_pairs = unique_pairs.rename(columns={
        "HP_ID": "_FALLBACK_HP_ID",
        **{field: f"_FALLBACK_{field}" for field in PERSON_FIELDS},
    })
    master = checked_merge(master, unique_pairs, on=["H_ID", "P_ID"],
                           validate="many_to_one")
    fallback_ok = (
        ~primary_match
        & ~master["HP_ID"].str.fullmatch(r"[1-9][0-9]*")
        & master["H_ID"].str.fullmatch(r"[1-9][0-9]*")
        & master["P_ID"].str.fullmatch(r"[1-9][0-9]*")
        & master["_FALLBACK_HP_ID"].notna()
    )
    for field in PERSON_FIELDS:
        master[field] = master[field].where(primary_ok, "")
        master.loc[fallback_ok, field] = master.loc[fallback_ok, f"_FALLBACK_{field}"]
    unmatched_person = int((~(primary_ok | fallback_ok)).sum())
    master.drop(columns=["_PERSON_JOIN", "_PERSON_H_ID", "_PERSON_P_ID",
                         "_FALLBACK_HP_ID", *(f"_FALLBACK_{field}" for field in PERSON_FIELDS)],
                inplace=True)

    households = pd.read_csv(OUTPUT_DIR / "household_features.csv",
                             usecols=["H_ID", *HOUSEHOLD_FIELDS],
                             dtype=str, keep_default_na=False)
    if households["H_ID"].eq("").any() or not households["H_ID"].is_unique:
        raise ValueError("household_features H_ID must be nonblank and unique")
    master = checked_merge(master, households, on="H_ID", validate="many_to_one",
                           indicator="_HOUSEHOLD_JOIN")
    unmatched_household = int(master["_HOUSEHOLD_JOIN"].ne("both").sum())
    master.drop(columns="_HOUSEHOLD_JOIN", inplace=True)

    vehicle_ages = []
    for i in (1, 2, 3):
        available = master[f"AV_{i}"].eq("1")
        powertrain = master[f"POWERTRAIN_{i}"].map({
            "ICE": "ICE", "HEV": "ICE", "PHEV": "PHEV", "BEV": "BEV",
        }).where(available)
        master[f"POWERTRAIN_MNL_{i}"] = powertrain
        add_dummies(master, powertrain, available & powertrain.notna(), {
            "PHEV": f"PT_PHEV_{i}", "BEV": f"PT_BEV_{i}",
        })

        segment = master[f"SEGMENT_{i}"]
        add_dummies(master, segment, available & segment.isin(
            ["SMALL", "COMPACT", "MEDIUM", "LARGE"]), {
                "COMPACT": f"SEG_COMPACT_{i}", "MEDIUM": f"SEG_MEDIUM_{i}",
                "LARGE": f"SEG_LARGE_{i}",
            })

        age = pd.to_numeric(master[f"VEHICLE_AGE_{i}"], errors="coerce")
        vehicle_ages.append(age.where(available & np.isfinite(age) & age.ge(0)))

        status = master[f"STATUS_{i}"]
        add_dummies(master, status, available & status.isin(["1", "2", "3"]), {
            "1": f"STATUS_LOW_{i}", "3": f"STATUS_HIGH_{i}",
        })

    vehicle_age_mean = pd.concat(vehicle_ages, ignore_index=True).mean()
    for i, age in enumerate(vehicle_ages, start=1):
        master[f"VEHICLE_AGE_C_{i}"] = age - vehicle_age_mean

    purpose = master["TOUR_MAIN_PURPOSE"].map({
        "1": "WORK_BUSINESS", "2": "WORK_BUSINESS",
        "3": "EDUCATION_ESCORT_REF", "7": "EDUCATION_ESCORT_REF",
        "4": "SHOPPING_ERRAND", "5": "SHOPPING_ERRAND", "6": "LEISURE",
    })
    master["PURPOSE_GROUP"] = purpose
    add_dummies(master, purpose, purpose.notna(), {
        "WORK_BUSINESS": "PURPOSE_WORK_BUSINESS",
        "SHOPPING_ERRAND": "PURPOSE_SHOPPING_ERRAND",
        "LEISURE": "PURPOSE_LEISURE",
    })

    travel_minutes = pd.to_numeric(master["TOUR_ON_THE_WAY_TIME_MIN"], errors="coerce")
    travel_minutes = travel_minutes.where(np.isfinite(travel_minutes) & travel_minutes.ge(0))
    hours = travel_minutes / 60
    log_hours = np.log1p(hours)
    mean_hours, mean_log_hours = hours.mean(), log_hours.mean()
    master["TOUR_TIME_HOURS"] = hours
    master["TOUR_TIME_LINEAR_C"] = hours - mean_hours
    master["TOUR_TIME_LOG_C"] = log_hours - mean_log_hours
    accompaniment = pd.to_numeric(master["ANY_ACCOMPANIMENT"], errors="coerce")
    master["ACCOMPANIED"] = accompaniment.where(accompaniment.isin([0, 1])).astype("Int8")

    n_trips = pd.to_numeric(master["N_TRIPS"], errors="coerce")
    n_trips = n_trips.where(np.isfinite(n_trips) & n_trips.gt(0) & n_trips.mod(1).eq(0))
    mean_n_trips = n_trips.mean()
    master["N_TRIPS_C"] = n_trips - mean_n_trips

    sex = master["HP_SEX"]
    add_dummies(master, sex, sex.isin(["1", "2"]), {"2": "FEMALE"})
    age_group = master["alter_gr5"].map({
        **{str(code): "18_29" for code in (4, 5)},
        **{str(code): "30_49" for code in (6, 7, 8, 9)},
        **{str(code): "50_PLUS" for code in (10, 11, 12, 13, 14, 15)},
    })
    add_dummies(master, age_group, age_group.notna(), {
        "18_29": "AGE_18_29", "50_PLUS": "AGE_50_PLUS",
    })
    master["EMPLOYED"] = master["erwerb"].map({"0": 0, "1": 1}).astype("Int8")

    household_type = master["household_type"]
    add_dummies(master, household_type,
                household_type.isin(["FAMILY", "YOUNG", "ADULT", "SENIOR"]),
                {"FAMILY": "FAMILY_HH"})

    means = {
        "VEHICLE_AGE_C": vehicle_age_mean,
        "TOUR_TIME_LINEAR_C": mean_hours,
        "TOUR_TIME_LOG_C": mean_log_hours,
        "N_TRIPS_C": mean_n_trips,
    }
    for source, valid_codes, target in (
        ("oek_status", ["1", "2", "3", "4", "5"], "OEK_STATUS_C"),
        ("hhgr_gr", ["1", "2", "3", "4", "5"], "HH_SIZE_SCORE_C"),
        ("quali_opnv", ["1", "2", "3", "4"], "PT_QUALITY_C"),
        ("XMStadt", ["1", "2", "3", "4", "5", "6"], "XMSTADT_C"),
    ):
        values = pd.to_numeric(master[source].where(master[source].isin(valid_codes)))
        means[target] = values.mean()
        master[target] = values - means[target]

    region = master["RegioStaR4"]
    add_dummies(master, region, region.isin(["11", "12", "21", "22"]), {
        "12": "REGIO_12", "21": "REGIO_21", "22": "REGIO_22",
    })

    if len(master) != len(candidates) or not master["CHOICE_ID"].equals(candidates["CHOICE_ID"]):
        raise AssertionError("Encoded master changed candidate count or order")
    if not master[original.columns].equals(original):
        raise AssertionError("An original Phase 5 field changed during encoding")
    for i in (1, 2, 3):
        encoded = [f"POWERTRAIN_MNL_{i}", f"PT_PHEV_{i}", f"PT_BEV_{i}",
                   f"SEG_COMPACT_{i}", f"SEG_MEDIUM_{i}", f"SEG_LARGE_{i}",
                   f"VEHICLE_AGE_C_{i}", f"STATUS_LOW_{i}", f"STATUS_HIGH_{i}"]
        if not master.loc[master[f"AV_{i}"].eq("0"), encoded].isna().all().all():
            raise AssertionError(f"Unavailable alternative {i} has encoded attributes")

    output_path = OUTPUT_DIR / "mnl" / "encoded_master.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(output_path, index=False)

    print(f"Candidates in/out: {len(candidates):,} / {len(master):,}; "
          f"households: {master['H_ID'].nunique():,}")
    print("DAY_TYPE:", master["DAY_TYPE"].replace("", "missing").value_counts().to_dict())
    print(f"Two/three recorded alternatives: {master['AV_3'].eq('0').sum():,} / "
          f"{master['AV_3'].eq('1').sum():,}")
    print(f"Unmatched joins: Tour {unmatched_tour:,}; Person {unmatched_person:,} "
          f"(identity conflicts {identity_conflict.sum():,}, fallback {fallback_ok.sum():,}); "
          f"Household {unmatched_household:,}")
    missing_fields = [
        "PURPOSE_GROUP", "TOUR_TIME_HOURS", "ACCOMPANIED", "N_TRIPS_C",
        "FEMALE", "AGE_18_29", "EMPLOYED", "FAMILY_HH", "OEK_STATUS_C",
        "HH_SIZE_SCORE_C", "REGIO_12", "PT_QUALITY_C", "XMSTADT_C",
    ]
    print("Missing encoded context fields:", master[missing_fields].isna().sum().to_dict())
    vehicle_missing = {
        f"{field}_{i}": int(master.loc[master[f"AV_{i}"].eq("1"), f"{field}_{i}"].isna().sum())
        for i in (1, 2, 3) for field in ("POWERTRAIN_MNL", "VEHICLE_AGE_C")
    }
    print("Missing encoded vehicle fields on available alternatives:", vehicle_missing)
    print("Centering means:", {name: f"{value:.15g}" for name, value in means.items()})
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
