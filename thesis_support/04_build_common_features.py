"""Extract common household, person, and vehicle features from raw MiD 2023."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
AGE_COLUMNS = [f"HP_ALTER_{number}" for number in range(1, 7)]
HOUSEHOLD_COLUMNS = [
    "H_ID", "H_GEW", "H_ANZAUTO", "hhgr_gr", "oek_status", "H_MIETE",
    "H_ANZRAD", "H_ANZPED", "H_CS", "RegioStaR4", "XMStadt", "quali_opnv",
]
PERSON_COLUMNS = [
    "H_ID", "HP_ID", "P_ID", "P_GEW", "HP_SEX", "alter_gr5", "erwerb",
    "P_VRAD", "P_VPED", "carsharing",
]
VEHICLE_COLUMNS = [
    "H_ID", "A_ID", "A_GEW", "A_ANTRIEB", "seg_kba_gr", "A_BAUJ",
    "A_HALTER", "status", "ST_JAHR",
]
POWERTRAIN_MAP = {
    "1": "ICE", "2": "ICE", "3": "HEV", "4": "PHEV", "5": "BEV",
    "6": "ICE", "7": "OTHER",
}
SEGMENT_MAP = {"1": "SMALL", "2": "COMPACT", "3": "MEDIUM", "4": "LARGE"}


def build_household_features() -> pd.DataFrame:
    raw = pd.read_csv(
        RAW_DIR / "MiD2023_Haushalte.csv",
        usecols=[*HOUSEHOLD_COLUMNS, "H_GR", "H_ART", *AGE_COLUMNS],
        dtype=str, keep_default_na=False,
    )
    if raw["H_ID"].eq("").any() or not raw["H_ID"].is_unique:
        raise ValueError("Raw Haushalte has a blank or duplicate H_ID")

    ages = raw[AGE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    size = pd.to_numeric(raw["H_GR"], errors="coerce")
    expected = pd.DataFrame({column: size.ge(number) for number, column in enumerate(AGE_COLUMNS, 1)})
    valid_age = ages.ge(0) & ages.le(85)
    unknown_age = ages.eq(999)
    absent = pd.DataFrame({column: ages[column].eq(3300 + number)
                           for number, column in enumerate(AGE_COLUMNS, 1)})
    slots_consistent = ((expected & (valid_age | unknown_age)) | (~expected & absent)).all(axis=1)
    private = ((raw["H_ART"].eq("1") & size.eq(1))
               | (raw["H_ART"].eq("2") & size.between(2, 6)))
    eligible = private & slots_consistent
    child = (valid_age & ages.lt(18) & expected).any(axis=1)
    complete = eligible & size.lt(6) & (valid_age | ~expected).all(axis=1)

    household_type = pd.Series("", index=raw.index)
    household_type.loc[eligible & child] = "FAMILY"
    household_type.loc[complete & ((ages.ge(18) & ages.le(34)) | ~expected).all(axis=1)] = "YOUNG"
    household_type.loc[complete & ((ages.ge(65) & ages.le(85)) | ~expected).all(axis=1)] = "SENIOR"
    household_type.loc[complete & household_type.eq("")
                       & ((ages.ge(18) & ages.le(85)) | ~expected).all(axis=1)] = "ADULT"

    features = raw[HOUSEHOLD_COLUMNS].copy()
    features.insert(4, "household_type", household_type)
    if len(features) != len(raw) or not features["H_ID"].equals(raw["H_ID"]):
        raise AssertionError("Household features changed the raw household universe")
    if not features["RegioStaR4"].isin(["11", "12", "21", "22"]).all():
        raise ValueError("Raw RegioStaR4 contains an unexpected category")

    print("Household-type examples (H_ID, size, observed ages):")
    for label in ("FAMILY", "YOUNG", "SENIOR", "ADULT"):
        sample = raw.loc[household_type.eq(label)].head(1)
        if not sample.empty:
            row = sample.iloc[0]
            print(f"  {label}: {row['H_ID']}, {row['H_GR']}, "
                  f"{[row[column] for column in AGE_COLUMNS[:int(row['H_GR'])]]}")
    unclassified = household_type.eq("")
    print(f"Unclassified households: {unclassified.sum():,} "
          f"(non-private: {(unclassified & raw['H_ART'].eq('3')).sum():,}; "
          f"private size 6+ without confirmed child: "
          f"{(unclassified & private & size.eq(6)).sum():,})")
    return features


def build_person_features() -> pd.DataFrame:
    persons = pd.read_csv(RAW_DIR / "MiD2023_Personen.csv", usecols=PERSON_COLUMNS,
                          dtype=str, keep_default_na=False)[PERSON_COLUMNS]
    invalid_hp = ~persons["HP_ID"].str.fullmatch(r"[1-9][0-9]*")
    duplicate_hp = persons["HP_ID"].duplicated(keep=False)
    if invalid_hp.any() or duplicate_hp.any():
        raise ValueError(f"Raw Personen has {invalid_hp.sum()} invalid and "
                         f"{duplicate_hp.sum()} duplicate HP_ID rows")
    assigned = persons["H_ID"].str.fullmatch(r"[1-9][0-9]*")
    duplicate_pair = persons.loc[assigned].duplicated(["H_ID", "P_ID"], keep=False)
    if duplicate_pair.any():
        raise ValueError(f"Raw Personen has {duplicate_pair.sum()} ambiguous nonzero H_ID/P_ID rows")
    print(f"Persons with unassignable H_ID=0, retained by HP_ID: {persons['H_ID'].eq('0').sum():,}")
    return persons


def build_vehicle_features() -> pd.DataFrame:
    raw = pd.read_csv(RAW_DIR / "MiD2023_Autos.csv", usecols=VEHICLE_COLUMNS,
                      dtype=str, keep_default_na=False)[VEHICLE_COLUMNS]
    valid_id = (raw["H_ID"].str.fullmatch(r"[1-9][0-9]*")
                & raw["A_ID"].isin(["1", "2", "3"]))
    duplicate_pair = raw.duplicated(["H_ID", "A_ID"], keep=False)
    invalid_rows = int((~valid_id).sum())
    duplicate_rows = int((valid_id & duplicate_pair).sum())
    print(f"Vehicle identifier issues: {invalid_rows:,} invalid rows; "
          f"{duplicate_rows:,} rows with a duplicate (H_ID, A_ID)")
    # Exclude every ambiguous pair, never keep an arbitrary first duplicate.
    cars = raw.loc[valid_id & ~duplicate_pair].copy()
    cars["POWERTRAIN"] = cars["A_ANTRIEB"].map(POWERTRAIN_MAP)
    cars["SEGMENT"] = cars["seg_kba_gr"].map(SEGMENT_MAP)
    survey_year = pd.to_numeric(cars["ST_JAHR"], errors="coerce")
    build_year = pd.to_numeric(cars["A_BAUJ"], errors="coerce")
    valid_years = (survey_year.isin([2023, 2024]) & build_year.between(1900, 2024)
                   & survey_year.ge(build_year))
    cars["VEHICLE_AGE"] = (survey_year - build_year).where(valid_years).astype("Int64")
    if cars.duplicated(["H_ID", "A_ID"]).any():
        raise AssertionError("Vehicle features contain a duplicate (H_ID, A_ID)")
    print("Vehicle-age examples (H_ID, A_ID, survey year, build year, age):")
    for year in ("2023", "2024"):
        example = cars.loc[cars["ST_JAHR"].eq(year) & cars["VEHICLE_AGE"].notna()].head(1)
        if not example.empty:
            print("  " + ", ".join(str(value) for value in
                                 example.iloc[0][["H_ID", "A_ID", "ST_JAHR", "A_BAUJ", "VEHICLE_AGE"]]))
    print(f"Raw vehicle rows: {len(raw):,}; identifiable unique vehicle rows: {len(cars):,}")
    return cars


def main() -> None:
    households = build_household_features()
    persons = build_person_features()
    cars = build_vehicle_features()
    households.to_csv(OUTPUT_DIR / "household_features.csv", index=False)
    persons.to_csv(OUTPUT_DIR / "person_features.csv", index=False)
    cars.to_csv(OUTPUT_DIR / "vehicle_features.csv", index=False)

    print(f"Households: {len(households):,} raw / output; "
          f"persons: {len(persons):,} raw / output; vehicles: {len(cars):,} output")
    print("household_type:", households["household_type"].replace("", "NA").value_counts().to_dict())
    print("H_ANZAUTO:", households["H_ANZAUTO"].value_counts().to_dict())
    household_missing = {
        "H_ANZAUTO": {"99"}, "H_MIETE": {"9", "309"}, "H_ANZRAD": {"99"},
        "H_ANZPED": {"99"}, "H_CS": {"9"}, "RegioStaR4": set(),
        "XMStadt": {"95"}, "quali_opnv": {"95"},
    }
    person_missing = {
        "HP_SEX": {"9"}, "alter_gr5": set(), "erwerb": {"9"}, "P_VRAD": {"9"},
        "P_VPED": {"9", "402"}, "carsharing": {"9", "202", "206", "403"},
    }
    print("Selected raw household missing/inapplicable codes:",
          {column: int(households[column].isin(codes | {""}).sum())
           for column, codes in household_missing.items()})
    print("Selected raw person missing/inapplicable codes:",
          {column: int(persons[column].isin(codes | {""}).sum())
           for column, codes in person_missing.items()})
    print("POWERTRAIN:", cars["POWERTRAIN"].fillna("NA").value_counts().to_dict())
    print("SEGMENT:", cars["SEGMENT"].fillna("NA").value_counts().to_dict())
    print("Raw status:", cars["status"].value_counts().to_dict())
    print("Raw A_HALTER:", cars["A_HALTER"].value_counts().to_dict())
    age = cars["VEHICLE_AGE"]
    print(f"VEHICLE_AGE: {age.isna().sum():,} missing; valid range "
          f"{age.min()} to {age.max()} years")
    for name in ("household_features.csv", "person_features.csv", "vehicle_features.csv"):
        print(f"Saved: {OUTPUT_DIR / name}")


if __name__ == "__main__":
    main()
