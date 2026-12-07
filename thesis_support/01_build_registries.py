"""Build independent household and directly reported trip files from raw MiD 2023."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
VALID_CAR_IDS = {"1", "2", "3"}
VALID_CAR_COUNTS = {"0", "1", "2", "3"}
POWERTRAIN_MAP = {
    "1": "ICE", "2": "ICE", "3": "HEV", "4": "PHEV",
    "5": "BEV", "6": "ICE", "7": "OTHER",
}
POWERTRAIN_COUNTS = ["N_ICE", "N_HEV", "N_PHEV", "N_BEV", "N_OTHER_UNKNOWN_PT"]
TRIP_COLUMNS = [
    "H_ID", "HP_ID", "P_ID", "W_ID", "W_RBW", "W_SO1", "W_ZWECK",
    "hwzweck2", "W_SZ", "W_AZ", "W_FOLGETAG", "wegmin", "wegkm",
    "pkw_fmf", "W_WAUTO", "W_ANZBEGL", "W_BEGL_HH", "W_GEW", "ST_JAHR",
    "BLAND", "hvm", "arbwo", "feiertag",
]


def read_raw(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read selected raw columns without converting identifiers or MiD codes."""
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)[columns]


def fleet_status(row: pd.Series) -> str:
    reported = row["H_ANZAUTO"]
    if reported not in VALID_CAR_COUNTS or row["HAS_MISSING_A_ID"]:
        return "UNKNOWN"
    if row["HAS_DUPLICATE_A_ID"] or row["HAS_NONSTANDARD_A_ID"]:
        return "CONFLICT"

    expected = set(str(number) for number in range(1, int(reported) + 1))
    recorded = set(row["RECORDED_FLEET_SET"].split("|")) if row["RECORDED_FLEET_SET"] else set()
    if len(recorded) > len(expected):
        return "CONFLICT"
    if len(recorded) < len(expected):
        return "FEWER_RECORDED"
    return "MATCHED" if recorded == expected else "CONFLICT"


def build_households() -> tuple[pd.DataFrame, int, int]:
    households = read_raw(RAW_DIR / "MiD2023_Haushalte.csv", ["H_ID", "H_ANZAUTO", "H_GEW", "BLAND"])
    cars = read_raw(RAW_DIR / "MiD2023_Autos.csv", ["H_ID", "A_ID", "A_ANTRIEB"])
    if households["H_ID"].eq("").any() or not households["H_ID"].is_unique:
        raise ValueError("Raw Haushalte must have a nonblank, unique H_ID per row")

    # Only the documented recorded car slots 1, 2 and 3 enter the fleet set.
    car_summary = cars.groupby("H_ID", sort=False).agg(
        N_RECORDED_CARS=("A_ID", lambda ids: ids[ids.isin(VALID_CAR_IDS)].nunique()),
        RECORDED_FLEET_SET=("A_ID", lambda ids: "|".join(sorted(set(ids[ids.isin(VALID_CAR_IDS)]), key=int))),
        HAS_MISSING_A_ID=("A_ID", lambda ids: ids.eq("").any()),
        HAS_NONSTANDARD_A_ID=("A_ID", lambda ids: (ids.ne("") & ~ids.isin(VALID_CAR_IDS)).any()),
        HAS_DUPLICATE_A_ID=("A_ID", lambda ids: ids.duplicated().any()),
    ).reset_index()

    # Resolve each valid recorded slot once. Conflicting raw codes make that slot ambiguous.
    valid_cars = cars.loc[cars["A_ID"].isin(VALID_CAR_IDS)]
    slots = valid_cars.groupby(["H_ID", "A_ID"], sort=False)["A_ANTRIEB"].agg(
        lambda codes: codes.iloc[0] if codes.nunique() == 1 else ""
    ).reset_index()
    slots["POWERTRAIN"] = slots["A_ANTRIEB"].map(POWERTRAIN_MAP).fillna("OTHER_UNKNOWN_PT")
    slots.loc[slots["POWERTRAIN"].eq("OTHER"), "POWERTRAIN"] = "OTHER_UNKNOWN_PT"
    powertrain = pd.crosstab(slots["H_ID"], slots["POWERTRAIN"])
    powertrain = powertrain.reindex(columns=["ICE", "HEV", "PHEV", "BEV", "OTHER_UNKNOWN_PT"], fill_value=0)
    powertrain.columns = POWERTRAIN_COUNTS
    powertrain = powertrain.reset_index()

    registry = households.merge(car_summary, on="H_ID", how="left", validate="one_to_one")
    if len(registry) != len(households):
        raise AssertionError("Household join changed the number of rows")
    registry["N_RECORDED_CARS"] = registry["N_RECORDED_CARS"].fillna(0).astype(int)
    registry["RECORDED_FLEET_SET"] = registry["RECORDED_FLEET_SET"].fillna("")
    for column in ("HAS_MISSING_A_ID", "HAS_NONSTANDARD_A_ID", "HAS_DUPLICATE_A_ID"):
        registry[column] = registry[column].eq(True)

    valid_count = registry["H_ANZAUTO"].isin(VALID_CAR_COUNTS)
    for column, counts in (
        ("IS_NO_CAR_HH", {"0"}),
        ("IS_SINGLE_CAR_HH", {"1"}),
        ("IS_MULTI_CAR_HH", {"2", "3"}),
    ):
        registry[column] = ""
        registry.loc[valid_count, column] = registry.loc[valid_count, "H_ANZAUTO"].isin(counts).astype(int)

    registry["FLEET_RECORD_MATCH_STATUS"] = registry.apply(fleet_status, axis=1)
    registry = registry.merge(powertrain, on="H_ID", how="left", validate="one_to_one", sort=False)
    registry[POWERTRAIN_COUNTS] = registry[POWERTRAIN_COUNTS].fillna(0).astype(int)
    if not registry[POWERTRAIN_COUNTS].sum(axis=1).eq(registry["N_RECORDED_CARS"]).all():
        raise AssertionError("Recorded powertrain counts do not sum to recorded cars")

    registry["FLEET_POWERTRAIN_GROUP"] = "OTHER_UNKNOWN"
    registry.loc[registry["H_ANZAUTO"].eq("0"), "FLEET_POWERTRAIN_GROUP"] = "NO_CAR"
    classifiable = (registry["H_ANZAUTO"].isin({"1", "2", "3"})
                    & registry["FLEET_RECORD_MATCH_STATUS"].eq("MATCHED")
                    & registry["N_RECORDED_CARS"].gt(0)
                    & registry["N_OTHER_UNKNOWN_PT"].eq(0))
    n_non_plugin = registry["N_ICE"] + registry["N_HEV"]
    n_plugin = registry["N_PHEV"] + registry["N_BEV"]
    registry.loc[classifiable & n_non_plugin.gt(0) & n_plugin.eq(0), "FLEET_POWERTRAIN_GROUP"] = "NON_PLUGIN_ONLY"
    registry.loc[classifiable & n_non_plugin.gt(0) & n_plugin.gt(0), "FLEET_POWERTRAIN_GROUP"] = "MIXED"
    registry.loc[classifiable & n_non_plugin.eq(0) & n_plugin.gt(0), "FLEET_POWERTRAIN_GROUP"] = "PLUGIN_ONLY"
    registry = registry[[
        "H_ID", "H_ANZAUTO", "N_RECORDED_CARS", "RECORDED_FLEET_SET",
        "IS_NO_CAR_HH", "IS_SINGLE_CAR_HH", "IS_MULTI_CAR_HH",
        "FLEET_RECORD_MATCH_STATUS", "H_GEW", "BLAND",
        *POWERTRAIN_COUNTS, "FLEET_POWERTRAIN_GROUP",
    ]]
    if not registry["H_ID"].is_unique or set(registry["H_ID"]) != set(households["H_ID"]):
        raise AssertionError("Household registry does not cover raw Haushalte exactly")

    unmatched_car_rows = int((~cars["H_ID"].isin(households["H_ID"])).sum())
    return registry, len(cars), unmatched_car_rows


def build_trips(path: Path) -> tuple[int, int, int]:
    raw_path = RAW_DIR / "MiD2023_Wege.csv"
    header = pd.read_csv(raw_path, nrows=0).columns.tolist()
    required = [column for column in TRIP_COLUMNS if column != "W_RBW"]
    missing = [column for column in required if column not in header]
    if "W_RBW" not in header or missing:
        raise ValueError(f"Raw Wege is missing required columns: {missing + ([] if 'W_RBW' in header else ['W_RBW'])}")
    columns = [*TRIP_COLUMNS, *(column for column in header if column.startswith("W_VM_"))]

    raw_rows = detailed_rows = rbw_rows = 0
    for chunk in pd.read_csv(raw_path, usecols=columns, dtype=str, keep_default_na=False, chunksize=100_000):
        chunk = chunk[columns]
        unexpected = set(chunk["W_RBW"]) - {"0", "1"}
        if unexpected:
            raise ValueError(f"Unexpected W_RBW codes: {sorted(unexpected)}")
        chunk.insert(0, "TRIP_UID", range(raw_rows + 1, raw_rows + len(chunk) + 1))
        detailed = chunk.loc[chunk["W_RBW"].eq("0")]
        detailed.to_csv(path, mode="w" if raw_rows == 0 else "a", header=raw_rows == 0, index=False)
        raw_rows += len(chunk)
        detailed_rows += len(detailed)
        rbw_rows += int(chunk["W_RBW"].eq("1").sum())

    if detailed_rows != raw_rows - rbw_rows:
        raise AssertionError("Retained trips do not equal the raw W_RBW=0 count")
    saved_ids = pd.read_csv(path, usecols=["TRIP_UID"], dtype=str)["TRIP_UID"]
    if len(saved_ids) != detailed_rows or not saved_ids.is_unique:
        raise AssertionError("Saved trips have a duplicate TRIP_UID or incorrect row count")
    return raw_rows, detailed_rows, rbw_rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    registry, car_rows, unmatched_car_rows = build_households()
    registry.to_csv(OUTPUT_DIR / "household_registry.csv", index=False)
    raw_trips, detailed_trips, rbw_removals = build_trips(OUTPUT_DIR / "trips_base.csv")

    print(f"Raw: {len(registry):,} households; {car_rows:,} car rows; {raw_trips:,} trips")
    print(f"Trips: {detailed_trips:,} directly reported; {rbw_removals:,} rbW removed")
    print("Household car categories:")
    for count, label in (("0", "no-car"), ("1", "single-car"), ("2", "multi-car (2)"), ("3", "multi-car (3+)")):
        print(f"  {label}: {registry['H_ANZAUTO'].eq(count).sum():,}")
    print(f"  uncategorized: {(~registry['H_ANZAUTO'].isin(VALID_CAR_COUNTS)).sum():,}")
    print("Fleet match status:")
    status_counts = registry["FLEET_RECORD_MATCH_STATUS"].value_counts()
    for status in ("MATCHED", "FEWER_RECORDED", "CONFLICT", "UNKNOWN"):
        print(f"  {status}: {status_counts.get(status, 0):,}")
    print("Recorded fleet powertrain groups:")
    powertrain_groups = registry["FLEET_POWERTRAIN_GROUP"].value_counts()
    for group in ("NO_CAR", "NON_PLUGIN_ONLY", "MIXED", "PLUGIN_ONLY", "OTHER_UNKNOWN"):
        print(f"  {group}: {powertrain_groups.get(group, 0):,}")
    print(f"Car rows without a raw household H_ID: {unmatched_car_rows:,}")
    print(f"Saved: {OUTPUT_DIR / 'household_registry.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'trips_base.csv'}")


if __name__ == "__main__":
    main()
