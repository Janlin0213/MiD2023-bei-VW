"""Map observed diary-day drivers to recorded cars in multi-car households."""

from pathlib import Path

import pandas as pd


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TRIP_COLUMNS = [
    "TRIP_UID", "H_ID", "HP_ID", "P_ID", "W_ID", "TOUR_ID",
    "TOUR_ASSIGNMENT_STATUS", "HOME_ORIGIN", "W_WAUTO", "W_SZ", "pkw_fmf",
]
USE_COLUMNS = [
    "TRIP_UID", "H_ID", "HP_ID", "P_ID", "DRIVER_ID", "W_ID", "TOUR_ID",
    "TOUR_ASSIGNMENT_STATUS", "HOME_ORIGIN", "A_ID", "W_SZ",
]
MAPPING_COLUMNS = [
    "H_ID", "N_OBSERVED_RECORDED_CAR_DRIVERS", "N_USED_RECORDED_CARS",
    "N_RECORDED_CAR_DRIVER_TRIPS", "CELL_ID", "MAPPING_COVERAGE",
]


def validated_driver_ids(trips: pd.DataFrame) -> pd.Series:
    """Prefer a cross-checked HP_ID; fall back only to an unambiguous H_ID/P_ID."""
    identities = trips[["HP_ID", "H_ID", "P_ID"]].drop_duplicates().copy()
    identities["PAIR"] = identities["H_ID"] + "|" + identities["P_ID"]
    has_hp = identities["HP_ID"].str.fullmatch(r"[1-9][0-9]*")
    has_pair = (identities["H_ID"].str.fullmatch(r"[0-9]+")
                & identities["P_ID"].str.fullmatch(r"[1-9][0-9]*"))
    bad_hp = set(identities.loc[has_hp].groupby("HP_ID")["PAIR"].nunique().loc[lambda x: x > 1].index)
    bad_pair = set(identities.loc[has_hp & has_pair].groupby("PAIR")["HP_ID"].nunique().loc[lambda x: x > 1].index)
    ambiguous_pair = set(identities.groupby("PAIR").size().loc[lambda x: x > 1].index)

    pair = trips["H_ID"] + "|" + trips["P_ID"]
    hp_numeric = trips["HP_ID"].str.fullmatch(r"[1-9][0-9]*")
    pair_numeric = (trips["H_ID"].str.fullmatch(r"[0-9]+")
                    & trips["P_ID"].str.fullmatch(r"[1-9][0-9]*"))
    use_hp = hp_numeric & pair_numeric & ~trips["HP_ID"].isin(bad_hp) & ~pair.isin(bad_pair)
    use_pair = (~hp_numeric & pair_numeric & trips["H_ID"].ne("0")
                & ~pair.isin(ambiguous_pair))
    driver = pd.Series("", index=trips.index)
    driver.loc[use_hp] = "HP:" + trips.loc[use_hp, "HP_ID"]
    driver.loc[use_pair] = "PAIR:" + pair.loc[use_pair]
    return driver


def build_use(trips: pd.DataFrame, households: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep every definite driver trip matched to its own household's fleet."""
    if trips["TRIP_UID"].eq("").any() or not trips["TRIP_UID"].is_unique:
        raise ValueError("trip_registry must have a nonblank, unique TRIP_UID")
    driver = validated_driver_ids(trips)
    wid = pd.to_numeric(trips["W_ID"], errors="coerce")
    valid_wid = wid.notna() & wid.ge(1) & wid.mod(1).eq(0)
    duplicate_wid = pd.DataFrame({"DRIVER_ID": driver, "W_ID": wid}).duplicated(keep=False)
    valid_trip_id = trips["TRIP_UID"].str.fullmatch(r"[1-9][0-9]*") & valid_wid & ~duplicate_wid

    fleet = {row.H_ID: set(row.RECORDED_FLEET_SET.split("|")) if row.RECORDED_FLEET_SET else set()
             for row in households.itertuples(index=False)}
    candidates = trips.loc[trips["H_ID"].isin(fleet) & trips["pkw_fmf"].eq("1")].copy()
    candidates["DRIVER_ID"] = driver.loc[candidates.index]
    candidates["VALID_IDS"] = (valid_trip_id.loc[candidates.index] & candidates["DRIVER_ID"].ne(""))
    matched = pd.Series(
        [car in fleet[hh] for hh, car in zip(candidates["H_ID"], candidates["W_WAUTO"])],
        index=candidates.index,
    )
    identity_exclusions = int((matched & ~candidates["VALID_IDS"]).sum())
    selected = candidates.loc[matched & candidates["VALID_IDS"]].copy()
    selected["A_ID"] = selected["W_WAUTO"]
    use = selected[USE_COLUMNS]
    if not use["TRIP_UID"].is_unique or not (selected["pkw_fmf"] == "1").all():
        raise AssertionError("Selected driver trips have duplicate IDs or uncertain driver roles")
    if not all(car in fleet[hh] for hh, car in zip(use["H_ID"], use["A_ID"])):
        raise AssertionError("Selected car is not in its household's recorded fleet")

    issues = {
        "identity_exclusions": identity_exclusions,
        "unmatched_fleet": int((~matched).sum()),
        "other_vehicle": int((~matched & candidates["W_WAUTO"].eq("4")).sum()),
        "vehicle_not_collected": int((~matched & candidates["W_WAUTO"].eq("202")).sum()),
        "unknown_vehicle": int((~matched & candidates["W_WAUTO"].eq("9")).sum()),
        "standard_id_absent": int((~matched & candidates["W_WAUTO"].isin(["1", "2", "3"])).sum()),
    }
    return use, issues


def build_mapping(use: pd.DataFrame, households: pd.DataFrame) -> pd.DataFrame:
    """Classify each multi-car household from distinct observed driver-car edges."""
    edges = use[["H_ID", "DRIVER_ID", "A_ID"]].drop_duplicates()
    grouped = edges.groupby("H_ID")
    driver_counts = grouped["DRIVER_ID"].nunique()
    car_counts = grouped["A_ID"].nunique()
    edge_counts = grouped.size()
    trip_counts = use.groupby("H_ID").size()

    mapping = households[["H_ID"]].copy()
    mapping["N_OBSERVED_RECORDED_CAR_DRIVERS"] = mapping["H_ID"].map(driver_counts).fillna(0).astype(int)
    mapping["N_USED_RECORDED_CARS"] = mapping["H_ID"].map(car_counts).fillna(0).astype(int)
    mapping["N_RECORDED_CAR_DRIVER_TRIPS"] = mapping["H_ID"].map(trip_counts).fillna(0).astype(int)
    n_drivers = mapping["N_OBSERVED_RECORDED_CAR_DRIVERS"]
    n_cars = mapping["N_USED_RECORDED_CARS"]
    n_edges = mapping["H_ID"].map(edge_counts).fillna(0).astype(int)
    mapping["CELL_ID"] = 0
    mapping.loc[(n_drivers == 1) & (n_cars == 1), "CELL_ID"] = 1
    mapping.loc[(n_drivers == 1) & (n_cars >= 2), "CELL_ID"] = 2
    mapping.loc[(n_drivers >= 2) & (n_edges == n_drivers) & (n_cars == n_drivers), "CELL_ID"] = 3
    mapping.loc[(n_drivers >= 2) & (mapping["CELL_ID"] == 0), "CELL_ID"] = 4
    mapping["MAPPING_COVERAGE"] = n_drivers.gt(0).astype(int)

    if not mapping["H_ID"].is_unique or len(mapping) != len(households):
        raise AssertionError("Household mapping lost or duplicated a multi-car household")
    if not mapping["MAPPING_COVERAGE"].eq(mapping["CELL_ID"].ne(0).astype(int)).all():
        raise AssertionError("Coverage and cell assignment disagree")
    if not mapping.loc[mapping["CELL_ID"].eq(0), "N_RECORDED_CAR_DRIVER_TRIPS"].eq(0).all():
        raise AssertionError("Cell 0 contains a qualifying driver trip")
    return mapping[MAPPING_COLUMNS]


def main() -> None:
    registry = pd.read_csv(
        OUTPUT_DIR / "household_registry.csv",
        usecols=["H_ID", "H_ANZAUTO", "IS_MULTI_CAR_HH", "RECORDED_FLEET_SET"],
        dtype=str, keep_default_na=False,
    )
    if not registry["H_ID"].is_unique:
        raise ValueError("household_registry has duplicate H_ID values")
    if not registry["IS_MULTI_CAR_HH"].eq("1").equals(registry["H_ANZAUTO"].isin(["2", "3"])):
        raise ValueError("Multi-car flag disagrees with H_ANZAUTO")
    households = registry.loc[registry["IS_MULTI_CAR_HH"].eq("1"), ["H_ID", "RECORDED_FLEET_SET"]]
    trips = pd.read_csv(OUTPUT_DIR / "trip_registry.csv", usecols=TRIP_COLUMNS,
                        dtype=str, keep_default_na=False)[TRIP_COLUMNS]
    use, issues = build_use(trips, households)
    mapping = build_mapping(use, households)
    use.to_csv(OUTPUT_DIR / "driver_vehicle_use.csv", index=False)
    mapping.to_csv(OUTPUT_DIR / "household_mapping.csv", index=False)

    covered = int(mapping["MAPPING_COVERAGE"].sum())
    cell_counts = mapping["CELL_ID"].value_counts()
    print(f"Multi-car households: {len(mapping):,}")
    print(f"Observed driver-car relationship: {covered:,} ({covered / len(mapping):.1%}); "
          f"Cell 0: {cell_counts.get(0, 0):,}")
    for cell in range(1, 5):
        print(f"  Cell {cell}: {cell_counts.get(cell, 0):,} "
              f"({cell_counts.get(cell, 0) / covered:.1%} of classifiable households)")
    print(f"Single-driver households: {cell_counts.get(1, 0) + cell_counts.get(2, 0):,}; "
          f"multi-driver: {cell_counts.get(3, 0) + cell_counts.get(4, 0):,}")
    print(f"Qualifying driver-car trips: {len(use):,}")
    home = use["HOME_ORIGIN"].value_counts()
    print(f"  HOME_ORIGIN=1: {home.get('1', 0):,}; =0: {home.get('0', 0):,}; "
          f"unknown: {(~use['HOME_ORIGIN'].isin(['0', '1'])).sum():,}")
    print(f"  with TOUR_ID: {use['TOUR_ID'].ne('').sum():,}; "
          f"without TOUR_ID: {use['TOUR_ID'].eq('').sum():,}")
    within_tour = use.loc[use["TOUR_ID"].ne("")].groupby(
        ["H_ID", "DRIVER_ID", "TOUR_ID"]
    )["A_ID"].nunique()
    print(f"Driver-tour combinations with >=2 recorded cars: {within_tour.ge(2).sum():,}")
    print(f"Fleet-unmatched definite-driver trips: {issues['unmatched_fleet']:,} "
          f"(other vehicle 4: {issues['other_vehicle']:,}; not collected 202: "
          f"{issues['vehicle_not_collected']:,}; unknown 9: {issues['unknown_vehicle']:,}; "
          f"standard ID absent: {issues['standard_id_absent']:,})")
    print(f"Matched trips excluded for ambiguous identifiers: {issues['identity_exclusions']:,}")
    print(f"Saved: {OUTPUT_DIR / 'driver_vehicle_use.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'household_mapping.csv'}")


if __name__ == "__main__":
    main()
