"""Build unencoded wide vehicle-choice candidates from the saved registries."""

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
BASE_COLUMNS = [
    "CHOICE_ID", "TRIP_UID", "TOUR_ID", "H_ID", "HP_ID", "P_ID",
    "CHOICE", "AV_1", "AV_2", "AV_3", "W_GEW", "arbwo", "feiertag",
    "DAY_TYPE", "CELL_ID",
]
VEHICLE_FIELDS = {
    "A_ID": "A_ID", "POWERTRAIN": "POWERTRAIN", "SEGMENT": "SEGMENT",
    "VEHICLE_AGE": "VEHICLE_AGE", "A_HALTER": "HOLDER", "status": "STATUS",
}


def merge_unchanged(left: pd.DataFrame, right: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Make one-to-one and many-to-one joins explicit and reject row multiplication."""
    joined = left.merge(right, **kwargs)
    if len(joined) != len(left):
        raise AssertionError("A source join changed the number of choice occasions")
    return joined


def main() -> None:
    use = pd.read_csv(OUTPUT_DIR / "driver_vehicle_use.csv", dtype=str, keep_default_na=False)
    if not use["TRIP_UID"].is_unique:
        raise ValueError("driver_vehicle_use has duplicate TRIP_UID values")
    home = use.loc[use["HOME_ORIGIN"].eq("1")].copy()
    no_tour = int(home["TOUR_ID"].eq("").sum())
    focal = home.loc[home["TOUR_ID"].ne("")].copy()
    valid_ids = (focal["TRIP_UID"].str.fullmatch(r"[1-9][0-9]*")
                 & focal["H_ID"].str.fullmatch(r"[1-9][0-9]*")
                 & focal["DRIVER_ID"].str.fullmatch(
                     r"HP:[1-9][0-9]*|PAIR:[1-9][0-9]*\|[1-9][0-9]*"))
    invalid_ids = int((~valid_ids).sum())
    focal = focal.loc[valid_ids].copy()
    if not focal["TRIP_UID"].is_unique or not focal["TOUR_ID"].is_unique:
        raise AssertionError("A focal trip or tour appears more than once")
    if not focal["TOUR_ASSIGNMENT_STATUS"].eq("ASSIGNED").all():
        raise AssertionError("Focal trips must have Phase 2 ASSIGNED status")

    tours = pd.read_csv(OUTPUT_DIR / "tour_registry.csv",
                        usecols=["TOUR_ID", "FIRST_TRIP_UID", "TOUR_CLOSED"],
                        dtype=str, keep_default_na=False)
    if not tours["TOUR_ID"].is_unique:
        raise ValueError("tour_registry has duplicate TOUR_ID values")
    focal = merge_unchanged(focal, tours, on="TOUR_ID", how="left", validate="one_to_one")
    bad_tours = focal["FIRST_TRIP_UID"].isna() | focal["TRIP_UID"].ne(focal["FIRST_TRIP_UID"])
    if bad_tours.any():
        raise AssertionError(f"{bad_tours.sum()} focal trips do not match their tour's FIRST_TRIP_UID")

    households = pd.read_csv(OUTPUT_DIR / "household_registry.csv",
                             usecols=["H_ID", "H_ANZAUTO", "IS_MULTI_CAR_HH",
                                      "FLEET_RECORD_MATCH_STATUS", "RECORDED_FLEET_SET"],
                             dtype=str, keep_default_na=False)
    if not households["H_ID"].is_unique:
        raise ValueError("household_registry has duplicate H_ID values")
    focal = merge_unchanged(focal, households, on="H_ID", how="left", validate="many_to_one")
    eligible = (focal["IS_MULTI_CAR_HH"].eq("1")
                & focal["FLEET_RECORD_MATCH_STATUS"].eq("MATCHED"))
    ineligible_occasions = int((~eligible).sum())
    candidates = focal.loc[eligible].copy()
    expected_fleet = ((candidates["H_ANZAUTO"].eq("2") & candidates["RECORDED_FLEET_SET"].eq("1|2"))
                      | (candidates["H_ANZAUTO"].eq("3") & candidates["RECORDED_FLEET_SET"].eq("1|2|3")))
    if not expected_fleet.all():
        raise AssertionError("A MATCHED multi-car household lacks the expected recorded alternatives")
    fleet_ids = candidates["RECORDED_FLEET_SET"].str.split("|")
    if not all(car in fleet for car, fleet in zip(candidates["A_ID"], fleet_ids)):
        raise AssertionError("A focal CHOICE is not in its household's recorded fleet")
    candidates["CHOICE"] = candidates["A_ID"].astype(int)
    for alternative in (1, 2, 3):
        available = fleet_ids.map(lambda ids: str(alternative) in ids)
        candidates[f"AV_{alternative}"] = available.astype(int)
        candidates[f"A_ID_{alternative}"] = available.map(
            {True: str(alternative), False: ""}
        )
    availability = candidates[["AV_1", "AV_2", "AV_3"]].to_numpy()
    if not availability[np.arange(len(candidates)), candidates["CHOICE"].to_numpy() - 1].all():
        raise AssertionError("A chosen vehicle is not an available recorded alternative")

    trip_weights = pd.read_csv(OUTPUT_DIR / "trip_registry.csv",
                               usecols=["TRIP_UID", "W_GEW", "arbwo", "feiertag"],
                               dtype=str, keep_default_na=False)
    if not trip_weights["TRIP_UID"].is_unique:
        raise ValueError("trip_registry has duplicate TRIP_UID values")
    candidates = merge_unchanged(candidates, trip_weights, on="TRIP_UID", how="left",
                                 validate="one_to_one")
    numeric_weight = pd.to_numeric(candidates["W_GEW"], errors="coerce")
    good_weight = np.isfinite(numeric_weight) & numeric_weight.gt(0)
    invalid_weight = int((~good_weight).sum())
    if invalid_weight:
        print("Invalid-weight focal TRIP_UID examples:",
              candidates.loc[~good_weight, "TRIP_UID"].head(5).tolist())
    candidates = candidates.loc[good_weight].copy()
    candidates["DAY_TYPE"] = pd.Series(pd.NA, index=candidates.index, dtype="Int64")
    candidates.loc[candidates["arbwo"].eq("1") & candidates["feiertag"].eq("0"), "DAY_TYPE"] = 0
    candidates.loc[candidates["arbwo"].eq("2") | candidates["feiertag"].eq("1"), "DAY_TYPE"] = 1

    mapping = pd.read_csv(OUTPUT_DIR / "household_mapping.csv",
                          usecols=["H_ID", "CELL_ID"], dtype=str, keep_default_na=False)
    if not mapping["H_ID"].is_unique:
        raise ValueError("household_mapping has duplicate H_ID values")
    candidates = merge_unchanged(candidates, mapping, on="H_ID", how="left",
                                 validate="many_to_one")
    if candidates["CELL_ID"].isna().any() or candidates["CELL_ID"].isin(["", "0"]).any():
        raise AssertionError("A validated driver-car choice lacks a classifiable household cell")

    vehicles = pd.read_csv(OUTPUT_DIR / "vehicle_features.csv",
                           usecols=["H_ID", *VEHICLE_FIELDS], dtype=str, keep_default_na=False)
    if vehicles.duplicated(["H_ID", "A_ID"]).any():
        raise ValueError("vehicle_features has duplicate (H_ID, A_ID) values")
    for alternative in (1, 2, 3):
        rename = {source: f"{target}_{alternative}" for source, target in VEHICLE_FIELDS.items()}
        attributes = vehicles.rename(columns=rename).copy()
        attributes[f"_FOUND_{alternative}"] = 1
        candidates = merge_unchanged(
            candidates, attributes, on=["H_ID", f"A_ID_{alternative}"],
            how="left", validate="many_to_one",
        )
        available = candidates[f"AV_{alternative}"].eq(1)
        if candidates.loc[available, f"_FOUND_{alternative}"].isna().any():
            raise AssertionError(f"Available vehicle {alternative} lacks a matching feature row")
        if alternative == 3:
            unavailable = ~available
            alt_columns = [f"{field}_{alternative}" for field in
                           ("POWERTRAIN", "SEGMENT", "VEHICLE_AGE", "HOLDER", "STATUS")]
            if (not candidates.loc[unavailable, f"A_ID_{alternative}"].eq("").all()
                    or not candidates.loc[unavailable, alt_columns].isna().all().all()):
                raise AssertionError("Unavailable third alternative has vehicle attributes")
        candidates.drop(columns=f"_FOUND_{alternative}", inplace=True)

    output_columns = [*BASE_COLUMNS, *(f"{field}_{alternative}"
                                      for alternative in (1, 2, 3)
                                      for field in ("A_ID", "POWERTRAIN", "SEGMENT",
                                                    "VEHICLE_AGE", "HOLDER", "STATUS"))]
    candidates["CHOICE_ID"] = "C" + candidates["TRIP_UID"]
    output = candidates[output_columns]
    if not output["CHOICE_ID"].is_unique or not output["TRIP_UID"].is_unique:
        raise AssertionError("Candidate choice IDs or focal trip IDs are duplicated")
    if len(output) != len(candidates):
        raise AssertionError("A vehicle join multiplied candidate choice occasions")
    output.to_csv(OUTPUT_DIR / "model_candidates.csv", index=False)

    print(f"Candidate occasions: {len(output):,}; households: {output['H_ID'].nunique():,}; "
          f"drivers: {candidates['DRIVER_ID'].nunique():,}")
    for label, frame in (("All candidates", output),
                         ("Cells 1-2", output.loc[output["CELL_ID"].isin(["1", "2"])])):
        counts = frame["DAY_TYPE"].value_counts(dropna=False)
        print(f"DAY_TYPE in {label} ({len(frame):,} occasions):")
        for value, name in ((0, "0"), (1, "1"), (pd.NA, "missing")):
            count = int(frame["DAY_TYPE"].isna().sum()) if pd.isna(value) else int(counts.get(value, 0))
            percentage = 100 * count / len(frame) if len(frame) else 0
            print(f"  {name}: {count:,} ({percentage:.1f}%)")
    print(f"Two recorded alternatives: {output['AV_3'].eq(0).sum():,}; "
          f"three: {output['AV_3'].eq(1).sum():,}")
    print("CHOICE:", output["CHOICE"].value_counts().sort_index().to_dict())
    print("Tours among candidates: CLOSED", candidates["TOUR_CLOSED"].eq("1").sum(),
          "; OPEN", candidates["TOUR_CLOSED"].eq("0").sum())
    print("Occasions by CELL_ID:", output["CELL_ID"].value_counts().sort_index().to_dict())
    households_by_cell = output.groupby("CELL_ID")["H_ID"].nunique()
    print("Distinct households by CELL_ID:", households_by_cell.to_dict())
    for label, cells in (("Single observed driver", ["1", "2"]),
                         ("Multiple observed drivers", ["3", "4"])):
        branch = output.loc[output["CELL_ID"].isin(cells)]
        print(f"{label} branch: {len(branch):,} occasions; {branch['H_ID'].nunique():,} households")
    print(f"Selection counts: {len(use):,} validated driver-car trips; "
          f"{len(home):,} home-origin; {no_tour:,} without tour; {invalid_ids:,} invalid IDs; "
          f"{ineligible_occasions:,} ineligible fleet-status occasions; "
          f"{invalid_weight:,} invalid weights")

    missing = {field: 0 for field in ("POWERTRAIN", "SEGMENT", "VEHICLE_AGE", "HOLDER", "STATUS")}
    special = {"HOLDER": 0, "STATUS": 0}
    for alternative in (1, 2, 3):
        available = candidates[f"AV_{alternative}"].eq(1)
        for field in missing:
            column = candidates.loc[available, f"{field}_{alternative}"]
            missing[field] += int((column.isna() | column.eq("")).sum())
            if field == "HOLDER":
                special[field] += int(column.isin(["9", "101", "202"]).sum())
            elif field == "STATUS":
                special[field] += int(column.eq("95").sum())
    print("Missing attributes on available alternatives (blank/NA):", missing)
    print("Official special codes on available alternatives:", special)
    optional_missing = pd.Series(False, index=output.index)
    for alternative in (1, 2, 3):
        available = output[f"AV_{alternative}"].eq(1)
        attributes = output[[f"POWERTRAIN_{alternative}", f"SEGMENT_{alternative}",
                             f"VEHICLE_AGE_{alternative}"]]
        optional_missing |= available & (attributes.isna() | attributes.eq("")).any(axis=1)
    if optional_missing.any():
        row = output.loc[optional_missing].iloc[0]
        print(f"Example retained with missing optional vehicle attribute: {row['CHOICE_ID']}")
    for label, frame in (("two-alternative", output.loc[output["AV_3"].eq(0)]),
                         ("three-alternative", output.loc[output["AV_3"].eq(1)]),
                         ("OPEN", output.loc[candidates["TOUR_CLOSED"].eq("0")]),
                         ("multi-driver cell", output.loc[output["CELL_ID"].isin(["3", "4"])])):
        if not frame.empty:
            row = frame.iloc[0]
            print(f"Example {label}: {row['CHOICE_ID']}, H_ID={row['H_ID']}, "
                  f"CHOICE={row['CHOICE']}, CELL_ID={row['CELL_ID']}")
    print(f"Saved: {OUTPUT_DIR / 'model_candidates.csv'}")


if __name__ == "__main__":
    main()
