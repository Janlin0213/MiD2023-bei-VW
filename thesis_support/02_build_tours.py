"""Reconstruct home-based tours from the independent Phase 1 registries."""

from collections import Counter
import math
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
MODE_MAP = {
    "W_VM_A": "WALK", "W_VM_B": "PEDELEC", "W_VM_C": "BICYCLE",
    "W_VM_D": "MOPED", "W_VM_E": "MOTORCYCLE", "W_VM_F": "E_SCOOTER",
    "W_VM_G": "CAR", "W_VM_H": "CARSHARING", "W_VM_I": "TRUCK",
    "W_VM_J": "BUS", "W_VM_K": "SUBWAY_LIGHTRAIL", "W_VM_L": "TRAM",
    "W_VM_M": "SUBURBAN_REGIONAL_RAIL", "W_VM_N": "ON_DEMAND_TRANSIT",
    "W_VM_O": "TAXI_RIDEHAIL", "W_VM_P": "FERRY",
    "W_VM_Q": "LONG_DISTANCE_RAIL", "W_VM_R": "LONG_DISTANCE_BUS",
    "W_VM_S": "CHARTER_BUS", "W_VM_T": "AIRPLANE", "W_VM_U": "OTHER",
}
ACTIVITY_PURPOSES = {str(code) for code in (*range(1, 8), *range(10, 17))}
VALID_MAIN_PURPOSES = {str(code) for code in range(1, 8)}
TOUR_COLUMNS = [
    "TOUR_ID", "H_ID", "HP_ID", "P_ID", "FIRST_TRIP_UID", "LAST_TRIP_UID",
    "TOUR_CLOSED", "N_TRIPS", "TOUR_N_DISTINCT_PURPOSES",
    "TOUR_START_MIN", "TOUR_END_MIN", "TOUR_ELAPSED_TIME_MIN",
    "TOUR_ON_THE_WAY_TIME_MIN", "TOUR_DISTANCE_KM", "ANY_ACCOMPANIMENT",
    "MODES_USED", "CAR_DRIVING_TIME_MIN", "N_DISTINCT_RECORDED_CARS",
    "RECORDED_CAR_IDS_USED",
    "SAME_RECORDED_CAR", "TOUR_MAIN_PURPOSE", "TOUR_MAIN_PURPOSE_SOURCE",
]


def clock_minutes(value: str) -> int:
    """Return a valid clock time in minutes, or -1 for missing/invalid text."""
    parts = value.split(":")
    if len(parts) not in (2, 3) or not all(part.isdecimal() for part in parts):
        return -1
    hour, minute = int(parts[0]), int(parts[1])
    second = int(parts[2]) if len(parts) == 3 else 0
    return hour * 60 + minute if 0 <= hour < 24 and 0 <= minute < 60 and second == 0 else -1


def valid_number(value: str, minimum: float, maximum: float) -> float | None:
    """Exclude blank and official special codes by the codebook's valid range."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and minimum <= number <= maximum else None


def person_keys(trips: pd.DataFrame) -> np.ndarray:
    """Cross-check HP_ID against H_ID/P_ID; use a unique pair as fallback."""
    identities = trips[["HP_ID", "H_ID", "P_ID"]].drop_duplicates().copy()
    identities["PAIR"] = identities["H_ID"] + "|" + identities["P_ID"]
    has_hp = identities["HP_ID"].str.fullmatch(r"[1-9][0-9]*")
    has_pair = identities["H_ID"].str.fullmatch(r"[0-9]+") & identities["P_ID"].str.fullmatch(r"[1-9][0-9]*")
    bad_hp = set(identities.loc[has_hp].groupby("HP_ID")["PAIR"].nunique().loc[lambda x: x > 1].index)
    bad_pair = set(identities.loc[has_hp & has_pair].groupby("PAIR")["HP_ID"].nunique().loc[lambda x: x > 1].index)
    ambiguous_pair = set(identities.groupby("PAIR").size().loc[lambda x: x > 1].index)

    pair = trips["H_ID"] + "|" + trips["P_ID"]
    hp_ok = (trips["HP_ID"].str.fullmatch(r"[1-9][0-9]*")
             & trips["H_ID"].str.fullmatch(r"[0-9]+")
             & trips["P_ID"].str.fullmatch(r"[1-9][0-9]*")
             & ~trips["HP_ID"].isin(bad_hp) & ~pair.isin(bad_pair))
    pair_ok = (~trips["HP_ID"].str.fullmatch(r"[1-9][0-9]*")
               & trips["H_ID"].str.fullmatch(r"[1-9][0-9]*")
               & trips["P_ID"].str.fullmatch(r"[1-9][0-9]*")
               & ~pair.isin(ambiguous_pair))
    return np.where(hp_ok, "HP:" + trips["HP_ID"], np.where(pair_ok, "PAIR:" + pair, ""))


def tour_features(indices: list[int], closed: bool, values: dict,
                  start_min: np.ndarray, end_min: np.ndarray,
                  fleets: dict[str, set[str]]) -> dict:
    """Aggregate one valid observed tour; optional missing values stay missing."""
    first, last = indices[0], indices[-1]
    distances = [valid_number(values["wegkm"][i], 0.01, 950) for i in indices]
    durations = [valid_number(values["wegmin"][i], 1, 480) for i in indices]
    accompaniment = [valid_number(values["W_ANZBEGL"][i], 0, 25) for i in indices]
    modes = [name for column, name in MODE_MAP.items()
             if column in values and any(values[column][i] == "1" for i in indices)]
    fleet = fleets.get(values["H_ID"][first], set())
    recorded_cars: set[str] = set()
    driving_durations = []
    for position, i in enumerate(indices):
        if values["pkw_fmf"][i] == "1":
            car = values["W_WAUTO"][i]
            if car in fleet:
                recorded_cars.add(car)
        # A definite single-mode driver trip must use a recorded household car.
        single_car = (values["pkw_fmf"][i] == "1"
                      and values["W_WAUTO"][i] in fleet
                      and all(column in values for column in (*MODE_MAP, "W_VM_Z"))
                      and values["W_VM_G"][i] == "1"
                      and values["W_VM_Z"][i] == "0"
                      and all(values[column][i] == "0" for column in MODE_MAP if column != "W_VM_G"))
        if single_car:
            driving_durations.append(durations[position])

    if closed:
        chosen = last
        purpose_source = "HOME_RETURN"
    else:
        known_distances = [(distance, position) for position, distance in enumerate(distances) if distance is not None]
        chosen = indices[max(known_distances, key=lambda item: item[0])[1]] if known_distances else None
        purpose_source = "LONGEST_TRIP" if chosen is not None else "UNKNOWN"
    main_purpose = values["hwzweck2"][chosen] if chosen is not None else None
    if main_purpose not in VALID_MAIN_PURPOSES:
        main_purpose, purpose_source = None, "UNKNOWN"

    distinct_purposes = {values["hwzweck2"][i] for i in indices
                         if values["W_ZWECK"][i] in ACTIVITY_PURPOSES
                         and values["hwzweck2"][i] in VALID_MAIN_PURPOSES}
    same_car = 0 if len(recorded_cars) >= 2 else 1 if len(recorded_cars) == 1 else None
    return {
        "TOUR_ID": "T" + values["TRIP_UID"][first],
        "H_ID": values["H_ID"][first], "HP_ID": values["HP_ID"][first],
        "P_ID": values["P_ID"][first],
        "FIRST_TRIP_UID": values["TRIP_UID"][first],
        "LAST_TRIP_UID": values["TRIP_UID"][last],
        "TOUR_CLOSED": int(closed), "N_TRIPS": len(indices),
        "TOUR_N_DISTINCT_PURPOSES": len(distinct_purposes),
        "TOUR_START_MIN": int(start_min[first]), "TOUR_END_MIN": int(end_min[last]),
        "TOUR_ELAPSED_TIME_MIN": int(end_min[last] - start_min[first]),
        "TOUR_ON_THE_WAY_TIME_MIN": sum(durations) if all(x is not None for x in durations) else None,
        "TOUR_DISTANCE_KM": round(sum(distances), 2) if all(x is not None for x in distances) else None,
        "ANY_ACCOMPANIMENT": (1 if any(x is not None and x > 0 for x in accompaniment)
                              else 0 if all(x == 0 for x in accompaniment) else None),
        "MODES_USED": "|".join(modes) if modes else None,
        "CAR_DRIVING_TIME_MIN": sum(driving_durations) if all(x is not None for x in driving_durations) else None,
        "N_DISTINCT_RECORDED_CARS": len(recorded_cars),
        "RECORDED_CAR_IDS_USED": "|".join(sorted(recorded_cars, key=int)) if recorded_cars else None,
        "SAME_RECORDED_CAR": same_car,
        "TOUR_MAIN_PURPOSE": main_purpose,
        "TOUR_MAIN_PURPOSE_SOURCE": purpose_source,
    }


def reconstruct(trips: pd.DataFrame, fleets: dict[str, set[str]]) -> tuple[pd.DataFrame, pd.DataFrame, Counter]:
    """Walk each person in W_ID order, closing or invalidating tours at breaks."""
    required = {"TRIP_UID", "H_ID", "HP_ID", "P_ID", "W_ID", "W_SO1", "W_ZWECK",
                "W_SZ", "W_AZ", "W_FOLGETAG", "wegmin", "wegkm", "W_ANZBEGL",
                "pkw_fmf", "W_WAUTO", "hwzweck2"}
    missing = required - set(trips.columns)
    if missing:
        raise ValueError(f"trips_base is missing columns: {sorted(missing)}")
    if not trips["TRIP_UID"].is_unique or trips["TRIP_UID"].eq("").any():
        raise ValueError("TRIP_UID must be unique and nonblank")

    n = len(trips)
    values = {column: trips[column].to_numpy(copy=False) for column in trips.columns}
    keys = person_keys(trips)
    numeric_id = pd.to_numeric(trips["W_ID"], errors="coerce")
    valid_id = numeric_id.notna() & numeric_id.ge(1) & numeric_id.mod(1).eq(0)
    ordered_id = numeric_id.where(valid_id, np.inf).to_numpy()
    duplicates = pd.DataFrame({"person": keys, "W_ID": ordered_id}).duplicated(keep=False).to_numpy()
    order = np.lexsort((np.arange(n), ordered_id, keys))
    departures = np.fromiter((clock_minutes(value) for value in values["W_SZ"]), dtype=np.int16, count=n)
    arrivals = np.fromiter((clock_minutes(value) for value in values["W_AZ"]), dtype=np.int16, count=n)
    start_min = np.full(n, -1, dtype=np.int32)
    end_min = np.full(n, -1, dtype=np.int32)
    origin_flags = np.full(n, "", dtype=object)
    destination_flags = np.full(n, "", dtype=object)
    tour_ids = np.full(n, "", dtype=object)
    assignment = np.full(n, "UNRESOLVED", dtype=object)
    tours = []
    tour_persons = Counter()
    current_person = None
    previous = None  # (origin, destination, normalized arrival)
    active: list[int] = []
    first_trip = True

    def finish(closed: bool) -> None:
        nonlocal active
        if not active:
            return
        if closed and destination_flags[active[-1]] != 1:
            raise AssertionError("A closed tour must end at home")
        if not closed and destination_flags[active[-1]] != 0:
            raise AssertionError("An open tour must end at a known non-home location")
        result = tour_features(active, closed, values, start_min, end_min, fleets)
        if result["TOUR_ELAPSED_TIME_MIN"] < 0:
            raise AssertionError("Tour has negative elapsed time")
        tours.append(result)
        tour_persons[current_person] += 1
        for position in active:
            assignment[position] = "ASSIGNED"
            tour_ids[position] = result["TOUR_ID"]
        active = []

    def break_sequence() -> None:
        nonlocal active, previous
        active = []  # Already UNRESOLVED until finish() assigns a valid tour.
        previous = None

    for i in order:
        person = keys[i]
        if person != current_person:
            finish(False)
            current_person, previous, active, first_trip = person, None, [], True
        if not person or not valid_id.iat[i] or duplicates[i]:
            break_sequence()
            first_trip = False
            continue

        departure, arrival, next_day = departures[i], arrivals[i], values["W_FOLGETAG"][i]
        if departure < 0 or arrival < 0 or next_day not in {"0", "1"}:
            break_sequence()
            first_trip = False
            continue
        day = previous[2] // 1440 if previous is not None else 0
        start = int(departure + day * 1440)
        end = int(arrival + (day + int(next_day)) * 1440)
        if end < start or end - start > 480 or (previous is not None and start < previous[2]):
            break_sequence()
            first_trip = False
            continue
        start_min[i], end_min[i] = start, end

        if previous is not None:
            origin = previous[1]
        elif first_trip:
            origin = 1 if values["W_SO1"][i] == "1" else 0 if values["W_SO1"][i] == "2" else None
        else:
            origin = None
        purpose = values["W_ZWECK"][i]
        destination = (1 if purpose == "8" else
                       previous[0] if purpose == "9" and previous is not None else
                       0 if purpose in ACTIVITY_PURPOSES else None)
        origin_flags[i] = origin if origin is not None else ""
        destination_flags[i] = destination if destination is not None else ""

        if origin == 1:
            if active:
                active = []  # Independent home departure cannot extend the old tour.
            active = [i]
        elif active and origin == 0:
            active.append(i)
        elif origin == 0 and destination is not None:
            assignment[i] = "OUTSIDE_SCOPE"

        if active and destination is None:
            active = []  # Unknown destination interrupts the whole unfinished tour.
        elif active and destination == 1:
            finish(True)

        previous = (origin, destination, end)
        first_trip = False
    finish(False)

    trips = trips.copy(deep=False)
    trips["HOME_ORIGIN"] = origin_flags
    trips["HOME_DESTINATION"] = destination_flags
    trips["TOUR_ID"] = tour_ids
    trips["TOUR_ASSIGNMENT_STATUS"] = assignment
    tour_registry = pd.DataFrame(tours, columns=TOUR_COLUMNS)
    if not tour_registry["TOUR_ID"].is_unique:
        raise AssertionError("TOUR_ID is not unique")
    assigned_ids = set(trips.loc[trips["TOUR_ASSIGNMENT_STATUS"].eq("ASSIGNED"), "TOUR_ID"])
    if assigned_ids != set(tour_registry["TOUR_ID"]):
        raise AssertionError("Assigned trips do not correspond to existing tours")
    return trips, tour_registry, tour_persons


def main() -> None:
    households = pd.read_csv(OUTPUT_DIR / "household_registry.csv",
                             usecols=["H_ID", "RECORDED_FLEET_SET"], dtype=str, keep_default_na=False)
    if not households["H_ID"].is_unique:
        raise ValueError("household_registry has duplicate H_ID values")
    fleets = {row.H_ID: set(row.RECORDED_FLEET_SET.split("|")) if row.RECORDED_FLEET_SET else set()
              for row in households.itertuples(index=False)}
    trips = pd.read_csv(OUTPUT_DIR / "trips_base.csv", dtype=str, keep_default_na=False)
    source_columns = trips.columns.tolist()
    source_uids = trips["TRIP_UID"].copy()
    trip_registry, tour_registry, tour_persons = reconstruct(trips, fleets)
    if (len(trip_registry) != len(trips) or source_columns != trip_registry.columns[:-4].tolist()
            or not source_uids.equals(trip_registry["TRIP_UID"])):
        raise AssertionError("Trip registry changed source rows, columns, or TRIP_UID values")
    trip_registry.to_csv(OUTPUT_DIR / "trip_registry.csv", index=False)
    tour_registry.to_csv(OUTPUT_DIR / "tour_registry.csv", index=False)

    counts = trip_registry["TOUR_ASSIGNMENT_STATUS"].value_counts()
    print(f"Input trips: {len(trips):,}")
    for status in ("ASSIGNED", "OUTSIDE_SCOPE", "UNRESOLVED"):
        print(f"  {status}: {counts.get(status, 0):,}")
    print(f"Tours: {len(tour_registry):,}; CLOSED: {tour_registry['TOUR_CLOSED'].eq(1).sum():,}; "
          f"OPEN: {tour_registry['TOUR_CLOSED'].eq(0).sum():,}")
    print(f"Persons with tours: {len(tour_persons):,}; with multiple tours: "
          f"{sum(count > 1 for count in tour_persons.values()):,}")
    print("Missing tour features:")
    for column in ("TOUR_DISTANCE_KM", "TOUR_ON_THE_WAY_TIME_MIN", "ANY_ACCOMPANIMENT",
                   "MODES_USED", "CAR_DRIVING_TIME_MIN", "SAME_RECORDED_CAR", "TOUR_MAIN_PURPOSE"):
        print(f"  {column}: {tour_registry[column].isna().sum():,}")
    print(f"Saved: {OUTPUT_DIR / 'trip_registry.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'tour_registry.csv'}")


if __name__ == "__main__":
    main()
