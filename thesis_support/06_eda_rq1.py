"""Weighted RQ1 descriptions of household car ownership and reported trip modes."""

from pathlib import Path
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, to_rgb
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output" / "rq1"
FIGURES = OUTPUT / "figures"
STATES = {
    "01": "Schleswig-Holstein", "02": "Hamburg", "03": "Niedersachsen",
    "04": "Bremen", "05": "Nordrhein-Westfalen", "06": "Hessen",
    "07": "Rheinland-Pfalz", "08": "Baden-Württemberg", "09": "Bayern",
    "10": "Saarland", "11": "Berlin", "12": "Brandenburg",
    "13": "Mecklenburg-Vorpommern", "14": "Sachsen",
    "15": "Sachsen-Anhalt", "16": "Thüringen",
}
REGIONS4 = {
    "11": "Metropolitan urban region", "12": "Regiopolitan urban region",
    "21": "Rural region near urban areas", "22": "Peripheral rural region",
}
REGIONS7 = {
    "71": "Urban region - Metropolis",
    "72": "Urban region - Regiopolis and large city",
    "73": "Urban region - Medium-sized town / urban area",
    "74": "Urban region - Small-town / village area",
    "75": "Rural region - Central city",
    "76": "Rural region - Medium-sized town / urban area",
    "77": "Rural region - Small-town / village area",
}
REGION7_SHORT = {
    "71": "Urban · Metropolis", "72": "Urban · Regiopolis / large city",
    "73": "Urban · Medium town / area", "74": "Urban · Small town / village",
    "75": "Rural · Central city", "76": "Rural · Medium town / area",
    "77": "Rural · Small town / village",
}
OWNERSHIP = {"0": "NO_CAR", "1": "SINGLE_CAR", "2": "MULTI_CAR", "3": "MULTI_CAR"}
OWNERSHIP_ORDER = ["NO_CAR", "SINGLE_CAR", "MULTI_CAR"]
OWNERSHIP_LABELS = ["No car", "Single car", "Multi-car"]
OWNERSHIP_COLORS = ["#BDBDBD", "#6BAED6", "#08519C"]
FLEET_ORDER = ["NO_CAR", "SINGLE_NON_PLUGIN", "SINGLE_PLUGIN", "SINGLE_UNKNOWN",
               "MULTI_NON_PLUGIN", "MULTI_MIXED", "MULTI_PLUGIN", "MULTI_UNKNOWN"]
FLEET_COMBINATIONS = {
    ("NO_CAR", "NO_CAR"): "NO_CAR",
    ("SINGLE_CAR", "NON_PLUGIN_ONLY"): "SINGLE_NON_PLUGIN",
    ("SINGLE_CAR", "PLUGIN_ONLY"): "SINGLE_PLUGIN",
    ("SINGLE_CAR", "OTHER_UNKNOWN"): "SINGLE_UNKNOWN",
    ("MULTI_CAR", "NON_PLUGIN_ONLY"): "MULTI_NON_PLUGIN",
    ("MULTI_CAR", "MIXED"): "MULTI_MIXED",
    ("MULTI_CAR", "PLUGIN_ONLY"): "MULTI_PLUGIN",
    ("MULTI_CAR", "OTHER_UNKNOWN"): "MULTI_UNKNOWN",
}
FLEET_COLORS = {
    "NO_CAR": "#BDBDBD", "SINGLE_NON_PLUGIN": "#6BAED6",
    "SINGLE_PLUGIN": "#9BD3AE", "SINGLE_UNKNOWN": "#E0E0E0",
    "MULTI_NON_PLUGIN": "#08519C", "MULTI_MIXED": "#39969D",
    "MULTI_PLUGIN": "#27834F", "MULTI_UNKNOWN": "#E0E0E0",
}
FLEET_LABEL_THRESHOLD = 2.0
MODES = {"1": "Walking", "2": "Cycling", "3": "Car", "4": "Car",
         "5": "Public transport"}
MODE_ORDER = ["Walking", "Cycling", "Public transport", "Car"]
MODE_COLORS = ["#9E9E9E", "#1B9E77", "#1F78B4", "#E69F00"]
PERSON_COLORS = {"SINGLE_CAR": "#4E79A7", "MULTI_CAR": "#E15759"}
PERSON_LABELS = {"SINGLE_CAR": "Single car", "MULTI_CAR": "Multi-car"}
PERSON_MEASURES = ["TOTAL_TRIPS", "TOTAL_DISTANCE_KM", "MIV_TRIPS", "MIV_DISTANCE_KM"]


def read_inputs():
    household = pd.read_csv(
        HERE / "output" / "household_registry.csv",
        usecols=["H_ID", "H_ANZAUTO", "H_GEW", "BLAND", "FLEET_POWERTRAIN_GROUP"],
        dtype=str, keep_default_na=False,
    )
    features = pd.read_csv(
        HERE / "output" / "household_features.csv",
        usecols=["H_ID", "RegioStaR4"], dtype=str, keep_default_na=False,
    )
    if household["H_ID"].eq("").any() or not household["H_ID"].is_unique:
        raise ValueError("Household registry has blank or duplicate H_ID")
    if features["H_ID"].eq("").any() or not features["H_ID"].is_unique:
        raise ValueError("Household features have blank or duplicate H_ID")
    base = household.merge(features, on="H_ID", how="left", validate="one_to_one", sort=False)
    if len(base) != len(household):
        raise AssertionError("Household join changed the row count")
    # Phase 4 does not export RegioStaR7; read only that raw household field here.
    regions7 = pd.read_csv(
        HERE.parent / "data_raw" / "MiD2023_Haushalte.csv",
        usecols=["H_ID", "RegioStaR7"], dtype=str, keep_default_na=False,
    )
    if regions7["H_ID"].eq("").any() or not regions7["H_ID"].is_unique:
        raise ValueError("Raw household RegioStaR7 source has blank or duplicate H_ID")
    base = base.merge(regions7, on="H_ID", how="left", validate="one_to_one", sort=False)
    if len(base) != len(household) or not base["H_ID"].reset_index(drop=True).equals(household["H_ID"]):
        raise AssertionError("RegioStaR7 join changed household rows or order")
    base["BLAND"] = base["BLAND"].str.strip().str.zfill(2)
    base["STATE_NAME"] = base["BLAND"].map(STATES).fillna("")
    base["OWNERSHIP_GROUP"] = base["H_ANZAUTO"].map(OWNERSHIP).fillna("")
    base = base[["H_ID", "BLAND", "STATE_NAME", "RegioStaR4", "H_ANZAUTO",
                 "OWNERSHIP_GROUP", "H_GEW", "RegioStaR7", "FLEET_POWERTRAIN_GROUP"]]
    if not base["H_ID"].is_unique:
        raise AssertionError("Household base has duplicate H_ID")
    base.to_csv(OUTPUT / "rq1_household_base.csv", index=False)

    trips = pd.read_csv(
        HERE / "output" / "trips_base.csv",
        usecols=["TRIP_UID", "H_ID", "hvm", "W_GEW", "arbwo", "feiertag"],
        dtype=str, keep_default_na=False,
    )
    if not trips["TRIP_UID"].is_unique:
        raise ValueError("Trips base has duplicate TRIP_UID")
    trip_count = len(trips)
    trips = trips.merge(base[["H_ID", "OWNERSHIP_GROUP", "RegioStaR4", "RegioStaR7"]],
                        on="H_ID", how="left", validate="many_to_one", sort=False)
    if len(trips) != trip_count:
        raise AssertionError("Trip join changed the row count")
    return base, trips


def weighted_shares(data, group_cols, category_col, categories, weight_col, unit):
    """One row per group/category, including categories with zero observations."""
    totals = data.groupby(group_cols, as_index=False, sort=False).agg(
        VALID_GROUP_N=(category_col, "size"),
        VALID_WEIGHT_DENOMINATOR=(weight_col, "sum"),
    )
    rows = totals.merge(pd.DataFrame({category_col: categories}), how="cross")
    counts = data.groupby([*group_cols, category_col], as_index=False, sort=False).agg(
        **{f"{unit}_N": (weight_col, "size"), "WEIGHTED_CATEGORY_TOTAL": (weight_col, "sum")},
    )
    rows = rows.merge(counts, on=[*group_cols, category_col], how="left", validate="one_to_one")
    rows[f"{unit}_N"] = rows[f"{unit}_N"].fillna(0).astype(int)
    rows["WEIGHTED_CATEGORY_TOTAL"] = rows["WEIGHTED_CATEGORY_TOTAL"].fillna(0.0)
    rows["SHARE_PCT"] = 100 * rows["WEIGHTED_CATEGORY_TOTAL"] / rows["VALID_WEIGHT_DENOMINATOR"]
    return rows


def state_geometries():
    layers = set(gpd.list_layers(HERE / "DE_VG5000.gpkg")["name"])
    if "vg5000_lan" not in layers:
        raise ValueError(f"No federal-state layer vg5000_lan; available layers: {sorted(layers)}")
    states = gpd.read_file(HERE / "DE_VG5000.gpkg", layer="vg5000_lan")
    if not {"SN_L", "GF", "geometry"}.issubset(states.columns):
        raise ValueError(f"Federal-state layer has unexpected columns: {list(states.columns)}")
    # GF=9 is land. GF=8 contains separate coastal/Bodensee water features.
    states = states.loc[states["GF"].astype(str).eq("9"), ["SN_L", "geometry"]].copy()
    states["SN_L"] = states["SN_L"].astype(str).str.zfill(2)
    if len(states) != 16 or not states["SN_L"].is_unique or set(states["SN_L"]) != set(STATES):
        raise ValueError("The GeoPackage land layer does not have one geometry per MiD state code")
    return states


def check_shares(data, groups, expected_groups):
    sums = data.groupby(groups, dropna=False)["SHARE_PCT"].sum()
    if len(sums) != expected_groups or not np.allclose(sums.to_numpy(), 100, atol=1e-8):
        raise AssertionError(f"Weighted percentages do not total 100% for {groups}")


def save_figure(fig, stem):
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(FIGURES / f"{stem}.svg", facecolor="white")
    plt.close(fig)


def label_color(fill):
    rgb = np.array(to_rgb(fill))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
    return "black" if luminance >= 0.18 else "white"


def plot_states(summary, geometries):
    fig, axes = plt.subplots(1, 3, figsize=(16, 8.5))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.87, bottom=0.19, wspace=0.04)
    fig.suptitle("Household Car Ownership across German Federal States", fontsize=17, y=0.95)
    cmap = plt.get_cmap("Blues")
    scale_max = 10 * (int(summary["SHARE_PCT"].max() // 10) + 1)
    bounds = geometries.total_bounds
    for ax, category, title in zip(axes, OWNERSHIP_ORDER, OWNERSHIP_LABELS):
        values = summary.loc[summary["OWNERSHIP_GROUP"].eq(category),
                             ["BLAND", "SHARE_PCT"]]
        mapped = geometries.merge(values, left_on="SN_L", right_on="BLAND",
                                  validate="one_to_one")
        if len(mapped) != 16:
            raise AssertionError("A state share did not match its polygon")
        mapped.plot(column="SHARE_PCT", ax=ax, cmap=cmap, vmin=0, vmax=scale_max,
                    edgecolor="#414141", linewidth=0.65)
        for row in mapped.itertuples():
            if row.SN_L in {"02", "04", "11"}:
                continue
            point = row.geometry.representative_point()
            ax.text(point.x, point.y, f"{row.SHARE_PCT:.0f}%", ha="center", va="center",
                    fontsize=7.5, bbox={"facecolor": "white", "alpha": 0.8,
                                        "edgecolor": "none", "pad": 1})
        ax.set_xlim(bounds[0] - 25000, bounds[2] + 25000)
        ax.set_ylim(bounds[1] - 25000, bounds[3] + 25000)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=12, pad=9)
        cities = values.set_index("BLAND")["SHARE_PCT"]
        city_note = (f"City-states: Hamburg {cities['02']:.0f}%  ·  "
                     f"Bremen {cities['04']:.0f}%  ·  Berlin {cities['11']:.0f}%")
        fig.text(ax.get_position().x0 + ax.get_position().width / 2, 0.165,
                 city_note, ha="center", fontsize=8)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, scale_max), cmap=cmap),
                       cax=fig.add_axes([0.30, 0.10, 0.40, 0.023]), orientation="horizontal")
    bar.set_ticks(np.arange(0, scale_max + 1, 10))
    bar.set_label("Weighted share of valid households (%)", fontsize=9)
    fig.text(0.5, 0.035, "Source: MiD 2023; household ownership weighted by H_GEW; "
             "geographical boundaries: © BKG.", ha="center", fontsize=8)
    save_figure(fig, "01_state_ownership")


def draw_stacks(ax, matrix, positions, categories, colors, height=0.58):
    left = np.zeros(len(matrix))
    for category, color in zip(categories, colors):
        widths = matrix[category].to_numpy()
        ax.barh(positions, widths, left=left, height=height, color=color,
                edgecolor="white", linewidth=0.5)
        for y, start, width in zip(positions, left, widths):
            if width >= 2.5:
                ax.text(start + width / 2, y, f"{width:.1f}%", ha="center",
                        va="center", color=label_color(color), fontsize=8, fontweight="bold")
        left += widths
    ax.set_xlim(0, 100)
    ax.set_xlabel("Weighted share (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_regional_ownership(summary):
    order = ["ALL", *REGIONS7]
    matrix = summary.pivot(index="REGION_CODE", columns="OWNERSHIP_GROUP", values="SHARE_PCT").loc[order]
    positions = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(12.5, 7.5))
    fig.subplots_adjust(left=0.40, right=0.96, top=0.86, bottom=0.27)
    fig.suptitle("Household Car Ownership by RegioStaR7", fontsize=16, y=0.95)
    draw_stacks(ax, matrix, positions, OWNERSHIP_ORDER, OWNERSHIP_COLORS)
    ax.set_yticks(positions, ["Germany Overall", *REGIONS7.values()])
    ax.invert_yaxis()
    ax.axhline(0.5, color="#888888", linewidth=0.7)
    handles = [Patch(facecolor=color, label=label)
               for color, label in zip(OWNERSHIP_COLORS, OWNERSHIP_LABELS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.12),
               ncol=3, frameon=False)
    fig.text(0.5, 0.035, "Source: MiD 2023; household ownership weighted by H_GEW; "
             "valid ownership categories only.", ha="center", fontsize=8)
    save_figure(fig, "02_regiostar7_ownership")


def plot_national_modes(summary):
    order = ["SINGLE_CAR", "MULTI_CAR"]
    matrix = summary.pivot(index="OWNERSHIP_GROUP", columns="MODE_GROUP", values="SHARE_PCT").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.0))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.83, bottom=0.24, wspace=0.24)
    fig.suptitle("National Modal Split: Single-Car vs Multi-Car Households", fontsize=16, y=0.95)
    for ax, ownership, title in zip(axes, order, ["Single-car households", "Multi-car households"]):
        _, _, percentages = ax.pie(
            matrix.loc[ownership, MODE_ORDER].to_numpy(),
            colors=MODE_COLORS, startangle=90, counterclock=False,
            autopct=lambda share: f"{share:.1f}%", pctdistance=0.72,
            wedgeprops={"edgecolor": "white", "linewidth": 1},
            textprops={"fontsize": 10, "fontweight": "bold"},
        )
        for label, color in zip(percentages, MODE_COLORS):
            label.set_color(label_color(color))
        ax.set_title(title, fontsize=12, pad=12)
        ax.set_aspect("equal")
    handles = [Patch(facecolor=color, label=label)
               for color, label in zip(MODE_COLORS, MODE_ORDER)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.12),
               ncol=4, frameon=False)
    fig.text(0.5, 0.045, "Source: MiD 2023; weighted modal split of directly reported trips "
             "(excluding rbW), using W_GEW.", ha="center", fontsize=8)
    save_figure(fig, "03_national_modal_split")


def plot_regional_modes(summary):
    groups = [(code, own) for code in REGIONS7 for own in ("SINGLE_CAR", "MULTI_CAR")]
    matrix = summary.pivot(index=["RegioStaR7", "OWNERSHIP_GROUP"],
                           columns="MODE_GROUP", values="SHARE_PCT").loc[groups]
    positions = np.array([2.0 * i + offset for i in range(len(REGIONS7)) for offset in (0, 0.8)])
    labels = [f"{REGION7_SHORT[code]} · {'Single car' if own == 'SINGLE_CAR' else 'Multi-car'}"
              for code, own in groups]
    fig, ax = plt.subplots(figsize=(15, 11))
    fig.subplots_adjust(left=0.37, right=0.97, top=0.88, bottom=0.21)
    fig.suptitle("Modal Split by Household Car Ownership and RegioStaR7", fontsize=16, y=0.96)
    draw_stacks(ax, matrix, positions, MODE_ORDER, MODE_COLORS, height=0.56)
    ax.set_yticks(positions, labels, fontsize=9)
    ax.invert_yaxis()
    for y in ((positions[2 * i + 1] + positions[2 * i + 2]) / 2 for i in range(len(REGIONS7) - 1)):
        ax.axhline(y, color="#b8b8b8", linewidth=0.8)
    handles = [Patch(facecolor=color, label=label)
               for color, label in zip(MODE_COLORS, MODE_ORDER)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.105),
               ncol=4, frameon=False)
    fig.text(0.5, 0.035, "Source: MiD 2023; weighted modal split of directly reported trips "
             "(excluding rbW), using W_GEW.", ha="center", fontsize=8)
    save_figure(fig, "04_regiostar7_modal_split")


def fleet_electrification_shares(households):
    households = households.copy()
    households["FLEET_PLOT_GROUP"] = [
        FLEET_COMBINATIONS.get(pair) for pair in zip(
            households["OWNERSHIP_GROUP"], households["FLEET_POWERTRAIN_GROUP"])
    ]
    if households["FLEET_PLOT_GROUP"].isna().any():
        invalid = households.loc[households["FLEET_PLOT_GROUP"].isna(),
                                 ["OWNERSHIP_GROUP", "FLEET_POWERTRAIN_GROUP"]].drop_duplicates()
        raise ValueError(f"Unexpected ownership/powertrain combinations: {invalid.to_dict('records')}")
    regional = households.loc[households["RegioStaR4"].isin(REGIONS4)].copy()
    regional["REGION_CODE"] = regional["RegioStaR4"]
    regional["REGION_NAME"] = regional["REGION_CODE"].map(REGIONS4)
    overall = households.assign(REGION_CODE="ALL", REGION_NAME="Germany Overall")
    data = pd.concat([overall, regional], ignore_index=True)
    summary = weighted_shares(data, ["REGION_CODE", "REGION_NAME"],
                              "FLEET_PLOT_GROUP", FLEET_ORDER, "H_WEIGHT", "HOUSEHOLD")
    details = pd.DataFrame([
        (plot, ownership, fleet) for (ownership, fleet), plot in FLEET_COMBINATIONS.items()
    ], columns=["FLEET_PLOT_GROUP", "OWNERSHIP_GROUP", "FLEET_POWERTRAIN_GROUP"])
    summary = summary.merge(details, on="FLEET_PLOT_GROUP", how="left", validate="many_to_one")
    within = summary.groupby(["REGION_CODE", "OWNERSHIP_GROUP"])["WEIGHTED_CATEGORY_TOTAL"].transform("sum")
    summary["WITHIN_OWNERSHIP_SHARE_PCT"] = np.where(
        within.gt(0), 100 * summary["WEIGHTED_CATEGORY_TOTAL"] / within, np.nan
    )
    check_shares(summary, ["REGION_CODE"], 1 + len(REGIONS4))
    region_order = {code: index for index, code in enumerate(["ALL", *REGIONS4])}
    summary = summary.sort_values("REGION_CODE", key=lambda codes: codes.map(region_order), kind="stable")
    columns = ["REGION_CODE", "REGION_NAME", "OWNERSHIP_GROUP", "FLEET_POWERTRAIN_GROUP",
               "FLEET_PLOT_GROUP", "HOUSEHOLD_N", "VALID_GROUP_N", "VALID_WEIGHT_DENOMINATOR",
               "WEIGHTED_CATEGORY_TOTAL", "SHARE_PCT", "WITHIN_OWNERSHIP_SHARE_PCT"]
    return summary[columns]


def plot_regional_fleet_electrification(summary):
    order = ["ALL", *REGIONS4]
    matrix = summary.pivot(index="REGION_CODE", columns="FLEET_PLOT_GROUP",
                           values="SHARE_PCT").loc[order, FLEET_ORDER]
    positions = np.arange(len(order)) * 1.35
    fig, ax = plt.subplots(figsize=(13, 7.3))
    fig.subplots_adjust(left=0.30, right=0.96, top=0.85, bottom=0.24)
    fig.suptitle("Household Car Ownership and Fleet Electrification by RegioStaR4",
                 fontsize=16, y=0.96)
    left = np.zeros(len(order))
    for category in FLEET_ORDER:
        widths = matrix[category].to_numpy()
        color = FLEET_COLORS[category]
        hatch = "///" if category.endswith("UNKNOWN") else None
        ax.barh(positions, widths, left=left, height=0.55, color=color,
                edgecolor="white", linewidth=0.5, hatch=hatch)
        for y, start, width in zip(positions, left, widths):
            if width >= FLEET_LABEL_THRESHOLD:
                center = start + width / 2
                if width < 3:
                    ax.text(center, y + 0.42, f"{width:.1f}%", ha="center", va="center",
                            color="#333333", fontsize=7)
                else:
                    ax.text(center, y, f"{width:.1f}%", ha="center", va="center",
                            color=label_color(color), fontsize=7 if width < 4 else 8,
                            fontweight="bold")
        left += widths
    no_car = matrix["NO_CAR"].to_numpy()
    single = matrix[["SINGLE_NON_PLUGIN", "SINGLE_PLUGIN", "SINGLE_UNKNOWN"]].sum(axis=1).to_numpy()
    multi = matrix[["MULTI_NON_PLUGIN", "MULTI_MIXED", "MULTI_PLUGIN", "MULTI_UNKNOWN"]].sum(axis=1).to_numpy()
    for y, no_share, single_share, multi_share in zip(positions, no_car, single, multi):
        for boundary in (no_share, no_share + single_share):
            ax.vlines(boundary, y - 0.29, y + 0.29, color="#333333", linewidth=1.2)
        for start, width, label in ((no_share, single_share, "Single car"),
                                    (no_share + single_share, multi_share, "Multi-car")):
            ax.text(start + width / 2, y - 0.40, f"{label} {width:.1f}%",
                    ha="center", va="center", fontsize=8, color="#333333")
    ax.set_yticks(positions, ["Germany Overall", *REGIONS4.values()])
    ax.set_ylim(positions[-1] + 0.65, -0.75)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Weighted share of all households (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axhline((positions[0] + positions[1]) / 2, color="#888888", linewidth=0.7)
    legend_labels = ["No car", "Single: ICE / HEV", "Single: BEV / PHEV", "Single: unknown / incomplete",
                     "Multi: all ICE / HEV", "Multi: mixed", "Multi: all BEV / PHEV", "Multi: unknown / incomplete"]
    handles = [Patch(facecolor=FLEET_COLORS[category], label=label,
                     hatch="///" if category.endswith("UNKNOWN") else None)
               for category, label in zip(FLEET_ORDER, legend_labels)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.11),
               ncol=4, frameon=False, fontsize=8)
    fig.text(0.5, 0.060, "Segment labels are shown for shares ≥ 2% of all households.",
             ha="center", fontsize=8)
    fig.text(0.5, 0.025,
             "Source: MiD 2023; household shares weighted by H_GEW. "
             "Powertrain composition refers to recorded household vehicles (up to three per household).",
             ha="center", fontsize=8)
    save_figure(fig, "07_regiostar4_fleet_electrification")


def daytype_modal_shares(mode_trips):
    valid_codes = mode_trips["arbwo"].isin(["1", "2"]) & mode_trips["feiertag"].isin(["0", "1"])
    day_type = pd.Series("UNKNOWN", index=mode_trips.index)
    day_type.loc[valid_codes & mode_trips["arbwo"].eq("1")
                 & mode_trips["feiertag"].eq("0")] = "WEEKDAY"
    day_type.loc[valid_codes & (mode_trips["arbwo"].eq("2")
                                 | mode_trips["feiertag"].eq("1"))] = "WEEKEND_HOLIDAY"
    typed = mode_trips.assign(DAY_TYPE=day_type)
    excluded = int(typed["DAY_TYPE"].eq("UNKNOWN").sum())
    summary = weighted_shares(typed.loc[typed["DAY_TYPE"].ne("UNKNOWN")],
                              ["DAY_TYPE", "OWNERSHIP_GROUP"], "MODE_GROUP",
                              MODE_ORDER, "TRIP_WEIGHT", "TRIP")
    check_shares(summary, ["DAY_TYPE", "OWNERSHIP_GROUP"], 4)
    columns = ["DAY_TYPE", "OWNERSHIP_GROUP", "MODE_GROUP", "TRIP_N", "VALID_GROUP_N",
               "VALID_WEIGHT_DENOMINATOR", "WEIGHTED_CATEGORY_TOTAL", "SHARE_PCT"]
    return summary[columns], excluded


def plot_daytype_modes(summary):
    groups = [(day, ownership) for day in ("WEEKDAY", "WEEKEND_HOLIDAY")
              for ownership in ("SINGLE_CAR", "MULTI_CAR")]
    matrix = summary.pivot(index=["DAY_TYPE", "OWNERSHIP_GROUP"],
                           columns="MODE_GROUP", values="SHARE_PCT").loc[groups]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.subplots_adjust(left=0.07, right=0.93, top=0.89, bottom=0.17,
                        wspace=0.20, hspace=0.25)
    fig.suptitle("National Modal Split by Day Type and Household Car Ownership", fontsize=16, y=0.97)
    for ax, (day, ownership) in zip(axes.flat, groups):
        _, _, percentages = ax.pie(
            matrix.loc[(day, ownership), MODE_ORDER].to_numpy(),
            colors=MODE_COLORS, startangle=90, counterclock=False,
            autopct=lambda share: f"{share:.1f}%", pctdistance=0.72,
            wedgeprops={"edgecolor": "white", "linewidth": 1},
            textprops={"fontsize": 10, "fontweight": "bold"},
        )
        for label, color in zip(percentages, MODE_COLORS):
            label.set_color(label_color(color))
        label = "Single-car" if ownership == "SINGLE_CAR" else "Multi-car"
        ax.set_title(f"{day} · {label} households", fontsize=11, pad=9)
        ax.set_aspect("equal")
    handles = [Patch(facecolor=color, label=label)
               for color, label in zip(MODE_COLORS, MODE_ORDER)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.085),
               ncol=4, frameon=False)
    fig.text(0.5, 0.035, "Source: MiD 2023; weighted modal split of directly reported trips "
             "(excluding rbW), using W_GEW.", ha="center", fontsize=8)
    save_figure(fig, "05_daytype_modal_split")


def weighted_quantile(values, weights, probability):
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    return values[np.searchsorted(np.cumsum(weights), probability * weights.sum())]


def build_person_mobility():
    """Use a raw person trip-count code to distinguish a zero diary from no diary."""
    households = pd.read_csv(OUTPUT / "rq1_household_base.csv",
                             usecols=["H_ID", "OWNERSHIP_GROUP"], dtype=str,
                             keep_default_na=False)
    persons = pd.read_csv(HERE / "output" / "person_features.csv",
                          usecols=["HP_ID", "H_ID", "P_GEW"], dtype=str,
                          keep_default_na=False)
    diary = pd.read_csv(HERE.parent / "data_raw" / "MiD2023_Personen.csv",
                        usecols=["HP_ID", "H_ID", "anzwege1"], dtype=str,
                        keep_default_na=False)
    if not (households["H_ID"].is_unique and persons["HP_ID"].is_unique
            and diary["HP_ID"].is_unique):
        raise AssertionError("Household or person IDs are duplicated")
    original_n = len(persons)
    persons = persons.merge(households, on="H_ID", how="left", validate="many_to_one",
                            sort=False)
    persons = persons.merge(diary, on="HP_ID", how="left", validate="one_to_one",
                            suffixes=("", "_DIARY"), sort=False)
    if len(persons) != original_n or not persons["H_ID"].eq(persons["H_ID_DIARY"]).all():
        raise AssertionError("Person or raw diary join changed identity or row count")
    person_weight = pd.to_numeric(persons["P_GEW"], errors="coerce")
    eligible = (persons["OWNERSHIP_GROUP"].isin(PERSON_COLORS)
                & np.isfinite(person_weight) & person_weight.gt(0))
    excluded_ownership = int((~persons["OWNERSHIP_GROUP"].isin(PERSON_COLORS)).sum())
    excluded_weight = int((persons["OWNERSHIP_GROUP"].isin(PERSON_COLORS) & ~eligible).sum())
    persons = persons.loc[eligible, ["HP_ID", "H_ID", "OWNERSHIP_GROUP", "P_GEW",
                                       "anzwege1"]].copy().reset_index(drop=True)
    persons["P_GEW"] = person_weight.loc[eligible].to_numpy()
    persons.rename(columns={"anzwege1": "RAW_ANZWEGE1"}, inplace=True)
    diary_count = pd.to_numeric(persons["RAW_ANZWEGE1"], errors="coerce")
    persons["VALID_DIARY"] = diary_count.between(0, 12) & diary_count.eq(diary_count.round())

    trips = pd.read_csv(HERE / "output" / "trips_base.csv",
                        usecols=["HP_ID", "H_ID", "hvm", "wegkm"], dtype=str,
                        keep_default_na=False)
    distance = pd.to_numeric(trips["wegkm"], errors="coerce")
    valid_distance = distance.between(0.01, 950)
    miv = trips["hvm"].isin(["3", "4"])
    trips["MIV_TRIP"] = miv.astype(int)
    trips["UNKNOWN_MODE"] = (~trips["hvm"].isin(MODES)).astype(int)
    trips["INVALID_DISTANCE"] = (~valid_distance).astype(int)
    trips["INVALID_MIV_DISTANCE"] = (miv & ~valid_distance).astype(int)
    trips["DISTANCE"] = distance.where(valid_distance, 0.0)
    trips["MIV_DISTANCE"] = trips["DISTANCE"].where(miv, 0.0)
    grouped = trips.groupby("HP_ID", sort=False, as_index=False).agg(
        TRIP_H_ID=("H_ID", "first"), TRIP_H_ID_N=("H_ID", "nunique"),
        OBSERVED_TRIPS=("H_ID", "size"), MIV_TRIPS=("MIV_TRIP", "sum"),
        UNKNOWN_MODE_TRIPS=("UNKNOWN_MODE", "sum"),
        INVALID_DISTANCE_TRIPS=("INVALID_DISTANCE", "sum"),
        INVALID_MIV_DISTANCE_TRIPS=("INVALID_MIV_DISTANCE", "sum"),
        TOTAL_DISTANCE_KM=("DISTANCE", "sum"),
        MIV_DISTANCE_KM=("MIV_DISTANCE", "sum"),
    )
    if grouped["TRIP_H_ID_N"].gt(1).any():
        raise AssertionError("A trip person ID refers to multiple households")
    before = len(persons)
    persons = persons.merge(grouped, on="HP_ID", how="left", validate="one_to_one", sort=False)
    if len(persons) != before or not persons["HP_ID"].is_unique:
        raise AssertionError("Trip aggregation multiplied person rows")
    mismatch = persons["TRIP_H_ID"].notna() & persons["H_ID"].ne(persons["TRIP_H_ID"])
    if mismatch.any():
        raise AssertionError(f"{mismatch.sum()} trip person IDs disagree with household IDs")
    observed = persons["OBSERVED_TRIPS"].fillna(0)
    inconsistent = persons["VALID_DIARY"] & observed.ne(diary_count)
    if inconsistent.any():
        raise AssertionError(f"{inconsistent.sum()} valid diary trip counts disagree with trips_base")
    if (persons["OBSERVED_TRIPS"].isna() & persons["VALID_DIARY"]
            & ~persons["RAW_ANZWEGE1"].eq("0")).any():
        raise AssertionError("A zero-trip assignment lacks a valid zero diary")
    for column in ["OBSERVED_TRIPS", "MIV_TRIPS", "UNKNOWN_MODE_TRIPS",
                   "INVALID_DISTANCE_TRIPS", "INVALID_MIV_DISTANCE_TRIPS",
                   "TOTAL_DISTANCE_KM", "MIV_DISTANCE_KM"]:
        persons[column] = persons[column].fillna(0)
    persons["TOTAL_TRIPS"] = observed.where(persons["VALID_DIARY"])
    persons["MIV_TRIPS"] = persons["MIV_TRIPS"].where(
        persons["VALID_DIARY"] & persons["UNKNOWN_MODE_TRIPS"].eq(0))
    persons["TOTAL_DISTANCE_KM"] = persons["TOTAL_DISTANCE_KM"].where(
        persons["VALID_DIARY"] & persons["INVALID_DISTANCE_TRIPS"].eq(0))
    persons["MIV_DISTANCE_KM"] = persons["MIV_DISTANCE_KM"].where(
        persons["VALID_DIARY"] & persons["UNKNOWN_MODE_TRIPS"].eq(0)
        & persons["INVALID_MIV_DISTANCE_TRIPS"].eq(0))
    persons = persons[["HP_ID", "H_ID", "OWNERSHIP_GROUP", "P_GEW", "RAW_ANZWEGE1",
                       "VALID_DIARY", "TOTAL_TRIPS", "MIV_TRIPS", "TOTAL_DISTANCE_KM",
                       "MIV_DISTANCE_KM", "UNKNOWN_MODE_TRIPS", "INVALID_DISTANCE_TRIPS",
                       "INVALID_MIV_DISTANCE_TRIPS"]]
    persons.to_csv(OUTPUT / "rq1_person_mobility_base.csv", index=False)

    summary_rows, distributions = [], []
    for ownership in PERSON_COLORS:
        group = persons.loc[persons["OWNERSHIP_GROUP"].eq(ownership)]
        diary_valid = group.loc[group["VALID_DIARY"]]
        for measure in PERSON_MEASURES:
            complete = group.loc[group[measure].notna()]
            values = complete[measure].to_numpy(dtype=float)
            weights = complete["P_GEW"].to_numpy(dtype=float)
            summary_rows.append({
                "OWNERSHIP_GROUP": ownership, "MEASURE": measure,
                "BASE_PERSON_N": len(group), "VALID_DIARY_PERSON_N": len(diary_valid),
                "VALID_PERSON_N": len(complete),
                "EXCLUDED_PERSON_N": len(group) - len(complete),
                "PERSON_COVERAGE_PCT": 100 * len(complete) / len(diary_valid),
                "VALID_WEIGHT_DENOMINATOR": weights.sum(),
                "WEIGHTED_MEAN": np.average(values, weights=weights),
                "WEIGHTED_MEDIAN": weighted_quantile(values, weights, 0.5),
            })
            if measure in ("TOTAL_TRIPS", "MIV_TRIPS"):
                counts = complete[["P_GEW"]].copy()
                counts["OWNERSHIP_GROUP"] = ownership
                counts["MEASURE"] = measure
                counts["TRIP_COUNT_CATEGORY"] = np.where(values >= 10, "10+",
                                                          values.astype(int).astype(str))
                distributions.append(counts)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "person_mobility_summary.csv", index=False)
    frequency = weighted_shares(pd.concat(distributions, ignore_index=True),
                                ["OWNERSHIP_GROUP", "MEASURE"], "TRIP_COUNT_CATEGORY",
                                [*map(str, range(10)), "10+"], "P_GEW", "PERSON")
    check_shares(frequency, ["OWNERSHIP_GROUP", "MEASURE"], 4)
    frequency.to_csv(OUTPUT / "person_trip_count_distribution.csv", index=False)
    plot_person_mobility(persons, summary, frequency)

    print(f"Person mobility: {len(persons):,} eligible persons; "
          f"{excluded_ownership:,} outside single/multi-car households; "
          f"{excluded_weight:,} invalid/nonpositive P_GEW.")
    for ownership in PERSON_COLORS:
        group = persons.loc[persons["OWNERSHIP_GROUP"].eq(ownership)]
        print(f"  {ownership}: {len(group):,} in base; {group['VALID_DIARY'].sum():,} "
              f"valid diaries; {(~group['VALID_DIARY']).sum():,} missing diaries; "
              f"{(group['VALID_DIARY'] & group['TOTAL_TRIPS'].eq(0)).sum():,} verified zero-trip persons; "
              f"{(group['VALID_DIARY'] & group['UNKNOWN_MODE_TRIPS'].gt(0)).sum():,} "
              f"with unknown mode; "
              f"{(group['VALID_DIARY'] & group['INVALID_DISTANCE_TRIPS'].gt(0)).sum():,} "
              f"with invalid trip distance")
        for row in summary.loc[summary["OWNERSHIP_GROUP"].eq(ownership)].itertuples():
            print(f"    {row.MEASURE}: n={row.VALID_PERSON_N:,}, "
                  f"excluded={row.EXCLUDED_PERSON_N:,}, coverage={row.PERSON_COVERAGE_PCT:.1f}%, "
                  f"mean={row.WEIGHTED_MEAN:.2f}, median={row.WEIGHTED_MEDIAN:.2f}")


def plot_person_mobility(persons, summary, frequency):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.87, bottom=0.15,
                        wspace=0.24, hspace=0.42)
    fig.suptitle("Person-Level Mobility Intensity by Household Car Ownership", fontsize=16)
    categories = [*map(str, range(10)), "10+"]
    all_total = persons.loc[persons["TOTAL_DISTANCE_KM"].notna()]
    display_p99 = weighted_quantile(all_total["TOTAL_DISTANCE_KM"].to_numpy(dtype=float),
                                    all_total["P_GEW"].to_numpy(dtype=float), 0.99)
    display_max = max(10, 10 * np.ceil(display_p99 / 10))

    def add_summary_note(ax, measure, location, include_median):
        lines = []
        for ownership in PERSON_COLORS:
            row = summary.loc[summary["OWNERSHIP_GROUP"].eq(ownership)
                              & summary["MEASURE"].eq(measure)].iloc[0]
            label = f"{PERSON_LABELS[ownership]}: mean {row.WEIGHTED_MEAN:.2f}"
            if include_median:
                label += f" · median {row.WEIGHTED_MEDIAN:.2f} km"
            lines.append(HPacker(children=[
                TextArea("■", textprops={"color": PERSON_COLORS[ownership], "fontsize": 10}),
                TextArea(label, textprops={"color": "#222222", "fontsize": 8}),
            ], align="center", pad=0, sep=4))
        note = AnchoredOffsetbox(loc=location,
                                 child=VPacker(children=lines, align="left", pad=0, sep=2),
                                 pad=0.4, borderpad=0.6, frameon=True)
        note.patch.set(facecolor="white", edgecolor="#dddddd", alpha=0.95)
        ax.add_artist(note)

    for ax, measure, title in [(axes[0, 0], "TOTAL_TRIPS", "A  Total trips per person/day"),
                               (axes[1, 0], "MIV_TRIPS", "C  MIV trips per person/day")]:
        matrix = frequency.loc[frequency["MEASURE"].eq(measure)].pivot(
            index="TRIP_COUNT_CATEGORY", columns="OWNERSHIP_GROUP",
            values="SHARE_PCT").loc[categories]
        x = np.arange(len(categories))
        for offset, ownership in [(-0.19, "SINGLE_CAR"), (0.19, "MULTI_CAR")]:
            ax.bar(x + offset, matrix[ownership], width=0.37,
                   color=PERSON_COLORS[ownership], label=PERSON_LABELS[ownership])
        ax.set_xticks(x, categories)
        ax.set_ylabel("P_GEW-weighted share of persons (%)")
        ax.set_xlabel("Trips (10+ includes 10 or more)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
        add_summary_note(ax, measure, "upper right", include_median=False)
    for ax, measure, title in [(axes[0, 1], "TOTAL_DISTANCE_KM", "B  Total distance per person/day"),
                               (axes[1, 1], "MIV_DISTANCE_KM", "D  MIV distance per person/day")]:
        for ownership in PERSON_COLORS:
            group = persons.loc[persons["OWNERSHIP_GROUP"].eq(ownership)
                                & persons[measure].notna()]
            values = group[measure].to_numpy(dtype=float)
            weights = group["P_GEW"].to_numpy(dtype=float)
            order = np.argsort(values, kind="stable")
            x = values[order]
            y = 100 * np.cumsum(weights[order]) / weights.sum()
            style = "-" if ownership == "SINGLE_CAR" else "--"
            ax.step(x, y, where="post", color=PERSON_COLORS[ownership], linestyle=style,
                    linewidth=2,
                    label=PERSON_LABELS[ownership])
        ax.set_xlim(0, display_max)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("P_GEW-weighted cumulative share (%)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        add_summary_note(ax, measure, "lower right", include_median=True)
    handles = [Patch(facecolor=PERSON_COLORS[key], label=PERSON_LABELS[key])
               for key in PERSON_COLORS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.09),
               ncol=2, frameon=False)
    fig.text(0.5, 0.042,
             f"Source: MiD 2023; directly reported trips (rbW excluded); person weights P_GEW. "
             f"ECDF view: 0–{display_max:.0f} km (pooled weighted 99th percentile, rounded up); "
             "all valid values enter statistics.", ha="center", fontsize=8)
    save_figure(fig, "06_person_mobility_intensity")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    base, trips = read_inputs()
    geometries = state_geometries()
    if set(base["BLAND"]) != set(geometries["SN_L"]):
        raise AssertionError("MiD household state codes do not match the 16 GeoPackage states")

    hh_weight = pd.to_numeric(base["H_GEW"], errors="coerce")
    valid_hh = (base["OWNERSHIP_GROUP"].ne("") & np.isfinite(hh_weight) & hh_weight.gt(0))
    households = base.loc[valid_hh].copy()
    households["H_WEIGHT"] = hh_weight.loc[valid_hh]
    state = weighted_shares(households, ["BLAND", "STATE_NAME"], "OWNERSHIP_GROUP",
                            OWNERSHIP_ORDER, "H_WEIGHT", "HOUSEHOLD")
    check_shares(state, ["BLAND"], 16)
    state.to_csv(OUTPUT / "state_ownership.csv", index=False)

    regional_hh = households.loc[households["RegioStaR7"].isin(REGIONS7)].copy()
    regional_hh["REGION_CODE"] = regional_hh["RegioStaR7"]
    regional_hh["REGION_NAME"] = regional_hh["REGION_CODE"].map(REGIONS7)
    regional = weighted_shares(regional_hh, ["REGION_CODE", "REGION_NAME"],
                               "OWNERSHIP_GROUP", OWNERSHIP_ORDER, "H_WEIGHT", "HOUSEHOLD")
    overall_hh = households.assign(REGION_CODE="ALL", REGION_NAME="Germany Overall")
    overall = weighted_shares(overall_hh, ["REGION_CODE", "REGION_NAME"],
                              "OWNERSHIP_GROUP", OWNERSHIP_ORDER, "H_WEIGHT", "HOUSEHOLD")
    regional = pd.concat([overall, regional], ignore_index=True)
    check_shares(regional, ["REGION_CODE"], 1 + len(REGIONS7))
    region_order = {code: index for index, code in enumerate(["ALL", *REGIONS7])}
    regional = regional.sort_values("REGION_CODE", key=lambda codes: codes.map(region_order), kind="stable")
    regional.to_csv(OUTPUT / "regiostar7_ownership.csv", index=False)
    fleet = fleet_electrification_shares(households)
    fleet.to_csv(OUTPUT / "regiostar4_fleet_electrification.csv", index=False)

    trip_weight = pd.to_numeric(trips["W_GEW"], errors="coerce")
    car_hh_trip = trips["OWNERSHIP_GROUP"].isin(["SINGLE_CAR", "MULTI_CAR"])
    valid_mode = trips["hvm"].isin(MODES)
    valid_trip = car_hh_trip & valid_mode & np.isfinite(trip_weight) & trip_weight.gt(0)
    mode_trips = trips.loc[valid_trip].copy()
    mode_trips["TRIP_WEIGHT"] = trip_weight.loc[valid_trip]
    mode_trips["MODE_GROUP"] = mode_trips["hvm"].map(MODES)
    national = weighted_shares(mode_trips, ["OWNERSHIP_GROUP"], "MODE_GROUP",
                               MODE_ORDER, "TRIP_WEIGHT", "TRIP")
    check_shares(national, ["OWNERSHIP_GROUP"], 2)
    national.to_csv(OUTPUT / "national_modal_split.csv", index=False)

    regional_trips = mode_trips.loc[mode_trips["RegioStaR7"].isin(REGIONS7)]
    region_modes = weighted_shares(regional_trips, ["RegioStaR7", "OWNERSHIP_GROUP"],
                                   "MODE_GROUP", MODE_ORDER, "TRIP_WEIGHT", "TRIP")
    region_modes["REGION_NAME"] = region_modes["RegioStaR7"].map(REGIONS7)
    check_shares(region_modes, ["RegioStaR7", "OWNERSHIP_GROUP"], 2 * len(REGIONS7))
    mode_order = {code: index for index, code in enumerate(REGIONS7)}
    region_modes = region_modes.sort_values("RegioStaR7", key=lambda codes: codes.map(mode_order), kind="stable")
    region_modes.to_csv(OUTPUT / "regiostar7_modal_split.csv", index=False)

    daytype, excluded_daytype = daytype_modal_shares(mode_trips)
    daytype.to_csv(OUTPUT / "daytype_modal_split.csv", index=False)

    plot_states(state, geometries)
    plot_regional_ownership(regional)
    plot_regional_fleet_electrification(fleet)
    plot_national_modes(national)
    plot_regional_modes(region_modes)
    plot_daytype_modes(daytype)

    for (day, ownership), count in daytype.groupby(["DAY_TYPE", "OWNERSHIP_GROUP"])["VALID_GROUP_N"].first().items():
        print(f"Day type {day}, {ownership}: {count:,} valid trips")
    print(f"Excluded for missing/invalid day type: {excluded_daytype:,} mode-eligible trips")
    for spatial, regions in (("RegioStaR7", REGIONS7), ("RegioStaR4", REGIONS4)):
        excluded = households.loc[~households[spatial].isin(regions)]
        print(f"{spatial}: {len(excluded):,} eligible households outside regional bars "
              f"({100 * excluded['H_WEIGHT'].sum() / households['H_WEIGHT'].sum():.2f}% weighted).")
    for ownership in ("SINGLE_CAR", "MULTI_CAR"):
        unknown = households.loc[households["OWNERSHIP_GROUP"].eq(ownership)
                                 & households["FLEET_POWERTRAIN_GROUP"].eq("OTHER_UNKNOWN")]
        total = households.loc[households["OWNERSHIP_GROUP"].eq(ownership)]
        print(f"{ownership} OTHER_UNKNOWN: {len(unknown):,} households; "
              f"{100 * unknown['H_WEIGHT'].sum() / total['H_WEIGHT'].sum():.2f}% within ownership.")
    three_plus = households.loc[households["H_ANZAUTO"].eq("3")]
    print(f"Three-or-more-car households: {len(three_plus):,}; "
          f"{100 * three_plus['H_WEIGHT'].sum() / households['H_WEIGHT'].sum():.2f}% of eligible weighted households.")

    print(f"Households: {len(base):,} total; {base['OWNERSHIP_GROUP'].eq('').sum():,} invalid ownership; "
          f"{(base['OWNERSHIP_GROUP'].ne('') & ~valid_hh).sum():,} invalid/nonpositive H_GEW; "
          f"{len(households):,} included in ownership shares.")
    print(f"Trips: {len(trips):,} directly reported (rbW excluded); "
          f"{trips['OWNERSHIP_GROUP'].isna().sum():,} unmatched households; "
          f"{trips['OWNERSHIP_GROUP'].eq('').sum():,} invalid household ownership; "
          f"{trips['OWNERSHIP_GROUP'].eq('NO_CAR').sum():,} no-car trips outside the comparison; "
          f"{(car_hh_trip & ~valid_mode).sum():,} invalid hvm among single/multi-car trips; "
          f"{(car_hh_trip & valid_mode & ~(np.isfinite(trip_weight) & trip_weight.gt(0))).sum():,} "
          f"invalid/nonpositive W_GEW; {len(mode_trips):,} included in national modal shares; "
          f"{len(regional_trips):,} included in regional modal shares.")
    print("All 16 state codes matched; ownership and modal shares sum to 100% in every group.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--person-only"]:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        FIGURES.mkdir(parents=True, exist_ok=True)
        build_person_mobility()
    elif not sys.argv[1:]:
        main()
        build_person_mobility()
    else:
        raise SystemExit("Usage: 06_eda_rq1.py [--person-only]")
