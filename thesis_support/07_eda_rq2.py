"""Describe observed diary-day driver–vehicle links in reported multi-car households."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output" / "rq2"
CELL_COLORS = ["#4E79A7", "#76A7C8", "#1B9E77", "#75BDA7"]


def main() -> None:
    mapping = pd.read_csv(
        HERE / "output" / "household_mapping.csv",
        usecols=["H_ID", "CELL_ID", "MAPPING_COVERAGE"],
        dtype=str, keep_default_na=False,
    )
    registry = pd.read_csv(
        HERE / "output" / "household_registry.csv",
        usecols=["H_ID", "H_GEW"], dtype=str, keep_default_na=False,
    )
    if not mapping["H_ID"].is_unique or not registry["H_ID"].is_unique:
        raise ValueError("H_ID must be unique in both inputs")
    n_total = len(mapping)
    data = mapping.merge(registry, on="H_ID", how="left", validate="one_to_one",
                         indicator=True, sort=False)
    if len(data) != n_total or not data["_merge"].eq("both").all():
        raise ValueError("Every mapping household must match exactly one registry row")
    data = data.drop(columns="_merge")
    if not data["CELL_ID"].isin([str(i) for i in range(5)]).all():
        raise ValueError("CELL_ID must contain only 0–4")
    data["CELL_ID"] = data["CELL_ID"].astype(int)
    if not data["MAPPING_COVERAGE"].eq(data["CELL_ID"].ne(0).astype(int).astype(str)).all():
        raise ValueError("MAPPING_COVERAGE disagrees with CELL_ID")

    weights = pd.to_numeric(data["H_GEW"], errors="coerce")
    valid_weight = np.isfinite(weights) & weights.gt(0)
    invalid_weights = int((~valid_weight).sum())
    data["WEIGHT"] = weights.where(valid_weight, 0.0)
    counts = data["CELL_ID"].value_counts().reindex(range(5), fill_value=0)
    weight_sums = data.groupby("CELL_ID")["WEIGHT"].sum().reindex(range(5), fill_value=0.0)
    n_classifiable = int(counts.loc[1:4].sum())
    weight_total = float(weight_sums.sum())
    weight_classifiable = float(weight_sums.loc[1:4].sum())
    if (counts.sum() != n_total or counts.loc[0] + n_classifiable != n_total
            or counts.loc[1:2].sum() + counts.loc[3:4].sum() != n_classifiable
            or n_classifiable == 0 or weight_total <= 0 or weight_classifiable <= 0):
        raise ValueError("Invalid cell or branch totals")
    cell_percent = 100 * counts.loc[1:4] / n_classifiable
    if not np.isclose(cell_percent.sum(), 100):
        raise ValueError("Four-cell percentages do not sum to 100")
    if not np.isclose(weight_total, weights.loc[valid_weight].sum()):
        raise ValueError("Invalid weights entered weighted calculations")

    rows = []

    def add(group: str, category: str, count: int, denominator: int,
            weight: float, weighted_denominator: float) -> None:
        rows.append({
            "statistic_group": group, "category": category,
            "n_households": int(count), "denominator_n": int(denominator),
            "percent": 100 * count / denominator,
            "valid_weight_sum": float(weight),
            "weighted_denominator": float(weighted_denominator),
            "weighted_percent": 100 * weight / weighted_denominator,
        })

    add("coverage", "All reported multi-car households", n_total, n_total,
        weight_total, weight_total)
    add("coverage", "Cell 0: No matched household-car driving trip", counts[0], n_total,
        weight_sums[0], weight_total)
    add("coverage", "Cells 1–4: At least one matched household-car driving trip", n_classifiable, n_total,
        weight_classifiable, weight_total)
    for cell in range(1, 5):
        add("cell", f"Cell {cell}", counts[cell], n_classifiable,
            weight_sums[cell], weight_classifiable)
    for category, cells in [("Single observed driver", [1, 2]),
                            ("Multiple observed drivers", [3, 4])]:
        add("branch", category, counts.loc[cells].sum(), n_classifiable,
            weight_sums.loc[cells].sum(), weight_classifiable)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "rq2_mapping_summary.csv", index=False)

    # Figure 1: all reported multi-car households form the denominator.
    fig, ax = plt.subplots(figsize=(11, 3.1))
    fig.suptitle("Observed driver–vehicle mapping coverage", fontsize=16, y=0.94)
    fig.text(0.5, 0.78, "Recorded household-car driving on the survey day",
             ha="center", fontsize=10)
    ax.set_position([0.07, 0.33, 0.86, 0.28])
    left = 0.0
    for count, label, color in [
        (counts[0], "No matched trip", "#BDBDBD"),
        (n_classifiable, "At least one matched trip", "#4E79A7"),
    ]:
        pct = 100 * count / n_total
        ax.barh(0, pct, left=left, height=0.55, color=color)
        ax.text(left + pct / 2, 0, f"{label}\n{pct:.1f}%  ·  n={count:,}",
                ha="center", va="center", fontsize=10,
                color="white" if color != "#BDBDBD" else "#222222")
        left += pct
    ax.set(xlim=(0, 100), ylim=(-0.5, 0.5))
    ax.axis("off")
    fig.text(0.5, 0.67, f"All reported multi-car households  ·  N={n_total:,}",
             ha="center", fontsize=10)
    fig.text(0.5, 0.11,
             "A matched trip needs an identifiable driver using a recorded vehicle of the same household.\n"
             "No matched trip does not mean no car travel.",
             ha="center", va="center", fontsize=8.5, color="#555555")
    fig.savefig(OUTPUT / "rq2_mapping_coverage.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Figure 2: Cell 0 uses N_total; Cells 1–4 use N_classifiable.
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.suptitle("Observed driver–vehicle mapping patterns", fontsize=16, y=0.96)
    ax.set_position([0.40, 0.20, 0.55, 0.70])
    positions = {0: 6.0, 1: 4.1, 2: 3.1, 3: 2.1, 4: 1.1}
    for cell, color in [(0, "#BDBDBD"), *zip(range(1, 5), CELL_COLORS)]:
        pct = float(100 * counts[0] / n_total if cell == 0 else cell_percent[cell])
        ax.barh(positions[cell], pct, height=0.48, color=color, zorder=2)
        ax.text(pct + 1.5, positions[cell], f"{pct:.1f}%  ·  n={counts[cell]:,}",
                ha="left", va="center", fontsize=10)
    ax.text(0, 6.65, f"Cell 0: % of all reported multi-car households (N={n_total:,})",
            ha="left", va="center", fontsize=9, color="#444444")
    ax.axhline(5.25, color="#CCCCCC", linewidth=0.8)
    ax.text(0, 4.85, f"Cells 1–4: % of classifiable households (N={n_classifiable:,})",
            ha="left", va="center", fontsize=9, color="#444444")
    ax.set(xlim=(0, 100), ylim=(0.4, 7.1), xlabel="Households (%)")
    ax.set_yticks(
        [positions[cell] for cell in range(5)],
        ["Cell 0 — No matched household-car driver trip",
         "Cell 1 — One driver, one car",
         "Cell 2 — One driver, multiple cars",
         "Cell 3 — Multiple drivers, one-to-one",
         "Cell 4 — Multiple drivers, mixed use"],
        fontsize=10,
    )
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    fig.text(0.5, 0.06,
             "Based on identifiable recorded household-car driving trips on the survey day. Cell 0 does not imply no car travel.",
             ha="center", va="center", fontsize=8.5, color="#555555")
    fig.savefig(OUTPUT / "rq2_four_cell_distribution.png", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"N_total={n_total:,}; N_classifiable={n_classifiable:,}; invalid H_GEW={invalid_weights:,}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
