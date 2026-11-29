"""Compute weighted MNL probability contrasts and clustered delta-method inference."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[2] / "output" / "mnl"
DESIGN_DIR = ROOT / "design" / "log_time"
ESTIMATION_DIR = ROOT / "estimation" / "log_time"
POST_DIR = ROOT / "post_estimation"
TOUR_TIME_DELTA_MINUTES = 10.0
AGE_INCREMENT_YEARS = 1.0
MODELS = {(model, day): f"{day.lower()}_{model.lower()}"
          for model in ("V1", "V2") for day in ("WEEKDAY", "WEEKEND")}
TARGET_INDICATORS = {
    "CHOOSE_PHEV": "PT_PHEV", "CHOOSE_BEV": "PT_BEV",
    "CHOOSE_COMPACT": "SEG_COMPACT", "CHOOSE_MEDIUM": "SEG_MEDIUM",
    "CHOOSE_LARGE": "SEG_LARGE", "CHOOSE_STATUS_LOW": "STATUS_LOW",
    "CHOOSE_STATUS_HIGH": "STATUS_HIGH",
}
BINARY_CONTEXTS = {"FEMALE", "ACCOMPANIED", "EMPLOYED", "FAMILY_HH"}
GROUPS = {
    "AGE_18_29": ("AGE_18_29", "AGE_50_PLUS"),
    "AGE_50_PLUS": ("AGE_18_29", "AGE_50_PLUS"),
    **{name: ("PURPOSE_WORK_BUSINESS", "PURPOSE_SHOPPING_ERRAND",
              "PURPOSE_LEISURE") for name in ("PURPOSE_WORK_BUSINESS",
                                       "PURPOSE_SHOPPING_ERRAND", "PURPOSE_LEISURE")},
    **{name: ("REGIO_12", "REGIO_21", "REGIO_22")
       for name in ("REGIO_12", "REGIO_21", "REGIO_22")},
}
ORDINAL_CONTEXTS = {
    "OEK_STATUS_C": ("oek_status", 5), "HH_SIZE_SCORE_C": ("hhgr_gr", 5),
    "PT_QUALITY_C": ("quali_opnv", 4), "XMSTADT_C": ("XMStadt", 6),
}
METADATA = ["CHOICE_ID", "H_ID", "DAY_TYPE", "CHOICE", "AV_1", "AV_2",
            "AV_3", "W_GEW"]
ORIGINAL_FIELDS = ["N_TRIPS", "TOUR_ON_THE_WAY_TIME_MIN", "oek_status",
                   "hhgr_gr", "quali_opnv", "XMStadt",
                   *(f"VEHICLE_AGE_{slot}" for slot in (1, 2, 3)),
                   *(f"VEHICLE_AGE_C_{slot}" for slot in (1, 2, 3))]
RESULT_COLUMNS = [
    "MODEL", "DAY_TYPE", "TERM", "CONTEXT", "VEHICLE", "TARGET_EVENT",
    "CONTEXT_CONTRAST", "EFFECT_TYPE", "ELIGIBILITY_RULE", "COEFFICIENT",
    "P_CLUSTER", "N_ELIGIBLE", "N_HOUSEHOLDS_ELIGIBLE", "N_TWO_ALT",
    "N_THREE_ALT", "SUM_W_ELIGIBLE", "WEIGHTED_P_BEFORE", "WEIGHTED_P_AFTER",
    "AGE_EFFECT_REFERENCE_PP", "AGE_EFFECT_CONTEXT_PP", "AME_PP", "AME_SE_PP",
    "Z_AME", "P_AME", "CI95_LOWER_PP", "CI95_UPPER_PP", "COMPUTATION_STATUS",
    "NOT_COMPUTED_REASON", "FOCAL_VEHICLE_RULE", "AGE_INCREMENT_YEARS",
]
COUNT_COLUMNS = ["N_ELIGIBLE", "N_HOUSEHOLDS_ELIGIBLE", "N_TWO_ALT", "N_THREE_ALT"]


def read_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)


def make_design(context: np.ndarray, differences: np.ndarray,
                context_index: np.ndarray, vehicle_index: np.ndarray) -> np.ndarray:
    """Rebuild all generic main and interaction terms from saved differences."""
    factors = np.ones((len(context), len(context_index)), dtype=float)
    interactive = context_index >= 0
    factors[:, interactive] = context[:, context_index[interactive]]
    return differences[:, :, vehicle_index] * factors[:, None, :]


def softmax(utilities: np.ndarray, available: np.ndarray) -> np.ndarray:
    values = np.where(available, utilities, -np.inf)
    maximum = np.max(values, axis=1)
    exp_values = np.exp(values - maximum[:, None])
    probabilities = exp_values / exp_values.sum(axis=1)[:, None]
    if (not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12)
            or not np.array_equal(probabilities[~available],
                                  np.zeros((~available).sum()))):
        raise ValueError("MNL probabilities violate choice-set availability")
    return probabilities


def predict(design: np.ndarray, beta: np.ndarray,
            available: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    utilities = np.column_stack((np.zeros(len(design)),
                                 design[:, 0, :] @ beta, design[:, 1, :] @ beta))
    return softmax(utilities, available), utilities


def event_probability_gradient(probabilities: np.ndarray, design: np.ndarray,
                               target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    event_probability = np.sum(probabilities * target, axis=1)
    gradient = (
        probabilities[:, 1, None]
        * (target[:, 1, None] - event_probability[:, None]) * design[:, 0, :]
        + probabilities[:, 2, None]
        * (target[:, 2, None] - event_probability[:, None]) * design[:, 1, :]
    )
    return event_probability, gradient


def covariance_for_model(filename: str, names: list[str], se: np.ndarray,
                         n_parameters: int) -> tuple[np.ndarray | None, str]:
    path = ESTIMATION_DIR / f"clustered_vcov_{filename}.csv"
    if not path.is_file():
        return None, "MISSING: clustered covariance file"
    try:
        matrix = pd.read_csv(path, index_col=0)
        if (len(names) != n_parameters or len(set(names)) != n_parameters
                or matrix.shape != (n_parameters, n_parameters)
                or not matrix.index.is_unique or not matrix.columns.is_unique
                or set(matrix.index) != set(names) or set(matrix.columns) != set(names)):
            raise ValueError("parameter names or dimensions differ from complete coefficient vector")
        values = matrix.loc[names, names].to_numpy(dtype=float)
        if (not np.isfinite(values).all() or not np.isfinite(se).all()
                or not np.allclose(values, values.T, rtol=1e-8, atol=1e-8)
                or (np.diag(values) <= 0).any()
                or not np.allclose(np.sqrt(np.diag(values)), se, rtol=1e-7, atol=1e-9)):
            raise ValueError("nonfinite, nonsymmetric or SE-inconsistent covariance")
        return values, f"PASS: {n_parameters} label-aligned parameters"
    except (OSError, ValueError, TypeError, KeyError) as error:
        return None, f"INVALID: {error}"


def load_model(model: str, day: str, dictionary: pd.DataFrame,
               coefficients: pd.DataFrame, summaries: pd.DataFrame,
               master: pd.DataFrame) -> dict:
    filename = MODELS[(model, day)]
    terms = dictionary.loc[dictionary["MODEL"].eq(model)].reset_index(drop=True)
    names = terms["TERM"].tolist()
    if terms.empty or terms["TERM"].duplicated().any():
        raise ValueError(f"{filename}: missing or duplicate design terms")
    vehicle_names = terms.loc[terms["TERM_TYPE"].eq("VEHICLE_MAIN"), "VEHICLE"].tolist()
    context_names = list(dict.fromkeys(terms.loc[
        terms["TERM_TYPE"].eq("CONTEXT_INTERACTION"), "CONTEXT"]))
    if (len(vehicle_names) != len(set(vehicle_names))
            or not terms["TERM_TYPE"].isin(["VEHICLE_MAIN", "CONTEXT_INTERACTION"]).all()
            or any(row.TERM != (row.VEHICLE if row.TERM_TYPE == "VEHICLE_MAIN"
                                else f"{row.CONTEXT}__X__{row.VEHICLE}")
                   for row in terms.itertuples(index=False))):
        raise ValueError(f"{filename}: malformed term dictionary")
    vehicle_index = np.array([vehicle_names.index(v) for v in terms["VEHICLE"]])
    context_index = np.array([context_names.index(c) if c else -1
                              for c in terms["CONTEXT"]])
    d21 = [f"D21__{name}" for name in names]
    d31 = [f"D31__{name}" for name in names]
    design = read_columns(DESIGN_DIR / f"{filename}.csv",
                          [*METADATA, *context_names, *d21, *d31])
    if design["CHOICE_ID"].eq("").any() or not design["CHOICE_ID"].is_unique:
        raise ValueError(f"{filename}: invalid CHOICE_ID")
    expected_day = "0" if day == "WEEKDAY" else "1"
    if not design["DAY_TYPE"].eq(expected_day).all():
        raise ValueError(f"{filename}: incorrect day-type coding")
    if not design["CHOICE_ID"].isin(master.index).all():
        raise ValueError(f"{filename}: missing encoded-master choice occasion")
    source = master.reindex(design["CHOICE_ID"]).reset_index(drop=True)
    for field in ("H_ID", "DAY_TYPE", "AV_1", "AV_2", "AV_3", "W_GEW"):
        if not design[field].reset_index(drop=True).equals(source[field]):
            raise ValueError(f"{filename}: {field} disagrees with encoded master")
    available = design[["AV_1", "AV_2", "AV_3"]].eq("1").to_numpy()
    if (not available[:, :2].all() or not design["AV_3"].isin(["0", "1"]).all()
            or not np.isin(available.sum(axis=1), [2, 3]).all()):
        raise ValueError(f"{filename}: invalid two-/three-vehicle availability")
    choice = pd.to_numeric(design["CHOICE"], errors="coerce").to_numpy(dtype=float)
    if (not np.isin(choice, [1, 2, 3]).all()
            or not available[np.arange(len(choice)), choice.astype(int) - 1].all()):
        raise ValueError(f"{filename}: observed choice is invalid or unavailable")
    weights = pd.to_numeric(design["W_GEW"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(weights) & (weights > 0)).all():
        raise ValueError(f"{filename}: invalid trip weights")

    context = design[context_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    saved = np.stack((design[d21].to_numpy(dtype=float),
                      design[d31].to_numpy(dtype=float)), axis=1)
    differences = np.stack((design[[f"D21__{v}" for v in vehicle_names]].to_numpy(dtype=float),
                            design[[f"D31__{v}" for v in vehicle_names]].to_numpy(dtype=float)),
                           axis=1)
    if not (np.isfinite(context).all() and np.isfinite(saved).all()):
        raise ValueError(f"{filename}: nonfinite saved context or design")
    for group in set(GROUPS.values()):
        if all(name in context_names for name in group):
            block = context[:, [context_names.index(name) for name in group]]
            if not (np.isin(block, [0, 1]).all() and (block.sum(axis=1) <= 1).all()):
                raise ValueError(f"{filename}: invalid grouped context dummy pattern")
    reconstructed = make_design(context, differences, context_index, vehicle_index)
    reconstruction_error = float(np.max(np.abs(reconstructed - saved)))
    if not np.allclose(reconstructed, saved, rtol=1e-11, atol=1e-10):
        raise ValueError(f"{filename}: full design reconstruction mismatch {reconstruction_error}")

    estimates = coefficients.loc[(coefficients["MODEL"] == model)
                                 & (coefficients["DAY_TYPE"] == day)]
    if (estimates["TERM"].duplicated().any() or set(estimates["TERM"]) != set(names)
            or len(estimates) != len(names)):
        raise ValueError(f"{filename}: incomplete coefficient vector")
    estimates = estimates.set_index("TERM").loc[names]
    beta = pd.to_numeric(estimates["COEFFICIENT"], errors="coerce").to_numpy(dtype=float)
    se = pd.to_numeric(estimates["CLUSTER_SE_HC0"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(beta).all():
        raise ValueError(f"{filename}: nonfinite fitted coefficients")
    fit = summaries.loc[(model, day)]
    if (fit["STATUS"] != "SUCCESS" or fit["TIME_FORM"] != "LOG"
            or int(fit["N_PARAMETERS"]) != len(names)
            or int(fit["N_OCCASIONS"]) != len(design)
            or int(fit["N_HOUSEHOLDS"]) != design["H_ID"].nunique()
            or int(fit["N_TWO_ALTERNATIVES"]) != int((~available[:, 2]).sum())
            or int(fit["N_THREE_ALTERNATIVES"]) != int(available[:, 2].sum())
            or not np.isclose(weights.sum(), float(fit["SUM_W_GEW"]),
                              rtol=1e-12, atol=1e-8)):
        raise ValueError(f"{filename}: sample differs from successful model summary")
    probabilities, utilities = predict(saved, beta, available)
    maximum = np.max(np.where(available, utilities, -np.inf), axis=1)
    log_denom = maximum + np.log(np.exp(np.where(available, utilities, -np.inf)
                                          - maximum[:, None]).sum(axis=1))
    chosen_utility = utilities[np.arange(len(choice)), choice.astype(int) - 1]
    likelihood = float(np.sum(weights * (chosen_utility - log_denom)))
    ll_error = likelihood - float(fit["WEIGHTED_LL_FINAL"])
    if not np.isclose(likelihood, float(fit["WEIGHTED_LL_FINAL"]),
                      rtol=1e-8, atol=1e-4):
        raise ValueError(f"{filename}: weighted LL mismatch {ll_error}")
    covariance, covariance_status = covariance_for_model(
        filename, names, se, int(fit["N_PARAMETERS"]))

    if "VEHICLE_AGE_C" in vehicle_names:
        age = source[[f"VEHICLE_AGE_{slot}" for slot in (1, 2, 3)]].apply(
            pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        centred = source[[f"VEHICLE_AGE_C_{slot}" for slot in (1, 2, 3)]].apply(
            pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if not (np.isfinite(age[available]).all() and (age[available] >= 0).all()
                and np.isfinite(centred[available]).all()):
            raise ValueError(f"{filename}: invalid available-vehicle age")
        age_differences = np.stack((centred[:, 1] - centred[:, 0],
                                    np.where(available[:, 2], centred[:, 2] - centred[:, 0], 0)),
                                   axis=1)
        if not np.allclose(age_differences,
                           differences[:, :, vehicle_names.index("VEHICLE_AGE_C")],
                           rtol=1e-12, atol=1e-10):
            raise ValueError(f"{filename}: vehicle-age differences disagree with encoded master")
    return dict(filename=filename, names=names, beta=beta, covariance=covariance,
                covariance_status=covariance_status, context_names=context_names,
                vehicle_names=vehicle_names, context_index=context_index,
                vehicle_index=vehicle_index, context=context, differences=differences,
                source=source, design=design, available=available, weights=weights,
                ll_error=ll_error, reconstruction_error=reconstruction_error)


def context_scenarios(data: dict, name: str, planned_label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return reference/target contexts and the valid forward-transition mask."""
    original = data["context"]
    names = data["context_names"]
    if name not in names:
        raise ValueError(f"Unknown model context {name}")
    index = names.index(name)
    before, after = original.copy(), original.copy()
    valid = np.ones(len(original), dtype=bool)
    label = planned_label
    if name in BINARY_CONTEXTS:
        if not np.isin(original[:, index], [0, 1]).all():
            raise ValueError(f"{name}: invalid binary context values")
        before[:, index], after[:, index] = 0, 1
    elif name in GROUPS:
        columns = [names.index(part) for part in GROUPS[name]]
        before[:, columns], after[:, columns] = 0, 0
        after[:, index] = 1
    elif name == "N_TRIPS_C":
        raw = pd.to_numeric(data["source"]["N_TRIPS"], errors="coerce").to_numpy(dtype=float)
        if (not np.isfinite(raw).all() or not ((raw > 0) & (raw == np.floor(raw))).all()
                or np.ptp(raw - original[:, index]) > 1e-8):
            raise ValueError("N_TRIPS_C: invalid source count or inconsistent centring")
        after[:, index] += 1
        label = "TRIP_COUNT_PLUS_1"
    elif name in ORDINAL_CONTEXTS:
        source_name, maximum = ORDINAL_CONTEXTS[name]
        raw = pd.to_numeric(data["source"][source_name], errors="coerce").to_numpy(dtype=float)
        if (not np.isfinite(raw).all() or not ((raw >= 1) & (raw <= maximum)
                                                 & (raw == np.floor(raw))).all()
                or np.ptp(raw - original[:, index]) > 1e-8):
            raise ValueError(f"{name}: invalid original score or inconsistent centring")
        valid = raw < maximum
        after[:, index] += 1
        label = "ONE_CATEGORY_SCORE_INCREASE"
    elif name == "TOUR_TIME_LOG_C":
        minutes = pd.to_numeric(data["source"]["TOUR_ON_THE_WAY_TIME_MIN"],
                                errors="coerce").to_numpy(dtype=float)
        logged = np.log1p(minutes / 60)
        if (not np.isfinite(minutes).all() or (minutes < 0).any()
                or np.ptp(logged - original[:, index]) > 1e-8):
            raise ValueError("TOUR_TIME_LOG_C: invalid minutes or inconsistent centring")
        after[:, index] += np.log1p((minutes + TOUR_TIME_DELTA_MINUTES) / 60) - logged
        label = "TOUR_TIME_PLUS_10_MIN"
    else:
        raise ValueError(f"No context comparison rule for {name}")
    return before, after, valid, label


def target_mask(data: dict, event: str) -> tuple[np.ndarray, np.ndarray]:
    indicator = TARGET_INDICATORS[event]
    available = data["available"]
    target = np.zeros_like(available)
    for slot in (1, 2, 3):
        values = data["source"][f"{indicator}_{slot}"].to_numpy()
        if not np.isin(values[available[:, slot - 1]], ["0", "1"]).all():
            raise ValueError(f"{event}: invalid encoded indicator on available vehicle")
        target[:, slot - 1] = available[:, slot - 1] & (values == "1")
    n_target = target.sum(axis=1)
    n_other = available.sum(axis=1) - n_target
    eligible = (n_target >= 1) & (n_other >= 1)
    if not (n_target[eligible] > 0).all() or not (n_other[eligible] > 0).all():
        raise ValueError(f"{event}: mixed-set classification failed")
    return target, eligible


def numeric_event_derivative(utilities: np.ndarray, design: np.ndarray,
                             available: np.ndarray, target: np.ndarray,
                             coordinates: list[int], epsilon: float = 1e-5) -> np.ndarray:
    result = np.empty((len(utilities), len(coordinates)))
    for column, coordinate in enumerate(coordinates):
        shift = np.column_stack((np.zeros(len(utilities)),
                                 design[:, 0, coordinate], design[:, 1, coordinate]))
        plus = np.sum(softmax(utilities + epsilon * shift, available) * target, axis=1)
        minus = np.sum(softmax(utilities - epsilon * shift, available) * target, axis=1)
        result[:, column] = (plus - minus) / (2 * epsilon)
    return result


def infer(effect: float, gradient: np.ndarray, covariance: np.ndarray | None) -> dict:
    if not np.isfinite(effect) or not np.isfinite(gradient).all():
        raise ValueError("Nonfinite probability effect or gradient")
    if covariance is None:
        return dict(AME_PP=100 * effect, COMPUTATION_STATUS="INFERENCE_UNAVAILABLE",
                    NOT_COMPUTED_REASON="Valid complete clustered covariance unavailable")
    variance = float(gradient @ covariance @ gradient)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(f"Invalid delta-method variance {variance}")
    se = np.sqrt(variance)
    z = effect / se
    return dict(AME_PP=100 * effect, AME_SE_PP=100 * se, Z_AME=z,
                P_AME=2 * norm.sf(abs(z)), CI95_LOWER_PP=100 * (effect - 1.96 * se),
                CI95_UPPER_PP=100 * (effect + 1.96 * se),
                COMPUTATION_STATUS="SUCCESS", NOT_COMPUTED_REASON="")


def support_fields(data: dict, eligible: np.ndarray) -> dict:
    available = data["available"][eligible]
    weights = data["weights"][eligible]
    n_two, n_three = int((available.sum(axis=1) == 2).sum()), int((available.sum(axis=1) == 3).sum())
    if n_two + n_three != int(eligible.sum()) or (eligible.sum() and weights.sum() <= 0):
        raise ValueError("Invalid eligible occasion counts or weight")
    return dict(N_ELIGIBLE=int(eligible.sum()),
                N_HOUSEHOLDS_ELIGIBLE=data["design"].loc[eligible, "H_ID"].nunique(),
                N_TWO_ALT=n_two, N_THREE_ALT=n_three,
                SUM_W_ELIGIBLE=float(weights.sum()))


def age_differences(differences: np.ndarray, age_index: int,
                    focal_slot: int) -> np.ndarray:
    changed = differences.copy()
    if focal_slot == 1:
        changed[:, 0, age_index] -= AGE_INCREMENT_YEARS
        changed[:, 1, age_index] -= AGE_INCREMENT_YEARS
    elif focal_slot == 2:
        changed[:, 0, age_index] += AGE_INCREMENT_YEARS
    elif focal_slot == 3:
        changed[:, 1, age_index] += AGE_INCREMENT_YEARS
    else:
        raise ValueError(f"Invalid focal vehicle slot {focal_slot}")
    if not np.array_equal(changed[:, :, np.arange(changed.shape[2]) != age_index],
                          differences[:, :, np.arange(differences.shape[2]) != age_index]):
        raise ValueError("Focal age perturbation changed another vehicle attribute")
    expected = np.array(((-1, -1), (1, 0), (0, 1))[focal_slot - 1])
    if not np.allclose(changed[:, :, age_index] - differences[:, :, age_index], expected):
        raise ValueError("Focal age perturbation changed the wrong age differences")
    return changed


def synthetic_permutation_check(data: dict) -> float:
    """Check age moderation is unchanged when two-/three-car labels permute."""
    names = data["vehicle_names"]
    context = np.zeros((1, len(data["context_names"])))
    accompanied = data["context_names"].index("ACCOMPANIED")
    age_index = names.index("VEHICLE_AGE_C")
    original = np.zeros((3, len(names)))
    original[:, age_index] = [4, 8, 2]
    original[1, names.index("PT_PHEV")] = 1
    original[2, names.index("PT_BEV")] = 1
    original[1, names.index("SEG_COMPACT")] = 1
    original[2, names.index("SEG_MEDIUM")] = 1

    def evaluate(cars: np.ndarray) -> float:
        n = len(cars)
        available = np.array([[True, True, n == 3]])
        def focal_probability(attributes: np.ndarray, context_value: float,
                              focal: int) -> float:
            scenario = context.copy()
            scenario[0, accompanied] = context_value
            diff = np.zeros((1, 2, len(names)))
            diff[0, 0, :] = attributes[1] - attributes[0]
            if n == 3:
                diff[0, 1, :] = attributes[2] - attributes[0]
            x = make_design(scenario, diff, data["context_index"], data["vehicle_index"])
            p, _ = predict(x, data["beta"], available)
            return float(p[0, focal])
        total = 0.0
        for focal in range(n):
            older = cars.copy()
            older[focal, age_index] += AGE_INCREMENT_YEARS
            total += ((focal_probability(older, 1, focal) - focal_probability(cars, 1, focal))
                      - (focal_probability(older, 0, focal) - focal_probability(cars, 0, focal))) / n
        return total

    errors = []
    for order in ([0, 1], [1, 0], [0, 1, 2], [2, 0, 1], [1, 2, 0]):
        baseline = evaluate(original[np.array(order)])
        reference = evaluate(original[:len(order)])
        errors.append(abs(baseline - reference))
    error = max(errors)
    if error > 1e-12:
        raise ValueError(f"Synthetic age-moderation permutation check failed: {error}")
    return error


def compute_model(data: dict, selected: pd.DataFrame,
                  support: pd.DataFrame, gradient_checks: dict[str, float]) -> list[dict]:
    rows = []
    n = len(data["design"])
    target_cache = {}
    for event in selected.loc[selected["VEHICLE"].ne("VEHICLE_AGE_C"), "TARGET_EVENT"].unique():
        if event not in TARGET_INDICATORS:
            raise ValueError(f"Unresolved categorical target {event}")
        target, mixed = target_mask(data, event)
        phase2 = support.loc[(support["MODEL"] == selected.iloc[0]["MODEL"])
                             & (support["DAY_TYPE"] == selected.iloc[0]["DAY_TYPE"])
                             & (support["TARGET_EVENT"] == event)
                             & (support["ELIGIBILITY_RULE"] == "TARGET_VS_NON_TARGET")]
        if len(phase2) != 1:
            raise ValueError(f"{data['filename']} {event}: missing unique Phase 2 support row")
        phase2 = phase2.iloc[0]
        counts = support_fields(data, mixed)
        if (counts["N_ELIGIBLE"] != int(phase2["N_ELIGIBLE"])
                or counts["N_HOUSEHOLDS_ELIGIBLE"] != int(phase2["N_HOUSEHOLDS"])
                or counts["N_TWO_ALT"] != int(phase2["N_TWO_ALT"])
                or counts["N_THREE_ALT"] != int(phase2["N_THREE_ALT"])
                or not np.isclose(counts["SUM_W_ELIGIBLE"], float(phase2["SUM_W_ELIGIBLE"]),
                                  rtol=1e-12, atol=1e-8)):
            raise ValueError(f"{data['filename']} {event}: mixed choice-set support differs from Phase 2")
        target_cache[event] = target, mixed, counts

    for context_name, context_rows in selected.groupby("CONTEXT", sort=False):
        labels = context_rows["CONTEXT_CONTRAST"].unique()
        if len(labels) != 1:
            raise ValueError(f"{context_name}: inconsistent Phase 1 contrast labels")
        before_context, after_context, context_valid, label = context_scenarios(
            data, context_name, labels[0])
        if not context_valid.any():
            for item in context_rows.itertuples(index=False):
                rows.append(dict(MODEL=item.MODEL, DAY_TYPE=item.DAY_TYPE, TERM=item.TERM,
                                 CONTEXT=item.CONTEXT, VEHICLE=item.VEHICLE,
                                 TARGET_EVENT=("CHOOSE_FOCAL_VEHICLE" if item.VEHICLE == "VEHICLE_AGE_C"
                                               else item.TARGET_EVENT), CONTEXT_CONTRAST=label,
                                 EFFECT_TYPE=("AGE_MODERATION_SECOND_DIFFERENCE"
                                              if item.VEHICLE == "VEHICLE_AGE_C"
                                              else "CONTEXT_FIRST_DIFFERENCE"),
                                 ELIGIBILITY_RULE=("ALL_AVAILABLE_FOCAL_VEHICLES"
                                                   if item.VEHICLE == "VEHICLE_AGE_C"
                                                   else "TARGET_VS_NON_TARGET"),
                                 COEFFICIENT=item.COEFFICIENT, P_CLUSTER=item.P_CLUSTER,
                                 COMPUTATION_STATUS="NOT_COMPUTED",
                                 NOT_COMPUTED_REASON=f"No valid forward transitions for {context_name}"))
            continue
        index = np.flatnonzero(context_valid)
        differences = data["differences"][index]
        available = data["available"][index]
        weights = data["weights"][index]
        x_before = make_design(before_context[index], differences,
                               data["context_index"], data["vehicle_index"])
        x_after = make_design(after_context[index], differences,
                              data["context_index"], data["vehicle_index"])
        p_before, u_before = predict(x_before, data["beta"], available)
        p_after, u_after = predict(x_after, data["beta"], available)
        for item in context_rows.itertuples(index=False):
            age_row = item.VEHICLE == "VEHICLE_AGE_C"
            row = dict(MODEL=item.MODEL, DAY_TYPE=item.DAY_TYPE, TERM=item.TERM,
                       CONTEXT=item.CONTEXT, VEHICLE=item.VEHICLE,
                       TARGET_EVENT="CHOOSE_FOCAL_VEHICLE" if age_row else item.TARGET_EVENT,
                       CONTEXT_CONTRAST=label,
                       EFFECT_TYPE=("AGE_MODERATION_SECOND_DIFFERENCE" if age_row
                                    else "CONTEXT_FIRST_DIFFERENCE"),
                       ELIGIBILITY_RULE=("ALL_AVAILABLE_FOCAL_VEHICLES" if age_row
                                         else "TARGET_VS_NON_TARGET"),
                       COEFFICIENT=item.COEFFICIENT, P_CLUSTER=item.P_CLUSTER)
            check_type = ("age" if age_row else "binary" if context_name in BINARY_CONTEXTS
                          else "grouped" if context_name in GROUPS
                          else "tour_time" if context_name == "TOUR_TIME_LOG_C"
                          else "ordinal_or_count")
            check_gradient = check_type not in gradient_checks
            coordinates = list(range(len(data["names"]))) if check_gradient else []
            if age_row:
                if "VEHICLE_AGE_C" not in data["vehicle_names"]:
                    raise ValueError("Vehicle-age interaction outside V1")
                age_index = data["vehicle_names"].index("VEHICLE_AGE_C")
                age_reference = np.zeros(len(index))
                age_context = np.zeros(len(index))
                gradient = np.zeros((len(index), len(data["names"])))
                numeric_gradient = np.zeros((len(index), len(coordinates))) if check_gradient else None
                focal_count = available.sum(axis=1)
                for focal in (0, 1, 2):
                    active = np.flatnonzero(available[:, focal])
                    if not len(active):
                        continue
                    one_focal = np.zeros((len(active), 3), dtype=bool)
                    one_focal[:, focal] = True
                    changed = age_differences(differences[active], age_index, focal + 1)
                    aged_before = make_design(before_context[index[active]], changed,
                                              data["context_index"], data["vehicle_index"])
                    aged_after = make_design(after_context[index[active]], changed,
                                             data["context_index"], data["vehicle_index"])
                    expected_age = np.array(((-1, -1), (1, 0), (0, 1))[focal])
                    age_terms = np.flatnonzero(data["vehicle_index"] == age_index)
                    for x_aged, x_original, scenario_context in (
                        (aged_before, x_before[active], before_context[index[active]]),
                        (aged_after, x_after[active], after_context[index[active]]),
                    ):
                        expected_change = expected_age[None, :, None] * np.where(
                            data["context_index"][age_terms] < 0, 1,
                            scenario_context[:, np.maximum(data["context_index"][age_terms], 0)]
                        )[:, None, :]
                        if not np.allclose(x_aged[:, :, age_terms] - x_original[:, :, age_terms],
                                           expected_change, rtol=1e-12, atol=1e-10):
                            raise ValueError("Age main/interaction reconstruction failed")
                    p_b_aged, u_b_aged = predict(aged_before, data["beta"], available[active])
                    p_a_aged, u_a_aged = predict(aged_after, data["beta"], available[active])
                    base_b, grad_base_b = event_probability_gradient(
                        p_before[active], x_before[active], one_focal)
                    base_a, grad_base_a = event_probability_gradient(
                        p_after[active], x_after[active], one_focal)
                    older_b, grad_older_b = event_probability_gradient(
                        p_b_aged, aged_before, one_focal)
                    older_a, grad_older_a = event_probability_gradient(
                        p_a_aged, aged_after, one_focal)
                    divisor = focal_count[active]
                    age_reference[active] += (older_b - base_b) / divisor
                    age_context[active] += (older_a - base_a) / divisor
                    gradient[active] += ((grad_older_a - grad_base_a)
                                         - (grad_older_b - grad_base_b)) / divisor[:, None]
                    if check_gradient:
                        numeric_gradient[active] += (
                            numeric_event_derivative(u_a_aged, aged_after, available[active],
                                                     one_focal, coordinates)
                            - numeric_event_derivative(u_after[active], x_after[active],
                                                       available[active], one_focal, coordinates)
                            - numeric_event_derivative(u_b_aged, aged_before, available[active],
                                                       one_focal, coordinates)
                            + numeric_event_derivative(u_before[active], x_before[active],
                                                       available[active], one_focal, coordinates)
                        ) / divisor[:, None]
                effect_reference = float(np.average(age_reference, weights=weights))
                effect_context = float(np.average(age_context, weights=weights))
                effect = float(np.average(age_context - age_reference, weights=weights))
                if not np.isclose(effect, effect_context - effect_reference, rtol=1e-8, atol=1e-12):
                    raise ValueError("Age second difference disagrees with intermediate effects")
                weighted_gradient = np.average(gradient, axis=0, weights=weights)
                eligible = context_valid.copy()
                row.update(AGE_EFFECT_REFERENCE_PP=100 * effect_reference,
                           AGE_EFFECT_CONTEXT_PP=100 * effect_context,
                           FOCAL_VEHICLE_RULE="EACH_AVAILABLE_ALTERNATIVE_EQUAL_WITHIN_OCCASION",
                           AGE_INCREMENT_YEARS=AGE_INCREMENT_YEARS)
                if check_gradient:
                    numeric = np.average(numeric_gradient, axis=0, weights=weights)
            else:
                target, mixed, phase2_counts = target_cache[item.TARGET_EVENT]
                eligible = context_valid & mixed
                local = mixed[index]
                if not local.any():
                    row.update(COMPUTATION_STATUS="NOT_COMPUTED",
                               NOT_COMPUTED_REASON="No mixed target/non-target choice sets after context restriction")
                    rows.append(row)
                    continue
                target_local = target[index][local]
                p_b, grad_b = event_probability_gradient(p_before[local], x_before[local],
                                                          target_local)
                p_a, grad_a = event_probability_gradient(p_after[local], x_after[local],
                                                          target_local)
                local_weights = weights[local]
                weighted_before = float(np.average(p_b, weights=local_weights))
                weighted_after = float(np.average(p_a, weights=local_weights))
                effect = float(np.average(p_a - p_b, weights=local_weights))
                if (not np.isclose(effect, weighted_after - weighted_before,
                                   rtol=1e-8, atol=1e-12)
                        or not (0 <= weighted_before <= 1 and 0 <= weighted_after <= 1)):
                    raise ValueError("Weighted target probability difference is inconsistent")
                weighted_gradient = np.average(grad_a - grad_b, axis=0, weights=local_weights)
                if context_valid.all() and int(eligible.sum()) != phase2_counts["N_ELIGIBLE"]:
                    raise ValueError("Unrestricted categorical support differs from Phase 2")
                if int(eligible.sum()) > phase2_counts["N_ELIGIBLE"]:
                    raise ValueError("Context-restricted support exceeds Phase 2")
                row.update(WEIGHTED_P_BEFORE=weighted_before,
                           WEIGHTED_P_AFTER=weighted_after)
                if check_gradient:
                    numeric = np.average(
                        numeric_event_derivative(u_after[local], x_after[local], available[local],
                                                 target_local, coordinates)
                        - numeric_event_derivative(u_before[local], x_before[local],
                                                   available[local], target_local, coordinates),
                        axis=0, weights=local_weights)
            if check_gradient:
                discrepancy = float(np.max(np.abs(numeric - weighted_gradient[coordinates])))
                if discrepancy > 2e-7:
                    raise ValueError(f"{check_type} numerical gradient mismatch {discrepancy}")
                gradient_checks[check_type] = (item.TERM, discrepancy)
            row.update(support_fields(data, eligible))
            row.update(infer(effect, weighted_gradient, data["covariance"]))
            rows.append(row)
    return rows


def thesis_table(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in results.itertuples(index=False):
        success = item.COMPUTATION_STATUS == "SUCCESS"
        p_cluster = float(item.P_CLUSTER)
        rows.append({
            "INTERACTION": f"{item.CONTEXT} × {item.VEHICLE}",
            "N_ELIGIBLE": item.N_ELIGIBLE if pd.notna(item.N_ELIGIBLE) else "",
            "BETA": round(float(item.COEFFICIENT), 3),
            "P_CLUSTER": "<0.0001" if p_cluster < 0.0001 else f"{p_cluster:.4f}",
            "AME_PP": round(float(item.AME_PP), 2) if success else "",
            "CI95_PP": (f"[{item.CI95_LOWER_PP:.2f}, {item.CI95_UPPER_PP:.2f}]"
                        if success else ""),
            "MODEL": item.MODEL, "DAY_TYPE": item.DAY_TYPE,
            "CONTRAST_LABEL": item.CONTEXT_CONTRAST,
            "EFFECT_TYPE": item.EFFECT_TYPE,
            "AME_LABEL": ("Context difference in the +1-year own-vehicle probability effect"
                          if item.EFFECT_TYPE == "AGE_MODERATION_SECOND_DIFFERENCE"
                          else "Weighted average context probability contrast"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    plan = pd.read_csv(POST_DIR / "ame_analysis_plan.csv", dtype=str, keep_default_na=False)
    support = pd.read_csv(POST_DIR / "ame_choice_set_support.csv", dtype=str,
                          keep_default_na=False)
    dictionary = pd.read_csv(DESIGN_DIR / "design_terms.csv", dtype=str,
                             keep_default_na=False)
    coefficients = pd.read_csv(ESTIMATION_DIR / "coefficients.csv", dtype=str,
                               keep_default_na=False)
    summaries = pd.read_csv(ESTIMATION_DIR / "model_summary.csv", dtype=str,
                            keep_default_na=False)
    if (plan.duplicated(["MODEL", "DAY_TYPE", "TERM"]).any()
            or dictionary.duplicated(["MODEL", "TERM"]).any()
            or summaries.duplicated(["MODEL", "DAY_TYPE"]).any()
            or set(zip(plan["MODEL"], plan["DAY_TYPE"])) != set(MODELS)):
        raise ValueError("Duplicate or missing current model groups/terms in saved inputs")
    selected = plan.merge(coefficients, on=["MODEL", "DAY_TYPE", "TERM"],
                          suffixes=("", "_ESTIMATE"), validate="one_to_one")
    if (len(selected) != len(plan) or not selected["TERM_TYPE"].eq("CONTEXT_INTERACTION").all()
            or not (pd.to_numeric(selected["P_CLUSTER"], errors="coerce") < 0.10).all()
            or any(not selected[field].eq(selected[f"{field}_ESTIMATE"]).all()
                   for field in ("CONTEXT", "VEHICLE", "COEFFICIENT", "P_CLUSTER"))):
        raise ValueError("Phase 1 selection disagrees with current estimated interactions")
    summaries = summaries.set_index(["MODEL", "DAY_TYPE"])
    needed = [*METADATA, *ORIGINAL_FIELDS,
              *(f"{indicator}_{slot}" for indicator in TARGET_INDICATORS.values()
                for slot in (1, 2, 3))]
    master = read_columns(ROOT / "encoded_master.csv", needed)
    if master["CHOICE_ID"].eq("").any() or not master["CHOICE_ID"].is_unique:
        raise ValueError("encoded_master.csv has missing or duplicate CHOICE_ID")
    master = master.set_index("CHOICE_ID")

    results = []
    gradient_checks = {}
    model_reports = []
    synthetic_error = None
    for (model, day), filename in MODELS.items():
        data = load_model(model, day, dictionary, coefficients, summaries, master)
        if model == "V1" and day == "WEEKDAY":
            synthetic_error = synthetic_permutation_check(data)
        group = plan.loc[(plan["MODEL"] == model) & (plan["DAY_TYPE"] == day)]
        results.extend(compute_model(data, group, support, gradient_checks))
        model_reports.append((model, day, len(data["design"]), data["ll_error"],
                              data["reconstruction_error"], data["covariance_status"]))
    if set(gradient_checks) != {"binary", "grouped", "ordinal_or_count", "tour_time", "age"}:
        raise ValueError(f"Missing representative numerical gradient check: {gradient_checks}")
    detailed = pd.DataFrame(results, columns=RESULT_COLUMNS).sort_values(
        ["MODEL", "DAY_TYPE", "TERM"], kind="stable").reset_index(drop=True)
    if len(detailed) != len(plan) or detailed.duplicated(["MODEL", "DAY_TYPE", "TERM"]).any():
        raise ValueError("Detailed result does not preserve one row per selected interaction")
    for column in COUNT_COLUMNS:
        detailed[column] = detailed[column].astype("Int64")
    thesis = thesis_table(detailed)
    POST_DIR.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(POST_DIR / "ame_results.csv", index=False, na_rep="")
    thesis.to_csv(POST_DIR / "ame_thesis_tables.csv", index=False, na_rep="")
    for model, day, size, ll_error, design_error, covariance_status in model_reports:
        print(f"{model} {day}: N={size:,}, weighted LL error={ll_error:.3g}, "
              f"max design error={design_error:.3g}, covariance {covariance_status}")
    print("Numerical gradient max absolute discrepancies:", gradient_checks)
    print(f"Synthetic two-/three-car age permutation max error: {synthetic_error:.3g}")
    print("Successful effects:", int(detailed["COMPUTATION_STATUS"].eq("SUCCESS").sum()))
    print("Incomplete effects:", int(detailed["COMPUTATION_STATUS"].ne("SUCCESS").sum()))
    print("Saved:", POST_DIR / "ame_results.csv", "and", POST_DIR / "ame_thesis_tables.csv")


if __name__ == "__main__":
    main()
