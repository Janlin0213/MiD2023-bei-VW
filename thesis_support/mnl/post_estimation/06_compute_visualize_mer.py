"""Evaluate saved V1 representative scenarios and compare their discrete effects."""

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from scipy.stats import norm


THESIS_ROOT = Path(__file__).resolve().parents[2]
MNL_ROOT = THESIS_ROOT / "output" / "mnl"
DESIGN_DIR = MNL_ROOT / "design" / "log_time"
ESTIMATION_DIR = MNL_ROOT / "estimation" / "log_time"
POST_DIR = MNL_ROOT / "post_estimation"
DAYS = {"WEEKDAY": "0", "WEEKEND": "1"}
SUPPORT_ORDER = {"NO_OBSERVED_SUPPORT": 0, "SPARSE_SUPPORT": 1, "SUPPORTED": 2}
TARGET_INDICATORS = {"CHOOSE_BEV": "PT_BEV", "CHOOSE_LARGE": "SEG_LARGE"}
Z95 = 1.959963984540054


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def make_design(context: np.ndarray, differences: np.ndarray,
                context_index: np.ndarray, vehicle_index: np.ndarray) -> np.ndarray:
    """Reconstruct generic main and interaction terms, as in Script 03."""
    factors = np.ones((len(context), len(context_index)), dtype=float)
    interactive = context_index >= 0
    factors[:, interactive] = context[:, context_index[interactive]]
    return differences[:, :, vehicle_index] * factors[:, None, :]


def predict(design: np.ndarray, beta: np.ndarray,
            available: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    utilities = np.column_stack((np.zeros(len(design)),
                                 design[:, 0, :] @ beta, design[:, 1, :] @ beta))
    values = np.where(available, utilities, -np.inf)
    maximum = np.max(values, axis=1)
    exp_values = np.exp(values - maximum[:, None])
    probabilities = exp_values / exp_values.sum(axis=1)[:, None]
    if (not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
            or not np.array_equal(probabilities[~available],
                                  np.zeros((~available).sum()))):
        raise ValueError("MNL probabilities violate choice-set availability")
    return probabilities, utilities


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


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float],
                           pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    cases = read_csv(POST_DIR / "representative_cases.csv")
    support = read_csv(POST_DIR / "representative_case_support.csv")
    center = read_csv(POST_DIR / "mer_centering_constants.csv")
    terms = read_csv(DESIGN_DIR / "design_terms.csv")
    coefficients = read_csv(ESTIMATION_DIR / "coefficients.csv")
    summaries = read_csv(ESTIMATION_DIR / "model_summary.csv")
    ids = read_csv(ESTIMATION_DIR / "estimation_sample_ids.csv")
    if cases.empty or cases["SCENARIO_ID"].eq("").any() or not cases["SCENARIO_ID"].is_unique:
        raise ValueError("Scenario IDs must be nonblank and unique")
    if center["ENCODED_VARIABLE"].duplicated().any() or not center["VALIDATION_STATUS"].eq("PASS").all():
        raise ValueError("Saved centering constants are missing or unvalidated")
    constants = dict(zip(center["ENCODED_VARIABLE"],
                         pd.to_numeric(center["CENTERING_CONSTANT"], errors="raise")))
    for raw, encoded, transform in (
        ("TOUR_ON_THE_WAY_TIME_MIN", "TOUR_TIME_LOG_C",
         lambda value: np.log1p(value / 60)),
        ("N_TRIPS", "N_TRIPS_C", lambda value: value),
        ("oek_status", "OEK_STATUS_C", lambda value: value),
        ("hhgr_gr", "HH_SIZE_SCORE_C", lambda value: value),
        ("quali_opnv", "PT_QUALITY_C", lambda value: value),
        ("XMStadt", "XMSTADT_C", lambda value: value),
    ):
        source = pd.to_numeric(cases[raw], errors="raise").to_numpy(dtype=float)
        saved = pd.to_numeric(cases[encoded], errors="raise").to_numpy(dtype=float)
        if encoded not in constants or not np.allclose(
                saved, transform(source) - constants[encoded], rtol=0, atol=1e-10):
            raise ValueError(f"{encoded}: scenario differs from saved centering constant")
    for slot in (1, 2):
        raw = pd.to_numeric(cases[f"VEHICLE_AGE_{slot}"], errors="raise")
        saved = pd.to_numeric(cases[f"VEHICLE_AGE_C_{slot}"], errors="raise")
        if "VEHICLE_AGE_C" not in constants or not np.allclose(
                saved, raw - constants["VEHICLE_AGE_C"], rtol=0, atol=1e-10):
            raise ValueError(f"VEHICLE_AGE_C_{slot}: centering mismatch")
    if (not cases["AV_1"].eq("1").all() or not cases["AV_2"].eq("1").all()
            or not cases["AV_3"].eq("0").all()):
        raise ValueError("Scenarios must preserve the saved two-alternative choice sets")
    third = [column for column in cases if column.endswith("_3") and column != "AV_3"]
    if not cases[third].eq("").all().all():
        raise ValueError("Unavailable third-alternative attributes must be blank")
    if not cases["TARGET_EVENT"].isin(TARGET_INDICATORS).all():
        raise ValueError("Unexpected target event in representative scenarios")
    if not cases[["SUPPORT_WEEKDAY", "SUPPORT_WEEKEND", "SUPPORT_COMMON"]].isin(
            list(SUPPORT_ORDER)).all().all():
        raise ValueError("Unexpected saved scenario support label")
    lookup = cases.set_index("SCENARIO_ID", verify_integrity=True)
    for row in cases.itertuples(index=False):
        if row.SUPPORT_COMMON != min((row.SUPPORT_WEEKDAY, row.SUPPORT_WEEKEND),
                                     key=SUPPORT_ORDER.__getitem__):
            raise ValueError(f"{row.SCENARIO_ID}: inconsistent common support")
        if row.CONTRAST_TO_SCENARIO_ID:
            if row.CONTRAST_TO_SCENARIO_ID not in lookup.index:
                raise ValueError(f"{row.SCENARIO_ID}: missing saved contrast endpoint")
            endpoint = lookup.loc[row.CONTRAST_TO_SCENARIO_ID]
            if (endpoint["STUDY"] != row.STUDY or endpoint["CONFIG_ID"] != row.CONFIG_ID
                    or endpoint["FOCAL_RAW_VALUE"] != row.CONTRAST_TO_RAW_VALUE
                    or row.CONTRAST_SUPPORT_STATUS != min(
                        (row.SUPPORT_WEEKDAY, row.SUPPORT_WEEKEND,
                         endpoint["SUPPORT_WEEKDAY"], endpoint["SUPPORT_WEEKEND"]),
                        key=SUPPORT_ORDER.__getitem__)):
                raise ValueError(f"{row.SCENARIO_ID}: inconsistent saved endpoint/support")
        elif row.CONTRAST_TO_RAW_VALUE or row.CONTRAST_SUPPORT_STATUS:
            raise ValueError(f"{row.SCENARIO_ID}: incomplete saved endpoint")
    local = support.loc[support["AUDIT_TYPE"].eq("SCENARIO_LOCAL")]
    if local.duplicated(["SCENARIO_ID", "DAY_TYPE"]).any():
        raise ValueError("Duplicate local support audit rows")
    expected = {(scenario_id, day) for scenario_id in cases["SCENARIO_ID"] for day in DAYS}
    if set(zip(local["SCENARIO_ID"], local["DAY_TYPE"])) != expected:
        raise ValueError("Local support audit does not cover every scenario and day")
    support_lookup = local.set_index(["SCENARIO_ID", "DAY_TYPE"], verify_integrity=True)
    for row in cases.itertuples(index=False):
        for day in DAYS:
            audit = support_lookup.loc[(row.SCENARIO_ID, day)]
            if audit["SUPPORT_STATUS"] != getattr(row, f"SUPPORT_{day}"):
                raise ValueError(f"{row.SCENARIO_ID}: saved support and audit disagree")
    if ids["CHOICE_ID"].eq("").any() or not ids["CHOICE_ID"].is_unique:
        raise ValueError("Invalid estimation sample manifest")
    if set(ids["DAY_TYPE"]) != set(DAYS.values()):
        raise ValueError("Unexpected estimation day-type codes")
    overlap = len(set(ids.loc[ids["DAY_TYPE"].eq("0"), "H_ID"])
                  & set(ids.loc[ids["DAY_TYPE"].eq("1"), "H_ID"]))
    return cases, support_lookup, constants, terms, coefficients, summaries, ids, overlap


def covariance_for_model(filename: str, names: list[str], se: np.ndarray
                         ) -> tuple[np.ndarray | None, str]:
    path = ESTIMATION_DIR / f"clustered_vcov_{filename}.csv"
    if not path.is_file():
        return None, "UNAVAILABLE_COVARIANCE_MISSING"
    try:
        matrix = pd.read_csv(path, index_col=0)
        if (matrix.shape != (len(names), len(names))
                or not matrix.index.is_unique or not matrix.columns.is_unique
                or set(matrix.index) != set(names) or set(matrix.columns) != set(names)):
            raise ValueError("parameter labels or dimensions disagree")
        values = matrix.loc[names, names].to_numpy(dtype=float)
        if (not np.isfinite(values).all() or not np.isfinite(se).all()
                or not np.allclose(values, values.T, rtol=1e-8, atol=1e-8)
                or (np.diag(values) <= 0).any()
                or not np.allclose(np.sqrt(np.diag(values)), se, rtol=1e-7, atol=1e-9)):
            raise ValueError("nonfinite, asymmetric, or SE-inconsistent covariance")
        return values, "AVAILABLE"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return None, f"UNAVAILABLE_COVARIANCE_INVALID: {exc}"


def load_model(day: str, dictionary: pd.DataFrame, coefficients: pd.DataFrame,
               summaries: pd.DataFrame, ids: pd.DataFrame) -> dict:
    filename = f"{day.lower()}_v1"
    terms = dictionary.loc[dictionary["MODEL"].eq("V1")].reset_index(drop=True)
    names = terms["TERM"].tolist()
    if not names or len(set(names)) != len(names):
        raise ValueError("Missing or duplicate V1 term definitions")
    vehicle_names = terms.loc[terms["TERM_TYPE"].eq("VEHICLE_MAIN"), "VEHICLE"].tolist()
    context_names = list(dict.fromkeys(
        terms.loc[terms["TERM_TYPE"].eq("CONTEXT_INTERACTION"), "CONTEXT"]))
    if (len(vehicle_names) != len(set(vehicle_names))
            or not terms["TERM_TYPE"].isin(["VEHICLE_MAIN", "CONTEXT_INTERACTION"]).all()
            or any(row.TERM != (row.VEHICLE if row.TERM_TYPE == "VEHICLE_MAIN"
                                else f"{row.CONTEXT}__X__{row.VEHICLE}")
                   for row in terms.itertuples(index=False))):
        raise ValueError("Malformed V1 term dictionary")
    vehicle_index = np.array([vehicle_names.index(v) for v in terms["VEHICLE"]])
    context_index = np.array([context_names.index(c) if c else -1
                              for c in terms["CONTEXT"]])
    selected = coefficients.loc[coefficients["MODEL"].eq("V1")
                                & coefficients["DAY_TYPE"].eq(day)]
    if selected["TERM"].duplicated().any() or set(selected["TERM"]) != set(names):
        raise ValueError(f"{filename}: incomplete coefficient vector")
    selected = selected.set_index("TERM").loc[names]
    for field in ("TERM_TYPE", "CONTEXT", "VEHICLE"):
        if not selected[field].reset_index(drop=True).equals(terms[field]):
            raise ValueError(f"{filename}: coefficient metadata differs from term dictionary")
    beta = pd.to_numeric(selected["COEFFICIENT"], errors="raise").to_numpy(dtype=float)
    se = pd.to_numeric(selected["CLUSTER_SE_HC0"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(beta).all():
        raise ValueError(f"{filename}: nonfinite coefficient")
    fit = summaries.loc[summaries["MODEL"].eq("V1") & summaries["DAY_TYPE"].eq(day)]
    if len(fit) != 1 or fit.iloc[0]["STATUS"] != "SUCCESS" or fit.iloc[0]["TIME_FORM"] != "LOG":
        raise ValueError(f"{filename}: successful V1 LOG fit not found")
    fit = fit.iloc[0]
    if int(fit["N_PARAMETERS"]) != len(names):
        raise ValueError(f"{filename}: parameter count mismatch")
    d21, d31 = [f"D21__{name}" for name in names], [f"D31__{name}" for name in names]
    columns = ["CHOICE_ID", "H_ID", "DAY_TYPE", "CHOICE", "AV_1", "AV_2", "AV_3",
               "W_GEW", *context_names, *d21, *d31]
    design = pd.read_csv(DESIGN_DIR / f"{filename}.csv", usecols=columns,
                         dtype=str, keep_default_na=False)
    recorded = ids.loc[ids["DAY_TYPE"].eq(DAYS[day]),
                       ["CHOICE_ID", "H_ID", "DAY_TYPE"]].reset_index(drop=True)
    if not design[["CHOICE_ID", "H_ID", "DAY_TYPE"]].reset_index(drop=True).equals(recorded):
        raise ValueError(f"{filename}: design differs from estimation sample manifest")
    available = design[["AV_1", "AV_2", "AV_3"]].eq("1").to_numpy()
    choice = pd.to_numeric(design["CHOICE"], errors="raise").to_numpy(dtype=int)
    weights = pd.to_numeric(design["W_GEW"], errors="raise").to_numpy(dtype=float)
    if (not available[:, :2].all() or not np.isin(available.sum(axis=1), [2, 3]).all()
            or not np.isin(choice, [1, 2, 3]).all()
            or not available[np.arange(len(choice)), choice - 1].all()
            or not (np.isfinite(weights) & (weights > 0)).all()
            or len(design) != int(fit["N_OCCASIONS"])
            or design["H_ID"].nunique() != int(fit["N_HOUSEHOLDS"])
            or int((~available[:, 2]).sum()) != int(fit["N_TWO_ALTERNATIVES"])
            or int(available[:, 2].sum()) != int(fit["N_THREE_ALTERNATIVES"])
            or not np.isclose(weights.sum(), float(fit["SUM_W_GEW"]),
                              rtol=1e-12, atol=1e-8)):
        raise ValueError(f"{filename}: estimation design differs from model summary")
    context = design[context_names].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    saved = np.stack((design[d21].to_numpy(dtype=float),
                      design[d31].to_numpy(dtype=float)), axis=1)
    differences = np.stack((
        design[[f"D21__{v}" for v in vehicle_names]].to_numpy(dtype=float),
        design[[f"D31__{v}" for v in vehicle_names]].to_numpy(dtype=float)), axis=1)
    rebuilt = make_design(context, differences, context_index, vehicle_index)
    reconstruction_error = float(np.max(np.abs(rebuilt - saved)))
    if not np.allclose(rebuilt, saved, rtol=1e-11, atol=1e-10):
        raise ValueError(f"{filename}: saved full design reconstruction failed")
    probabilities, utilities = predict(saved, beta, available)
    maximum = np.max(np.where(available, utilities, -np.inf), axis=1)
    log_denom = maximum + np.log(np.exp(np.where(available, utilities, -np.inf)
                                          - maximum[:, None]).sum(axis=1))
    log_chosen = utilities[np.arange(len(choice)), choice - 1] - log_denom
    likelihood = float(np.sum(weights * log_chosen))
    ll_error = likelihood - float(fit["WEIGHTED_LL_FINAL"])
    if not np.isclose(likelihood, float(fit["WEIGHTED_LL_FINAL"]),
                      rtol=1e-8, atol=1e-4):
        raise ValueError(f"{filename}: weighted log-likelihood mismatch {ll_error}")
    covariance, covariance_status = covariance_for_model(filename, names, se)
    return dict(day=day, names=names, beta=beta, covariance=covariance,
                covariance_status=covariance_status, vehicle_names=vehicle_names,
                context_names=context_names, vehicle_index=vehicle_index,
                context_index=context_index, ll_error=ll_error,
                reconstruction_error=reconstruction_error, n_design=len(design))


def scenario_arrays(cases: pd.DataFrame, model: dict
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    context = cases[model["context_names"]].apply(
        pd.to_numeric, errors="raise").to_numpy(dtype=float)
    available = cases[["AV_1", "AV_2", "AV_3"]].eq("1").to_numpy()
    vehicles = np.zeros((len(cases), 3, len(model["vehicle_names"])), dtype=float)
    for slot in (1, 2):
        vehicles[:, slot - 1, :] = cases[
            [f"{name}_{slot}" for name in model["vehicle_names"]]
        ].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(context).all() or not np.isfinite(vehicles).all():
        raise ValueError("Nonfinite scenario model input")
    target = np.zeros((len(cases), 3), dtype=bool)
    for event, indicator in TARGET_INDICATORS.items():
        selected = cases["TARGET_EVENT"].eq(event).to_numpy()
        for slot in (1, 2, 3):
            target[selected, slot - 1] = cases.loc[
                selected, f"{indicator}_{slot}"].eq("1").to_numpy()
    target &= available
    if not (target.any(axis=1) & (available & ~target).any(axis=1)).all():
        raise ValueError("Every scenario needs available target and non-target vehicles")
    return context, vehicles, available, target


def design_for_vehicles(context: np.ndarray, vehicles: np.ndarray,
                        available: np.ndarray, model: dict) -> np.ndarray:
    differences = np.stack((vehicles[:, 1, :] - vehicles[:, 0, :],
                            np.where(available[:, 2, None],
                                     vehicles[:, 2, :] - vehicles[:, 0, :], 0)), axis=1)
    return make_design(context, differences, model["context_index"],
                       model["vehicle_index"])


def delta(effect: float, gradient: np.ndarray, covariance: np.ndarray | None,
          unavailable_status: str, scale: float = 1.0) -> dict:
    if covariance is None:
        return dict(se=None, lower=None, upper=None, z=None, p=None,
                    status=unavailable_status, variance=None)
    variance = float(gradient @ covariance @ gradient)
    if not np.isfinite(variance) or variance < -1e-10:
        return dict(se=None, lower=None, upper=None, z=None, p=None,
                    status="UNAVAILABLE_INVALID_VARIANCE", variance=None)
    variance = max(variance, 0.0) * scale**2
    se = float(np.sqrt(variance))
    if se == 0:
        return dict(se=None, lower=None, upper=None, z=None, p=None,
                    status="UNAVAILABLE_ZERO_VARIANCE", variance=None)
    z = effect / se
    return dict(se=se, lower=effect - Z95 * se, upper=effect + Z95 * se,
                z=z, p=float(2 * norm.sf(abs(z))), status="AVAILABLE",
                variance=variance)


def numerical_checks(model: dict, cases: pd.DataFrame, context: np.ndarray,
                     vehicles: np.ndarray, available: np.ndarray,
                     target: np.ndarray, design: np.ndarray,
                     event_p: np.ndarray, gradient: np.ndarray) -> tuple[float, float]:
    swapped = vehicles.copy()
    swapped[:, [0, 1], :] = swapped[:, [1, 0], :]
    swapped_available = available.copy()
    swapped_available[:, [0, 1]] = swapped_available[:, [1, 0]]
    swapped_target = target.copy()
    swapped_target[:, [0, 1]] = swapped_target[:, [1, 0]]
    swapped_design = design_for_vehicles(context, swapped, swapped_available, model)
    swapped_p, _ = predict(swapped_design, model["beta"], swapped_available)
    swapped_event, _ = event_probability_gradient(swapped_p, swapped_design, swapped_target)
    permutation_error = float(np.max(np.abs(swapped_event - event_p)))
    if permutation_error > 1e-12:
        raise ValueError(f"{model['day']}: target probability changes when slots swap")
    first = next(i for i, endpoint in enumerate(cases["CONTRAST_TO_SCENARIO_ID"])
                 if endpoint)
    index = {name: i for i, name in enumerate(cases["SCENARIO_ID"])}
    second = index[cases.iloc[first]["CONTRAST_TO_SCENARIO_ID"]]
    directions = []
    for name in ("PT_BEV", "TOUR_TIME_LOG_C__X__PT_BEV"):
        unit = np.zeros(len(model["beta"]))
        unit[model["names"].index(name)] = 1
        directions.append(unit)
    direction = np.arange(1, len(model["beta"]) + 1, dtype=float)
    directions.append(direction / np.linalg.norm(direction))
    discrepancy = 0.0
    epsilon = 1e-5
    for direction in directions:
        plus, _ = predict(design, model["beta"] + epsilon * direction, available)
        minus, _ = predict(design, model["beta"] - epsilon * direction, available)
        plus_event, _ = event_probability_gradient(plus, design, target)
        minus_event, _ = event_probability_gradient(minus, design, target)
        numerical_p = (plus_event[first] - minus_event[first]) / (2 * epsilon)
        numerical_mer = ((plus_event[second] - plus_event[first])
                         - (minus_event[second] - minus_event[first])) / (2 * epsilon)
        discrepancy = max(discrepancy,
                          abs(numerical_p - gradient[first] @ direction),
                          abs(numerical_mer
                              - (gradient[second] - gradient[first]) @ direction))
    if discrepancy > 1e-7:
        raise ValueError(f"{model['day']}: analytical gradient check failed {discrepancy}")
    return permutation_error, discrepancy


def calculate(cases: pd.DataFrame, support: pd.DataFrame,
              models: dict[str, dict], overlap: int
              ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float]]]:
    records = cases.to_dict("records")
    index = {row["SCENARIO_ID"]: i for i, row in enumerate(records)}
    states, predictions, checks = {}, [], {}
    for day, model in models.items():
        context, vehicles, available, target = scenario_arrays(cases, model)
        design = design_for_vehicles(context, vehicles, available, model)
        probabilities, _ = predict(design, model["beta"], available)
        event_p, gradient = event_probability_gradient(probabilities, design, target)
        if not (np.isfinite(event_p).all() and (event_p >= 0).all()
                and (event_p <= 1).all() and np.isfinite(gradient).all()):
            raise ValueError(f"{day}: invalid conditional scenario probabilities")
        checks[day] = numerical_checks(model, cases, context, vehicles, available,
                                       target, design, event_p, gradient)
        states[day] = dict(p=event_p, gradient=gradient)
        for i, row in enumerate(records):
            inference = delta(float(event_p[i]), gradient[i], model["covariance"],
                              model["covariance_status"])
            audit = support.loc[(row["SCENARIO_ID"], day)]
            predictions.append(dict(
                MODEL="V1", DAY_TYPE=day, **row,
                P_TARGET=float(event_p[i]), P_TARGET_SE=inference["se"],
                P_TARGET_CI95_LOWER=inference["lower"],
                P_TARGET_CI95_UPPER=inference["upper"],
                LOCAL_N_OCCASIONS=int(audit["N_OCCASIONS"]),
                LOCAL_N_HOUSEHOLDS=int(audit["N_HOUSEHOLDS"]),
                INFERENCE_STATUS=inference["status"]))
    contrasts = []
    for row in records:
        endpoint_id = row["CONTRAST_TO_SCENARIO_ID"]
        if not endpoint_id:
            continue
        end = records[index[endpoint_id]]
        before_i, after_i = index[row["SCENARIO_ID"]], index[endpoint_id]
        output = dict(
            STUDY=row["STUDY"], CONFIG_ID=row["CONFIG_ID"],
            SCENARIO_TYPE=row["SCENARIO_TYPE"], TARGET_EVENT=row["TARGET_EVENT"],
            FOCAL_CONTEXT=row["FOCAL_CONTEXT"],
            FROM_SCENARIO_ID=row["SCENARIO_ID"], TO_SCENARIO_ID=endpoint_id,
            FROM_RAW_VALUE=row["FOCAL_RAW_VALUE"], TO_RAW_VALUE=end["FOCAL_RAW_VALUE"],
            FROM_LABEL=row["FOCAL_LABEL"], TO_LABEL=end["FOCAL_LABEL"],
            SUPPORT_WEEKDAY_FROM=row["SUPPORT_WEEKDAY"],
            SUPPORT_WEEKEND_FROM=row["SUPPORT_WEEKEND"],
            SUPPORT_WEEKDAY_TO=end["SUPPORT_WEEKDAY"],
            SUPPORT_WEEKEND_TO=end["SUPPORT_WEEKEND"],
            CONTRAST_SUPPORT_STATUS=row["CONTRAST_SUPPORT_STATUS"])
        inference_by_day = {}
        for day, model in models.items():
            state = states[day]
            before, after = float(state["p"][before_i]), float(state["p"][after_i])
            mer = 100 * (after - before)
            grad_mer = state["gradient"][after_i] - state["gradient"][before_i]
            inference = delta(mer, grad_mer, model["covariance"],
                              model["covariance_status"], scale=100)
            inference_by_day[day] = inference
            from_audit = support.loc[(row["SCENARIO_ID"], day)]
            to_audit = support.loc[(endpoint_id, day)]
            output.update({
                f"{day}_P_BEFORE": before, f"{day}_P_AFTER": after,
                f"{day}_MER_PP": mer, f"{day}_MER_SE_PP": inference["se"],
                f"{day}_CI95_LOWER_PP": inference["lower"],
                f"{day}_CI95_UPPER_PP": inference["upper"],
                f"{day}_P_VALUE": inference["p"],
                f"{day}_INFERENCE_STATUS": inference["status"],
                f"{day}_LOCAL_HOUSEHOLDS_FROM": int(from_audit["N_HOUSEHOLDS"]),
                f"{day}_LOCAL_HOUSEHOLDS_TO": int(to_audit["N_HOUSEHOLDS"]),
                f"{day}_LOCAL_OCCASIONS_FROM": int(from_audit["N_OCCASIONS"]),
                f"{day}_LOCAL_OCCASIONS_TO": int(to_audit["N_OCCASIONS"]),
            })
        difference = output["WEEKEND_MER_PP"] - output["WEEKDAY_MER_PP"]
        if overlap:
            diff = dict(se=None, lower=None, upper=None, z=None, p=None,
                        status="UNAVAILABLE_HOUSEHOLD_OVERLAP")
        elif any(item["status"] != "AVAILABLE" for item in inference_by_day.values()):
            diff = dict(se=None, lower=None, upper=None, z=None, p=None,
                        status="UNAVAILABLE_MODEL_INFERENCE")
        else:
            variance = (inference_by_day["WEEKDAY"]["variance"]
                        + inference_by_day["WEEKEND"]["variance"])
            se = float(np.sqrt(variance))
            if not np.isfinite(se) or se <= 0:
                diff = dict(se=None, lower=None, upper=None, z=None, p=None,
                            status="UNAVAILABLE_INVALID_VARIANCE")
            else:
                z = difference / se
                diff = dict(se=se, lower=difference - Z95 * se,
                            upper=difference + Z95 * se, z=z,
                            p=float(2 * norm.sf(abs(z))), status="AVAILABLE")
        output.update(DIFF_MER_WE_MINUS_WD_PP=difference, DIFF_SE_PP=diff["se"],
                      DIFF_CI95_LOWER_PP=diff["lower"],
                      DIFF_CI95_UPPER_PP=diff["upper"], DIFF_Z=diff["z"],
                      DIFF_P_VALUE=diff["p"], DIFF_INFERENCE_STATUS=diff["status"])
        contrasts.append(output)
    prediction_table = pd.DataFrame(predictions)
    contrast_table = pd.DataFrame(contrasts)
    if (len(prediction_table) != 2 * len(cases)
            or len(contrast_table) != cases["CONTRAST_TO_SCENARIO_ID"].ne("").sum()
            or prediction_table.duplicated(["DAY_TYPE", "SCENARIO_ID"]).any()
            or contrast_table["FROM_SCENARIO_ID"].duplicated().any()):
        raise ValueError("Output rows do not match saved scenarios and endpoints")
    for row in contrast_table.itertuples(index=False):
        if (not np.isclose(row.WEEKDAY_MER_PP,
                           100 * (row.WEEKDAY_P_AFTER - row.WEEKDAY_P_BEFORE))
                or not np.isclose(row.WEEKEND_MER_PP,
                                  100 * (row.WEEKEND_P_AFTER - row.WEEKEND_P_BEFORE))
                or not np.isclose(row.DIFF_MER_WE_MINUS_WD_PP,
                                  row.WEEKEND_MER_PP - row.WEEKDAY_MER_PP)):
            raise ValueError(f"{row.FROM_SCENARIO_ID}: MER arithmetic mismatch")
    for table, estimate, lower, upper, status_column in (
        (prediction_table, "P_TARGET", "P_TARGET_CI95_LOWER",
         "P_TARGET_CI95_UPPER", "INFERENCE_STATUS"),
        (contrast_table, "WEEKDAY_MER_PP", "WEEKDAY_CI95_LOWER_PP",
         "WEEKDAY_CI95_UPPER_PP", "WEEKDAY_INFERENCE_STATUS"),
        (contrast_table, "WEEKEND_MER_PP", "WEEKEND_CI95_LOWER_PP",
         "WEEKEND_CI95_UPPER_PP", "WEEKEND_INFERENCE_STATUS"),
        (contrast_table, "DIFF_MER_WE_MINUS_WD_PP", "DIFF_CI95_LOWER_PP",
         "DIFF_CI95_UPPER_PP", "DIFF_INFERENCE_STATUS"),
    ):
        valid = table[status_column].eq("AVAILABLE")
        if valid.any() and (not np.isfinite(table.loc[valid, [estimate, lower, upper]]
                                          .to_numpy(dtype=float)).all()
                            or (table.loc[valid, lower] > table.loc[valid, estimate]).any()
                            or (table.loc[valid, upper] < table.loc[valid, estimate]).any()):
            raise ValueError(f"Invalid pointwise confidence interval for {estimate}")
    return prediction_table, contrast_table, checks


def dashboard_payload(cases: pd.DataFrame, predictions: pd.DataFrame,
                      contrasts: pd.DataFrame) -> dict:
    by_prediction = {(row["SCENARIO_ID"], row["DAY_TYPE"]): row
                     for row in predictions.to_dict("records")}
    by_contrast = {row["FROM_SCENARIO_ID"]: row
                   for row in contrasts.to_dict("records")}
    study_titles = {
        "TOUR_TIME_BEV": "Tour Time × BEV",
        "XMSTADT_BEV": "XMStadt × BEV",
        "PT_QUALITY_LARGE": "PT Quality × Large",
    }
    pt_labels = {"1": "Very poor", "2": "Poor", "3": "Good", "4": "Very good"}
    xm_labels = {"1": "5-minute city", "2": "10-minute city", "3": "15-minute city",
                 "4": "20-minute city", "5": "30-minute city",
                 "6": "60-minute city / other residential areas"}
    xm_ticks = {"1": "5-min", "2": "10-min", "3": "15-min", "4": "20-min",
                "5": "30-min", "6": "60-min / other"}
    payload = {}
    for (study, config), group in cases.groupby(["STUDY", "CONFIG_ID"], sort=False):
        first = group.iloc[0]
        vehicle = lambda slot: (
            f"{'ICE/HEV' if first[f'POWERTRAIN_MNL_{slot}'] == 'ICE' else first[f'POWERTRAIN_MNL_{slot}']} "
            f"{first[f'SEGMENT_{slot}'].title()}, {first[f'VEHICLE_AGE_{slot}']} years")
        person = (f"{'Female' if first['FEMALE'] == '1' else 'Male'} driver, "
                  f"age {first['DRIVER_AGE_GROUP']}, "
                  f"{'employed' if first['EMPLOYED'] == '1' else 'not employed'}")
        tour = (f"{first['PURPOSE_GROUP'].replace('_', ' ').title()} tour, "
                f"{'accompanied' if first['ACCOMPANIED'] == '1' else 'unaccompanied'}, "
                f"{first['N_TRIPS']} trips")
        spatial = f"RegioStaR4 {first['RegioStaR4']}"
        if study != "PT_QUALITY_LARGE":
            spatial += f"; PT quality {pt_labels[first['quali_opnv']]}"
        if study != "XMSTADT_BEV":
            spatial += f"; XMStadt {xm_labels[first['XMStadt']]}"
        fixed_time = ("" if study == "TOUR_TIME_BEV"
                      else f"; tour travel time {first['TOUR_ON_THE_WAY_TIME_MIN']} minutes")
        context = (f"{person}; {first['household_type'].title()} household of "
                   f"{first['hhgr_gr']}, economic status {first['oek_status']}; "
                   f"{tour}; {spatial}{fixed_time}.")
        indicator = TARGET_INDICATORS[first["TARGET_EVENT"]]
        target_slots = [slot for slot in (1, 2) if first[f"{indicator}_{slot}"] == "1"]
        if len(target_slots) != 1:
            raise ValueError(f"{study}/{config}: dashboard needs one focal target vehicle")
        target_slot = target_slots[0]
        competitor_slot = 3 - target_slot
        points, planned = [], []
        for scenario in group.to_dict("records"):
            identifier = scenario["SCENARIO_ID"]
            points.append(dict(
                id=identifier, raw=int(scenario["FOCAL_RAW_VALUE"]),
                label=scenario["FOCAL_LABEL"],
                tick=(xm_ticks[scenario["FOCAL_RAW_VALUE"]] if study == "XMSTADT_BEV"
                      else str(scenario["FOCAL_RAW_VALUE"]) if study == "TOUR_TIME_BEV"
                      else scenario["FOCAL_LABEL"]),
                common=scenario["SUPPORT_COMMON"],
                days={day: {
                    "p": by_prediction[(identifier, day)]["P_TARGET"],
                    "lower": by_prediction[(identifier, day)]["P_TARGET_CI95_LOWER"],
                    "upper": by_prediction[(identifier, day)]["P_TARGET_CI95_UPPER"],
                    "inference": by_prediction[(identifier, day)]["INFERENCE_STATUS"],
                    "support": scenario[f"SUPPORT_{day}"],
                    "households": by_prediction[(identifier, day)]["LOCAL_N_HOUSEHOLDS"],
                    "occasions": by_prediction[(identifier, day)]["LOCAL_N_OCCASIONS"],
                } for day in DAYS}))
            if identifier not in by_contrast:
                continue
            result = by_contrast[identifier]
            to_raw = int(result["TO_RAW_VALUE"])
            full_label = f"{scenario['FOCAL_LABEL']} → {result['TO_LABEL']}"
            short_label = (f"{scenario['FOCAL_RAW_VALUE']} → {to_raw} min"
                           if study == "TOUR_TIME_BEV" else
                           f"{xm_ticks[scenario['FOCAL_RAW_VALUE']]} → {xm_ticks[str(to_raw)]}"
                           if study == "XMSTADT_BEV" else full_label)
            planned.append(dict(
                from_id=identifier, to_id=result["TO_SCENARIO_ID"],
                label=full_label, short_label=short_label,
                support=result["CONTRAST_SUPPORT_STATUS"],
                days={day: {
                    "mer": result[f"{day}_MER_PP"],
                    "lower": result[f"{day}_CI95_LOWER_PP"],
                    "upper": result[f"{day}_CI95_UPPER_PP"],
                    "p_value": result[f"{day}_P_VALUE"],
                    "inference": result[f"{day}_INFERENCE_STATUS"],
                    "from_households": result[f"{day}_LOCAL_HOUSEHOLDS_FROM"],
                    "to_households": result[f"{day}_LOCAL_HOUSEHOLDS_TO"],
                    "from_occasions": result[f"{day}_LOCAL_OCCASIONS_FROM"],
                    "to_occasions": result[f"{day}_LOCAL_OCCASIONS_TO"],
                } for day in DAYS},
                diff=dict(
                    mer=result["DIFF_MER_WE_MINUS_WD_PP"],
                    lower=result["DIFF_CI95_LOWER_PP"],
                    upper=result["DIFF_CI95_UPPER_PP"],
                    p_value=result["DIFF_P_VALUE"],
                    inference=result["DIFF_INFERENCE_STATUS"])))
        payload[f"{study}__{config}"] = dict(
            title=f"{study_titles[study]} — {config}", study=study,
            probability_title=("Probability of choosing BEV" if first["TARGET_EVENT"] == "CHOOSE_BEV"
                               else "Probability of choosing a Large vehicle"),
            target_vehicle=f"Car {target_slot}: {vehicle(target_slot)}",
            competitor_vehicle=f"Car {competitor_slot}: {vehicle(competitor_slot)}",
            context=context, points=points, contrasts=planned)
    if len(payload) != cases.groupby(["STUDY", "CONFIG_ID"]).ngroups:
        raise ValueError("Dashboard groups do not match saved scenario combinations")
    return payload


def write_dashboard(payload: dict) -> None:
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    encoded = json.dumps(clean(payload), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c")
    options = []
    current_study = None
    for key, item in payload.items():
        study = item["study"]
        if study != current_study:
            if current_study is not None:
                options.append("</optgroup>")
            options.append(f'<optgroup label="{html.escape(item["title"].split(" — ")[0])}">')
            current_study = study
        options.append(f'<option value="{html.escape(key)}">{html.escape(item["title"])}</option>')
    options.append("</optgroup>")
    page = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scenario-based Vehicle Choice Analysis</title>
<style>
:root { color-scheme:light; --ink:#1d2c37; --muted:#586875; --line:#dce4e9; --blue:#286b9c; --orange:#d17931; }
* { box-sizing:border-box; }
body { margin:0; background:#fff; color:var(--ink); font-family:Arial,Helvetica,sans-serif; }
.page { max-width:1200px; margin:0 auto; padding:24px 32px 38px; }
.masthead { border-bottom:1px solid var(--line); padding-bottom:16px; }
h1 { margin:0; font-size:clamp(28px,2.4vw,36px); letter-spacing:-.025em; }
.subtitle { margin:6px 0 0; color:var(--muted); font-size:16px; }
.controls { padding:17px 0 16px; border-bottom:1px solid var(--line); }
select { display:block; width:min(100%,710px); min-height:44px; padding:9px 36px 9px 13px;
  border:1px solid #b9c7d0; border-radius:6px; background:#fff; color:var(--ink);
  font:600 15px Arial,Helvetica,sans-serif; }
select:focus-visible { outline:3px solid #88b9d8; outline-offset:2px; }
.context { padding:18px 0 4px; }
h2 { margin:0; font-size:clamp(23px,2.1vw,30px); letter-spacing:-.02em; }
.vehicle-pair { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin-top:13px; }
.vehicle-card { padding:11px 14px; border:1px solid var(--line); border-radius:6px; font-size:14px; }
.vehicle-card.target { border-left:4px solid var(--blue); }
.vehicle-card.competitor { border-left:4px solid #aebcc6; }
.vehicle-card strong { display:block; margin-bottom:4px; font-size:12px; color:var(--muted); }
.support-warning { margin:11px 0 0; color:#5f526e; font-size:13px; }
[hidden] { display:none !important; }
.profile { margin-top:11px; color:var(--muted); font-size:13px; }
.profile summary,.comparison summary { cursor:pointer; font-weight:700; color:#365b72; }
.profile p { margin:8px 0 0; line-height:1.45; }
.panel { margin-top:19px; border-top:1px solid var(--line); padding-top:15px; }
h3 { margin:0 0 4px; font-size:19px; }
.panel p { margin:4px 0 0; font-size:13px; color:var(--muted); line-height:1.4; }
.chart { width:100%; }
#probability-chart { height:390px; }
#mer-chart { height:420px; }
.comparison { margin-top:19px; border-top:1px solid var(--line); padding-top:15px; }
.comparison p { margin:10px 0; color:var(--muted); font-size:13px; line-height:1.45; }
.table-wrap { overflow-x:auto; }
table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th,td { padding:9px 10px; text-align:left; border-bottom:1px solid var(--line); }
th { color:#435662; background:#f7f9fa; font-weight:700; }
td:nth-child(n+2) { white-space:nowrap; }
.note { margin:18px 0 0; padding:12px 15px; border-left:3px solid #aebcc6;
  background:#f7f9fa; color:#42535f; font-size:12px; line-height:1.5; }
@media (max-width:700px) { .page { padding:18px 16px 26px; }
  .vehicle-pair { grid-template-columns:1fr; gap:8px; } #probability-chart { height:410px; } }
</style></head><body><main class="page">
<header class="masthead"><h1>Scenario-based Vehicle Choice Analysis</h1>
<p class="subtitle">V1 representative scenarios | Weekday and Weekend / Holiday</p></header>
<section class="controls"><select id="selection" aria-label="Study and vehicle configuration">__OPTIONS__</select></section>
<section class="context" aria-live="polite"><h2 id="selection-title"></h2>
<div class="vehicle-pair"><div class="vehicle-card target"><strong>Target vehicle</strong><span id="target-vehicle"></span></div>
<div class="vehicle-card competitor"><strong>Competitor</strong><span id="competitor-vehicle"></span></div></div>
<p id="support-warning" class="support-warning" hidden>Some scenarios have limited local data support. Interpret these predictions as exploratory.</p>
<details class="profile"><summary>Fixed scenario profile</summary><p id="profile"></p></details></section>
<section class="panel"><h3 id="probability-title"></h3>
<p id="category-guide"></p><div id="probability-chart" class="chart" role="img"
aria-label="Weekday and weekend target-event probabilities with pointwise confidence intervals"></div></section>
<section class="panel"><h3>Probability change (MER)</h3><p id="mer-subtitle"></p>
<div id="mer-chart" class="chart" role="img"
aria-label="Horizontal Weekday and Weekend MER estimates with pointwise confidence intervals"></div></section>
<details class="comparison"><summary>Statistical comparison between day types</summary>
<p id="comparison-summary"></p>
<p>These tests compare the models' probability responses under identical evaluation conditions.
Intervals and tests are pointwise and are not adjusted for multiple comparisons;
a nonsignificant difference does not establish equal effects.</p>
<div class="table-wrap"><table><thead><tr><th>Contrast</th><th>Weekend − Weekday MER (pp)</th>
<th>95% CI (pp)</th><th>p-value</th></tr></thead><tbody id="comparison-rows"></tbody></table></div></details>
<p class="note">Both fitted models use identical evaluation scenarios. These are conditional model predictions,
not causal or population-average effects. Support labels describe local vehicle-configuration/time or joint-spatial
observations, not full-profile common support; sparse and unsupported cases are exploratory. Confidence intervals are
pointwise household-clustered delta-method intervals, conditional on the fitted models and fixed scenarios.
The dashed 50% line indicates equal predicted choice probability between the target and competitor in these two-vehicle
scenarios; it is not a significance threshold or deterministic choice. Probability intervals can extend beyond 0–100%;
the plot clips them to that axis and their original limits remain in the CSV. These intervals do not account for model misspecification, extrapolation uncertainty, or
multiple comparisons.</p>
</main><script>__PLOTLY_JS__</script><script>
const items = __DATA__;
const days = ["WEEKDAY","WEEKEND"];
const colors = {WEEKDAY:"#286b9c",WEEKEND:"#d17931"};
const dayLabels = {WEEKDAY:"Weekday",WEEKEND:"Weekend / Holiday"};
const supportLabels = {SUPPORTED:"Local support available",SPARSE_SUPPORT:"Sparse local support",
  NO_OBSERVED_SUPPORT:"No observed local support"};
const plotConfig = {responsive:true,displaylogo:false,displayModeBar:"hover",
  modeBarButtons:[["toImage"]],toImageButtonOptions:{format:"png",scale:3}};
function amount(n) {
  const value = Math.abs(n);
  if (value === 0) return "0.00";
  if (value < .001) return value.toExponential(2);
  return value.toFixed(value < .01 ? 4 : value < .1 ? 3 : 2);
}
const signed = n => (n >= 0 ? "+" : "−") + amount(n);
const pct = n => (100*n).toFixed(100*n < 1 ? 2 : 1) + "%";
const ci = (lo,hi,scale,unit) => lo === null || hi === null ? "Inference unavailable" :
  "95% CI [" + signed(scale*lo) + ", " + signed(scale*hi) + "] " + unit;
const pText = p => p === null ? "p unavailable" : p < .001 ? "p < 0.001" : "p = " + p.toFixed(4);
function whiskers(rows, value, lower, upper, scale, color) {
  if (!rows.every(row => row[lower] !== null && row[upper] !== null)) return undefined;
  return {type:"data",symmetric:false,visible:true,thickness:1.25,width:3,color:color,
    array:rows.map(row => scale*(row[upper]-row[value])),
    arrayminus:rows.map(row => scale*(row[value]-row[lower]))};
}
function renderComparison(item) {
  const available = item.contrasts.filter(row =>
    row.diff.inference === "AVAILABLE" && row.diff.p_value !== null);
  const missing = item.contrasts.length - available.length;
  let summary;
  if (!available.length) summary = "Cross-model inference is unavailable for these contrasts.";
  else if (available.some(row => row.diff.p_value < .05))
    summary = "Some contrasts show statistically significant differences between day-type MERs at the 5% pointwise level.";
  else summary = "No contrast shows a statistically significant difference between day-type MERs at the 5% pointwise level.";
  if (missing && available.length)
    summary += " Inference is unavailable for " + missing + " contrast" + (missing === 1 ? "." : "s.");
  document.getElementById("comparison-summary").textContent = summary;
  const body = document.getElementById("comparison-rows");
  body.textContent = "";
  for (const row of item.contrasts) {
    const diff = row.diff;
    const interval = diff.lower === null || diff.upper === null ? "Unavailable"
      : "[" + signed(diff.lower) + ", " + signed(diff.upper) + "]";
    const cells = [row.short_label, signed(diff.mer), interval,
      diff.p_value === null ? "Unavailable" : pText(diff.p_value)];
    const tr = document.createElement("tr");
    for (const value of cells) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.appendChild(td);
    }
    tr.firstChild.title = row.label;
    body.appendChild(tr);
  }
}
function render() {
  const item = items[document.getElementById("selection").value];
  if (!item) return;
  document.getElementById("selection-title").textContent = item.title;
  document.getElementById("target-vehicle").textContent = item.target_vehicle;
  document.getElementById("competitor-vehicle").textContent = item.competitor_vehicle;
  document.getElementById("profile").textContent = item.context;
  document.getElementById("probability-title").textContent = item.probability_title;
  document.getElementById("support-warning").hidden = !(
    item.points.some(point => point.common !== "SUPPORTED") ||
    item.contrasts.some(row => row.support !== "SUPPORTED"));
  document.getElementById("category-guide").textContent = item.study === "TOUR_TIME_BEV"
    ? "Tour travel time in original minutes."
    : "Ordinal categories are discrete; connecting lines guide the eye only.";
  document.getElementById("mer-subtitle").textContent = item.study === "TOUR_TIME_BEV"
    ? "Predicted probability change for each 10-minute increase, holding other scenario attributes fixed."
    : item.study === "XMSTADT_BEV"
    ? "Predicted probability change between adjacent XMStadt categories, holding other attributes fixed."
    : "Predicted probability change between adjacent PT quality categories, holding other attributes fixed.";
  const x = item.points.map(point => item.study === "TOUR_TIME_BEV" ? point.raw : point.label);
  const ticks = item.points.map(point => point.tick);
  const probabilityTraces = [];
  for (const day of days) {
    const rows = item.points.map(point => point.days[day]);
    const hasCI = rows.every(row => row.lower !== null && row.upper !== null);
    if (item.study === "TOUR_TIME_BEV" && hasCI) {
      probabilityTraces.push({type:"scatter",mode:"lines",x:x,
        y:rows.map(row => 100*row.lower),line:{width:0},showlegend:false,hoverinfo:"skip"});
      probabilityTraces.push({type:"scatter",mode:"lines",x:x,
        y:rows.map(row => 100*row.upper),line:{width:0},fill:"tonexty",
        fillcolor:day === "WEEKDAY" ? "rgba(40,107,156,0.12)" : "rgba(209,121,49,0.12)",
        showlegend:false,hoverinfo:"skip"});
    }
    const trace = {type:"scatter",mode:"lines+markers",name:dayLabels[day],x:x,
      y:rows.map(row => 100*row.p),line:{color:colors[day],width:2.2},
      marker:{color:colors[day],size:9},
      text:rows.map((row,i) => "<b>" + dayLabels[day] + "</b><br>" + item.points[i].label +
        "<br>Probability: " + pct(row.p) + "<br>" +
        ci(row.lower,row.upper,100,"%") + "<br>" + supportLabels[row.support] +
        " (" + row.households + " households; " + row.occasions + " occasions)"),
      hovertemplate:"%{text}<extra></extra>"};
    if (item.study !== "TOUR_TIME_BEV")
      trace.error_y = whiskers(rows,"p","lower","upper",100,colors[day]);
    probabilityTraces.push(trace);
  }
  const probabilityLayout = {
    autosize:true,paper_bgcolor:"white",plot_bgcolor:"white",
    margin:{l:78,r:32,t:58,b:92},
    font:{family:"Arial, Helvetica, sans-serif",color:"#243541",size:13},
    xaxis:{title:{text:item.study === "TOUR_TIME_BEV" ? "Tour travel time (minutes)"
      : item.study === "XMSTADT_BEV" ? "XMStadt category" : "PT quality category",standoff:16},
      type:item.study === "TOUR_TIME_BEV" ? "linear" : "category",
      tickmode:"array",tickvals:x,ticktext:ticks,tickangle:0,
      tickfont:{size:12},ticks:"outside",ticklen:5,showline:true,linecolor:"#8494a0",
      showgrid:false,automargin:true},
    yaxis:{title:{text:"Target-event probability (%)",standoff:10},range:[0,100],
      tick0:0,dtick:25,ticksuffix:"%",showgrid:true,gridcolor:"#e7ecef",zeroline:false},
    shapes:[{type:"line",xref:"paper",x0:0,x1:1,yref:"y",y0:50,y1:50,
      line:{color:"#8c9aa4",width:1,dash:"dash"},layer:"below"}],
    annotations:[{xref:"paper",x:0.99,xanchor:"right",yref:"y",y:50,yshift:9,
      text:"Equal choice probability",showarrow:false,
      font:{size:11,color:"#687986"},bgcolor:"rgba(255,255,255,0.82)"}],
    legend:{orientation:"h",x:0,y:1.16},
    hoverlabel:{bgcolor:"white",font:{size:13},align:"left"}
  };
  if (item.study !== "TOUR_TIME_BEV") {
    probabilityLayout.xaxis.categoryorder = "array";
    probabilityLayout.xaxis.categoryarray = x;
  }
  Plotly.react("probability-chart",probabilityTraces,probabilityLayout,plotConfig);
  const labels = item.contrasts.map(row => row.short_label);
  const positions = item.contrasts.map((_row,i) => i);
  const merTraces = days.map(day => {
    const rows = item.contrasts.map(row => row.days[day]);
    return {type:"scatter",mode:"markers",name:dayLabels[day],
      x:rows.map(row => row.mer),y:positions.map(i => i + (day === "WEEKDAY" ? -.15 : .15)),
      marker:{color:colors[day],size:10},
      error_x:whiskers(rows,"mer","lower","upper",1,colors[day]),
      text:rows.map((row,i) => "<b>" + dayLabels[day] + "</b><br>" +
        item.contrasts[i].label + "<br>MER: " + signed(row.mer) + " pp<br>" +
        ci(row.lower,row.upper,1,"pp") + "<br>" + pText(row.p_value) +
        "<br>" + supportLabels[item.contrasts[i].support] +
        "<br>Endpoint households: " + row.from_households + " → " + row.to_households +
        "<br>Endpoint occasions: " + row.from_occasions + " → " + row.to_occasions),
      hovertemplate:"%{text}<extra></extra>"};
  });
  const limits = [0];
  for (const row of item.contrasts) for (const day of days) {
    const result = row.days[day];
    limits.push(result.mer,result.lower,result.upper);
  }
  const finite = limits.filter(Number.isFinite);
  const low = Math.min(...finite), high = Math.max(...finite);
  const padding = Math.max(.25,(high-low)*.08);
  const merLayout = {
    autosize:true,paper_bgcolor:"white",plot_bgcolor:"white",
    margin:{l:220,r:36,t:55,b:68},
    font:{family:"Arial, Helvetica, sans-serif",color:"#243541",size:13},
    xaxis:{title:{text:"Probability change (pp)",standoff:12},
      range:[low-padding,high+padding],showgrid:true,gridcolor:"#edf1f3",
      zeroline:true,zerolinecolor:"#263b49",zerolinewidth:1.7,ticks:"outside"},
    yaxis:{tickmode:"array",tickvals:positions,ticktext:labels,
      range:[labels.length-.65,-.65],showgrid:false,zeroline:false,
      tickfont:{size:12},automargin:true},
    legend:{orientation:"h",x:0,y:1.17},
    hoverlabel:{bgcolor:"white",font:{size:13},align:"left"}
  };
  document.getElementById("mer-chart").style.height =
    Math.max(340,100 + 55*labels.length) + "px";
  Plotly.react("mer-chart",merTraces,merLayout,plotConfig);
  renderComparison(item);
}
document.getElementById("selection").addEventListener("change",render);
render();
</script></body></html>'''
    page = (page.replace("__OPTIONS__", "\n".join(options))
            .replace("__DATA__", encoded)
            .replace("__PLOTLY_JS__", get_plotlyjs()))
    (POST_DIR / "mer_v1_comparison.html").write_text(page, encoding="utf-8")


def main() -> None:
    cases, support, constants, terms, coefficients, summaries, ids, overlap = load_inputs()
    models = {day: load_model(day, terms, coefficients, summaries, ids) for day in DAYS}
    if models["WEEKDAY"]["names"] != models["WEEKEND"]["names"]:
        raise ValueError("Weekday and Weekend V1 parameter names differ")
    predictions, contrasts, checks = calculate(cases, support, models, overlap)
    payload = dashboard_payload(cases, predictions, contrasts)
    POST_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(POST_DIR / "mer_predictions.csv", index=False,
                       na_rep="", float_format="%.17g")
    contrasts.to_csv(POST_DIR / "mer_contrasts.csv", index=False,
                     na_rep="", float_format="%.17g")
    write_dashboard(payload)
    for day, model in models.items():
        permutation, gradient = checks[day]
        print(f"{day} V1: N={model['n_design']}; weighted LL error={model['ll_error']:.3g}; "
              f"design error={model['reconstruction_error']:.3g}; "
              f"covariance={model['covariance_status']}; "
              f"slot-swap error={permutation:.3g}; gradient error={gradient:.3g}")
    print(f"Household overlap: {overlap}; scenarios: {len(cases)}; "
          f"predictions: {len(predictions)}; contrasts: {len(contrasts)}")
    print("Saved mer_predictions.csv, mer_contrasts.csv, and mer_v1_comparison.html to", POST_DIR)


if __name__ == "__main__":
    main()
