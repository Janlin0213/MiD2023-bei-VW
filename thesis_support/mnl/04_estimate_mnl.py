"""Estimate the four fixed weighted MNL designs with household-clustered HC0 inference."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from biogeme.biogeme import BIOGEME
from biogeme.database import Database
from biogeme.expressions import Beta, Variable
from biogeme.models import loglogit
from biogeme.parameters import Parameters


MODELS = ["weekday_v1", "weekday_v2", "weekend_v1", "weekend_v2"]
ROOT = Path(__file__).resolve().parents[1] / "output" / "mnl"
INPUT_DIR = ROOT / "design" / "log_time"
OUTPUT_DIR = ROOT / "estimation" / "log_time"
SUMMARY_COLUMNS = [
    "MODEL", "DAY_TYPE", "STATUS", "ERROR_MESSAGE", "N_OCCASIONS", "N_HOUSEHOLDS",
    "N_TWO_ALTERNATIVES", "N_THREE_ALTERNATIVES", "SUM_W_GEW", "N_PARAMETERS",
    "CONVERGED", "CLUSTER_SE_VALID", "FINAL_GRADIENT_NORM", "WEIGHTED_LL_INITIAL", "WEIGHTED_LL_FINAL",
    "WEIGHTED_LL_NULL", "MCFADDEN_R2", "AIC_WEIGHTED", "BIC_WEIGHTED",
    "BIOGEME_VERSION", "TIME_FORM", "HESSIAN_SOURCE",
]
COEFFICIENT_COLUMNS = [
    "MODEL", "DAY_TYPE", "TERM", "TERM_TYPE", "CONTEXT", "VEHICLE",
    "COEFFICIENT", "CLUSTER_SE_HC0", "Z_CLUSTER", "P_CLUSTER", "CI95_LOWER",
    "CI95_UPPER",
]


def load_model(name: str, dictionary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model = name.rsplit("_", 1)[1].upper()
    terms = dictionary.loc[dictionary["MODEL"].eq(model)].copy()
    expected = 114 if model == "V1" else 76
    if len(terms) != expected or terms["TERM"].duplicated().any():
        raise ValueError(f"{name}: expected {expected} unique generic terms")
    frame = pd.read_csv(INPUT_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
    names = terms["TERM"].tolist()
    d21 = [f"D21__{term}" for term in names]
    d31 = [f"D31__{term}" for term in names]
    required = {"CHOICE_ID", "H_ID", "DAY_TYPE", "CHOICE", "W_GEW",
                "AV_1", "AV_2", "AV_3", *d21, *d31}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    if frame["CHOICE_ID"].eq("").any() or not frame["CHOICE_ID"].is_unique:
        raise ValueError(f"{name}: CHOICE_ID is missing or duplicated")
    if not frame["H_ID"].str.fullmatch(r"[1-9][0-9]*").all():
        raise ValueError(f"{name}: H_ID is invalid")
    expected_day = "0" if name.startswith("weekday_") else "1"
    if not frame["DAY_TYPE"].eq(expected_day).all():
        raise ValueError(f"{name}: DAY_TYPE does not match the model")
    if (not frame["AV_1"].eq("1").all() or not frame["AV_2"].eq("1").all()
            or not frame["AV_3"].isin(["0", "1"]).all()
            or not frame["CHOICE"].isin(["1", "2", "3"]).all()):
        raise ValueError(f"{name}: invalid availability or choice codes")
    if (frame["CHOICE"].eq("3") & frame["AV_3"].eq("0")).any():
        raise ValueError(f"{name}: unavailable Car 3 was chosen")

    numeric = frame[["CHOICE", "AV_1", "AV_2", "AV_3", "W_GEW", *d21, *d31]]
    numeric = numeric.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all() or not numeric["W_GEW"].gt(0).all():
        raise ValueError(f"{name}: nonfinite design value or invalid weight")
    if not numeric.loc[numeric["AV_3"].eq(0), d31].eq(0).all().all():
        raise ValueError(f"{name}: unavailable Car 3 has nonzero D31 contrasts")
    return frame, terms, numeric


def fitted_quantities(numeric: pd.DataFrame, names: list[str], beta: np.ndarray):
    d21 = numeric[[f"D21__{term}" for term in names]].to_numpy(dtype=float)
    d31 = numeric[[f"D31__{term}" for term in names]].to_numpy(dtype=float)
    available_3 = numeric["AV_3"].to_numpy(dtype=int) == 1
    weights = numeric["W_GEW"].to_numpy(dtype=float)
    choice = numeric["CHOICE"].to_numpy(dtype=int)
    u2, u3 = d21 @ beta, d31 @ beta
    u3 = np.where(available_3, u3, -np.inf)
    maximum = np.maximum(0, np.maximum(u2, u3))
    e1, e2, e3 = np.exp(-maximum), np.exp(u2 - maximum), np.exp(u3 - maximum)
    denominator = e1 + e2 + e3
    p2, p3 = e2 / denominator, e3 / denominator
    log_denominator = maximum + np.log(denominator)
    chosen_utility = np.where(choice == 2, u2, np.where(choice == 3, u3, 0))
    weighted_ll = float(np.sum(weights * (chosen_utility - log_denominator)))
    return d21, d31, weights, choice, p2, p3, weighted_ll


def clustered_covariance(frame: pd.DataFrame, numeric: pd.DataFrame,
                         names: list[str], beta: np.ndarray, raw) -> tuple[np.ndarray, str, float]:
    d21, d31, weights, choice, p2, p3, weighted_ll = fitted_quantities(numeric, names, beta)
    expected_design = p2[:, None] * d21 + p3[:, None] * d31
    chosen_design = np.where((choice == 2)[:, None], d21,
                             np.where((choice == 3)[:, None], d31, 0))
    scores = weights[:, None] * (chosen_design - expected_design)
    household_codes, households = pd.factorize(frame["H_ID"], sort=False)
    cluster_scores = np.zeros((len(households), len(names)))
    np.add.at(cluster_scores, household_codes, scores)
    meat = cluster_scores.T @ cluster_scores

    # Exact analytic weighted MNL Hessian, used only if Biogeme's is unusable.
    analytic_h = (d21.T @ ((weights * p2)[:, None] * d21)
                  + d31.T @ ((weights * p3)[:, None] * d31)
                  - expected_design.T @ (weights[:, None] * expected_design))
    raw_names = list(raw.beta_names)
    order = [raw_names.index(term) for term in names]
    source = "BIOGEME"
    try:
        h = -np.asarray(raw.hessian, dtype=float)[np.ix_(order, order)]
        if (h.shape != (len(names), len(names)) or not np.isfinite(h).all()
                or not np.allclose(h, h.T, rtol=1e-8, atol=1e-7)):
            raise ValueError("Biogeme Hessian has invalid shape, values, or symmetry")
        h = (h + h.T) / 2
        np.linalg.cholesky(h)
        if not np.allclose(h, analytic_h, rtol=1e-4, atol=1e-4):
            raise ValueError("Biogeme and analytic weighted Hessians disagree")
    except (TypeError, ValueError, IndexError, np.linalg.LinAlgError) as error:
        source = f"ANALYTIC_FALLBACK: {error}"
        h = (analytic_h + analytic_h.T) / 2
        if not np.isfinite(h).all():
            raise ValueError("Analytic weighted Hessian is nonfinite") from error
        np.linalg.cholesky(h)

    left = np.linalg.solve(h, meat)
    covariance = np.linalg.solve(h, left.T).T
    covariance = (covariance + covariance.T) / 2
    if (not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=1e-8, atol=1e-8)
            or not (np.diag(covariance) > 0).all()):
        raise ValueError("Household-clustered HC0 covariance is invalid")
    return covariance, source, weighted_ll


def save_progress(summaries: list[dict], coefficients: list[pd.DataFrame]) -> None:
    pd.DataFrame(summaries, columns=SUMMARY_COLUMNS).to_csv(
        OUTPUT_DIR / "model_summary.csv", index=False)
    combined = (pd.concat(coefficients, ignore_index=True) if coefficients
                else pd.DataFrame(columns=COEFFICIENT_COLUMNS))
    combined[COEFFICIENT_COLUMNS].to_csv(OUTPUT_DIR / "coefficients.csv", index=False)


def main() -> None:
    if not MODELS or len(MODELS) != len(set(MODELS)) or not set(MODELS) <= {
        "weekday_v1", "weekday_v2", "weekend_v1", "weekend_v2"
    }:
        raise ValueError("MODELS must be a nonempty list of the four predefined names")
    biogeme_version = version("biogeme")
    if biogeme_version != "3.3.3":
        raise RuntimeError(f"Biogeme 3.3.3 is required; found {biogeme_version}")
    dictionary = pd.read_csv(INPUT_DIR / "design_terms.csv", dtype=str, keep_default_na=False)
    if not {"MODEL", "TERM", "TERM_TYPE", "CONTEXT", "VEHICLE"} <= set(dictionary):
        raise ValueError("design_terms.csv is missing required dictionary fields")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name in MODELS:
        day, model = name.rsplit("_", 1)
        summaries.append(dict.fromkeys(SUMMARY_COLUMNS, "") | {
            "MODEL": model.upper(), "DAY_TYPE": day.upper(), "STATUS": "INTERRUPTED",
            "ERROR_MESSAGE": "Run stopped before model completion",
            "CONVERGED": False, "CLUSTER_SE_VALID": False,
            "BIOGEME_VERSION": biogeme_version, "TIME_FORM": "LOG",
        })
        (OUTPUT_DIR / f"clustered_vcov_{name}.csv").unlink(missing_ok=True)
    coefficients = []
    save_progress(summaries, coefficients)

    # A shared manifest is written once; a selected single model is also supported.
    try:
        manifest_parts = []
        for day in ("weekday", "weekend"):
            selected = [name for name in MODELS if name.startswith(day + "_")]
            if not selected:
                continue
            metadata = [pd.read_csv(INPUT_DIR / f"{name}.csv",
                                    usecols=["CHOICE_ID", "H_ID", "DAY_TYPE"],
                                    dtype=str, keep_default_na=False) for name in selected]
            if len(metadata) == 2 and not metadata[0].equals(metadata[1]):
                raise ValueError(f"{day}: V1 and V2 sample identifiers differ")
            manifest_parts.append(metadata[0])
        manifest = pd.concat(manifest_parts, ignore_index=True)
        if manifest["CHOICE_ID"].eq("").any() or not manifest["CHOICE_ID"].is_unique:
            raise ValueError("Estimation sample manifest has missing or duplicate CHOICE_ID")
        manifest.to_csv(OUTPUT_DIR / "estimation_sample_ids.csv", index=False)
    except Exception as error:
        for row in summaries:
            row["STATUS"] = "FAILED"
            row["ERROR_MESSAGE"] = f"Sample manifest validation: {type(error).__name__}: {error}"
        save_progress(summaries, coefficients)
        print(f"Sample manifest validation failed: {error}")
        return

    for index, name in enumerate(MODELS):
        row = summaries[index]
        try:
            print(f"Estimating {name}", flush=True)
            frame, terms, numeric = load_model(name, dictionary)
            names = terms["TERM"].tolist()
            weights = numeric["W_GEW"].to_numpy(dtype=float)
            alternatives = numeric[["AV_1", "AV_2", "AV_3"]].sum(axis=1).to_numpy(dtype=float)
            null_ll = -float(np.sum(weights * np.log(alternatives)))
            row.update({
                "N_OCCASIONS": len(frame), "N_HOUSEHOLDS": frame["H_ID"].nunique(),
                "N_TWO_ALTERNATIVES": int(numeric["AV_3"].eq(0).sum()),
                "N_THREE_ALTERNATIVES": int(numeric["AV_3"].eq(1).sum()),
                "SUM_W_GEW": float(weights.sum()), "N_PARAMETERS": len(names),
                "WEIGHTED_LL_NULL": null_ll,
            })
            database = Database(name, numeric)
            betas = {term: Beta(term, 0, None, None, 0) for term in names}
            utilities = {
                1: 0,
                2: sum(betas[term] * Variable(f"D21__{term}") for term in names),
                3: sum(betas[term] * Variable(f"D31__{term}") for term in names),
            }
            availability = {i: Variable(f"AV_{i}") for i in (1, 2, 3)}
            formulas = {
                "log_like": loglogit(utilities, availability, Variable("CHOICE")),
                "weight": Variable("W_GEW"),
            }
            biogeme = BIOGEME(database, formulas, parameters=Parameters(),
                              generate_html=False,
                              generate_yaml=False, generate_netcdf=False,
                              save_iterations=False)
            biogeme.model_name = f"rq2_rq3_{name}"
            results = biogeme.estimate(starting_values={term: 0.0 for term in names})
            raw = results.raw_estimation_results
            if raw.number_of_observations != len(frame) or raw.number_of_excluded_data != 0:
                raise ValueError(f"{name}: Biogeme changed the observation count")
            if set(raw.beta_names) != set(names) or len(raw.beta_names) != len(names):
                raise ValueError(f"{name}: Biogeme parameter names do not match dictionary")
            estimates = results.get_beta_values()
            beta = np.array([estimates[term] for term in names], dtype=float)
            final_ll = float(raw.final_log_likelihood)
            if not np.isfinite(beta).all() or not np.isfinite(final_ll):
                raise ValueError(f"{name}: estimates or final likelihood are nonfinite")
            row["WEIGHTED_LL_FINAL"] = final_ll
            row["WEIGHTED_LL_INITIAL"] = raw.initial_log_likelihood
            row["CONVERGED"] = bool(results.algorithm_has_converged)
            try:
                row["FINAL_GRADIENT_NORM"] = float(results.gradient_norm)
            except (AttributeError, ValueError):
                pass
            if not results.algorithm_has_converged:
                row["STATUS"] = "NON_CONVERGED"
                row["ERROR_MESSAGE"] = "Biogeme did not report convergence; inference withheld"
                continue

            covariance, hessian_source, checked_ll = clustered_covariance(
                frame, numeric, names, beta, raw)
            if not np.isclose(checked_ll, final_ll, rtol=1e-8, atol=1e-4):
                raise ValueError(f"{name}: independent weighted LL disagrees with Biogeme")
            standard_errors = np.sqrt(np.diag(covariance))
            z_values = beta / standard_errors
            coefficient_table = terms[["MODEL", "TERM", "TERM_TYPE", "CONTEXT", "VEHICLE"]].copy()
            coefficient_table.insert(1, "DAY_TYPE", row["DAY_TYPE"])
            coefficient_table["COEFFICIENT"] = beta
            coefficient_table["CLUSTER_SE_HC0"] = standard_errors
            coefficient_table["Z_CLUSTER"] = z_values
            coefficient_table["P_CLUSTER"] = 2 * norm.sf(np.abs(z_values))
            coefficient_table["CI95_LOWER"] = beta - 1.96 * standard_errors
            coefficient_table["CI95_UPPER"] = beta + 1.96 * standard_errors
            if not np.allclose(coefficient_table["CLUSTER_SE_HC0"],
                               np.sqrt(np.diag(covariance))):
                raise AssertionError("Saved clustered SE would disagree with covariance diagonal")
            covariance_table = pd.DataFrame(covariance, index=names, columns=names)
            covariance_table.to_csv(OUTPUT_DIR / f"clustered_vcov_{name}.csv")
            coefficients.append(coefficient_table)
            row.update({
                "STATUS": "SUCCESS", "ERROR_MESSAGE": "", "CLUSTER_SE_VALID": True,
                "HESSIAN_SOURCE": hessian_source,
                "MCFADDEN_R2": 1 - final_ll / null_ll,
                "AIC_WEIGHTED": 2 * len(names) - 2 * final_ll,
                "BIC_WEIGHTED": np.log(len(frame)) * len(names) - 2 * final_ll,
            })
        except KeyboardInterrupt:
            row["STATUS"] = "INTERRUPTED"
            row["ERROR_MESSAGE"] = "Keyboard interruption during estimation"
            break
        except Exception as error:
            row["STATUS"] = "FAILED"
            row["ERROR_MESSAGE"] = f"{type(error).__name__}: {error}"
        finally:
            save_progress(summaries, coefficients)
            print(f"{name}: {row['STATUS']} {row['ERROR_MESSAGE']}", flush=True)
    print(f"Saved estimation results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
