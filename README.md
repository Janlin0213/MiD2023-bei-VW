# MiD 2023 — Vehicle Allocation in Multi-Car Households

Research pipeline for analysing household car ownership, daily mobility and within-household vehicle choice using the German national travel survey *Mobilität in Deutschland 2023* (MiD 2023).

The workflow reconstructs home-based tours and observed driver–vehicle relationships, estimates weighted multinomial logit (MNL) models by day type, and interprets vehicle-choice probabilities through average marginal effects (AME) and marginal effects at representative values (MER).

[Repository structure](#repository-structure) · [Setup](#setup) · [Run the analysis](#run-the-analysis) · [Methodology](thesis_support/README.md)

## Repository structure

```text
.
├── data_raw/
│   └── .gitkeep
├── thesis_support/
│   ├── 01_build_registries.py
│   ├── 02_build_tours.py
│   ├── 03_build_driver_vehicle_mapping.py
│   ├── 04_build_common_features.py
│   ├── 05_build_model_candidates.py
│   ├── 06_eda_rq1.py
│   ├── 07_eda_rq2.py
│   ├── mnl/
│   │   ├── 01_build_encoded_master.py
│   │   ├── 02_prepare_mnl_design.py
│   │   ├── 03_diagnose_mnl_design.py
│   │   ├── 04_estimate_mnl.py
│   │   └── post_estimation/
│   │       ├── 01_prepare_ame_plan.py
│   │       ├── 02_audit_ame_support.py
│   │       ├── 03_compute_weighted_ame.py
│   │       ├── 04_visualize_ame.py
│   │       ├── 05_prepare_representative_cases.py
│   │       └── 06_compute_visualize_mer.py
│   ├── .gitignore
│   └── README.md
├── .gitignore
├── requirements.txt
└── README.md
```

The tree shows the intended tracked files. Raw data, the auxiliary GeoPackage and all generated results are supplied or produced locally and are excluded from Git. No legacy pipeline code or processed datasets are required.

## Analytical workflow

```mermaid
flowchart TD
    Raw["MiD 2023 raw CSVs"] --> R["01 · Registries"]
    Raw --> F["04 · Common features"]
    R --> T["02 · Home-based tours"]
    R --> M["03 · Driver–vehicle mapping"]
    T --> M
    R --> C["05 · Choice candidates"]
    T --> C
    M --> C
    F --> C
    R --> E1["06 · RQ1: Ownership and mobility"]
    F --> E1
    Raw --> E1
    G["Spatial boundary input"] --> E1
    R --> E2["07 · RQ2: Driver–vehicle mapping"]
    M --> E2
    C --> Enc["MNL 01 · Encoded master"]
    F --> Enc
    T --> Enc
    Enc --> D["MNL 02 · Model designs"]
    D --> QA["MNL 03 · Diagnostics"]
    D --> Fit["MNL 04 · Estimation"]
    QA -. Review .-> Fit
    Enc --> A1["Post 01–04 · AME"]
    D --> A1
    Fit --> A1
    Enc --> A2["Post 05–06 · Representative cases and MER"]
    D --> A2
    Fit --> A2
```

Descriptive analyses, AME and MER are separate branches with shared upstream inputs. Diagnostics should be reviewed before estimation, but the estimation script does not read diagnostic outputs.

## Setup

### Data inputs

Obtain the authorised MiD 2023 data separately and place the following original CSV files in `data_raw/`. Do not commit survey microdata or respondent-level outputs.

| Required file | Unit |
| --- | --- |
| `data_raw/MiD2023_Haushalte.csv` | Household |
| `data_raw/MiD2023_Personen.csv` | Person |
| `data_raw/MiD2023_Wege.csv` | Trip |
| `data_raw/MiD2023_Autos.csv` | Vehicle |

RQ1 additionally requires the locally supplied `thesis_support/DE_VG5000.gpkg`. It is the [BKG *Verwaltungsgebiete 1:5 000 000, Stand 31.12. (VG5000 31.12.)*](https://gdz.bkg.bund.de/index.php/default/digitale-geodaten/verwaltungsgebiete/verwaltungsgebiete-1-5-000-000-stand-31-12-vg5000-12-31.html) dataset, downloaded by the researcher from the official page as the UTM32s GeoPackage ZIP. Its reference date is 31 December 2025, the official update date is 13 May 2026, and the reference scale is 1:5,000,000. The local `vg5000_lan` layer has description `2025-12-31` and supplies `SN_L`, `GF` and geometry for the 16 German federal states used. The dataset is licensed under [Datenlizenz Deutschland – Namensnennung – Version 2.0 (dl-de/by-2-0)](https://www.govdata.de/dl-de/by-2-0); see the [official source-attribution information](https://sgx.geodatenzentrum.de/web_public/gdz/datenquellen/datenquellen_vg_nuts.pdf). The GeoPackage is used only for RQ1 spatial visualisation.

### Python environment

The existing working environment uses Python **3.12.13** and the direct dependencies pinned in [`requirements.txt`](requirements.txt), including Biogeme 3.3.3. Create and activate a virtual environment using that Python version, then install the packages. Example for Windows PowerShell, with Python 3.12.13 already available:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Use the existing environment instead if it already contains the required versions. The pins record the working environment's direct dependencies and GeoPackage reader; a fresh installation and complete transitive dependency resolution have not yet been validated.

## Run the analysis

Run from the repository root with the selected environment active. All generated files are written under `thesis_support/output/`.

### 1. Data preparation

| Script | Purpose | Main outputs (under `thesis_support/output/`) |
| --- | --- | --- |
| [01](thesis_support/01_build_registries.py) | Household inventory and directly reported trips | `household_registry.csv`, `trips_base.csv` |
| [02](thesis_support/02_build_tours.py) | Reconstruct home-based tours | `trip_registry.csv`, `tour_registry.csv` |
| [03](thesis_support/03_build_driver_vehicle_mapping.py) | Identify observed diary-day driver–car links | `driver_vehicle_use.csv`, `household_mapping.csv` |
| [04](thesis_support/04_build_common_features.py) | Extract household, person and vehicle attributes | `household_features.csv`, `person_features.csv`, `vehicle_features.csv` |
| [05](thesis_support/05_build_model_candidates.py) | Construct wide, unencoded choice occasions | `model_candidates.csv` |

The current `household_registry.csv` has 218,101 rows and 16 columns, including `N_ICE`, `N_HEV`, `N_PHEV`, `N_BEV`, `N_OTHER_UNKNOWN_PT` and `FLEET_POWERTRAIN_GROUP`.

```bash
python thesis_support/01_build_registries.py
python thesis_support/02_build_tours.py
python thesis_support/03_build_driver_vehicle_mapping.py
python thesis_support/04_build_common_features.py
python thesis_support/05_build_model_candidates.py
```

### 2. Descriptive analysis

| Script | Analysis | Prerequisites | Output directory |
| --- | --- | --- | --- |
| [06 · RQ1](thesis_support/06_eda_rq1.py) | Car ownership, fleet electrification, modal split and person mobility | Preparation 01 and 04; raw household/person files; GeoPackage | `thesis_support/output/rq1/` |
| [07 · RQ2](thesis_support/07_eda_rq2.py) | Mapping coverage and diary-day driver–vehicle cells | Preparation 01–03 | `thesis_support/output/rq2/` |

```bash
python thesis_support/06_eda_rq1.py
python thesis_support/07_eda_rq2.py
```

The optional `--person-only` argument for RQ1 requires its previously generated household base, in addition to the person features, trip base and relevant raw person fields. Neither EDA script is required for MNL.

RQ1 day-type modal shares use the same classification as Phase 5/MNL: weekday when `arbwo=1` and `feiertag=0`; weekend/holiday when `arbwo=2` or `feiertag=1`; otherwise unknown. A weekend or holiday can be classified even if the other source variable is invalid or missing.

### 3. MNL modelling

After preparation 01–05, run:

```bash
python thesis_support/mnl/01_build_encoded_master.py
python thesis_support/mnl/02_prepare_mnl_design.py
python thesis_support/mnl/03_diagnose_mnl_design.py
python thesis_support/mnl/04_estimate_mnl.py
```

| Step | Purpose | Main outputs (under `thesis_support/output/mnl/`) |
| --- | --- | --- |
| [01](thesis_support/mnl/01_build_encoded_master.py) | Encode the candidate master without dropping occasions | `encoded_master.csv` |
| [02](thesis_support/mnl/02_prepare_mnl_design.py) | Define common complete-case samples and utility-difference designs | `design/log_time/`: `common_sample.csv`, four designs, preparation audit, term dictionary |
| [03](thesis_support/mnl/03_diagnose_mnl_design.py) | Review term support, rank and VIF | `diagnostics/log_time/`: support, VIF and summary |
| [04](thesis_support/mnl/04_estimate_mnl.py) | Estimate weighted models and household-clustered uncertainty | `estimation/log_time/`: coefficients, model summary, sample IDs, covariance matrices |

| Specification | Vehicle attributes | Generic parameters | Day types |
| --- | --- | ---: | --- |
| V1 | Powertrain, segment, vehicle age | 114 | Weekday; weekend/holiday |
| V2 | Powertrain, status | 76 | Weekday; weekend/holiday |

Both specifications use 18 context terms interacting with vehicle attributes, the same prepared complete-case occasions within each day type, and two or three recorded alternatives. The common V1/V2 pool is saved before the day split as `design/log_time/common_sample.csv` (22,350 rows × 98 encoded-master columns); the corresponding LINEAR preparation uses `design/linear_time/`. The estimation pool is restricted to mapping Cells 1–2 and tours with `SAME_RECORDED_CAR=1`. `CELL_ID` describes household-day driver–vehicle links; `SAME_RECORDED_CAR=1` identifies exactly one recorded household car definitely driven within the tour and does not prove full physical vehicle continuity. HEV is grouped with ICE for modelling.

**Time configuration:** keep `TIME_FORM = "LOG"` in `02_prepare_mnl_design.py` for the complete workflow. The preparation script can also generate LINEAR designs, but diagnostics, estimation and post-estimation currently read LOG outputs only. LINEAR is not an implemented end-to-end configuration.

### 4. Post-estimation

After successful LOG estimation, run either or both branches below. MER does not consume AME outputs.

**AME — weighted probability contrasts on eligible observed occasions**

```bash
python thesis_support/mnl/post_estimation/01_prepare_ame_plan.py
python thesis_support/mnl/post_estimation/02_audit_ame_support.py
python thesis_support/mnl/post_estimation/03_compute_weighted_ame.py
python thesis_support/mnl/post_estimation/04_visualize_ame.py
```

**MER — probability contrasts at common representative scenarios for the V1 models**

```bash
python thesis_support/mnl/post_estimation/05_prepare_representative_cases.py
python thesis_support/mnl/post_estimation/06_compute_visualize_mer.py
```

Main results under `thesis_support/output/mnl/post_estimation/`:

| Analysis | Outputs |
| --- | --- |
| AME | `ame_analysis_plan.csv`, `ame_choice_set_support.csv`, `ame_results.csv`, `ame_thesis_tables.csv`, `ame_v1_comparison.html` |
| Representative cases | `representative_cases.csv`, `representative_case_support.csv`, `mer_centering_constants.csv` |
| MER | `mer_predictions.csv`, `mer_contrasts.csv`, `mer_v1_comparison.html` |

## Interpretation and limitations

- `H_ANZAUTO=3` means three or more owned cars; the observed fleet covers at most three recorded vehicles.
- Recorded choice-set membership does not establish physical availability at departure. Driver–vehicle mapping describes observed diary-day use, not permanent assignment.
- Open tours describe the observed portion; tour characteristics may be realised rather than known in advance.
- Household, person and trip weights are applied to their respective analytical units. RQ1 modal shares exclude regular occupational trips (rbW) and differ in scope from the official MiD modal split.
- AME and MER use model-based probability contrasts, not causal effects. AME selection is exploratory; MER uses synthetic cases and must be interpreted with the support audit.

See the [detailed methodology](thesis_support/README.md) for variable definitions, sample restrictions, encoding and effect calculations.

## Reproduction status

A read-only audit of all 17 Python scripts found no legacy runtime dependencies or hard-coded absolute paths. The working environment versions and the local GeoPackage structure were checked. A full clean-checkout run, fresh environment installation and comparison of regenerated results against the accepted baseline are still pending.

## Data reference

*Mobilität in Deutschland 2023* (MiD 2023), infas, DLR, IVT and infas 360 on behalf of the German Federal Ministry of Transport. See the [official MiD website](https://www.mobilitaet-in-deutschland.de/) for documentation and data access information.
