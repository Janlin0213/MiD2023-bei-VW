# Detailed pipeline documentation

[Back to repository overview](../README.md)

This document records operational definitions and methodological details. Run all commands from the repository root. Output paths are given relative to the repository root unless a specific output directory is stated. For environment setup and complete execution commands, see the [repository overview](../README.md).

## Phase 1: household and trip registries

Run from the repository root with `python thesis_support/01_build_registries.py` (or `.venv/Scripts/python.exe` on Windows). The script reads only the original CSVs in `data_raw/`, with paths resolved relative to the script location. No legacy path module is needed:

- `MiD2023_Haushalte.csv`: one household row keyed by `H_ID`; `H_ANZAUTO` defines car ownership and `H_GEW` is the household weight.
- `MiD2023_Autos.csv`: recorded vehicle rows keyed by `(H_ID, A_ID)`; valid recorded slots are `1`, `2`, and `3`.
- `MiD2023_Wege.csv`: raw trip rows; `W_RBW=0` denotes directly reported trips and `W_RBW=1` denotes regular occupational trips (rbW), which are removed.

### Registry and fleet matching

The script writes `thesis_support/output/household_registry.csv` and `thesis_support/output/trips_base.csv`. The registry contains every raw household, including households without trips. Car categories use only `H_ANZAUTO`: `0` no car, `1` one car, `2` or `3` multiple cars. Other or missing codes have blank category indicators and `UNKNOWN` fleet status. `N_RECORDED_CARS` and `RECORDED_FLEET_SET` count unique valid raw car IDs. `MATCHED` means the recorded IDs are exactly the expected slots; `FEWER_RECORDED` means slots are missing; `CONFLICT` covers surplus, duplicate, or nonstandard IDs; `UNKNOWN` covers an invalid household count or missing car ID. For `H_ANZAUTO=3`, `MATCHED` means three vehicles are recorded; the official category means **three or more cars**, not exactly three owned.

### Fleet powertrain classification

The current `household_registry.csv` has 218,101 rows and 16 columns.

Six descriptive registry fields follow the original ten: `N_ICE`, `N_HEV`, `N_PHEV`, `N_BEV`, `N_OTHER_UNKNOWN_PT`, and `FLEET_POWERTRAIN_GROUP`. Original `A_ANTRIEB` codes 1/2/6 map to ICE, 3 to HEV, 4 to PHEV, 5 to BEV, and 7 to OTHER. Codes 94/99, blanks, and unexpected codes are unknown. Each valid `(H_ID,A_ID)` slot is counted once; conflicting powertrain codes in duplicate records make that slot unknown. The five counts sum to `N_RECORDED_CARS`. Non-plug-in means ICE or HEV; plug-in means BEV or PHEV. The group is `NO_CAR` for reported zero-car households; for car owners it is `NON_PLUGIN_ONLY`, `MIXED`, or `PLUGIN_ONLY` only when the recorded fleet is `MATCHED`, nonempty, and has no other/unknown powertrain. All other car-owning or invalid-ownership cases are `OTHER_UNKNOWN`. For `H_ANZAUTO=3`, the group describes all **recorded** vehicles; additional unrecorded owned vehicles may exist. These fields do not affect modelling eligibility.

### Trip base and identifiers

`trips_base.csv` keeps the listed source variables and all available `W_VM_*` indicators for every raw `W_RBW=0` row, even when other fields are missing. `W_ZWECK` is preserved for later home-destination reconstruction; `hwzweck2` serves a different purpose. `TRIP_UID` is the original one-based raw Wege data-row position, assigned before filtering. Values retain MiD coding, and no household or person match is required to retain a trip.

Phase 1 also preserves original `BLAND` in both output files and original trip main mode `hvm`, `arbwo`, and `feiertag` in `trips_base.csv`, without recoding these variables.

## Phase 2: home-based tours

Run `python thesis_support/02_build_tours.py` from the repository root. It reads only the two Phase 1 output files and writes `thesis_support/output/trip_registry.csv` and `thesis_support/output/tour_registry.csv`. The trip registry retains every `trips_base.csv` row and source column, adding only home-origin, home-destination, tour ID, and assignment status. Unknown home flags are blank. If `hvm` is present, it remains the unchanged trip main mode; tour modes come from `W_VM_*` instead.

### Tour boundaries

Trips are ordered by numeric `W_ID` within a cross-checked person identity. A confirmed departure from home starts a tour; a confirmed home arrival closes it. `W_ZWECK=8` means home, while `9` returns to the preceding trip's origin only when that origin is known. Valid activity destinations are non-home. A reliable sequence ending away from home is OPEN. Missing location, invalid time, duplicate order, or overlap makes the unfinished sequence UNRESOLVED; a later confirmed home arrival can anchor a new departure. Missing `W_ID` numbers alone are allowed. `TOUR_ID` is `T` plus the first raw `TRIP_UID`.

### Tour time, distance and accompaniment

Clock times are normalized to minutes from the diary day, using `W_FOLGETAG` for an explicit next-day arrival. No rollover is inferred from a clock decrease alone. MiD special codes stay missing: valid `wegmin` is 1–480, `wegkm` is 0.01–950, and `W_ANZBEGL` is 0–25 (25 means 25 or more). Tour distance and on-the-way time sum all valid constituent values, or are blank if a component is missing; elapsed time includes activity stops. OPEN totals cover only the observed portion. Accompaniment is 1 if any trip reports companions, 0 if all explicitly report none, otherwise blank.

### Mode and vehicle-use features

`MODES_USED` collects every `W_VM_* = 1` mode, once per tour, in this fixed order: `A` WALK; `B` PEDELEC; `C` BICYCLE; `D` MOPED; `E` MOTORCYCLE; `F` E_SCOOTER; `G` CAR; `H` CARSHARING; `I` TRUCK; `J` BUS; `K` SUBWAY_LIGHTRAIL; `L` TRAM; `M` SUBURBAN_REGIONAL_RAIL; `N` ON_DEMAND_TRANSIT; `O` TAXI_RIDEHAIL; `P` FERRY; `Q` LONG_DISTANCE_RAIL; `R` LONG_DISTANCE_BUS; `S` CHARTER_BUS; `T` AIRPLANE; `U` OTHER. `W_VM_Z` is excluded because it denotes missing mode information.

`tour_registry.csv` includes `H_ID`, `HP_ID`, and the first constituent trip's `P_ID` for person linkage. `N_DISTINCT_RECORDED_CARS` counts recorded household cars definitely driven (`pkw_fmf=1` and `W_WAUTO` in the household fleet); `RECORDED_CAR_IDS_USED` lists their sorted A_ID values, or is blank when none is identified. `SAME_RECORDED_CAR` is 1 for exactly one such car, 0 for two or more, and blank for none. It describes diversity of definitely observed recorded household cars, not consistency across every car-related trip. Mixed-role, unknown-role, other-car, and unmatched-car trips do not add a definite recorded car or erase one already identified.

`CAR_DRIVING_TIME_MIN` sums valid `wegmin` only for definite single-mode car-driver trips using a recorded household car (`pkw_fmf=1`, matched `W_WAUTO`, `W_VM_G=1`, every other mode 0, and `W_VM_Z=0`). It is zero when no trip qualifies and blank if a qualifying trip lacks valid duration. It may combine driving across multiple recorded cars; it is not necessarily the driving time of the vehicle chosen at the first home departure. A CLOSED tour's main purpose comes from the return-home trip's `hwzweck2`; an OPEN tour uses the earliest longest-distance observed trip. Valid main-purpose codes are 1–7. Distinct purposes count valid `hwzweck2` categories on activity trips, excluding home and return trips.

## Phase 3: observed diary-day driver–vehicle mapping

Run `python thesis_support/03_build_driver_vehicle_mapping.py` from the repository root. It reads only `thesis_support/output/trip_registry.csv` and `thesis_support/output/household_registry.csv`, then writes `thesis_support/output/driver_vehicle_use.csv` and `thesis_support/output/household_mapping.csv`. Mapping uses **all** detailed trips in reported multi-car households, including trips outside reconstructed tours. A trip contributes when `pkw_fmf=1`, its person and trip identifiers are unambiguous, and `W_WAUTO` matches that household's `RECORDED_FLEET_SET`. `DRIVER_ID` uses a validated `HP_ID`, or an unambiguous `H_ID` + `P_ID` fallback. `W_WAUTO=4` is another vehicle, not a recorded household car. Fleet inventory status does not filter households or valid observed links.

### Mapping cells

`driver_vehicle_use.csv` retains one row per qualifying trip. `household_mapping.csv` retains every reported multi-car household: Cell 0 has no identifiable recorded-car driving link; Cell 1 has one observed driver and one recorded car; Cell 2 has one driver and multiple recorded cars; Cell 3 has multiple drivers with a one-to-one driver–car mapping; Cell 4 has multiple drivers with car switching or sharing. Counts and cells describe observed diary-day relationships only. They do not establish permanent vehicle assignment or the vehicle chosen for a later home-origin choice model.

## Phase 4: common features from raw data

Run `python thesis_support/04_build_common_features.py` from the repository root. It reads the original `data_raw/MiD2023_Haushalte.csv`, `MiD2023_Personen.csv`, and `MiD2023_Autos.csv` directly. The outputs are `thesis_support/output/household_features.csv` (one raw household per `H_ID`), `thesis_support/output/person_features.csv` (one raw person per validated `HP_ID`), and `thesis_support/output/vehicle_features.csv` (one identifiable, unique raw `(H_ID,A_ID)` vehicle pair). Persons with `H_ID=0` remain in the person table under their valid `HP_ID`. These tables retain all household ownership categories and do not depend on observed driving or mapping cells. `household_registry.csv` holds the separate derived car inventory and ownership indicators; it is not an input to Phase 4. The registry, household mapping, and household feature tables can later be joined on `H_ID`.

### Household classification

Household, person, and vehicle source fields retain their MiD codes. The study-specific `household_type` uses private households with size and age slots that agree: FAMILY if any confirmed member is younger than 18; otherwise YOUNG if every member is 18–34, SENIOR if every member is at least 65, or ADULT if every member is at least 18. Unknown member age (`999`) prevents the all-member categories but not a confirmed FAMILY. Nonexistent slots (`3302`–`3306`) are not ages. For `H_GR=6` (six or more), only a confirmed FAMILY is assigned because further members may be unobserved. Non-private `H_ART=3` and otherwise incomplete composition have missing household type. `H_ANZAUTO=3` remains the official three-or-more category. `RegioStaR4` retains `11` metropolitan urban, `12` regiopolitan urban, `21` rural near urban, and `22` peripheral rural; these are categories, not continuous values.

### Vehicle attributes

Vehicle `POWERTRAIN` maps `A_ANTRIEB` 1/2/6 to ICE, 3 to HEV, 4 to PHEV, 5 to BEV, and 7 to OTHER; 94/99 are missing. `SEGMENT` maps `seg_kba_gr` 1/2/3/4 to SMALL/COMPACT/MEDIUM/LARGE; 95 is missing. `VEHICLE_AGE` is each row's valid `ST_JAHR` (2023 or 2024) minus valid `A_BAUJ` (1900–2024), if nonnegative; `9999` yields missing age. Raw `A_HALTER` 1/2/3 mean private/company/other holder, while 9/101/202 are missing or not collected. Raw `status` 1/2/3 mean low/medium/high; 95 is unassignable. Special codes are assessed per source variable, not replaced universally: for example, `H_MIETE` 9/309, `P_VPED` 9/402, and `carsharing` 9/202/206/403 are unavailable or inapplicable for those attributes. Their original codes stay in the feature files for later handling.

## Phase 5: wide vehicle-choice candidates

Run `python thesis_support/05_build_model_candidates.py` from the repository root. It reads only the saved `thesis_support/output/driver_vehicle_use.csv`, `trip_registry.csv`, `tour_registry.csv`, `household_registry.csv`, `household_mapping.csv`, and `vehicle_features.csv`, and writes `thesis_support/output/model_candidates.csv`. The five scripts run in numbered order, with Phase 3 and Phase 4 both supplying Phase 5. This stage uses their existing verified outputs; it does not rerun earlier stages.

### Choice-occasion eligibility

Each candidate is a definite recorded-household-car driver trip with `HOME_ORIGIN=1` and a valid `TOUR_ID`. The tour's `FIRST_TRIP_UID` is checked for consistency, not used as another filter. Only households marked multi-car and `MATCHED` in `household_registry.csv` enter this candidate table. `CHOICE` is the focal trip's recorded `A_ID`; `CHOICE_ID` is `C` plus its original `TRIP_UID`; `W_GEW` is the original positive trip weight. `CELL_ID` is descriptive household-day metadata and does not determine eligibility. OPEN tours and repeated departures by the same driver remain eligible. `DRIVER_ID` remains in use for identity validation but is not exported in `model_candidates.csv`.

### Day type

The raw `arbwo` and `feiertag` fields are inherited from Phase 1 and Phase 2 through `trip_registry.csv`. `DAY_TYPE=0` identifies a non-holiday weekday (`arbwo=1` and `feiertag=0`); `DAY_TYPE=1` identifies a weekend or public holiday (`arbwo=2` or `feiertag=1`). Other combinations remain missing in `DAY_TYPE`, and those candidates are retained. Day-type-specific samples and model encoding belong to the later RQ2/RQ3 preparation stage.

### Recorded choice sets

The same wide columns represent recorded alternatives 1, 2, and 3 for every row. `AV_j=1` means car `j` is in the household's recorded conceptual choice set; it does not prove physical availability at departure. For two-car households, `AV_3=0` and all third-car attributes are blank. Available cars join by exact `(H_ID,A_ID)` to Phase 4 `POWERTRAIN`, `SEGMENT`, `VEHICLE_AGE`, raw `A_HALTER` (`HOLDER_j`), and raw `status` (`STATUS_j`). Missing optional attributes remain missing, and raw holder/status special codes remain unchanged. The official `H_ANZAUTO=3` means three or more owned cars, so three recorded alternatives need not cover every owned car. This is an unencoded candidate table for later model-specific preparation, not a finalized estimation sample or a vehicle-state reconstruction.

## RQ1 descriptive analysis

Run `python thesis_support/01_build_registries.py` and `python thesis_support/04_build_common_features.py` before `python thesis_support/06_eda_rq1.py` from the repository root (or use `.venv/Scripts/python.exe` on Windows). RQ1 reads `thesis_support/output/household_registry.csv`, `thesis_support/output/household_features.csv`, `thesis_support/output/trips_base.csv`, `thesis_support/DE_VG5000.gpkg`, and only `H_ID`/`RegioStaR7` from raw `MiD2023_Haushalte.csv`; Phase 2, 3 and 5 outputs are not inputs; Phase 4 features are required. It writes the reusable one-row-per-household `thesis_support/output/rq1/rq1_household_base.csv` and summary CSVs, with PNG/SVG figures in `thesis_support/output/rq1/figures/`. Ownership and fleet shares use finite positive household weight `H_GEW` among valid car-ownership categories. Modal shares use positive `W_GEW` among valid `hvm` modes for directly reported, non-rbW trips in single- and multi-car households. The modal figures therefore do not represent the full official MiD split including rbW.

### Spatial analysis and fleet electrification

RQ1 uses the locally supplied `thesis_support/DE_VG5000.gpkg` from the Bundesamt für Kartographie und Geodäsie (BKG; German Federal Agency for Cartography and Geodesy). The researcher downloaded [*Verwaltungsgebiete 1:5 000 000, Stand 31.12. (VG5000 31.12.)*](https://gdz.bkg.bund.de/index.php/default/digitale-geodaten/verwaltungsgebiete/verwaltungsgebiete-1-5-000-000-stand-31-12-vg5000-12-31.html) from the official product page as the UTM32s GeoPackage ZIP. Its reference date is 31 December 2025, its official update date is 13 May 2026, and its reference scale is 1:5,000,000. The local `vg5000_lan` layer has `gpkg_contents.description` `2025-12-31`, with `SN_L`, `GF` and geometry fields; RQ1 uses one land geometry for each of the 16 German federal states. The file is not tracked and is used only for RQ1 spatial visualisation. The licence is [Datenlizenz Deutschland – Namensnennung – Version 2.0 (dl-de/by-2-0)](https://www.govdata.de/dl-de/by-2-0); see the [official source-attribution information](https://sgx.geodatenzentrum.de/web_public/gdz/datenquellen/datenquellen_vg_nuts.pdf).

The regional ownership and modal split analyses use the household's **RegioStaR7** classification (codes 71–77): `thesis_support/output/rq1/regiostar7_ownership.csv` with Figure `02_regiostar7_ownership`, and `thesis_support/output/rq1/regiostar7_modal_split.csv` with Figure `04_regiostar7_modal_split`. The **RegioStaR4** household analysis writes `thesis_support/output/rq1/regiostar4_fleet_electrification.csv` and Figure `07_regiostar4_fleet_electrification`. Its eight segments subdivide the original no-car, single-car, and multi-car shares by recorded fleet powertrain; incomplete/unknown cases remain in the denominator. The CSV gives both all-household and within-ownership percentages. The analysis describes current recorded fleet configurations, not future EV purchase intentions, replacement probabilities, or market demand.

### Day-type modal split

The day-type extension uses raw `arbwo` and `feiertag`, matching Phase 5/MNL: `WEEKDAY` is `arbwo=1` with `feiertag=0`; `WEEKEND_HOLIDAY` is `arbwo=2` or `feiertag=1`, even when the other source code is invalid or missing. All other combinations are `UNKNOWN` and omitted from day-type shares. `thesis_support/output/rq1/daytype_modal_split.csv` and `thesis_support/output/rq1/figures/05_daytype_modal_split.png`/`.svg` compare the four grouped modes by day type and household car ownership.

### Person-level mobility

The person-level extension adds `thesis_support/output/rq1/rq1_person_mobility_base.csv`, `person_mobility_summary.csv`, `person_trip_count_distribution.csv`, and Figure 06 (`.png`/`.svg`). Run only this extension with `python thesis_support/06_eda_rq1.py --person-only` after generating the RQ1 household base; the normal command also includes it. It reads the existing RQ1 household base, person features, and non-rbW trip base. Because person features have no diary-completeness field, it also reads only `HP_ID`, `H_ID`, and `anzwege1` from raw `MiD2023_Personen.csv`: valid `anzwege1=0` confirms an observed zero-trip diary, while codes `803`/`804` indicate unavailable trip capture or unknown mobility. The four measures use positive `P_GEW` and complete persons for each measure. Unknown `hvm` makes MIV measures unavailable; invalid `wegkm` (outside 0.01–950 km, including `9994`/`9999`) makes the affected distance measure unavailable. Count charts group 10 or more trips as `10+`; distance ECDFs calculate from all complete values but display 0 to the rounded pooled weighted 99th percentile.

## RQ2 descriptive analysis

After preparation scripts 01–03, run `python thesis_support/07_eda_rq2.py` from the repository root (or `.venv/Scripts/python.exe` on Windows). It reads only `thesis_support/output/household_mapping.csv` and `thesis_support/output/household_registry.csv`, using every reported multi-car household in the mapping as its population, and writes `thesis_support/output/rq2/rq2_mapping_summary.csv`, `rq2_mapping_coverage.png`, and `rq2_four_cell_distribution.png`. The figures show unweighted diary-day mapping coverage and separate bars for Cells 0–4; Cell 0 uses all mapped households as its denominator, while Cells 1–4 use classifiable households. The CSV also reports branch shares and household-weighted shares using finite, positive `H_GEW`; invalid weights are excluded only from weighted statistics. These observed links describe diary-day use of recorded cars, not permanent vehicle assignments, licences, or long-term preferences.

## MNL preparation, diagnostics and estimation

### Encoding and sample construction

`mnl/01_build_encoded_master.py` joins `model_candidates.csv` with tour, person and household features, retaining the candidate rows and order. The encoded master stores both centred linear tour hours and centred `log1p` tour hours. Invalid category values remain missing rather than being interpreted as reference categories. ICE and HEV are pooled in the model powertrain reference; segment reference is SMALL, status reference is medium, and person age reference is 30–49.

`mnl/02_prepare_mnl_design.py` applies the following filters in sequence:

1. Mapping Cells 1–2.
2. Valid day type.
3. `SAME_RECORDED_CAR=1`.
4. Complete context terms.
5. Complete available-vehicle attributes in both V1 and V2.
6. Split the common pool into weekday and weekend/holiday samples.

The designs use differences relative to alternative 1 (`D21` and `D31`), with zero `D31` contrasts for an unavailable third alternative. V1 has 114 generic terms and V2 has 76; both have 18 context terms. The default `TIME_FORM = "LOG"` writes to `thesis_support/output/mnl/design/log_time/`. The optional LINEAR preparation writes to `thesis_support/output/mnl/design/linear_time/`, but diagnostics, estimation and post-estimation are configured for LOG only. Keep LOG for the full workflow. A term dictionary and preparation audit are saved alongside the four designs.

The existing common V1/V2 pool is saved before the day split as `common_sample.csv` in the corresponding design directory, preserving all 98 encoded-master columns and row order (22,350 occasions in the accepted LOG configuration). `CELL_ID` records household-day driver–vehicle patterns; `SAME_RECORDED_CAR` records whether exactly one (1), at least two (0), or no (missing) distinct recorded household cars were definitely identified as driven within a tour. Its value 1 remains the sample restriction and does not prove full physical vehicle continuity.

### Diagnostics and estimation

`mnl/03_diagnose_mnl_design.py` reads the four LOG designs and their term dictionary and writes support, rank and VIF diagnostics under `thesis_support/output/mnl/diagnostics/log_time/`. Review them before interpreting estimates. Diagnostics are a methodological review step, not a file dependency of estimation.

`mnl/04_estimate_mnl.py` reads the same four LOG designs and term dictionary, uses Biogeme 3.3.3, and estimates weighted MNL models using `W_GEW`. Results under `thesis_support/output/mnl/estimation/log_time/` include `coefficients.csv`, `model_summary.csv`, `estimation_sample_ids.csv` and `clustered_vcov_<model>.csv` covariance files for the fitted models. The coefficient results include household-clustered HC0 standard errors; the sample IDs identify the actual saved estimation occasions.

The full code has been inspected for dependencies but has not been rerun from a clean checkout. See the repository overview for the environment and reproduction status.

## MNL post-estimation: weighted AME

| Script | Role | Output |
| --- | --- | --- |
| `01_prepare_ame_plan.py` | Select interaction terms with finite `P_CLUSTER < 0.10` in the four successful LOG models | `ame_analysis_plan.csv` |
| `02_audit_ame_support.py` | Validate sample IDs, mixed target/non-target choice-set support and covariance availability | `ame_choice_set_support.csv` |
| `03_compute_weighted_ame.py` | Calculate weighted probability contrasts with full-model utilities and clustered delta-method uncertainty where available | `ame_results.csv`, `ame_thesis_tables.csv` |
| `04_visualize_ame.py` | Visualise saved AME results with Plotly (V1 comparison) | `ame_v1_comparison.html` |

Run steps 01–04 in order using paths under `thesis_support/mnl/post_estimation/` from the repository root. The scripts read saved LOG-time model designs, estimation results and encoded source data as applicable; step 04 reads `ame_results.csv` only. All AME outputs are under `thesis_support/output/mnl/post_estimation/`. Categorical target probabilities sum over available alternatives with the specified attribute; mixed sets must contain both target and non-target alternatives. Context changes update all affected terms, not just the selected coefficient. Tour time increases by 10 minutes, trip count by one, and ordinal scores by one category where the forward step is valid. Vehicle-age moderation uses a one-year focal-vehicle change and probability contrasts. Weights are positive `W_GEW`; effects are expressed in percentage points. The selection threshold defines the scope of the exploratory analysis, not a significance threshold for every resulting AME. See the saved plan and result files for specific estimands and support.

## MNL post-estimation: representative cases and MER

This branch uses successful V1 LOG-time model results and does not require the AME outputs.

### Step 05: common representative cases

Run `python thesis_support/mnl/post_estimation/05_prepare_representative_cases.py` from the repository root with the configured Python environment. It reads `thesis_support/output/mnl/encoded_master.csv`, `thesis_support/output/mnl/design/log_time/design_terms.csv`, `thesis_support/output/mnl/estimation/log_time/estimation_sample_ids.csv`, `thesis_support/output/mnl/estimation/log_time/model_summary.csv`, and the two V1 design CSVs. It writes only `thesis_support/output/mnl/post_estimation/representative_cases.csv`, `representative_case_support.csv`, and `mer_centering_constants.csv`. The same 43 synthetic scenarios can be evaluated under either successful V1 LOG-time model; this step computes no predictions or effects.

The frozen studies use E1–E3 for BEV, L1 for Large, 10–70 minutes in 10-minute steps, all six XMStadt codes, and all four PT-quality codes. Household, person, tour, vehicle, and choice-set values are held common across day types. The support table uses actual estimation occasions and original positive `W_GEW`; a local cell is `SUPPORTED` at 10 or more distinct households per day type, `SPARSE_SUPPORT` at 1–9, and `NO_OBSERVED_SUPPORT` at zero. These labels describe only local vehicle-configuration/time or joint-spatial support. Vehicle-age neighborhoods and exact complete-profile matches are supplementary evidence, not inputs to the labels; `SUPPORTED` does not imply adequate support for the complete synthetic profile. Exact complete-profile matches are absent, and the spatial contrasts remain exploratory; inspect the saved endpoint support labels before future MER analysis.

### Step 06: scenario MER comparison

Run `python thesis_support/mnl/post_estimation/06_compute_visualize_mer.py` from the repository root with the configured Python environment. It reads the Phase 5 representative cases, support audit, and centering constants alongside the V1 term dictionary, saved estimation designs and sample IDs, coefficients, model summaries, and household-clustered covariance matrices. It writes only `thesis_support/output/mnl/post_estimation/mer_predictions.csv`, `mer_contrasts.csv`, and the standalone offline `mer_v1_comparison.html` dashboard. Probabilities in the prediction CSV are on the 0–1 scale; dashboard probabilities are percentages.

For each saved endpoint pair, MER is 100 × (target-event probability after − before) in percentage points. The cross-model comparison is Weekend MER minus Weekday MER. Pointwise confidence intervals use the household-clustered delta method and the full coefficient covariance; cross-model inference adds the two MER variances only when the day-type estimation samples have no household overlap. The scenarios are conditional model interpretations, not causal or population-average effects. Saved support labels describe local vehicle-configuration/time or joint-spatial observations only; sparse or unsupported complete profiles require exploratory interpretation.
