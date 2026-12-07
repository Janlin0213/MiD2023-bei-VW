"""Present selected V1 context AMEs without changing the saved estimates."""

import csv
import html
import json
import math
from pathlib import Path

from plotly.offline import get_plotlyjs


POST_DIR = Path(__file__).resolve().parents[2] / "output" / "mnl" / "post_estimation"
SOURCE = POST_DIR / "ame_results.csv"
DAYS = ("WEEKDAY", "WEEKEND")
NOTE = ("Bars: selected weighted model-based probability contrasts. Significance: nominal "
        "p-values. Weekday–weekend differences have not been formally tested.")
NOT_ASSESSED_REASON = "Outside initial AME screening criteria."
STATUS_LABELS = {"SIGNIFICANT": "Statistically significant",
                 "NON_SIGNIFICANT": "Not statistically significant",
                 "NOT_COMPUTED": "Not assessed"}
CONTEXTS = {
    # Label, reference, comparison, source code, exact English contrast.
    "ACCOMPANIED": ("Travel companionship", "Unaccompanied", "Accompanied",
                    "NO_TO_YES", "When travelling with companions rather than alone."),
    "AGE_18_29": ("Driver age (18–29 vs. 30–49)", "Age 30–49", "Age 18–29",
                  "AGE_30_49_TO_18_29", "Comparing drivers aged 18–29 with those aged 30–49."),
    "AGE_50_PLUS": ("Driver age (50+ vs. 30–49)", "Age 30–49", "Age 50+",
                    "AGE_30_49_TO_50_PLUS", "Comparing drivers aged 50+ with those aged 30–49."),
    "EMPLOYED": ("Employment (Employed vs. not employed)", "Not employed", "Employed",
                 "NOT_EMPLOYED_TO_EMPLOYED", "Comparing employed drivers with non-employed drivers."),
    "FEMALE": ("Driver sex (Female vs. Male)", "Male", "Female",
               "MALE_TO_FEMALE", "Comparing female drivers with male drivers."),
    "HH_SIZE_SCORE_C": ("Household size (+1 category)", "Observed size category",
                        "One category higher", "ONE_CATEGORY_SCORE_INCREASE",
                        "When household size increases by one category."),
    "N_TRIPS_C": ("Number of trips per tour (+1)", "Observed trip count",
                  "One additional trip", "TRIP_COUNT_PLUS_1",
                  "When the number of trips per tour increases by one."),
    "OEK_STATUS_C": ("Economic status (+1 category)", "Observed status category",
                     "One category higher", "ONE_CATEGORY_SCORE_INCREASE",
                     "When household economic status improves by one category."),
    "PT_QUALITY_C": ("Public transport quality", "Observed PT quality category",
                     "One category higher", "ONE_CATEGORY_SCORE_INCREASE",
                     "When public transport quality improves by one category."),
    "PURPOSE_LEISURE": ("Leisure purpose", "Education / escort", "Leisure",
                        "EDUCATION_ESCORT_TO_LEISURE", "When tour purpose changes from education / escort to leisure."),
    "PURPOSE_SHOPPING_ERRAND": ("Shopping / errand purpose", "Education / escort",
                                "Shopping / errand", "EDUCATION_ESCORT_TO_SHOPPING_ERRAND",
                                "When tour purpose changes from education / escort to shopping / errands."),
    "REGIO_12": ("Regiopolitan urban region", "Metropolitan urban (11)",
                 "Regiopolitan urban (12)", "REGIO_11_TO_12",
                 "Comparing regiopolitan urban regions with metropolitan urban regions."),
    "REGIO_22": ("Peripheral rural region", "Metropolitan urban (11)",
                 "Peripheral rural (22)", "REGIO_11_TO_22",
                 "Comparing peripheral rural regions with metropolitan urban regions."),
    "TOUR_TIME_LOG_C": ("Tour travel time (+10 min)", "Observed tour travel time",
                        "Ten minutes longer", "TOUR_TIME_PLUS_10_MIN",
                        "When tour travel time increases by 10 minutes."),
    "XMSTADT_C": ("Residential accessibility", "Observed accessibility category",
                   "One category poorer", "ONE_CATEGORY_SCORE_INCREASE",
                   "When residential accessibility worsens by one category."),
}
VEHICLES = {
    # Selector group, source event, chart title.
    "PT_BEV": ("BEV", "CHOOSE_BEV", "Probability of choosing a BEV"),
    "PT_PHEV": ("PHEV", "CHOOSE_PHEV", "Probability of choosing a PHEV"),
    "SEG_COMPACT": ("Compact vehicle", "CHOOSE_COMPACT", "Probability of choosing a compact vehicle"),
    "SEG_MEDIUM": ("Medium vehicle", "CHOOSE_MEDIUM", "Probability of choosing a medium vehicle"),
    "SEG_LARGE": ("Large vehicle", "CHOOSE_LARGE", "Probability of choosing a large vehicle"),
}
VEHICLE_ORDER = ("PT_BEV", "PT_PHEV", "SEG_COMPACT", "SEG_MEDIUM", "SEG_LARGE")
DEFAULT_TERM = "PT_QUALITY_C__X__SEG_LARGE"
NUMERIC_ESTIMATE_FIELDS = ("AME_PP", "P_AME", "CI95_LOWER_PP", "CI95_UPPER_PP",
                           "WEIGHTED_P_BEFORE", "WEIGHTED_P_AFTER",
                           "N_ELIGIBLE", "N_HOUSEHOLDS_ELIGIBLE")


def number(row: dict, field: str) -> float:
    value = row[field]
    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(f"{row['TERM']} {row['DAY_TYPE']}: invalid {field}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{row['TERM']} {row['DAY_TYPE']}: nonfinite {field}")
    return result


def label_for(row: dict) -> tuple[str, str, str, str, str, str]:
    context, vehicle = row["CONTEXT"], row["VEHICLE"]
    if context not in CONTEXTS or vehicle not in VEHICLES:
        raise ValueError(f"Unmapped relationship: {context} × {vehicle}")
    title, reference, comparison, contrast, description = CONTEXTS[context]
    target, event, chart_title = VEHICLES[vehicle]
    if (row["TERM"] != f"{context}__X__{vehicle}"
            or row["CONTEXT_CONTRAST"] != contrast
            or row["TARGET_EVENT"] != event
            or row["ELIGIBILITY_RULE"] != "TARGET_VS_NON_TARGET"):
        raise ValueError(f"Inconsistent contrast or target definition for {row['TERM']}")
    return f"{title} → {target}", reference, comparison, description, chart_title, target


def select_results() -> tuple[list[dict], dict, int, int]:
    with SOURCE.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        if columns is None or not set(NUMERIC_ESTIMATE_FIELDS).issubset(columns):
            raise ValueError("ame_results.csv is missing required estimate columns")
        rows = list(reader)
    source = [row for row in rows if row["MODEL"] == "V1"
              and row["EFFECT_TYPE"] == "CONTEXT_FIRST_DIFFERENCE"]
    by_key = {}
    for row in source:
        if row["DAY_TYPE"] not in DAYS:
            raise ValueError(f"Unexpected day type: {row['DAY_TYPE']}")
        label_for(row)
        key = (row["TERM"], row["DAY_TYPE"])
        if key in by_key:
            raise ValueError(f"Duplicate V1 relationship/day type: {key}")
        by_key[key] = row
        if row["COMPUTATION_STATUS"] == "SUCCESS":
            values = [number(row, field) for field in NUMERIC_ESTIMATE_FIELDS]
            ame, p, lower, upper, before, after, occasions, households = values
            if not (0 <= p <= 1 and lower <= ame <= upper
                    and 0 <= before <= 1 and 0 <= after <= 1
                    and occasions > 0 and households > 0):
                raise ValueError(f"Invalid estimate or interval for {key}")
    for term in {row["TERM"] for row in source}:
        group = [by_key[(term, day)] for day in DAYS if (term, day) in by_key]
        if len({(row["CONTEXT_CONTRAST"], row["TARGET_EVENT"],
                 row["ELIGIBILITY_RULE"], row["CONTEXT"], row["VEHICLE"])
                for row in group}) != 1:
            raise ValueError(f"Day types disagree on contrast, event or eligibility: {term}")
    computed = [row for row in source if row["COMPUTATION_STATUS"] == "SUCCESS"]
    significant = [row for row in computed if number(row, "P_AME") < 0.05]
    terms = {row["TERM"] for row in significant}
    if DEFAULT_TERM not in terms:
        raise ValueError(f"Default relationship absent from selected results: {DEFAULT_TERM}")
    templates = {row["TERM"]: row for row in source}
    ordered = sorted(terms, key=lambda term: (VEHICLE_ORDER.index(templates[term]["VEHICLE"]),
                                              label_for(templates[term])[0]))
    records, groups = [], {}
    for term in ordered:
        template = templates[term]
        title, reference, comparison, description, chart_title, target = label_for(template)
        groups[term] = {"title": title, "reference": reference,
                        "comparison": comparison, "contrast": description,
                        "chart_title": chart_title, "target": target,
                        "vehicle": template["VEHICLE"], "days": {}}
        for day in DAYS:
            existing = by_key.get((term, day))
            if existing is None:
                row = {field: "" for field in columns}
                for field in ("MODEL", "TERM", "CONTEXT", "VEHICLE", "TARGET_EVENT",
                              "CONTEXT_CONTRAST", "EFFECT_TYPE", "ELIGIBILITY_RULE"):
                    row[field] = template[field]
                row["DAY_TYPE"] = day
                row["COMPUTATION_STATUS"] = "NOT_COMPUTED"
                row["NOT_COMPUTED_REASON"] = NOT_ASSESSED_REASON
            else:
                row = existing.copy()
            success = row["COMPUTATION_STATUS"] == "SUCCESS"
            status = ("SIGNIFICANT" if number(row, "P_AME") < 0.05 else "NON_SIGNIFICANT") if success else "NOT_COMPUTED"
            row.update(DISPLAY_STATUS=status, PRESENTATION_STATUS=STATUS_LABELS[status],
                       SOURCE_RECORD_PRESENT="YES" if existing else "NO",
                       RELATIONSHIP_LABEL=title, REFERENCE_CATEGORY=reference,
                       COMPARISON_CATEGORY=comparison,
                       CONTRAST_DESCRIPTION=description, TARGET_LABEL=target)
            records.append(row)
            groups[term]["days"][day] = row
    if len(records) != 2 * len(terms) or any(row["EFFECT_TYPE"] != "CONTEXT_FIRST_DIFFERENCE"
                                             for row in records):
        raise ValueError("Selection lost a day type or included an age moderation effect")
    return records, groups, len(computed), len(significant)


def axis_limit(days: dict) -> float:
    bounds = [abs(number(row, field)) for row in days.values()
              if row["DISPLAY_STATUS"] != "NOT_COMPUTED"
              for field in ("AME_PP", "CI95_LOWER_PP", "CI95_UPPER_PP")]
    extent = max(bounds, default=1.0) * 1.25
    step = 10 ** math.floor(math.log10(extent)) / 2
    return math.ceil(extent / step) * step


def web_payload(groups: dict) -> dict:
    payload = {}
    for term, group in groups.items():
        item = {key: group[key] for key in ("title", "reference", "comparison", "contrast",
                                           "chart_title", "target", "vehicle")}
        item["limit"] = axis_limit(group["days"])
        item["days"] = {}
        for day in DAYS:
            row = group["days"][day]
            result = {"status": row["DISPLAY_STATUS"],
                      "status_label": row["PRESENTATION_STATUS"]}
            if row["DISPLAY_STATUS"] != "NOT_COMPUTED":
                result.update(ame=number(row, "AME_PP"),
                              lower=number(row, "CI95_LOWER_PP"),
                              upper=number(row, "CI95_UPPER_PP"),
                              p=number(row, "P_AME"),
                              before=number(row, "WEIGHTED_P_BEFORE"),
                              after=number(row, "WEIGHTED_P_AFTER"),
                              occasions=int(row["N_ELIGIBLE"]),
                              households=int(row["N_HOUSEHOLDS_ELIGIBLE"]))
            item["days"][day] = result
        payload[term] = item
    return payload


def plot_interactive(groups: dict) -> None:
    options = []
    for vehicle in VEHICLE_ORDER:
        choices = [(term, group) for term, group in groups.items() if group["vehicle"] == vehicle]
        if not choices:
            continue
        options.append(f'<optgroup label="{html.escape(VEHICLES[vehicle][0])}">')
        for term, group in choices:
            selected = " selected" if term == DEFAULT_TERM else ""
            options.append(f'<option value="{html.escape(term)}"{selected}>'
                           f'{html.escape(group["title"])}</option>')
        options.append("</optgroup>")
    payload = json.dumps(web_payload(groups), ensure_ascii=False).replace("<", "\\u003c")
    page = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Household Vehicle Choice | V1 AME explorer</title>
<style>
:root { color-scheme: light; --ink:#1d2c37; --muted:#586875; --line:#dce4e9; --blue:#286b9c; --orange:#d17931; }
* { box-sizing:border-box; }
body { margin:0; background:#fff; color:var(--ink); font-family:Arial,Helvetica,sans-serif; }
.page { max-width:1200px; margin:0 auto; padding:24px 32px 32px; }
.masthead { border-bottom:1px solid var(--line); padding-bottom:16px; }
h1 { margin:0; font-size:clamp(28px,2.4vw,36px); letter-spacing:-.025em; font-weight:700; }
.subtitle { margin:6px 0 0; color:var(--muted); font-size:16px; }
.controls { padding:17px 0 19px; border-bottom:1px solid var(--line); }
.selector { max-width:710px; }
select { display:block; width:100%; min-height:44px; padding:9px 36px 9px 13px; border:1px solid #b9c7d0; border-radius:6px; background:#fff; color:var(--ink); font:600 15px Arial,Helvetica,sans-serif; }
select:focus-visible { outline:3px solid #88b9d8; outline-offset:2px; }
.analysis { padding-top:20px; }
h2 { margin:0; font-size:clamp(23px,2.1vw,30px); letter-spacing:-.02em; }
.context { margin:7px 0 0; color:var(--muted); font-size:15px; line-height:1.35; }
.metrics,.summaries { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
.metrics { margin-top:17px; }
.metric { min-height:100px; padding:14px 18px 13px; border:1px solid var(--line); border-left:5px solid var(--bar-color); border-radius:6px; background:#fff; }
.metric.weekday { --bar-color:var(--blue); } .metric.weekend { --bar-color:var(--orange); }
.metric-top { display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 12px; }
.day { font-size:15px; font-weight:700; } .status { font-size:12px; color:var(--muted); }
.value { margin-top:6px; font-size:clamp(25px,2.5vw,36px); font-weight:700; line-height:1.08; font-variant-numeric:tabular-nums; }
.interval { margin-top:6px; color:var(--muted); font-size:13px; }
.metric.nonsig .value { color:#536b7a; } .metric.missing .value { font-size:25px; color:#596b77; }
.chart-wrap { margin-top:7px; }
#chart { width:100%; height:clamp(315px,41vh,455px); }
.summaries { margin-top:1px; }
.summary-card { padding:10px 15px 11px; border-top:1px solid var(--line); color:var(--muted); font-size:13px; line-height:1.45; }
.summary-card strong { display:block; color:var(--ink); font-size:13px; margin-bottom:3px; }
.note { margin:16px 0 0; padding:11px 14px; border-left:3px solid #aebcc6; background:#f7f9fa; color:#42535f; font-size:12px; line-height:1.45; }
details { margin-top:13px; color:var(--muted); font-size:12px; }
summary { cursor:pointer; font-weight:700; color:#365b72; }
.detail-copy { max-width:920px; padding:9px 0; line-height:1.5; }
@media (max-width:700px) { .page { padding:18px 16px 24px; } .metrics,.summaries { grid-template-columns:1fr; gap:8px; } .metric { min-height:86px; } #chart { height:360px; } }
@media (max-height:800px) and (min-width:701px) {
  .page { padding-top:12px; } .masthead { padding-bottom:10px; }
  .controls { padding:10px 0 11px; } .analysis { padding-top:12px; }
  .metrics { margin-top:9px; } .metric { min-height:88px; padding:10px 14px; }
  #chart { height:255px; } .note { margin-top:10px; padding:8px 12px; }
}
</style></head><body><main class="page">
<header class="masthead"><h1>Household Vehicle Choice</h1><p class="subtitle">MiD 2023 | Weighted average probability changes</p></header>
<section class="controls" aria-label="Explorer controls">
  <div class="selector"><select id="relationship" aria-label="Context–vehicle relationship">__OPTIONS__</select></div>
</section>
<section class="analysis" aria-live="polite"><h2 id="chart-title"></h2><p class="context" id="contrast"></p></section>
<section class="metrics" aria-label="Average marginal effects">
  <div class="metric weekday" id="metric-weekday"><div class="metric-top"><span class="day">Weekday</span><span class="status" id="status-weekday"></span></div><div class="value" id="value-weekday"></div><div class="interval" id="interval-weekday"></div></div>
  <div class="metric weekend" id="metric-weekend"><div class="metric-top"><span class="day">Weekend / Holiday</span><span class="status" id="status-weekend"></span></div><div class="value" id="value-weekend"></div><div class="interval" id="interval-weekend"></div></div>
</section>
<div class="chart-wrap"><div id="chart" role="img" aria-label="Weekday and weekend probability changes"></div></div>
<section class="summaries" aria-label="Model predictions and eligible samples">
  <div class="summary-card"><strong>Weekday</strong><span id="summary-weekday"></span></div>
  <div class="summary-card"><strong>Weekend / Holiday</strong><span id="summary-weekend"></span></div>
</section>
<p class="note">__NOTE__</p>
<details><summary>Statistical and screening details</summary><div class="detail-copy" id="detail-copy"></div></details>
</main><script>__PLOTLY_JS__</script><script>
const items = __DATA__;
const colors = {WEEKDAY:"#286b9c", WEEKEND:"#d17931"};
const dayLabels = {WEEKDAY:"Weekday", WEEKEND:"Weekend / Holiday"};
const count = n => new Intl.NumberFormat("en-US").format(n);
const signed = n => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(2);
const pText = p => p < 0.001 ? "p < 0.001" : "p = " + p.toFixed(4);
const percent = p => (100 * p).toFixed(1) + "%";
function renderCard(day, row) {
  const key = day === "WEEKDAY" ? "weekday" : "weekend";
  const card = document.getElementById("metric-" + key);
  card.classList.toggle("nonsig", row.status === "NON_SIGNIFICANT");
  card.classList.toggle("missing", row.status === "NOT_COMPUTED");
  document.getElementById("status-" + key).textContent = row.status_label;
  document.getElementById("value-" + key).textContent = row.status === "NOT_COMPUTED" ? "Not assessed" : signed(row.ame) + " pp";
  document.getElementById("interval-" + key).textContent = row.status === "NOT_COMPUTED"
    ? "Outside initial AME screening criteria."
    : "95% CI [" + signed(row.lower) + ", " + signed(row.upper) + "] pp · " + pText(row.p);
  document.getElementById("summary-" + key).textContent = row.status === "NOT_COMPUTED"
    ? "Model-predicted probability and eligible sample: not assessed."
    : "Model-predicted probability: " + percent(row.before) + " before → " + percent(row.after)
      + " after · " + count(row.occasions) + " eligible occasions · " + count(row.households) + " households";
}
function render() {
  const item = items[document.getElementById("relationship").value];
  const limit = item.limit;
  document.getElementById("chart-title").textContent = item.chart_title;
  document.getElementById("contrast").textContent = item.contrast;
  const traces = [], annotations = [];
  for (const day of ["WEEKDAY", "WEEKEND"]) {
    const row = item.days[day], label = dayLabels[day];
    renderCard(day, row);
    if (row.status === "NOT_COMPUTED") {
      traces.push({type:"bar", x:[label], y:[null], showlegend:false, hoverinfo:"skip"});
      annotations.push({x:label, y:0.72*limit, xref:"x", yref:"y", text:"Not assessed", showarrow:false,
                        font:{size:15, color:"#667683"}});
      continue;
    }
    const hover = "<b>" + label + "</b><br>" + item.contrast
      + "<br>Weighted AME: " + signed(row.ame) + " pp"
      + "<br>95% CI: [" + signed(row.lower) + ", " + signed(row.upper) + "] pp"
      + "<br>AME " + pText(row.p)
      + "<br>Eligible occasions: " + count(row.occasions)
      + "<br>Eligible households: " + count(row.households)
      + "<br>Model-predicted probability before: " + percent(row.before)
      + "<br>Model-predicted probability after: " + percent(row.after) + "<extra></extra>";
    traces.push({type:"bar", x:[label], y:[row.ame], width:0.46, showlegend:false,
      marker:{color:colors[day], opacity:row.status === "NON_SIGNIFICANT" ? 0.48 : 1},
      hovertemplate:hover});
  }
  const layout = {autosize:true, showlegend:false, bargap:0.56, paper_bgcolor:"white", plot_bgcolor:"white",
    margin:{l:78,r:22,t:12,b:54}, font:{family:"Arial, Helvetica, sans-serif", color:"#243541", size:13},
    xaxis:{categoryorder:"array", categoryarray:["Weekday","Weekend / Holiday"], fixedrange:true,
           showgrid:false, tickfont:{size:15,color:"#243541"}},
    yaxis:{range:[-limit,limit], fixedrange:true, title:{text:"Probability change (pp)",standoff:10},
           zeroline:true, zerolinecolor:"#263b49", zerolinewidth:2,
           showgrid:true, gridcolor:"#e7ecef", ticksuffix:" pp"},
    annotations:annotations, hoverlabel:{bgcolor:"white", font:{size:13}, align:"left"}};
  Plotly.react("chart", traces, layout, {responsive:true, displaylogo:false, displayModeBar:"hover",
    modeBarButtons:[["toImage"]], toImageButtonOptions:{format:"png",filename:"ame_v1_comparison",scale:3}});
  document.getElementById("detail-copy").textContent =
    "This relationship appears because at least one available V1 AME has a nominal p-value below 0.05. "
    + "An unassessed counterpart was outside the initial coefficient-significance screening and has no AME estimate. "
    + "The contrasts use model-predicted probabilities, not observed choice shares. "
    + "The difference between weekday and weekend estimates has not been formally tested.";
}
document.getElementById("relationship").addEventListener("change",render);
const query = new URLSearchParams(window.location.search);
if (Object.prototype.hasOwnProperty.call(items, query.get("relationship")))
  document.getElementById("relationship").value = query.get("relationship");
render();
</script></body></html>'''
    page = (page.replace("__OPTIONS__", "\n".join(options))
            .replace("__NOTE__", html.escape(NOTE))
            .replace("__PLOTLY_JS__", get_plotlyjs())
            .replace("__DATA__", payload))
    (POST_DIR / "ame_v1_comparison.html").write_text(page, encoding="utf-8")


def main() -> None:
    records, groups, computed_count, significant_count = select_results()
    plot_interactive(groups)
    print(f"V1 successful context first differences: {computed_count}")
    print(f"Nominally significant estimates (P_AME < 0.05): {significant_count}")
    print(f"Selected relationships: {len(groups)}; comparison records: {len(records)}")
    print("Comparison statuses:", {status: sum(row["DISPLAY_STATUS"] == status for row in records)
                                  for status in ("SIGNIFICANT", "NON_SIGNIFICANT", "NOT_COMPUTED")})
    print("Saved:", POST_DIR / "ame_v1_comparison.html")


if __name__ == "__main__":
    main()
