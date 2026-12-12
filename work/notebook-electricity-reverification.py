import re
# nb_electricity_reverification (Fabric Notebook, PySpark)
# Bronze snapshot -> Silver -> verification gate -> Gold (Delta)
"""Electricity-mix core logic (P1 local implementation).

Designed to be copied into Fabric Notebooks with minimal changes:
all file paths are arguments, and every function takes/returns pandas
DataFrames. Units are TWh unless a column name says otherwise.

Classification policy (P0, Metric V1):
- Only the 9 individual sources enter Silver.
- Aggregate rows (Fossil/Renewables/Clean/Total generation/...) are
  kept separately for verification only.
- Demand / Net imports are not generation and are explicitly excluded
  from generation sums (kept separately for the Demand identity check).
- A missing individual-source row for an area-year is treated as 0 TWh
  (verified in P0: aggregates still reconcile within rounding).
"""

import numpy as np
import pandas as pd

INDIVIDUAL_SOURCES = [
    "Coal", "Gas", "Other fossil",
    "Hydro", "Wind", "Solar", "Bioenergy", "Other renewables",
    "Nuclear",
]
FOSSIL_SOURCES = ["Coal", "Gas", "Other fossil"]
RENEWABLE_SOURCES = ["Hydro", "Wind", "Solar", "Bioenergy", "Other renewables"]
FOCUS_AREAS = ["World", "China", "United States", "India", "EU", "Germany", "Japan"]

BOOL_COLS = ["is_aggregate", "is_generation", "included_in_silver",
             "renewable_flag", "nuclear_flag", "fossil_flag", "clean_flag"]


def _to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def load_master(path) -> pd.DataFrame:
    master = pd.read_csv(path)
    for c in BOOL_COLS:
        master[c] = _to_bool(master[c])
    return master


def load_bronze(path) -> pd.DataFrame:
    """Load the Ember CSV as-is (Bronze). No filtering here."""
    return pd.read_csv(path)


def _category(row) -> str:
    if row["fossil_flag"]:
        return "fossil"
    if row["renewable_flag"]:
        return "renewable"
    if row["nuclear_flag"]:
        return "nuclear"
    return "other"


def build_silver(bronze: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Apply the classification master; keep only included_in_silver rows."""
    m = master.set_index("source_code")
    df = bronze.copy()
    df["source_code"] = df["Electricity source"]
    df["included_in_silver"] = df["source_code"].map(m["included_in_silver"]).fillna(False)
    silver = df[df["included_in_silver"]].copy()
    silver["category"] = silver["source_code"].map(
        {code: _category(m.loc[code]) for code in m.index})
    silver = silver.rename(columns={
        "Area": "area", "ISO 3 code": "iso3", "Year": "year",
        "Area type": "area_type", "Generation (TWh)": "generation_twh",
        "Share of generation (%)": "share_pct",
        "Emissions (MtCO2e)": "emissions_mtco2e",
        "Emissions intensity (gCO2e/kWh)": "intensity_gco2e_kwh",
    })
    cols = ["area", "iso3", "area_type", "year", "source_code", "category",
            "generation_twh", "share_pct", "emissions_mtco2e",
            "intensity_gco2e_kwh"]
    return silver[cols].reset_index(drop=True)


def build_aggregate_check(bronze: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Rows excluded from Silver (aggregates + Demand/Net imports),
    retained only for verification."""
    included = set(master.loc[master["included_in_silver"], "source_code"])
    df = bronze[~bronze["Electricity source"].isin(included)].copy()
    df = df.rename(columns={
        "Area": "area", "Year": "year", "Area type": "area_type",
        "Electricity source": "source_code",
        "Generation (TWh)": "generation_twh",
        "Share of generation (%)": "share_pct",
        "Emissions (MtCO2e)": "emissions_mtco2e",
        "Emissions intensity (gCO2e/kWh)": "intensity_gco2e_kwh",
    })
    cols = ["area", "area_type", "year", "source_code", "generation_twh",
            "share_pct", "emissions_mtco2e", "intensity_gco2e_kwh"]
    return df[cols].reset_index(drop=True)


def build_gold_mix(silver: pd.DataFrame, aggregate: pd.DataFrame) -> pd.DataFrame:
    """Area-year mix (Gold): totals derived from the 9 individual sources.

    The area-year universe comes from the Total generation aggregate rows
    so coverage matches the source file; missing individual rows = 0.
    Demand / Net imports / emissions / intensity are joined from the
    aggregate rows for reference and checks, never summed into generation.
    """
    piv = (silver.pivot_table(index=["area", "area_type", "year"],
                              columns="source_code", values="generation_twh",
                              aggfunc="sum")
           .reset_index())
    for src in INDIVIDUAL_SOURCES:
        if src not in piv.columns:
            piv[src] = 0.0
    piv[INDIVIDUAL_SOURCES] = piv[INDIVIDUAL_SOURCES].fillna(0.0)

    total_rows = aggregate[aggregate["source_code"] == "Total generation"][
        ["area", "area_type", "year", "generation_twh",
         "emissions_mtco2e", "intensity_gco2e_kwh"]].rename(columns={
             "generation_twh": "total_generation_agg_twh",
             "emissions_mtco2e": "emissions_mtco2e",
             "intensity_gco2e_kwh": "intensity_gco2e_kwh"})
    gold = total_rows.merge(piv, on=["area", "area_type", "year"], how="left")
    gold[INDIVIDUAL_SOURCES] = gold[INDIVIDUAL_SOURCES].fillna(0.0)

    gold["total_twh"] = gold[INDIVIDUAL_SOURCES].sum(axis=1)
    gold["fossil_twh"] = gold[FOSSIL_SOURCES].sum(axis=1)
    gold["renewable_twh"] = gold[RENEWABLE_SOURCES].sum(axis=1)
    gold["nuclear_twh"] = gold["Nuclear"]
    gold["clean_twh"] = gold["renewable_twh"] + gold["nuclear_twh"]
    gold["wind_solar_twh"] = gold["Wind"] + gold["Solar"]
    gold["residual_o_twh"] = gold["total_generation_agg_twh"] - (
        gold["fossil_twh"] + gold["clean_twh"])
    for name in ["fossil", "renewable", "nuclear", "clean"]:
        gold[f"{name}_share_pct"] = np.where(
            gold["total_twh"] > 0,
            gold[f"{name}_twh"] / gold["total_twh"] * 100, np.nan)

    for src, col in [("Demand", "demand_twh"), ("Net imports", "net_imports_twh")]:
        ref = aggregate[aggregate["source_code"] == src][
            ["area", "year", "generation_twh"]].rename(
                columns={"generation_twh": col})
        gold = gold.merge(ref, on=["area", "year"], how="left")
    return gold.sort_values(["area", "year"]).reset_index(drop=True)


def decompose(mix: pd.DataFrame, areas, year_start: int, year_end: int,
              unstable_abs_twh: float = 1.0) -> pd.DataFrame:
    """Period decomposition with replacement rates.

    Replacement rate is defined only when delta_total > 0. When
    0 < delta_total < unstable_abs_twh the rate is arithmetically
    defined but flagged unstable (tiny denominator).
    """
    rows = []
    idx = mix.set_index(["area", "year"])
    for area in areas:
        base = {"area": area, "year_start": year_start, "year_end": year_end}
        if (area, year_start) not in idx.index or (area, year_end) not in idx.index:
            rows.append({**base, "typology": "判定対象外",
                         "judgment": "判定対象外（欠測）"})
            continue
        a, b = idx.loc[(area, year_start)], idx.loc[(area, year_end)]
        d = {k: float(b[f"{k}_twh"] - a[f"{k}_twh"])
             for k in ["total", "demand", "renewable", "wind_solar",
                       "nuclear", "clean", "fossil"]}
        d_total = d["total"]
        rate = d["clean"] / d_total * 100 if d_total > 0 else np.nan
        rate_ren = d["renewable"] / d_total * 100 if d_total > 0 else np.nan
        if d_total > 0 and d["fossil"] > 0.01:
            typology, judgment = "化石増型", "化石増"
        elif d_total > 0 and d["fossil"] < -0.01:
            typology, judgment = "化石減・総増型", "化石減"
        elif d_total > 0:
            typology, judgment = "化石横ばい型", "化石横ばい"
        else:
            typology = "総発電減型"
            judgment = "化石減" if d["fossil"] < -0.01 else (
                "化石増" if d["fossil"] > 0.01 else "化石横ばい")
        rows.append({
            **base,
            "total_start_twh": float(a["total_twh"]),
            "total_end_twh": float(b["total_twh"]),
            "delta_total_twh": d_total,
            "delta_demand_twh": d["demand"],
            "delta_renewable_twh": d["renewable"],
            "delta_wind_solar_twh": d["wind_solar"],
            "delta_nuclear_twh": d["nuclear"],
            "delta_clean_twh": d["clean"],
            "delta_fossil_twh": d["fossil"],
            "replacement_rate_pct": rate,
            "renewable_replacement_rate_pct": rate_ren,
            "rate_unstable_flag": bool(0 < d_total < unstable_abs_twh),
            "typology": typology, "judgment": judgment,
        })
    return pd.DataFrame(rows)


def typology_all_areas(mix: pd.DataFrame, all_areas,
                       year_start: int = 2015, year_end: int = 2024) -> pd.DataFrame:
    """Typology for every area in the file (countries + aggregates)."""
    return decompose(mix, list(all_areas), year_start, year_end)


def e1_definition_sensitivity(mix: pd.DataFrame, areas=FOCUS_AREAS,
                              year_start: int = 2015, year_end: int = 2024) -> pd.DataFrame:
    """E1: renewable-only vs clean (renewable+nuclear), same data/period."""
    dec = decompose(mix, areas, year_start, year_end)
    out = dec[["area", "year_start", "year_end", "delta_total_twh",
               "delta_renewable_twh", "delta_nuclear_twh", "delta_clean_twh",
               "delta_fossil_twh", "renewable_replacement_rate_pct",
               "replacement_rate_pct", "judgment"]].copy()
    out["definition_gap_pt"] = (out["replacement_rate_pct"]
                                - out["renewable_replacement_rate_pct"])
    out["experiment"] = "E1_definition_sensitivity"
    return out


def e2_estimate_inclusion(mix: pd.DataFrame, areas=FOCUS_AREAS) -> pd.DataFrame:
    """E2: with vs without the 2025 estimate year, same definitions.

    This is NOT a data-vintage comparison (E4, not yet possible);
    it only shows what adding the estimate year does to the conclusion.
    """
    frames = []
    for (y0, y1, label) in [(2015, 2024, "excl_2025_estimate"),
                            (2015, 2025, "incl_2025_estimate"),
                            (2024, 2025, "single_year_2024_2025_estimate")]:
        dec = decompose(mix, areas, y0, y1)
        dec["scope"] = label
        dec["experiment"] = "E2_estimate_inclusion"
        frames.append(dec)
    return pd.concat(frames, ignore_index=True)


"""Verification suite with FAIL/WARN separation (P0 policy).

FAIL = data-quality / calculation inconsistency -> gate stops the pipeline.
WARN = conclusion change (judgment reversal, typology change, row-count
change) -> recorded, pipeline continues.
SKIP = comparison baseline not supplied (first run).
"""

import numpy as np
import pandas as pd


TOL_TWH = 0.01
TOL_SHARE_PT = 0.1


def _row(test_id, label, severity, status, actual, expected, tolerance, note=""):
    return {"test_id": test_id, "label": label, "severity": severity,
            "status": status, "actual": actual, "expected": expected,
            "tolerance": tolerance, "note": note}


def run_verification(bronze, master, silver, aggregate, mix, decomposition,
                     fixture: dict | None = None,
                     previous_decomposition: pd.DataFrame | None = None,
                     expected_row_count: int | None = None) -> pd.DataFrame:
    rows = []

    # V01 duplicate keys
    dup = int(bronze.duplicated(subset=["Area", "Year", "Electricity source"]).sum())
    rows.append(_row("V01", "重複キー", "FAIL",
                     "PASS" if dup == 0 else "FAIL", dup, 0, 0,
                     "Area×Year×Electricity source"))

    # V02 unregistered source codes
    unreg = sorted(set(bronze["Electricity source"]) - set(master["source_code"]))
    rows.append(_row("V02", "未登録電源コード", "FAIL",
                     "PASS" if not unreg else "FAIL", len(unreg), 0, 0,
                     ",".join(unreg)))

    # V03 aggregate contamination of Silver
    bad_master = master[master["included_in_silver"]
                        & ~master["source_code"].isin(INDIVIDUAL_SOURCES)]
    bad_silver = sorted(set(silver["source_code"]) - set(INDIVIDUAL_SOURCES))
    rows.append(_row("V03", "集計行混入", "FAIL",
                     "PASS" if bad_master.empty and not bad_silver else "FAIL",
                     len(bad_master) + len(bad_silver), 0, 0,
                     "master混入=" + ",".join(bad_master["source_code"])
                     + " silver混入=" + ",".join(bad_silver)))

    # V04 double counting: Silver sum vs Total generation aggregate
    silver_sum = (silver.groupby(["area", "year"])["generation_twh"].sum()
                  .rename("silver_sum"))
    total_agg = (aggregate[aggregate["source_code"] == "Total generation"]
                 .set_index(["area", "year"])["generation_twh"]
                 .rename("total_agg"))
    joined = pd.concat([silver_sum, total_agg], axis=1, join="inner")
    max_double = float((joined["silver_sum"] - joined["total_agg"]).abs().max())
    rows.append(_row("V04", "二重計上（Silver合計 vs 総発電）", "FAIL",
                     "PASS" if max_double <= TOL_TWH else "FAIL",
                     round(max_double, 6), 0, TOL_TWH, "最大絶対差 TWh"))

    # V05 aggregate-integrity group
    sub = {}
    sub["total_vs_sum9"] = float(
        (mix["total_generation_agg_twh"] - mix["total_twh"]).abs().max())
    sub["fossil_clean_vs_total"] = float(
        (mix["fossil_twh"] + mix["clean_twh"] - mix["total_twh"]).abs().max())
    for agg_name, col in [("Fossil", "fossil_twh"), ("Renewables", "renewable_twh"),
                          ("Clean", "clean_twh")]:
        ref = (aggregate[aggregate["source_code"] == agg_name]
               .set_index(["area", "year"])["generation_twh"])
        derived = mix.set_index(["area", "year"])[col]
        both = pd.concat([ref.rename("agg"), derived.rename("der")],
                         axis=1, join="inner")
        sub[f"agg_{agg_name}"] = float((both["agg"] - both["der"]).abs().max())
    share_sum = (silver.groupby(["area", "year"])["share_pct"].sum()
                 .rename("share_sum"))
    share_joined = pd.concat([share_sum, total_agg], axis=1, join="inner")
    big = share_joined[share_joined["total_agg"] >= 1.0]
    sub["share_sum_dev_pt"] = float((big["share_sum"] - 100).abs().max())
    n_excluded_share = int((share_joined["total_agg"] < 1.0).sum())
    ok = (max(v for k, v in sub.items() if k != "share_sum_dev_pt") <= TOL_TWH
          and sub["share_sum_dev_pt"] <= TOL_SHARE_PT)
    rows.append(_row("V05", "集計整合グループ", "FAIL",
                     "PASS" if ok else "FAIL",
                     round(max(sub.values()), 6), 0, TOL_TWH,
                     "; ".join(f"{k}={v:.6f}" for k, v in sub.items())
                     + f"; 構成比検査は総発電>=1TWhの{len(big)}地域年"
                     f"（<{1}TWhの{n_excluded_share}地域年は丸め支配のため除外）"))

    # V06 residual O
    max_resid = float(mix["residual_o_twh"].abs().max())
    rows.append(_row("V06", "残差O（総-(化石+クリーン)）", "FAIL",
                     "PASS" if max_resid <= TOL_TWH else "FAIL",
                     round(max_resid, 6), 0, TOL_TWH, "最大絶対値 TWh"))

    # V07 delta identity
    dec = decomposition.dropna(subset=["delta_total_twh"])
    max_ident = float((dec["delta_fossil_twh"]
                       - (dec["delta_total_twh"] - dec["delta_clean_twh"])
                       ).abs().max()) if len(dec) else 0.0
    rows.append(_row("V07", "ΔF恒等式 Δ化石=Δ総-Δクリーン", "FAIL",
                     "PASS" if max_ident <= TOL_TWH else "FAIL",
                     round(max_ident, 6), 0, TOL_TWH, "最大絶対差 TWh"))

    # V08 replacement-rate domain
    domain_bad = dec[(dec["delta_total_twh"] <= 0)
                     & dec["replacement_rate_pct"].notna()]
    corr_bad = dec[(dec["delta_total_twh"] > 0) & (
        ((dec["replacement_rate_pct"] > 100) & (dec["delta_fossil_twh"] > TOL_TWH))
        | ((dec["replacement_rate_pct"] < 100) & (dec["delta_fossil_twh"] < -TOL_TWH)))]
    rows.append(_row("V08", "置換率定義域・判定対応", "FAIL",
                     "PASS" if domain_bad.empty and corr_bad.empty else "FAIL",
                     len(domain_bad) + len(corr_bad), 0, 0,
                     "Δ総<=0で率あり / 率100%とΔ化石符号の不一致"))

    # V09 Demand identity + exclusion
    demand = (aggregate[aggregate["source_code"] == "Demand"]
              .set_index(["area", "year"])["generation_twh"])
    netimp = (aggregate[aggregate["source_code"] == "Net imports"]
              .set_index(["area", "year"])["generation_twh"])
    did = pd.concat([demand.rename("demand"), total_agg, netimp.rename("net")],
                    axis=1, join="inner")
    max_demand = float((did["demand"] - did["total_agg"] - did["net"]).abs().max())
    leaked = sorted(set(silver["source_code"]) & {"Demand", "Net imports"})
    rows.append(_row("V09", "Demand取り違え（需要=総発電+純輸入、Silver除外）",
                     "FAIL",
                     "PASS" if max_demand <= TOL_TWH and not leaked else "FAIL",
                     round(max_demand, 6), 0, TOL_TWH,
                     f"恒等式最大差TWh; Silver混入={','.join(leaked)}"))

    # V10 coverage of required area-years
    missing = []
    mix_idx = set(zip(mix["area"], mix["year"]))
    for area in FOCUS_AREAS:
        for year in range(2015, 2026):
            if (area, year) not in mix_idx:
                missing.append(f"{area}:{year}")
    cov = {y: int(mix[mix["year"] == y]["area"].nunique())
           for y in (2015, 2024, 2025)}
    rows.append(_row("V10", "カバレッジ欠落（主要対象2015-2025）", "FAIL",
                     "PASS" if not missing else "FAIL",
                     len(missing), 0, 0,
                     f"地域数2015={cov[2015]} 2024={cov[2024]} 2025={cov[2025]}; "
                     + ",".join(missing)))

    # V11 fixed-fixture headline regression
    if fixture:
        actuals = _fixture_actuals(mix)
        diffs = {k: abs(actuals[k] - v) for k, v in fixture.items()
                 if k in actuals}
        tol = {k: (0.05 if k.endswith("_pct") else 0.6) for k in fixture}
        bad = {k: round(d, 4) for k, d in diffs.items() if d > tol[k]}
        rows.append(_row("V11", "固定フィクスチャ看板数値回帰", "FAIL",
                         "PASS" if not bad else "FAIL",
                         len(bad), 0, 0,
                         "不一致=" + str(bad) if bad else
                         f"{len(diffs)}件すべて許容内（率±0.05pt、量±0.6TWh）"))
    else:
        rows.append(_row("V11", "固定フィクスチャ看板数値回帰", "FAIL",
                         "SKIP", "", "", "", "フィクスチャ未指定"))

    # W01/W02 conclusion-change warnings vs previous run
    if previous_decomposition is not None:
        cur = decomposition.set_index("area")
        prev = previous_decomposition.set_index("area")
        common = cur.index.intersection(prev.index)
        rev = [a for a in common
               if cur.loc[a, "judgment"] != prev.loc[a, "judgment"]]
        rows.append(_row("W01", "判定反転", "WARN",
                         "WARN" if rev else "PASS", len(rev), 0, 0,
                         ",".join(rev)))
        typ = [a for a in common
               if cur.loc[a, "typology"] != prev.loc[a, "typology"]]
        rows.append(_row("W02", "類型変化", "WARN",
                         "WARN" if typ else "PASS", len(typ), 0, 0,
                         ",".join(typ)))
    else:
        rows.append(_row("W01", "判定反転", "WARN", "SKIP", "", "", "",
                         "前回結果なし（初回）"))
        rows.append(_row("W02", "類型変化", "WARN", "SKIP", "", "", "",
                         "前回結果なし（初回）"))

    # W03 row-count change
    if expected_row_count is not None:
        changed = len(bronze) != expected_row_count
        rows.append(_row("W03", "行数変化", "WARN",
                         "WARN" if changed else "PASS",
                         len(bronze), expected_row_count, 0,
                         "版更新の可能性。FAILにはしない"))
    else:
        rows.append(_row("W03", "行数変化", "WARN", "SKIP", len(bronze),
                         "", "", "基準行数未指定"))

    return pd.DataFrame(rows)


def _fixture_actuals(mix: pd.DataFrame) -> dict:
    """Headline values for the fixed fixture (feasibility.md snapshot)."""
    idx = mix.set_index(["area", "year"])
    world_dec = decompose(mix, ["World"], 2015, 2024).iloc[0]
    world_2425 = decompose(mix, ["World"], 2024, 2025).iloc[0]
    return {
        "world_renewable_share_2015_pct": float(idx.loc[("World", 2015), "renewable_share_pct"]),
        "world_renewable_share_2024_pct": float(idx.loc[("World", 2024), "renewable_share_pct"]),
        "world_fossil_2015_twh": float(idx.loc[("World", 2015), "fossil_twh"]),
        "world_fossil_2024_twh": float(idx.loc[("World", 2024), "fossil_twh"]),
        "world_replacement_rate_2015_2024_pct": float(world_dec["replacement_rate_pct"]),
        "world_renewable_rate_2015_2024_pct": float(world_dec["renewable_replacement_rate_pct"]),
        "world_replacement_rate_2024_2025_pct": float(world_2425["replacement_rate_pct"]),
        "world_delta_fossil_2024_2025_twh": float(world_2425["delta_fossil_twh"]),
    }


FIXTURE = {
    "world_renewable_share_2015_pct": 22.9,
    "world_renewable_share_2024_pct": 31.8,
    "world_fossil_2015_twh": 16011,
    "world_fossil_2024_twh": 18446,
    "world_replacement_rate_2015_2024_pct": 65.5,
    "world_renewable_rate_2015_2024_pct": 62.1,
    "world_replacement_rate_2024_2025_pct": 105.6,
    "world_delta_fossil_2024_2025_twh": -48,
}


def gate(results: pd.DataFrame) -> None:
    """Raise if any FAIL; WARN/SKIP do not stop the pipeline."""
    failed = results[results["status"] == "FAIL"]
    if not failed.empty:
        raise RuntimeError(
            f"verification failed: {len(failed)} case(s) FAIL: "
            + ", ".join(failed["test_id"]))


# ===== Fabric main: ingest check -> silver -> verification gate -> gold =====
# Lakehouse Files layout:
#   Files/bronze/ember/as_of=2026-12-10/ember_generation_yearly_global.csv
#   Files/ref/classification-master.csv
BRONZE_PATH = "/lakehouse/default/Files/bronze/ember/as_of=2026-12-10/ember_generation_yearly_global.csv"
MASTER_PATH = "/lakehouse/default/Files/ref/classification-master.csv"
EXPECTED_ROWS = 104169
PERIODS = [(2000,2010),(2010,2020),(2015,2024),(2020,2024),(2015,2025),(2024,2025)]

master = load_master(MASTER_PATH)
bronze = load_bronze(BRONZE_PATH)
silver = build_silver(bronze, master)
aggregate = build_aggregate_check(bronze, master)
mix = build_gold_mix(silver, aggregate)
dec_focus = decompose(mix, FOCUS_AREAS, 2015, 2024)
results = run_verification(bronze, master, silver, aggregate, mix, dec_focus,
                           fixture=FIXTURE, expected_row_count=EXPECTED_ROWS)
print(results[["test_id","severity","status"]].to_string(index=False))

def save_delta(df, table):
    df = df.copy()
    df.columns = [re.sub(r"[ ,;{}()\n\t=]+", "_", str(c)).strip("_") for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    spark.createDataFrame(df).write.format("delta").mode("overwrite").saveAsTable(table)
    print("saved", table, len(df))

# Save verification results first, then gate: on FAIL the notebook raises
# and Gold tables are NOT overwritten.
save_delta(results, "test_results")
gate(results)

dec_all = pd.concat([decompose(mix, FOCUS_AREAS, y0, y1) for y0,y1 in PERIODS], ignore_index=True)
save_delta(mix[mix["area"].isin(FOCUS_AREAS)], "gold_area_year_mix")
save_delta(dec_all, "gold_period_decomposition")
save_delta(typology_all_areas(mix, sorted(bronze["Area"].unique())), "gold_typology")
save_delta(e1_definition_sensitivity(mix), "gold_e1_definition_sensitivity")
save_delta(e2_estimate_inclusion(mix), "gold_e2_estimate_inclusion")
print("ALL PASS - gold tables updated")
