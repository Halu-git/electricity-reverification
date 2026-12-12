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
from __future__ import annotations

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
