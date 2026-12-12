"""Verification suite with FAIL/WARN separation (P0 policy).

FAIL = data-quality / calculation inconsistency -> gate stops the pipeline.
WARN = conclusion change (judgment reversal, typology change, row-count
change) -> recorded, pipeline continues.
SKIP = comparison baseline not supplied (first run).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from electricity_core import FOCUS_AREAS, INDIVIDUAL_SOURCES, decompose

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
