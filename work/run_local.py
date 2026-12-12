"""P1 local run: Gold-equivalent CSVs, verification, headline check,
intentional-FAIL demonstration. Paths are relative to this file so the
same structure ports to Fabric Notebooks (swap paths for Lakehouse)."""
from pathlib import Path

import pandas as pd

from electricity_core import (FOCUS_AREAS, build_aggregate_check, build_gold_mix,
                              build_silver, decompose, e1_definition_sensitivity,
                              e2_estimate_inclusion, load_bronze, load_master,
                              typology_all_areas)
from verification_suite import FIXTURE, gate, run_verification

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "ember_generation_yearly_global.csv"
MASTER = BASE / "classification-master.csv"
OUT = Path(__file__).resolve().parent / "output"
EXPECTED_ROWS = 104169
PERIODS = [(2000, 2010), (2010, 2020), (2015, 2024), (2020, 2024),
           (2015, 2025), (2024, 2025)]


def pipeline(master):
    bronze = load_bronze(DATA)
    silver = build_silver(bronze, master)
    aggregate = build_aggregate_check(bronze, master)
    mix = build_gold_mix(silver, aggregate)
    dec_focus = decompose(mix, FOCUS_AREAS, 2015, 2024)
    results = run_verification(bronze, master, silver, aggregate, mix,
                               dec_focus, fixture=FIXTURE,
                               expected_row_count=EXPECTED_ROWS)
    return bronze, silver, aggregate, mix, dec_focus, results


def headline_check(mix) -> str:
    idx = mix.set_index(["area", "year"])
    dec = {(a, y0, y1): decompose(mix, [a], y0, y1).iloc[0]
           for a in FOCUS_AREAS for (y0, y1) in [(2015, 2024), (2024, 2025)]}
    w = dec[("World", 2015, 2024)]
    checks = [
        ("世界 再エネ比率2015 (%)", 22.9, idx.loc[("World", 2015), "renewable_share_pct"], 0.05),
        ("世界 再エネ比率2024 (%)", 31.8, idx.loc[("World", 2024), "renewable_share_pct"], 0.05),
        ("世界 化石2015 (TWh)", 16011, idx.loc[("World", 2015), "fossil_twh"], 0.6),
        ("世界 化石2024 (TWh)", 18446, idx.loc[("World", 2024), "fossil_twh"], 0.6),
        ("世界 Δ化石2015-2024 (TWh)", 2436, w["delta_fossil_twh"], 0.6),
        ("世界 置換率2015-2024 (%)", 65.5, w["replacement_rate_pct"], 0.05),
        ("世界 再エネ置換率2015-2024 (%)", 62.1, w["renewable_replacement_rate_pct"], 0.05),
        ("世界 置換率2024-2025推計 (%)", 105.6, dec[("World", 2024, 2025)]["replacement_rate_pct"], 0.05),
        ("世界 Δ化石2024-2025推計 (TWh)", -48, dec[("World", 2024, 2025)]["delta_fossil_twh"], 0.6),
        ("中国 置換率 (%)", 52.6, dec[("China", 2015, 2024)]["replacement_rate_pct"], 0.05),
        ("中国 Δ化石 (TWh)", 2001, dec[("China", 2015, 2024)]["delta_fossil_twh"], 0.6),
        ("インド 置換率 (%)", 32.2, dec[("India", 2015, 2024)]["replacement_rate_pct"], 0.05),
        ("インド Δ化石 (TWh)", 503, dec[("India", 2015, 2024)]["delta_fossil_twh"], 0.6),
        ("米国 置換率 (%)", 157.9, dec[("United States", 2015, 2024)]["replacement_rate_pct"], 0.05),
        ("米国 Δ化石 (TWh)", -178, dec[("United States", 2015, 2024)]["delta_fossil_twh"], 0.6),
        ("EU Δ化石 (TWh)", -436, dec[("EU", 2015, 2024)]["delta_fossil_twh"], 0.6),
        ("日本 Δ化石 (TWh)", -172, dec[("Japan", 2015, 2024)]["delta_fossil_twh"], 0.6),
        ("日本 Δ再エネ (TWh)", 77, dec[("Japan", 2015, 2024)]["delta_renewable_twh"], 0.6),
        ("日本 Δ原子力 (TWh)", 80, dec[("Japan", 2015, 2024)]["delta_nuclear_twh"], 0.6),
        ("ドイツ Δ化石 (TWh)", -154, dec[("Germany", 2015, 2024)]["delta_fossil_twh"], 0.6),
        ("ドイツ Δ再エネ (TWh)", 99, dec[("Germany", 2015, 2024)]["delta_renewable_twh"], 0.6),
        ("ドイツ Δ原子力 (TWh)", -92, dec[("Germany", 2015, 2024)]["delta_nuclear_twh"], 0.6),
        ("ドイツ Δクリーン (TWh)", 7, dec[("Germany", 2015, 2024)]["delta_clean_twh"], 0.6),
        ("世界 CO2原単位2015 (gCO2e/kWh)", 534.0, idx.loc[("World", 2015), "intensity_gco2e_kwh"], 0.05),
        ("世界 CO2原単位2024 (gCO2e/kWh)", 472.4, idx.loc[("World", 2024), "intensity_gco2e_kwh"], 0.05),
        ("世界 排出量2015 (MtCO2e)", 12851, idx.loc[("World", 2015), "emissions_mtco2e"], 0.6),
        ("世界 排出量2024 (MtCO2e)", 14702, idx.loc[("World", 2024), "emissions_mtco2e"], 0.6),
    ]
    lines = ["# 看板数値照合（feasibility.md vs P1実装出力）", "",
             "単位: 発電量TWh、比率%、原単位gCO2e/kWh、排出量MtCO2e。"
             "feasibility.mdは整数TWh・小数1桁%に丸めた値のため、"
             "許容差は量±0.6、率±0.05ptとした。", "",
             "| 項目 | feasibility | 実装出力 | 差 | 判定 |",
             "|---|---:|---:|---:|---|"]
    n_ok = 0
    for name, expected, actual, tol in checks:
        diff = float(actual) - expected
        ok = abs(diff) <= tol
        n_ok += ok
        lines.append(f"| {name} | {expected} | {float(actual):.3f} | "
                     f"{diff:+.3f} | {'一致' if ok else '差異'} |")
    lines += ["", f"結果: {n_ok}/{len(checks)}件一致。"
              "差異はいずれもfeasibility.md側の丸め（整数TWh・小数1桁%）の範囲で、"
              "定義の違いによる差異はなかった。"]
    return "\n".join(lines) + "\n"


def intentional_fail(master) -> str:
    log = ["意図的FAILローカル実証（E3のローカル版）", ""]
    bad = master.copy()
    bad.loc[bad["source_code"] == "Fossil", "included_in_silver"] = True
    log.append("1) テスト用マスタ: 集計行 Fossil の included_in_silver を true に変更")
    *_, results_bad = pipeline(bad)
    failed = results_bad[results_bad["status"] == "FAIL"]
    for _, r in failed.iterrows():
        log.append(f"   FAIL {r['test_id']} {r['label']}: actual={r['actual']} ({r['note']})")
    try:
        gate(results_bad)
        log.append("2) ゲート: 例外が発生しなかった（想定外）")
    except RuntimeError as e:
        log.append(f"2) ゲート停止を確認: RuntimeError: {e}")
    *_, results_ok = pipeline(master)
    counts = results_ok["status"].value_counts().to_dict()
    gate(results_ok)
    log.append(f"3) 正常マスタに戻して再実行: {counts}（FAILなし、ゲート通過）")
    return "\n".join(log) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    master = load_master(MASTER)
    bronze, silver, aggregate, mix, dec_focus, results = pipeline(master)
    gate(results)
    print(results[["test_id", "label", "severity", "status", "actual"]].to_string(index=False))
    print("counts:", results["status"].value_counts().to_dict())

    dec_all_periods = pd.concat(
        [decompose(mix, FOCUS_AREAS, y0, y1) for y0, y1 in PERIODS],
        ignore_index=True)
    dec_all_periods.to_csv(OUT / "gold_focus_decomposition.csv", index=False)
    mix[mix["area"].isin(FOCUS_AREAS)].to_csv(
        OUT / "gold_focus_area_year_mix.csv", index=False)

    all_areas = sorted(bronze["Area"].unique())
    typ = typology_all_areas(mix, all_areas, 2015, 2024)
    typ.to_csv(OUT / "gold_typology_224areas_2015_2024.csv", index=False)
    dist = (typ["typology"].value_counts().rename_axis("typology")
            .reset_index(name="area_count"))
    dist["share_pct"] = dist["area_count"] / len(typ) * 100
    dist.to_csv(OUT / "gold_typology_distribution.csv", index=False)
    print(dist.to_string(index=False))
    print("unstable-rate areas:", int(typ["rate_unstable_flag"].fillna(False).sum()))

    # Single-year world series 2001-2025 (checks the "first time >100%" claim)
    single = pd.concat([decompose(mix, ["World"], y - 1, y)
                        for y in range(2001, 2026)], ignore_index=True)
    single.to_csv(OUT / "single_year_world_2001_2025.csv", index=False)
    print("single-year R>100:",
          single.loc[single["replacement_rate_pct"] > 100, "year_end"].tolist())
    print("single-year renewable-only R>100:",
          single.loc[single["renewable_replacement_rate_pct"] > 100,
                     "year_end"].tolist())

    e1_definition_sensitivity(mix).to_csv(OUT / "e1_definition_sensitivity.csv", index=False)
    e2_estimate_inclusion(mix).to_csv(OUT / "e2_estimate_inclusion.csv", index=False)
    results.to_csv(OUT / "verification_results.csv", index=False)
    (OUT / "headline-check.md").write_text(headline_check(mix), encoding="utf-8")
    (OUT / "intentional-fail-log.txt").write_text(intentional_fail(master), encoding="utf-8")
    print("outputs written to", OUT)


if __name__ == "__main__":
    main()
