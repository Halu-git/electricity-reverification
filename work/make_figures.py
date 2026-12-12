"""P5 figures: from work/output CSVs (verified vs raw Ember aggregates)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "Noto Sans CJK JP"
OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)
BASE = os.path.join(os.path.dirname(__file__), "output")
dec = pd.read_csv(f"{BASE}/gold_focus_decomposition.csv")
mix = pd.read_csv(f"{BASE}/gold_focus_area_year_mix.csv")
typ = pd.read_csv(f"{BASE}/gold_typology_distribution.csv")
NAMES = {"World": "世界", "China": "中国", "United States": "米国", "India": "インド",
         "EU": "EU", "Germany": "ドイツ", "Japan": "日本"}

# Fig1 period replacement rates (world) + 2025 estimate separate color
w = dec[(dec.area == "World") & dec.year_start.isin([2000, 2010, 2015, 2024])]
w = w[w.apply(lambda r: (r.year_start, r.year_end) in
               [(2000, 2010), (2010, 2020), (2015, 2024), (2024, 2025)], axis=1)]
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = [f"{int(r.year_start)}–{int(r.year_end)}" + ("\n(推計)" if r.year_end == 2025 else "")
          for r in w.itertuples()]
colors = ["#7aa6c2"] * 3 + ["#e0a458"]
ax.bar(labels, w.replacement_rate_pct, color=colors, label="クリーン全体")
ax.bar(labels, w.renewable_replacement_rate_pct, color="none",
       edgecolor="#2e7d32", linewidth=2, label="再エネのみ")
ax.axhline(100, color="#c62828", linestyle="--", label="100%の壁")
for i, r in enumerate(w.itertuples()):
    ax.text(i, r.replacement_rate_pct + 2, f"{r.replacement_rate_pct:.1f}%",
            ha="center", fontsize=10)
ax.set_ylabel("置換率 (%)"); ax.set_title("世界の置換率推移（Δクリーン/Δ総発電）")
ax.legend(); ax.set_ylim(0, 125); fig.tight_layout()
fig.savefig(f"{OUT}/fig1_replacement_trend.png", dpi=200); plt.close(fig)

# Fig2 world waterfall-style decomposition 2015-2024
r = dec[(dec.area == "World") & (dec.year_start == 2015) & (dec.year_end == 2024)].iloc[0]
fig, ax = plt.subplots(figsize=(8, 4.5))
vals = [r.delta_total_twh, r.delta_clean_twh, r.delta_fossil_twh]
labs = [f"Δ総発電\n+{vals[0]:,.0f}", f"Δクリーン\n+{vals[1]:,.0f}", f"Δ化石\n+{vals[2]:,.0f}"]
ax.bar(labs, vals, color=["#546e7a", "#2e7d32", "#c62828"])
ax.set_ylabel("TWh"); ax.set_title("世界 2015–2024年の分解（置換率65.5% / 再エネのみ62.1%）")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_world_decomposition.png", dpi=200); plt.close(fig)

# Fig3 country scatter dClean vs dTotal 2015-2024
c = dec[(dec.year_start == 2015) & (dec.year_end == 2024) & (dec.area != "World")]
fig, ax = plt.subplots(figsize=(8, 5))
lim = [-600, 4600]
ax.plot(lim, lim, color="#c62828", linestyle="--", label="100%線 (Δクリーン=Δ総)")
ax.axhline(0, color="gray", lw=.8); ax.axvline(0, color="gray", lw=.8)
ax.scatter(c.delta_total_twh, c.delta_clean_twh, s=90, color="#1565c0")
for r in c.itertuples():
    ax.annotate(NAMES[r.area], (r.delta_total_twh, r.delta_clean_twh),
                textcoords="offset points", xytext=(8, 6), fontsize=11)
ax.set_xlabel("Δ総発電 (TWh)"); ax.set_ylabel("Δクリーン (TWh)")
ax.set_title("主要対象 2015–2024年（左半分=総発電減型、置換率は定義しない）")
ax.legend(); fig.tight_layout()
fig.savefig(f"{OUT}/fig3_country_scatter.png", dpi=200); plt.close(fig)

# Fig4 CO2 intensity vs emissions (world)
wm = mix[(mix.area == "World") & mix.year.between(2015, 2024)]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(wm.year, wm.intensity_gco2e_kwh, marker="o", color="#1565c0", label="CO2原単位")
ax.set_ylabel("gCO2e/kWh", color="#1565c0")
ax2 = ax.twinx()
ax2.plot(wm.year, wm.emissions_mtco2e, marker="s", color="#c62828", label="排出量")
ax2.set_ylabel("MtCO2e", color="#c62828")
ax.set_title("世界：原単位は下がっても排出量は増えた（2015–2024年）")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_co2.png", dpi=200); plt.close(fig)

# Fig5 typology distribution 224 areas
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(typ.typology, typ.area_count, color="#7aa6c2")
for i, r in enumerate(typ.itertuples()):
    ax.text(r.area_count + 2, i, f"{int(r.area_count)}地域 ({r.share_pct:.1f}%)", va="center")
ax.set_xlabel("地域数"); ax.set_title("全224地域の類型分布（2015–2024年）")
ax.set_xlim(0, typ.area_count.max() * 1.35); fig.tight_layout()
fig.savefig(f"{OUT}/fig5_typology.png", dpi=200); plt.close(fig)
print("figures done:", sorted(os.listdir(OUT)))
