"""Fig6 boundary/quadrant + Fig7 reversal threshold. Data: gold_typology_224areas."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "Noto Sans CJK JP"
HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(HERE, "output", "gold_typology_224areas_2015_2024.csv"))
AGG = ["ASEAN","Africa","Asia","EU","Europe","G20","G7","Middle East",
       "North America","OECD","Oceania","World"]
df["is_agg"] = df.area.isin(AGG)
COLORS = {"化石増型":"#c62828","化石減・総増型":"#2e7d32","総発電減型":"#1565c0",
          "化石横ばい型":"#9e9e9e","判定対象外":"#d7ccc8"}

# Fig6: boundary + quadrant, symlog so World/China and small areas coexist
fig, ax = plt.subplots(figsize=(8.5, 6))
for typ, g in df.groupby("typology"):
    ind = g[~g.is_agg]; agg = g[g.is_agg]
    ax.scatter(ind.delta_total_twh, ind.delta_clean_twh, s=28, alpha=.75,
               color=COLORS.get(typ, "gray"), label=f"{typ} ({len(g)})")
    ax.scatter(agg.delta_total_twh, agg.delta_clean_twh, s=110, marker="X",
               facecolors="none", edgecolors=COLORS.get(typ, "gray"), linewidths=1.6)
diag = np.concatenate([[-1000,-100,-10,0,10,100], np.linspace(200, 8000, 80)])
ax.plot(diag, diag, color="#c62828", ls="--", lw=1.4, label="境界線 Δクリーン=Δ総（置換率100%）")
ax.axhline(0, color="gray", lw=.8); ax.axvline(0, color="gray", lw=.8)
ax.set_xscale("symlog", linthresh=100); ax.set_yscale("symlog", linthresh=100)
ax.set_xlim(-1200, 14000); ax.set_ylim(-600, 9000)
NAMES = {"World":"世界","China":"中国","United States":"米国","India":"インド",
         "EU":"EU","Germany":"ドイツ","Japan":"日本"}
for area, name in NAMES.items():
    r = df[df.area == area].iloc[0]
    ax.annotate(name, (r.delta_total_twh, r.delta_clean_twh),
                textcoords="offset points", xytext=(7, 6), fontsize=10)
ax.text(0.98, 0.04, "×印＝集計地域12件（World/EU等、個別国と重複）\n対角線より上＝化石減／下＝化石増（Δ総>0）\n左半分＝総発電減型（置換率は定義しない）",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=.85))
ax.set_xlabel("Δ総発電 2015–2024 (TWh、symlog軸)")
ax.set_ylabel("Δクリーン 2015–2024 (TWh、symlog軸)")
ax.set_title("化石減の境界線と全224地域の類型（2015–2024年）")
ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_boundary_quadrant.png", dpi=200); plt.close(fig)

# Fig7: 2025 reversal threshold (arithmetic only, no measured revision width)
fig, ax = plt.subplots(figsize=(8.5, 3.2))
ax.barh(["2025年推計\nΔ化石"], [-48], color="#2e7d32", height=.45)
ax.axvline(0, color="#c62828", ls="--", lw=1.6, label="符号反転の境目（0 TWh）")
ax.annotate("推計 −48 TWh\n（世界総発電の約0.15%）", (-48, 0),
            textcoords="offset points", xytext=(-10, 18), ha="right", fontsize=10)
ax.annotate("改定が +48 TWh を超えると\nΔ化石はプラス（化石増）に反転", (0, 0),
            textcoords="offset points", xytext=(12, -32), ha="left", fontsize=10)
ax.set_xlim(-160, 160); ax.set_xlabel("Δ化石 2024–2025年推計 (TWh)")
ax.set_title("2025年推計「反転の境目」（損益分岐の算術。実測の改定幅ではない）")
ax.legend(fontsize=9); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_reversal_threshold.png", dpi=200); plt.close(fig)
print("done", sorted(os.listdir(OUT)))
