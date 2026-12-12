# 世界の電力構成の再検証（置換率100%の壁）

Ember Yearly Electricity Data を使い、「再エネ比率が上がったこと」と「化石発電が絶対量で減ったこと」は別の問いであることを、置換率（Δクリーン発電 ÷ Δ総発電）で検証する再現用資料です。Microsoft Fabric 上の再検証基盤（Bronze/Silver/Gold＋検算ゲート＋Pipeline再実行）と同じロジックを、ローカルでも実行できる形で同梱しています。

## 主な結果（2026-12-10取得版）

- 世界2015–2024年：再エネ比率22.9%→31.8%、置換率65.5%（再エネのみ62.1%）、化石発電+2,436 TWh
- 世界2024–2025年推計：置換率105.6%（再エネのみ102.1%）、化石発電−48 TWh。ただし単年で100%を超えるのは初めてではなく、2015年（102.5%）と2019年（112.5%）にも前例があります（`work/output/single_year_world_2001_2025.csv`）
- 全224地域の類型（2015–2024年）：化石増型108／化石減・総増型55／総発電減型30／化石横ばい型16／判定対象外15

## データの取得（原本CSVは同梱しません）

出典：Ember, Yearly Electricity Data（CC BY 4.0）。版を固定するため、原本CSVはこのリポジトリに同梱せず、取得手順とハッシュで特定します。

1. 公式URLからCSVを取得します。
   https://files.ember-energy.org/public-downloads/generation/outputs/release_generation_yearly_global.csv
2. 取得したファイルを `data/ember_generation_yearly_global.csv` に置きます。
3. 本記事で使った版は2026-12-10取得、104,169行、SHA-256は次のとおりです。取得時期が違えばハッシュと行数は変わり、結果も改定分だけ動きえます（それ自体が版比較の材料になります）。

   ```
   130295933e12e7918c64a998b71aef07e7c139d470b1c0f520a937a1767b3f81
   ```

   照合例（Linux/macOS）：`sha256sum data/ember_generation_yearly_global.csv`

## 実行手順

```bash
pip install -r requirements.txt
cd work
python3 run_local.py        # 検算ゲート（FAILで停止）→ Gold相当CSV・類型・単年系列を output/ に出力
python3 make_figures.py     # 図表 fig1〜fig5 を figures/ に生成（日本語フォント Noto Sans CJK JP が必要）
python3 make_fig6_fig7.py   # 図表 fig6〜fig7 を生成
```

`run_local.py` は検算12件（PASS 12 / SKIP 2。SKIPは前版比較が必要なWARN系2件）を通したうえで、`output/headline-check.md`（看板数値照合）と `output/intentional-fail-log.txt`（集計行混入の意図的FAIL実験ログ）も出力します。意図的FAIL用の汚染マスタは同梱せず、実験はコード内でマスタを複製して改変する形です。

## 定義（Metric V1）

- 化石 = Coal + Gas + Other fossil
- 再エネ = Hydro + Wind + Solar + Bioenergy + Other renewables
- クリーン = 再エネ + Nuclear
- 置換率 R = Δクリーン ÷ Δ総発電 × 100。再エネ置換率 R_ren = Δ再エネ ÷ Δ総発電 × 100。Δは期間両端の差（期間累積差）で、年平均ではありません。
- 置換率は Δ総発電 > 0 の場合にのみ定義します。Δ総発電 ≤ 0 では率を表示せず、Δ総・Δクリーン・Δ化石の絶対量分解で判定します。
- 集計行（Fossil / Renewables / Clean / Wind and solar / Hydro, bioenergy and other renewables / Total generation）は合計に含めず検算専用に分離し、Demand / Net imports は発電ではないため明示除外します（`classification-master.csv`）。

### 類型のしきい値（2015–2024年、`work/electricity_core.py` の `decompose`）

| 類型 | 条件 |
|---|---|
| 化石増型 | Δ総発電 > 0 かつ Δ化石 > +0.01 TWh |
| 化石減・総増型 | Δ総発電 > 0 かつ Δ化石 < −0.01 TWh |
| 化石横ばい型 | Δ総発電 > 0 かつ \|Δ化石\| ≤ 0.01 TWh |
| 総発電減型 | Δ総発電 ≤ 0（今回Δ総発電=0の地域はなく、30地域すべてΔ総発電<0） |
| 判定対象外 | 2015年または2024年の地域年データ（Total generation行）がファイルにない（今回は15地域とも2024年が欠測） |

置換率の不安定フラグは 0 < Δ総発電 < 1.0 TWh の場合に立ちます（該当68地域）。フラグが立っても率は計算され類型も付きますが、分母が小さいため率の大小は解釈しません。

母集団224地域には集計地域12件（ASEAN、Africa、Asia、EU、Europe、G20、G7、Middle East、North America、OECD、Oceania、World）が含まれ、個別国と重複して数えられています。

## ファイル構成

- `classification-master.csv` — 電源分類マスタ（Metric V1）
- `work/electricity_core.py` — Bronze/Silver/Gold構築、期間分解、類型、E1/E2感度
- `work/verification_suite.py` — 検算ゲート（FAIL/WARN/SKIP）
- `work/run_local.py` — ローカル実行入口（検算→出力CSV→看板照合→意図的FAILログ）
- `work/notebook-electricity-reverification.py` — Fabric Notebook版コード
- `work/make_figures.py` / `work/make_fig6_fig7.py` — 図表生成
- `work/output/` — Gold相当CSV、類型分布、単年系列、検算結果、看板照合
- `work/figures/` — 記事図表
- `work/screenshots/` — Fabric実機画面（ワークスペース、系譜、検算、Pipeline、Power BI）

## Fabric構成（概要）

ワークスペース `electricity-reverification`、Lakehouse `electricity_lakehouse`、Pipeline `pl_electricity_reverification`。Bronzeに取得版スナップショット（`as_of=2026-12-10`、上書き禁止）、Silverで分類マスタによる集計行分離、Goldで指標定義を一元化し、検算FAILではGold確定に進まずPipelineを停止します。実データ版同士の比較（E4）とWARN系2件の有効化は、次回版取得時に実施します。

## 帰属

データ出典：Ember（CC BY 4.0）。EmberのGlobal Electricity Review 2026（2026年4月公表）の2025年公表値（クリーン+887 TWh、需要+849 TWh、化石−38 TWh、91か国で需要の93%をカバー）は、記事本文で本取得版との突き合わせに引用しています。需要と総発電は別の量のため、同条件の版比較ではありません。
