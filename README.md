# 魚眼マルチカメラによる乳牛の個体追跡(位置誤差を考慮した統合)

魚眼カメラ複数台で撮影した牛舎映像から、乳牛を牛舎座標(BEV)上で追跡する手法のコードと最終結果です。
カメラごとの位置誤差(検出誤差・投影面の高さ誤差)を共分散行列で表し、カメラの有効範囲と個体統合に使います。
データセットは [MooTrack360](https://wacv.thecvf.com/virtual/2026/poster/927) を使用しています(データ・重みは本リポジトリに含みません)。

## 手法の概要

1. 画素 (u, v) と射影面の高さ h に対する世界座標 (X, Y) のヤコビ行列 `G = [J, g]` を求める。
2. カメラ i の位置誤差の共分散行列 `Σ_i = G_i diag(σ_px², σ_px², σ_h²) G_iᵀ`。
3. 同一個体を観測した2台の射影位置の差 d が、平均 0、共分散 `Σ_i + Σ_j` の正規分布に従うとして、負の対数尤度を最小化し σ_px, σ_h を推定する(`estimate_sigma_he_kai_ver5.py`。射影面の高さは μ_h で補正)。
4. 有効範囲 `k·√λmax(Σ) ≤ ε`(ε = 0.425 m)、個体統合 `d² = Δᵀ(Σ_i+Σ_j)⁻¹Δ ≤ χ²`(マハラノビス距離)、追跡はカルマンフィルタ。

比較手法(先行研究 Aou ら, VISAPP 2025):HE(ホモグラフィ誤差)< T_HE の範囲、IoU(0.10)による統合(ハンガリー法)、SORT による追跡。

## 結果(検出単位の評価、546 フレーム、未検出の無効化あり)

| 手法 | 有効範囲(和集合) | IDF1 | HOTA | IDSW |
|---|---|---|---|---|
| 比較手法(T_HE=0.02 m/px) | 610.6 m²(92.5%) | 0.9862 | 0.9823 | 148 |
| 比較手法(T_HE=0.03 m/px) | 659.9 m²(100.0%) | 0.9606 | 0.9562 | 1285 |
| 比較手法(T_HE=0.05 m/px) | 660.0 m²(100.0%) | 0.8583 | 0.8717 | 6867 |
| 距離統合 + カルマン(euclid) | — | 0.9747 | 0.9689 | 1778 |
| **提案手法(maha_h_valid)** | 657.7 m²(99.7%) | **0.9924** | **0.9882** | **80** |

詳細(層別・全指標)は `results/` を参照してください。評価の GT 延べ数は、有効範囲が違うため手法ごとに異なります。

## 構成

```
src/        すべてのスクリプト(import が同じ階層を前提にしているため平らに置く)
results/    最終結果(トレードオフ図、σ の JSON、評価指標まとめ)
docs/       手法の概要スライドなど
```

主なスクリプト:

| ファイル | 役割 |
|---|---|
| `src/eval_idf1_det_ver17.py` | 検出単位の IDF1 / HOTA / IDSW などの評価(比較手法・提案手法) |
| `src/estimate_sigma_he_kai_ver5.py` | σ_px, σ_h, μ_h の推定(2 段階) |
| `src/he_kai_sigma_model_ver1.py` | σ モデルと、カメラ有効範囲の計算 |
| `src/phase3_he_kai_matching_ver10.py` | マハラノビス距離による個体統合 |
| `src/kalman_bev_tracker_ver1.py` / `sort_iou_tracker_ver1.py` | 追跡器(提案 / 比較) |
| `src/area_valid_ranges_ver1.py` | 有効範囲の面積(和集合・重なり) |
| `src/plot_tradeoff_ver1.py` | カバー率と IDF1 のトレードオフ図 |
| `src/render_idsw_compare_ver14.py` | IDSW の定性比較画像 |
| `src/yolo_cache_ver1.py` | YOLO 検出結果のキャッシュ |

## セットアップ

```bash
uv venv && uv pip install -r requirements.txt   # または pip install -r requirements.txt
```

### データの配置

MooTrack360 のデータ・YOLO の重みを各自で用意し、下の「パスの設定」を自分の環境に合わせてください。
必要なもの:フレーム画像、アノテーション XML(1 fps)、校正用の floor plan JSON、YOLO の重み(`best.pt`)。

### パスの設定

以下のファイルに、実行環境のパスが定数として書かれています。公開前に、自分の環境の値(または環境変数)に置き換えてください。

- `src/render_bev_frames_yolo_zonepose_ver1.py`(`XML_DIR`, `IMAGE_DIR`, `FLOORPLAN_JSON_PATH`, 出力先, `YOLO_WEIGHTS_PATH`)
- `src/phase3_bev_multicam_yolo_check_zonepose_ver3.py`(同上、`TRACKEVAL_DIR`)
- `src/phase3_bev_multicam_gt_zonepose_ver1.py`(`XML_DIR`, `FLOORPLAN_JSON_PATH`, `TRACKEVAL_DIR`)
- `src/compute_acceptable_fisheye_radius.py`(`FLOORPLAN_JSON_PATH`)
- `src/analyze_projection_error_vs_tri_gt_ver3.py`(`XML_DIR`)
- `src/estimate_sigma_he_kai_ver4.py`(`ANN_XML_DIR`。環境変数 `ANN_XML_DIR` でも指定できる)

## 再現手順

```bash
# 1) σ の推定(出力: bev_calibration_refined/sigma_he_kai_ver5.json)
python src/estimate_sigma_he_kai_ver5.py

# 2) 評価(最終結果の表。SKIP=1 は未検出の無効化)
IDF1DET_SKIP_MISSED_SEEN=1 python src/eval_idf1_det_ver17.py

# 3) 有効範囲の面積、トレードオフ図
python src/area_valid_ranges_ver1.py
python src/plot_tradeoff_ver1.py

# 4) IDSW の定性比較画像(PRIMARY=P で提案手法の IDSW 場面)
python src/render_idsw_compare_ver14.py
PRIMARY=P python src/render_idsw_compare_ver14.py
```

評価の主な環境変数:`IDF1DET_SKIP_MISSED_SEEN`、`IDF1DET_RANGE`(`he_kai` で共通の有効範囲)、`AOU_HE_THRS`(T_HE の候補)、`NAME_ASSIGN`(`greedy` で名前付けを貪欲法に戻す)、`YOLO_CACHE=0`(キャッシュ無効)。
出力は `baseline_out/` に作られます(git には含めない)。

## 注意

- 初回は YOLO の推論に時間がかかります。2 回目以降は `yolo_cache_ver1` のキャッシュで速くなります。
- IDSW は、同一個体の検出が割れる(未統合)場合も数えるため、純粋な ID スイッチだけの数ではありません。
- ライセンス・引用情報は公開前に追記してください(TODO)。