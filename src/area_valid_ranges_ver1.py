"""
area_valid_ranges_ver1.py  (配置: research/phase5/。同じフォルダに eval_idf1_det_ver16.py が必要)

カメラごとの有効範囲の面積[m2]と、統合領域の面積[m2]を、有効範囲の決め方ごとに出力する。
  カメラごとの面積 : 各カメラの有効範囲(多角形)の面積
  統合領域(和集合) : どれか 1 台以上の有効範囲に入る領域 = 追跡できる範囲全体
  重なり領域       : 2 台以上の有効範囲に入る領域 = 個体統合が働く範囲
  隣接ペアごとの重なり: Camera_1∩2, 2∩3 など
  (どれも牛舎の範囲 0〜real_w × 0〜real_h で切り取った値。AREA_CLIP=0 で切り取らない)
有効範囲の決め方(列): orig(許容ピクセル誤差の表) / px_var(検出誤差だけ) / he_kai(提案: 検出誤差+高さ誤差) / aou_he@T(先行研究 Aou らの HE<T)
  Aou らの T は AOU_HE_THRS(既定 0.01,0.02,0.03,0.05)。追加で見たい列は AREA_KINDS="orig,px_var,he_kai" のように指定(既定は he_kai と aou_he@各T)。

使い方(research/ で):
    uv run python ./phase5/area_valid_ranges_ver1.py
    AOU_HE_THRS=0.02,0.025,0.03 AREA_KINDS=px_var,he_kai uv run python ./phase5/area_valid_ranges_ver1.py
出力: 画面 + phase5/baseline_out/area_valid_ranges_ver1/area_valid_ranges.csv
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import baseline_iou_ver1 as bl
import eval_idf1_det_ver16 as ev


def to_shape(poly, clip_box=None):
    from shapely.geometry import Polygon
    if poly is None or len(poly) < 3:
        return Polygon()
    g = Polygon(np.asarray(poly, dtype=float))
    if not g.is_valid:
        g = g.buffer(0)
    if clip_box is not None:
        g = g.intersection(clip_box)
    return g


def main():
    import render_bev_trajectory_he_kai_ver6 as rv
    rf, ym, hk = rv.rf, rv.ym, bl.hk
    from Mootrack_core import CAM_IDS, ROT_FMT, apply_camera_overrides, get_intrinsics, load_floorplan, resolve_poses
    from curved_zone_utils_ver1 import N_ANGLES, ZONE_HEIGHT_M, build_camera_polygons
    from he_kai_sigma_model_ver1 import build_valid_polygons, load_model
    from shapely.geometry import box
    from shapely.ops import unary_union

    os.environ.setdefault("HE_SIGMA_MODEL", "const")
    json_path = os.environ.get("HE_SIGMA_JSON") or str(Path(rf.OUTPUT_DIR) / "bev_calibration_refined" / "sigma_he_kai_ver5.json")
    model = load_model(json_path)
    regions, cameras_json, real_w, real_h = load_floorplan(rf.FLOORPLAN_JSON_PATH)
    poses = resolve_poses(apply_camera_overrides(cameras_json), root="Area1", fmt=ROT_FMT)
    hk._YM, hk._MODEL = ym, model
    hk.setup_poses(poses)
    clip = box(0, 0, real_w, real_h) if os.environ.get("AREA_CLIP", "1") == "1" else None
    print(f"牛舎 {real_w} m x {real_h} m (面積 {real_w * real_h:.1f} m2) / 切り取り: {'あり' if clip is not None else 'なし'}")

    aou_h = ev.BASE_H if ev.BASE_H > 0 else ZONE_HEIGHT_M
    kinds = [k.strip() for k in os.environ.get("AREA_KINDS", "he_kai").split(",") if k.strip()] + [f"aou_he@{t:g}" for t in ev.AOU_THRS]

    def get_poly(kind):
        if kind == "orig":
            return build_camera_polygons(poses, CAM_IDS, get_intrinsics, height_m=ZONE_HEIGHT_M, n_angles=N_ANGLES, verbose=False)
        if kind == "he_kai":
            return build_valid_polygons(poses, CAM_IDS, get_intrinsics, model, hk.EPS_VALID_M, hk.K_SIGMA,
                                        height_m=ZONE_HEIGHT_M, n_angles=N_ANGLES, verbose=False)
        if kind == "px_var":
            return build_valid_polygons(poses, CAM_IDS, get_intrinsics, ev.PxOnlyModel(model), hk.EPS_VALID_M, hk.K_SIGMA,
                                        height_m=ZONE_HEIGHT_M, n_angles=N_ANGLES, verbose=False)
        if kind.startswith("aou_he@"):
            return ev.build_aou_he_polygons(poses, CAM_IDS, get_intrinsics, float(kind.split("@")[1]), aou_h, N_ANGLES, verbose=False)
        raise SystemExit(f"有効範囲 {kind} は非対応")

    pairs = list(zip(CAM_IDS[:-1], CAM_IDS[1:]))
    rows = []     # (項目, {kind: 値})
    table = {}
    for kind in kinds:
        shp = {cid: to_shape(p, clip) for cid, p in get_poly(kind).items()}
        col = {}
        for cid in CAM_IDS:
            col[f"{cid} の有効範囲"] = shp[cid].area
        union = unary_union(list(shp.values()))
        col["統合領域(和集合)"] = union.area
        # 2 台以上に入る領域 = 全ペアの共通部分の和集合
        ov = unary_union([shp[a].intersection(shp[b]) for i, a in enumerate(CAM_IDS) for b in CAM_IDS[i + 1:]])
        col["重なり領域(2台以上)"] = ov.area
        for a, b in pairs:
            col[f"重なり {a}∩{b}"] = shp[a].intersection(shp[b]).area
        col["カメラ面積の合計"] = sum(shp[c].area for c in CAM_IDS)
        col["牛舎に対する統合領域の割合[%]"] = 100.0 * union.area / (real_w * real_h)
        col["統合領域に対する重なりの割合[%]"] = 100.0 * ov.area / union.area if union.area > 0 else float("nan")
        table[kind] = col

    items = list(next(iter(table.values())).keys())
    w = 30
    print("\n面積 [m2](割合は %)")
    print(f"{'項目':<{w}}" + "".join(f"{k:>16}" for k in kinds))
    for it in items:
        print(f"{it:<{w}}" + "".join(f"{table[k][it]:>16.2f}" for k in kinds))

    out_dir = Path(THIS_DIR) / "baseline_out" / "area_valid_ranges_ver1"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "area_valid_ranges.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["項目"] + kinds)
        for it in items:
            wr.writerow([it] + [f"{table[k][it]:.3f}" for k in kinds])
    print(f"\nCSV保存: {path}")

if __name__ == "__main__":
    main()