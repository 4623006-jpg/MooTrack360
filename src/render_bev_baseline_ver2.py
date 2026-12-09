"""
render_bev_baseline_ver2.py  (配置: research/phase5/。同じフォルダに render_bev_baseline_ver1.py と eval_idf1_det_ver16.py が必要)

比較手法 B(IoU 統合 + Aou らの有効範囲 HE < T_HE + SORT 追跡)の定性評価の動画。ver16 の評価と同じ設定で BEV の動画を作る。
  ver1 との違い: 有効範囲を Aou らの HE の閾値(既定 0.02 m/px)の多角形にした / 想定高さを IDF1DET_BASE_H(既定 0.9)にした /
                 追跡を SORT(IoU) にした(ver16 の B と同じ。矩形は 論文の式 8〜11 の矩形をクラスタごとに平均)
  描画の見方は ver1 と同じ(緑=正しい統合、赤=誤統合、橙=統合し損ね、白=単独、灰=名前なし、FN/FP/SW の輪とその原因)。
  BEV に描かれる各カメラの範囲の線が、Aou らの有効範囲(HE < T_HE)。

使い方(research/ で):
    uv run python ./phase5/render_bev_baseline_ver2.py                      # iou@0.10, T_HE=0.02
    AOU_HE=0.03 uv run python ./phase5/render_bev_baseline_ver2.py iou@0.10
    HE_FRAME_START=100 HE_FRAME_END=200 HE_FRAME_STEP=10 ...                # フレームを絞る
    RB_ERR_ONLY=1 ...                                                        # 誤りのあったフレームと前後だけを動画にする(PNG は全フレーム)
環境変数: AOU_HE(既定 0.02)、IDF1DET_BASE_H(既定 0.9)、HE_SIGMA_JSON、RB_ERR_ONLY、RB_CONTEXT、RB_OUT_DIR、HE_FRAME_* ほか(ver1 / ver16 と同じ)
出力: research/phase5/baseline_out/bev_video_ver2/iou_t0.10_HE0.02/frames/*.png と bev_baseline_iou_t0.10_HE0.02.mp4
"""

import os
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import baseline_iou_ver1 as bl
import render_bev_baseline_ver1 as rb
import eval_idf1_det_ver16 as ev
from eval_idf1_det_ver1 import fuse_points

AOU_HE = float(os.environ.get("AOU_HE", "0.02"))
OUT_ROOT = Path(os.environ.get("RB_OUT_DIR", os.path.join(THIS_DIR, "baseline_out", "bev_video_ver2")))
ERR_ONLY = rb.ERR_ONLY
CONTEXT = rb.CONTEXT


def main():
    import motmetrics as mm
    from ultralytics import YOLO
    arg = (sys.argv[1:] or ["iou@0.10"])[0]
    thr = float(arg.split("@", 1)[1]) if arg.startswith("iou@") else (0.1 if arg == "iou" else None)
    if thr is None:
        raise SystemExit("引数は iou か iou@<しきい値> (例: iou@0.10)")
    name = f"iou_t{thr:.2f}_HE{AOU_HE:g}"

    import render_bev_trajectory_he_kai_ver6 as rv
    rf, ym, hk = rv.rf, rv.ym, bl.hk
    from Mootrack_core import (CAM_IDS, ROT_FMT, apply_camera_overrides, filter_outside_floorplan_bounds, get_intrinsics,
                               load_floorplan, resolve_poses)
    from curved_zone_utils_ver1 import N_ANGLES, filter_by_curved_zone, get_adjacent_pairs
    from he_kai_sigma_model_ver1 import load_model
    from sort_iou_tracker_ver1 import SortIouTracker, cluster_rects

    rf.USE_POSE_CONSTRAINT = os.environ.get("HE_POSE_CONSTRAINT", "0") == "1"
    print(f"姿勢別統合制約: {'ON' if rf.USE_POSE_CONSTRAINT else 'OFF'} / B: IoU>={thr} / Aou らの HE<{AOU_HE:g} m/px / 高さ {ev.BASE_H} m / "
          f"フレーム {rv.FRAME_START}〜{rv.FRAME_END} 刻み {rv.FRAME_STEP} / 追跡=SORT(IoU)")

    import gt_ignore_ver1 as gi
    gt_ignore_state = gi.apply(ym)

    os.environ.setdefault("HE_SIGMA_MODEL", "const")
    json_path = os.environ.get("HE_SIGMA_JSON") or str(Path(rf.OUTPUT_DIR) / "bev_calibration_refined" / "sigma_he_kai_ver5.json")
    model = load_model(json_path)

    regions, cameras_json, real_w, real_h = load_floorplan(rf.FLOORPLAN_JSON_PATH)
    poses = resolve_poses(apply_camera_overrides(cameras_json), root="Area1", fmt=ROT_FMT)
    hk._YM, hk._MODEL = ym, model
    hk.setup_poses(poses)
    bl.MAP_WH = (real_w, real_h)
    orig_heights = (rf.STANDING_HEIGHT_M, rf.LYING_HEIGHT_M)
    rv.set_heights(bl.BASE_HEIGHTS, orig_heights, model)
    aou_h = ev.BASE_H if ev.BASE_H > 0 else None
    if aou_h:
        rf.STANDING_HEIGHT_M = rf.LYING_HEIGHT_M = aou_h          # ver16 の B と同じ(立つ・伏せ共通の高さ)

    from curved_zone_utils_ver1 import ZONE_HEIGHT_M
    polygons = ev.build_aou_he_polygons(poses, CAM_IDS, get_intrinsics, AOU_HE, aou_h or ZONE_HEIGHT_M, N_ANGLES)
    adjacent_pairs = get_adjacent_pairs(CAM_IDS)
    yolo_model = YOLO(rf.YOLO_WEIGHTS_PATH)
    xml_dir, image_dir = Path(rf.XML_DIR), Path(rf.IMAGE_DIR)
    frame_indices = list(range(rv.FRAME_START, rv.FRAME_END + 1, rv.FRAME_STEP))
    exclude = getattr(ym, "EXCLUDE_GT_NAMES", set())

    out_dir = OUT_ROOT / name / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker = SortIouTracker()
    history = defaultdict(lambda: deque(maxlen=rv.TRAIL_LENGTH))
    acc = mm.MOTAccumulator(auto_id=True)
    causes, state_counts = Counter(), Counter()
    saved, err_flags = [], []
    n_fallback = 0

    for frame_idx in frame_indices:
        xml_path = xml_dir / f"{rf.frame_name(frame_idx)}.xml"
        image_path = image_dir / f"{rf.frame_name(frame_idx)}.jpg"
        if not image_path.exists():
            continue
        has_gt = xml_path.exists()
        gt_objects = rf.parse_voc_annotation(xml_path) if has_gt else []

        raw = rf.yolo_world_points_per_camera_with_pose(yolo_model, image_path, poses)
        per_camera = {cid: [dict(it) for it in items] for cid, items in raw.items()}
        deduped = rf.deduplicate_per_camera(per_camera, rf.DEDUP_IOU_THRESHOLD)
        filtered = filter_by_curved_zone(deduped, polygons)
        filtered = filter_outside_floorplan_bounds(filtered, real_w, real_h, margin_m=0.0, verbose=False)

        det = rb.fuse_iou_detail(filtered, adjacent_pairs, thr, rf.USE_POSE_CONSTRAINT, ym.height_for)
        names = rb.detection_names(gt_objects, filtered, CAM_IDS, rf.IMAGE_WIDTH_PX, exclude) if has_gt else {}
        states = rb.classify_clusters(det["clusters"], names)
        for s in states:
            state_counts[s] += 1
        info = rb.cluster_info(det, states, names)

        gt_raw = []
        if has_gt:
            gt_per_cam = rf.gt_world_points_per_camera(gt_objects, poses, rf.IMAGE_WIDTH_PX)
            gt_raw = [{"name": it["name"], "cam_id": c, "world_xy": it["world_xy"]} for c, items in gt_per_cam.items() for it in items]

        fused = fuse_points(det["clusters"], filtered, None)
        def _det_rect(cid_, it_, _hf=ym.height_for):
            poly = bl.det_polygon(cid_, it_, _hf(it_.get("pose")))
            return None if poly is None else poly.bounds
        rects_, n_fb = cluster_rects(det["clusters"], filtered, _det_rect)
        n_fallback += n_fb
        for fp_, r_ in zip(fused, rects_):
            fp_["rect"] = r_
        outputs = tracker.update(fused)
        track_outputs = [(t, xy) for t, xy in outputs if t is not None]
        for tid, xy in track_outputs:
            history[tid].append((float(xy[0]), float(xy[1])))

        canvas = rv.draw_frame_trajectory(frame_idx, regions, poses, polygons, real_w, real_h, gt_raw, track_outputs, history, has_gt)
        rb.draw_detections(canvas, det, states, names, thr)
        counts = rb.overlay_events(acc, canvas, gt_raw, track_outputs, rv.MATCH_THR_M, info, causes) if has_gt else dict(sw=0, fn=0, fp=0)
        n_fm, n_sp = states.count("false_merge"), states.count("split")
        cv2.putText(canvas, f"[B: IoU>={thr:g}, HE<{AOU_HE:g}, SORT]", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"false-merge={n_fm} split(dup)={n_sp} | FN={counts['fn']} FP={counts['fp']} SW={counts['sw']}", (8, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        rb.draw_legend(canvas, 0)
        path = out_dir / f"{rf.frame_name(frame_idx)}.png"
        cv2.imwrite(str(path), canvas)
        saved.append(path)
        err_flags.append(bool(n_fm or n_sp or counts["fn"] or counts["fp"] or counts["sw"]))
        if len(saved) % 20 == 0:
            print(f"  {len(saved)}/{len(frame_indices)} 枚処理済み (直近 {rf.frame_name(frame_idx)})")

    print(f"\n{len(saved)}枚を保存: {out_dir}  (矩形が作れず代用の正方形を使ったクラスタ数: {n_fallback})")
    print("\n■ クラスタの状態(全フレームの合計)")
    for s in ("correct_merge", "false_merge", "split", "single", "unnamed"):
        print(f"  {rb.STATE_JA[s]:<14}{state_counts[s]:>7}")
    print("\n■ 誤りの原因の推定(全フレームの合計)")
    for k in sorted(causes):
        print(f"  {k:<14}{causes[k]:>6}")
    try:
        summary = mm.metrics.create().compute(acc, metrics=rv.METRIC_KEYS, name=name)
        print("\n■ 動画のフレームだけの指標(評価の IDF1 とは数え方が違う。MOTA 系の目安)")
        print(summary.round(4).to_string())
    except Exception as e:
        print(f"(指標の表の計算に失敗: {e})")
    gi.report(gt_ignore_state)

    sel = saved
    if ERR_ONLY:
        keep = set()
        for i, f in enumerate(err_flags):
            if f:
                keep.update(range(max(0, i - CONTEXT), min(len(saved), i + CONTEXT + 1)))
        sel = [saved[i] for i in sorted(keep)]
        print(f"誤りのあったフレームと前後 {CONTEXT} フレーム: {len(sel)}/{len(saved)} 枚を動画にします")
    if sel:
        rf.make_video_from_frames(out_dir, OUT_ROOT / name / f"bev_baseline_{name}.mp4", rv.VIDEO_FPS, sel)


if __name__ == "__main__":
    main()