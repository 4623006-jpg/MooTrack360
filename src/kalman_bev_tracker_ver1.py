"""
kalman_bev_tracker_ver1.py  (配置: research/phase5/)

ReIDBevTracker(Mootrack_core.py)に、Kalman フィルタ(等速直線運動)を足した追跡器。ReIDBevTracker 本体は変更しない。
  ・各トラックに状態 [x, y, vx, vy](単位 m、時間は 1 フレーム単位)の Kalman フィルタを持たせる。
  ・毎フレーム、トラックの位置を予測し、予測位置と検出(統合点)の距離をハンガリー法で 1 対 1 に対応づける(閾値 dist_thr)。
  ・対応したら Kalman の更新で位置と速度を直す。
  ・対応のなかったトラックは、予測だけ進める。max_missed フレーム連続で対応がないと、lost_tracks に移す(ReIDBevTracker と同じ)。
  ・それ以外(境界付近だけ新規 ID、内部は lost_tracks との ReID、見つからなければ警告つきで新規 ID)は ReIDBevTracker と同じ。
    lost_tracks の位置は、見失った時点の最後に観測した位置(予測はしない。元と同じにして、Kalman の効果だけを見るため)。

環境変数(すべて任意):
  KF_MAX_MISSED  対応がなくても保持するフレーム数(既定 5)
  KF_R           観測雑音の標準偏差 [m](既定 0.3。統合点の位置の誤差)
  KF_Q_POS       過程雑音(位置)の標準偏差 [m/フレーム](既定 0.05)
  KF_Q_VEL       過程雑音(速度)の標準偏差 [m/フレーム^2](既定 0.05)
  KF_P_VEL       初期の速度の標準偏差 [m/フレーム](既定 1.0。速度は未観測なので大きめ)

使い方:
    tracker = make_kalman_tracker(rv, real_w, real_h)   # rv = render_bev_trajectory_he_kai_ver6
    outputs = tracker.update(fused)  # 戻り値は ReIDBevTracker と同じ: [(track_id, world_xy)](このフレームで対応できたトラックのみ)
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

KF_MAX_MISSED = int(os.environ.get("KF_MAX_MISSED", 5))
KF_R = float(os.environ.get("KF_R", 0.3))
KF_Q_POS = float(os.environ.get("KF_Q_POS", 0.05))
KF_Q_VEL = float(os.environ.get("KF_Q_VEL", 0.05))
KF_P_VEL = float(os.environ.get("KF_P_VEL", 1.0))

_F = np.eye(4)
_F[0, 2] = _F[1, 3] = 1.0           # dt = 1 フレーム
_H = np.eye(2, 4)


class _KF:
    def __init__(self, xy):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([KF_R ** 2, KF_R ** 2, KF_P_VEL ** 2, KF_P_VEL ** 2])
        self.Q = np.diag([KF_Q_POS ** 2, KF_Q_POS ** 2, KF_Q_VEL ** 2, KF_Q_VEL ** 2])
        self.R = np.eye(2) * KF_R ** 2

    def predict(self):
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + self.Q
        return self.x[:2].copy()

    def update(self, xy):
        y = np.asarray(xy, dtype=np.float64) - _H @ self.x
        S = _H @ self.P @ _H.T + self.R
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ _H) @ self.P


class KalmanReIDBevTracker:
    def __init__(self, dist_thr: float, max_missed: int, real_w: float, real_h: float,
                 edge_margin_m: float = 0.7, reid_dist_thr: Optional[float] = None,
                 lost_max_age: Optional[int] = None, verbose: bool = False):
        self.dist_thr = dist_thr
        self.max_missed = max_missed
        self.real_w, self.real_h = real_w, real_h
        self.edge_margin_m = edge_margin_m
        self.reid_dist_thr = reid_dist_thr if reid_dist_thr is not None else dist_thr * 2.0
        self.lost_max_age = lost_max_age
        self.verbose = verbose
        self.tracks: Dict[int, dict] = {}       # tid -> {"xy": 最後の観測, "kf": _KF, "missed": int}
        self.lost_tracks: Dict[int, dict] = {}  # tid -> {"xy": 最後の観測, "lost_age": int}
        self.next_id = 1

    def _is_near_boundary(self, xy) -> bool:
        x, y = float(xy[0]), float(xy[1])
        m = self.edge_margin_m
        return x <= m or x >= self.real_w - m or y <= m or y >= self.real_h - m

    def _new_track(self, xy):
        self.tracks[self.next_id] = {"xy": xy, "kf": _KF(xy), "missed": 0}
        self.next_id += 1

    def update(self, fused_points: List[dict]) -> List[Tuple[int, np.ndarray]]:
        track_ids = list(self.tracks.keys())
        n_trk, n_det = len(track_ids), len(fused_points)
        matched_trk, matched_det = set(), set()

        # 0. 全トラックの位置を予測
        preds = {tid: self.tracks[tid]["kf"].predict() for tid in track_ids}

        # 1. 予測位置と検出の距離でハンガリー法
        if n_trk > 0 and n_det > 0:
            cost = np.zeros((n_trk, n_det))
            for i, tid in enumerate(track_ids):
                for j, fp in enumerate(fused_points):
                    cost[i, j] = float(np.linalg.norm(preds[tid] - fp["world_xy"]))
            row_idx, col_idx = linear_sum_assignment(cost)
            for i, j in zip(row_idx, col_idx):
                if cost[i, j] <= self.dist_thr:
                    tid = track_ids[i]
                    t = self.tracks[tid]
                    t["kf"].update(fused_points[j]["world_xy"])
                    t["xy"] = fused_points[j]["world_xy"]
                    t["missed"] = 0
                    matched_trk.add(tid)
                    matched_det.add(j)

        # 2. 未対応トラックは missed を増やし、max_missed を超えたら lost_tracks へ
        for tid in track_ids:
            if tid not in matched_trk:
                self.tracks[tid]["missed"] += 1
        still_active: Dict[int, dict] = {}
        for tid, t in self.tracks.items():
            if t["missed"] <= self.max_missed:
                still_active[tid] = t
            else:
                self.lost_tracks[tid] = {"xy": t["xy"], "lost_age": 0}
        self.tracks = still_active

        # 3. lost_tracks の期限切れを削除
        if self.lost_max_age is not None:
            for tid in list(self.lost_tracks.keys()):
                if self.lost_tracks[tid]["lost_age"] > self.lost_max_age:
                    del self.lost_tracks[tid]

        # 4. 未対応の検出: 境界付近は新規 ID、内部は lost_tracks との ReID
        unmatched = [j for j in range(n_det) if j not in matched_det]
        near = [j for j in unmatched if self._is_near_boundary(fused_points[j]["world_xy"])]
        near_set = set(near)
        interior = [j for j in unmatched if j not in near_set]
        for j in near:
            self._new_track(fused_points[j]["world_xy"])

        reid_matched = set()
        if interior and self.lost_tracks:
            lost_ids = list(self.lost_tracks.keys())
            cost = np.full((len(lost_ids), len(interior)), 1e6)
            for a, tid in enumerate(lost_ids):
                for b, j in enumerate(interior):
                    d = float(np.linalg.norm(self.lost_tracks[tid]["xy"] - fused_points[j]["world_xy"]))
                    if d <= self.reid_dist_thr:
                        cost[a, b] = d
            row_idx, col_idx = linear_sum_assignment(cost)
            for a, b in zip(row_idx, col_idx):
                if cost[a, b] <= self.reid_dist_thr:
                    tid, j = lost_ids[a], interior[b]
                    xy = fused_points[j]["world_xy"]
                    self.tracks[tid] = {"xy": xy, "kf": _KF(xy), "missed": 0}   # 速度は引き継がず初期化
                    del self.lost_tracks[tid]
                    reid_matched.add(j)

        for j in interior:
            if j in reid_matched:
                continue
            if self.verbose:
                print(f"  [ReID警告] 牛舎内部で見失いリストに該当無しの新規検出 xy={np.round(fused_points[j]['world_xy'], 2)} -> 新規ID({self.next_id})")
            self._new_track(fused_points[j]["world_xy"])

        # 5. lost_tracks の年齢を進める
        for t in self.lost_tracks.values():
            t["lost_age"] += 1

        return [(tid, t["xy"]) for tid, t in self.tracks.items() if t["missed"] == 0]


def make_kalman_tracker(rv, real_w, real_h):
    """rv の追跡設定(追跡閾値、境界の幅、ReID 距離、lost の寿命)を使い、max_missed だけ KF_MAX_MISSED(既定 5)にする。"""
    return KalmanReIDBevTracker(dist_thr=rv.TRACK_THR_M, max_missed=KF_MAX_MISSED, real_w=real_w, real_h=real_h,
                                edge_margin_m=rv.EDGE_MARGIN, reid_dist_thr=rv.REID_THR, lost_max_age=rv.LOST_AGE)