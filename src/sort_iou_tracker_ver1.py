"""
sort_iou_tracker_ver1.py  (配置: research/phase5/)

IoU ベースの SORT(Bewley et al. 2016)を、牛舎座標(BEV)上の矩形に使うための追跡器。山本先生の論文(DPT フレームワーク)の追跡に合わせる。
  ・統合したクラスタごとに 1 つの矩形を持つ(同じ個体の矩形の平均。論文 3.3)。
  ・各トラックの矩形を、等速直線運動の Kalman フィルタで予測する(状態 [x, y, s, r, vx, vy, vs]。x, y: 中心、s: 面積、r: 縦横比。元の SORT と同じ)。
  ・予測矩形と検出矩形の IoU を、ハンガリー法で 1 対 1 に対応づける。重みは IoU - τ(論文の式 2)。IoU が τ 未満のペアは使わない。論文は τ = 0.1。
  ・対応のなかった検出は新しいトラックにする。対応のなかったトラックは、max_age フレーム連続で対応がないと破棄する。

元の SORT との違い(意図的):
  ・評価は検出ごとの ID が要るので、フレームの全検出に ID を返す(元の SORT の min_hits による「確定前のトラックは出力しない」は使わない)。
  ・検出ごとの ID を直接返す(元の SORT は、出力が [x1, y1, x2, y2, ID] だけで、どの検出かが分からない)。
  ・Kalman の雑音の値は元の SORT のもの(ピクセル用に決められた値)。ここは単位が m なので、SORT_R_SCALE / SORT_Q_SCALE で倍率を変えられる(既定 1.0)。

環境変数(すべて任意):
  SORT_IOU_THR   τ(既定 0.1。論文)
  SORT_MAX_AGE   対応がなくても保持するフレーム数(既定 1。元の SORT の既定。論文に値の記述なし)
  SORT_R_SCALE   観測雑音 R の倍率(既定 1.0) / SORT_Q_SCALE 過程雑音 Q の倍率(既定 1.0)
  SORT_FALLBACK_HALF_M  矩形が作れないクラスタ(全メンバーの射影に失敗)の代わりに、統合点を中心に作る正方形の半辺 [m](既定 0.4)

使い方(別のスクリプトから):
    tracker = SortIouTracker()
    outputs = tracker.update(fused)      # fused: [{"world_xy": ndarray(2), "rect": (x1, y1, x2, y2)}, ...]
    # outputs: [(追跡 ID, fused[i]["world_xy"]), ...](fused と同じ順。座標は同じオブジェクトを返すので、track_ids_for で対応づけられる)
"""

import os

import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_THR = float(os.environ.get("SORT_IOU_THR", 0.1))
MAX_AGE = int(os.environ.get("SORT_MAX_AGE", 5))
R_SCALE = float(os.environ.get("SORT_R_SCALE", 1.0))
Q_SCALE = float(os.environ.get("SORT_Q_SCALE", 1.0))
FALLBACK_HALF_M = float(os.environ.get("SORT_FALLBACK_HALF_M", 0.4))


def rect_to_z(r):
    x1, y1, x2, y2 = r
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w * h, w / h], dtype=np.float64)


def x_to_rect(x):
    s, r = x[2], x[3]
    w = np.sqrt(s * r)
    h = s / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0])


def iou_matrix(a, b):
    """a: (N,4), b: (M,4) の矩形どうしの IoU"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


_F = np.eye(7)
_F[0, 4] = _F[1, 5] = _F[2, 6] = 1.0
_H = np.eye(4, 7)


class _Track:
    _next_id = 1

    def __init__(self, rect):
        self.x = np.zeros(7)
        self.x[:4] = rect_to_z(rect)
        self.P = np.eye(7)
        self.P[4:, 4:] *= 1000.0       # 速度は未観測なので不確かさを大きく
        self.P *= 10.0
        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0
        self.R *= R_SCALE
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.Q *= Q_SCALE
        self.id = _Track._next_id
        _Track._next_id += 1
        self.time_since_update = 0
        self.hits = 1

    def predict(self):
        if self.x[6] + self.x[2] <= 0:
            self.x[6] *= 0.0
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + self.Q
        self.time_since_update += 1
        return x_to_rect(self.x)

    def update(self, rect):
        z = rect_to_z(rect)
        y = z - _H @ self.x
        S = _H @ self.P @ _H.T + self.R
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ _H) @ self.P
        self.time_since_update = 0
        self.hits += 1


class SortIouTracker:
    def __init__(self, iou_thr=IOU_THR, max_age=MAX_AGE):
        self.iou_thr, self.max_age = float(iou_thr), int(max_age)
        self.tracks = []
        _Track._next_id = 1

    def update(self, fused):
        rects = [np.asarray(fp["rect"], dtype=np.float64) for fp in fused]
        # 予測(不正な予測矩形のトラックは捨てる)
        preds, alive = [], []
        for trk in self.tracks:
            p = trk.predict()
            if np.all(np.isfinite(p)):
                preds.append(p)
                alive.append(trk)
        self.tracks = alive
        ious = iou_matrix(preds, rects)
        det_tid = [None] * len(rects)
        matched_trk = set()
        if ious.size:
            w = np.where(ious >= self.iou_thr, ious - self.iou_thr, 0.0)      # 重み IoU - τ(τ 未満は使わない。論文の式 2)
            rows, cols = linear_sum_assignment(-w)
            for r, c in zip(rows, cols):
                if ious[r, c] >= self.iou_thr:
                    self.tracks[r].update(rects[c])
                    det_tid[c] = self.tracks[r].id
                    matched_trk.add(r)
        for c, tid in enumerate(det_tid):                                         # 対応のなかった検出は新しいトラック
            if tid is None:
                trk = _Track(rects[c])
                self.tracks.append(trk)
                det_tid[c] = trk.id
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [(tid, fp["world_xy"]) for tid, fp in zip(det_tid, fused)]


def cluster_rects(clusters, per_camera, det_rect_fn):
    """クラスタごとの矩形(同じ個体の矩形の平均。論文 3.3)。
    det_rect_fn(カメラ名, 検出) -> (x1, y1, x2, y2) または None(射影できない)。
    全メンバーが None のクラスタは、統合点を中心とする正方形(半辺 SORT_FALLBACK_HALF_M)にする。
    戻り値: (矩形のリスト, 代用の矩形を使ったクラスタ数)"""
    out, n_fallback = [], 0
    for mem in clusters:
        rs = [det_rect_fn(c, per_camera[c][i]) for c, i in mem]
        rs = [r for r in rs if r is not None]
        if rs:
            out.append(tuple(np.mean(np.array(rs, dtype=np.float64), axis=0)))
        else:
            pts = np.array([per_camera[c][i]["world_xy"] for c, i in mem], dtype=np.float64)
            cx, cy = pts.mean(axis=0)
            out.append((cx - FALLBACK_HALF_M, cy - FALLBACK_HALF_M, cx + FALLBACK_HALF_M, cy + FALLBACK_HALF_M))
            n_fallback += 1
    return out, n_fallback