"""
yolo_cache_ver1.py  (配置: research/phase5/)

YOLO の検出(+ 床への投影)をディスクに保存して、2 回目以降の実行で YOLO を回さないようにする共通部品。
どのスクリプトも rf.yolo_world_points_per_camera_with_pose(yolo_model, image_path, poses) を呼んでいるので、この関数を
「保存してあれば読む、無ければ計算して保存する」版に差し替える。呼び出し側のコードは変えなくてよい。

使い方: スクリプトの中で、rf(refine_calibration_ba_ver8 など、yolo_world_points_per_camera_with_pose を持つモジュール)を取り出した直後に 2 行足す。
    import yolo_cache_ver1
    yolo_cache_ver1.enable(rf)
  例: ver16 の評価なら、main() の中の  rf, ym, hk = rv.rf, rv.ym, bl.hk  の次の行。
      YOLO(rf.YOLO_WEIGHTS_PATH) の読み込みはそのまま(数秒。キャッシュにあるフレームでは使われない)。

保存の仕方: baseline_out/yolo_cache_ver1/ に、(画像, 想定高さ, 設定)ごとに 1 ファイル。途中で止めても、そこまでは保存されている。
キャッシュのキー(どれかが変わると別のキャッシュになる = 古い結果を使わない):
    画像のパスとサイズ / 想定高さ(rf.STANDING_HEIGHT_M, rf.LYING_HEIGHT_M) / YOLO の重みファイルの更新日時 /
    カメラの姿勢(R, t)の中身 / rf と Mootrack_core の .py の更新日時(しきい値や校正値を書き換えたとき) / 環境変数 MOOTRACK_CALIB
環境変数: YOLO_CACHE=0 でキャッシュを使わない(毎回計算)、YOLO_CACHE_DIR で保存先を変える。
終了時に「ヒット n / ミス m」を表示する。
注意: rf の関数の中で、上のキー以外の値(環境変数など)に結果が依存する場合は、その値が変わったあとは YOLO_CACHE_DIR を変えるか、フォルダを消す。
"""

import atexit
import hashlib
import os
import pickle
import sys
from pathlib import Path

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_stats = {"hit": 0, "miss": 0}


def _stamp(path):
    try:
        st = os.stat(path)
        return f"{path}|{st.st_mtime_ns}|{st.st_size}"
    except OSError:
        return f"{path}|missing"


def _poses_sig(poses):
    h = hashlib.sha1()
    for cid in sorted(poses):
        p = poses[cid]
        h.update(str(cid).encode())
        for attr in ("R", "t"):
            v = getattr(p, attr, None)
            h.update(np.ascontiguousarray(np.asarray(v, dtype=np.float64)).tobytes() if v is not None else b"none")
    return h.hexdigest()


def enable(rf, cache_dir=None):
    """rf.yolo_world_points_per_camera_with_pose を、ディスクに保存する版に差し替える(2 回呼んでも 1 回分)"""
    if os.environ.get("YOLO_CACHE", "1") == "0":
        print("YOLO キャッシュ: 無効(YOLO_CACHE=0)")
        return
    if getattr(rf.yolo_world_points_per_camera_with_pose, "_cached", False):
        return
    orig = rf.yolo_world_points_per_camera_with_pose
    root = Path(cache_dir or os.environ.get("YOLO_CACHE_DIR") or os.path.join(THIS_DIR, "baseline_out", "yolo_cache_ver1"))
    root.mkdir(parents=True, exist_ok=True)
    core = sys.modules.get("Mootrack_core")
    fixed = "|".join([
        _stamp(getattr(rf, "YOLO_WEIGHTS_PATH", "")),
        _stamp(getattr(rf, "__file__", "")),
        _stamp(getattr(core, "__file__", "")) if core is not None else "",
        os.environ.get("MOOTRACK_CALIB", ""),
    ])
    sig_cache = {}

    def wrapped(yolo_model, image_path, poses, *args, **kwargs):
        pid = id(poses)
        if pid not in sig_cache:
            sig_cache[pid] = _poses_sig(poses)
        try:
            isize = os.stat(image_path).st_size
        except OSError:
            isize = -1
        key = "|".join([str(image_path), str(isize), f"{getattr(rf, 'STANDING_HEIGHT_M', None)!r}", f"{getattr(rf, 'LYING_HEIGHT_M', None)!r}",
                        sig_cache[pid], fixed, repr(args), repr(sorted(kwargs.items()))])
        fn = root / (hashlib.sha1(key.encode()).hexdigest() + ".pkl")
        if fn.exists():
            try:
                with open(fn, "rb") as f:
                    res = pickle.load(f)
                _stats["hit"] += 1
                return res
            except Exception:
                pass                                         # 壊れていたら計算し直す
        res = orig(yolo_model, image_path, poses, *args, **kwargs)
        try:
            tmp = fn.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, fn)
        except Exception as e:
            print(f"(YOLO キャッシュの保存に失敗: {e})")
        _stats["miss"] += 1
        return res

    wrapped._cached = True
    rf.yolo_world_points_per_camera_with_pose = wrapped
    print(f"YOLO キャッシュ: 有効 ({root})")
    atexit.register(lambda: print(f"YOLO キャッシュ: ヒット {_stats['hit']} / ミス {_stats['miss']}"))