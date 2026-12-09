"""
estimate_sigma_he_kai_ver5.py  (配置: research/phase4/he_kai/、同じフォルダの estimate_sigma_he_kai_ver4.py を読み込んで使う)

ver5 (ver4 からの変更): 高さの補正 μ_h と、誤差の分散 (σ_px, σ_h) を、別々の 2 段階で推定する。ver4 は残したまま、別ファイル。
  ver4 : μ_h(姿勢ごと), σ_h(姿勢ごと), σ_px を、1 つの最尤推定で同時に求めていた。
  ver5 : 1 回の実行で、次の 2 段階を続けて行う(別々に実行する必要はない)。
    段階 1  高さの補正 μ_h(姿勢ごと): 同じ牛の 2 カメラの食い違い d = P_i - P_j を、
            d ≈ g_i μ_i - g_j μ_j で最小二乗に当てはめ、食い違いが最小になる μ_h を求める(分散は使わない)。
    段階 2  補正後の食い違い d' = d - (g_i μ_i - g_j μ_j) が、平均 0、共分散 S(= σ_px² J Jᵀ + σ_h² g gᵀ をペアで足したもの)の
            正規分布に従うと仮定し、μ_h を固定したまま、σ_px(と σ_h)の負の対数尤度を最小化する。
  交差検証とブートストラップは、段階 1 と段階 2 の両方をやり直して行う(2 段階の手順全体の評価)。
  出力: sigma_he_kai_ver5.json(形式は ver4 と同じ。phase3 / he_kai_sigma_model_ver1.py がそのまま読める)。
        HE_SIGMA_JSON=<このjson> で使う。
  追加の表示: const モデルについて、ver4(同時推定)と ver5(2 段階)の μ_h, σ_h, σ_px, nll の比較。
  環境変数: ver4 と同じ(HE_FRAME_START/END/STEP, IOU_THR, TRIM_CHI2, N_BOOT, N_BINS, H_A_STANDING, H_A_LYING, ANN_XML_DIR)に加えて
    MU_TRIM_M: 段階 1 で、残差(補正後の食い違いの大きさ)がこの値[m]を超えるペアを除いて、もう一度 μ_h を求める(既定 0 = 除かない。ID 取り違えの外れ値対策)

使い方: uv run python ./phase4/he_kai/estimate_sigma_he_kai_ver5.py
"""

import json
import os

import numpy as np
from scipy.optimize import minimize

import estimate_sigma_he_kai_ver4 as v4

MU_TRIM_M = float(os.environ.get("MU_TRIM_M", 0))


# ---------------------------------------------------------------------------
# 段階 1: 高さの補正 μ_h(最小二乗。分散は使わない)
# ---------------------------------------------------------------------------
def stage1_mu(data, sel, trim_m=None, return_info=False):
    """食い違い d = P_i - P_j を d ≈ g_i μ_{p(i)} - g_j μ_{p(j)} に当てはめる最小二乗解 μ = (μ_standing, μ_lying)。
    sel: 使うペアの番号。trim_m > 0 なら、残差が trim_m [m] を超えるペアを除いて 1 回やり直す。"""
    trim_m = MU_TRIM_M if trim_m is None else trim_m
    i, j = data["i"][sel], data["j"][sel]
    pi, pj = data["pidx"][i], data["pidx"][j]
    gi, gj = data["g"][i], data["g"][j]
    d = data["P"][i] - data["P"][j]
    n = len(sel)
    B = np.zeros((2 * n, 2))
    b = np.empty(2 * n)
    b[0::2], b[1::2] = d[:, 0], d[:, 1]
    for p in range(2):
        for k in range(2):
            B[k::2, p] = np.where(pi == p, gi[:, k], 0.0) - np.where(pj == p, gj[:, k], 0.0)

    def solve(keep_pairs):
        rows = np.flatnonzero(np.repeat(keep_pairs, 2))
        mu, *_ = np.linalg.lstsq(B[rows], b[rows], rcond=None)
        return np.clip(mu, v4.MU_H_BOUNDS[0], v4.MU_H_BOUNDS[1])

    keep = np.ones(n, dtype=bool)
    mu = solve(keep)
    res = (b - B @ mu).reshape(n, 2)
    if trim_m > 0:
        keep = np.linalg.norm(res, axis=1) <= trim_m
        if keep.sum() >= 10:
            mu = solve(keep)
            res = (b - B @ mu).reshape(n, 2)
        else:
            keep = np.ones(n, dtype=bool)
    if not return_info:
        return mu
    d_norm0 = np.linalg.norm(d, axis=1)
    d_norm1 = np.linalg.norm(res, axis=1)
    info = dict(n=int(n), n_used=int(keep.sum()),
                rms_before=float(np.sqrt((d_norm0[keep] ** 2).mean())), rms_after=float(np.sqrt((d_norm1[keep] ** 2).mean())))
    return mu, info


# ---------------------------------------------------------------------------
# 2 段階の推定(ver4 の fit と同じ引数・戻り値 theta = [σ_px..., σ_h(2), μ_h(2)])
# ---------------------------------------------------------------------------
def fit_two_stage(spec, data, sel, x_init=None):
    mu = stage1_mu(data, sel)
    ns = spec.n_sigma
    x0 = np.array(spec.x0() + [0.4, 0.3]) if x_init is None else np.asarray(x_init, dtype=np.float64)[:ns + 2]
    bounds = spec.bounds() + [v4.SIG_H_BOUNDS] * 2
    res = minimize(lambda x: v4.nll_terms(np.concatenate([x, mu]), spec, data, sel)[0].sum(), x0, method="L-BFGS-B", bounds=bounds)
    return np.concatenate([res.x, mu]), float(res.fun)


def main():
    import phase3_bev_multicam_gt_zonepose_ver1 as g
    import Mootrack_core as mc
    import fit_assumed_height_vs_tri_gt_ver1 as fh
    from ultralytics import YOLO
    from Mootrack_core import ROT_FMT, apply_camera_overrides, get_intrinsics, load_floorplan_cameras, resolve_poses

    joint_fit = v4.fit                       # ver4 の同時推定(比較用に残す)
    v4.fit = fit_two_stage                   # ver4 の交差検証・ブートストラップ・モデル比較が、2 段階の推定を使うようにする

    out_dir = g.OUTPUT_DIR / "bev_calibration_refined"
    out_dir.mkdir(parents=True, exist_ok=True)
    ym = v4.load_yolo_module()
    frames = list(range(v4.FRAME_START, v4.FRAME_END + 1, v4.FRAME_STEP))
    cam_ids = list(g.CAM_IDS)
    poses = resolve_poses(apply_camera_overrides(load_floorplan_cameras(g.FLOORPLAN_JSON_PATH)), root="Area1", fmt=ROT_FMT)
    print(f"校正セット: {getattr(mc, 'CALIBRATION_SET', 'Mootrack_core.pyの現在値')} / フレーム {len(frames)}個 ({frames[0]}..{frames[-1]}) / 想定高さ h_a={v4.H_A}")
    print("ver5: 段階 1 で μ_h を最小二乗で求め、段階 2 で μ_h を固定して σ を最尤で求める")
    model = YOLO(ym.YOLO_WEIGHTS_PATH)

    raw, info = v4.build_raw_yolo(frames, ym, model, poses, cam_ids)
    print("\n■ サンプル作成の内訳: " + " / ".join(f"{k} {v}" for k, v in info.items()))
    v4._N_CAM = len(cam_ids)
    data = v4.prepare(raw, poses, get_intrinsics, fh, cam_ids)
    names = sorted({s["cow"] for s in raw})
    name_id = {n: k for k, n in enumerate(names)}
    data["cow"] = np.array([name_id[raw[a]["cow"]] for a in data["i"]])
    n_pairs = len(data["i"])
    print(f"サンプル {len(raw)}件 / 牛の名前 {len(np.unique(data['cow']))}頭 / 2カメラの組 {n_pairs}")
    if n_pairs < 20:
        print("ペアが少なすぎて推定できません")
        return

    # 外れ値の確認(ver4 と同じ。const の 2 段階推定で)
    th0, _ = fit_two_stage(v4.Spec("const"), data, np.arange(n_pairs))
    _, m2 = v4.nll_terms(th0, v4.Spec("const"), data, np.arange(n_pairs))
    print(f"\n■ 初期推定(const, 2 段階)のマハラノビス距離²: 中央値 {np.median(m2):.2f}(理想 1.39) / 90%点 {np.percentile(m2, 90):.1f}(理想 4.6)"
          f" / 99%超(>{v4.CHI2_99}): {(m2 > v4.CHI2_99).mean() * 100:.1f}% / 最大 {m2.max():.1f}")
    if v4.TRIM_CHI2 > 0:
        keep = np.where(m2 <= v4.TRIM_CHI2)[0]
        print(f"  TRIM_CHI2={v4.TRIM_CHI2}: {n_pairs - len(keep)}組を除いて推定し直す")
        for key in ("i", "j", "cow"):
            data[key] = data[key][keep]
        n_pairs = len(keep)

    # 段階 1 の結果
    sel_all = np.arange(n_pairs)
    mu1, st = stage1_mu(data, sel_all, return_info=True)
    print(f"\n■ 段階 1: 高さの補正 μ_h(最小二乗)")
    for k, p in enumerate(v4.POSES):
        print(f"  μ_h {p}: {mu1[k]:+.3f} m  -> h_eff = {v4.H_A[p]} + ({mu1[k]:+.3f}) = {v4.H_A[p] + mu1[k]:.3f} m")
    print(f"  使ったペア {st['n_used']}/{st['n']} / 食い違いの RMS: 補正前 {st['rms_before']:.3f} m -> 補正後 {st['rms_after']:.3f} m")

    # ver4(同時推定)との比較: const
    cs = v4.Spec("const")
    th_j, nll_j = joint_fit(cs, data, sel_all)
    th_t, nll_t = fit_two_stage(cs, data, sel_all)
    print(f"\n■ ver4(同時推定)と ver5(2 段階)の比較(const)")
    print(f"  {'':<14}{'σ_px[px]':>10}{'σ_h立位':>9}{'σ_h横臥':>9}{'μ_h立位':>9}{'μ_h横臥':>9}{'nll':>10}")
    print(f"  {'ver4 同時':<14}{th_j[0]:>10.2f}{th_j[1]:>9.3f}{th_j[2]:>9.3f}{th_j[3]:>+9.3f}{th_j[4]:>+9.3f}{nll_j:>10.2f}")
    print(f"  {'ver5 2 段階':<14}{th_t[0]:>10.2f}{th_t[1]:>9.3f}{th_t[2]:>9.3f}{th_t[3]:>+9.3f}{th_t[4]:>+9.3f}{nll_t:>10.2f}")
    print(f"  nll の差(ver5 - ver4) = {nll_t - nll_j:+.2f}(同時推定が最尤なので、0 以上。小さければ 2 段階にしても当てはまりはほぼ変わらない)")

    rng = np.random.default_rng(v4.SEED)
    results = v4.run_estimation(data, rng)
    best = min(results, key=lambda n: results[n]["cv_nll"])
    print(f"\n選択(CV nll が最小): {best}   ※ 差が小さいモデルどうしは、パラメータの少ない const を優先してよい")
    v4.cmp_cam_vs_const(results, data, cam_ids, rng)

    spec, theta = results[best]["spec"], results[best]["theta"]
    print(f"\nブートストラップ({v4.N_BOOT}回, 牛単位。段階 1・2 の両方をやり直す) 中 ...")
    boots = v4.bootstrap(spec, data, theta, rng)
    lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    labels = ([f"σ_px(r={spec.knots[k]:.0f}px)" for k in range(spec.n_sigma)] if spec.kind == "bins"
              else [f"σ_px {c}" for c in cam_ids] if spec.kind == "cam"
              else {"const": ["σ_px"], "linear": ["σ_px: a", "σ_px: b(/1000px)"]}[spec.kind])
    labels += ["σ_h standing[m]", "σ_h lying[m]", "μ_h standing[m]", "μ_h lying[m]"]
    print(f"{'パラメータ':<22}{'推定値':>10}{'95%区間':>22}")
    for lab, v, a, b in zip(labels, theta, lo, hi):
        print(f"{lab:<22}{v:>10.3f}{('[%.3f, %.3f]' % (a, b)):>22}")
    ns = spec.n_sigma
    for k, p in enumerate(v4.POSES):
        print(f"  h_eff {p}: {v4.H_A[p] + theta[ns + 2 + k]:.3f} m  (h_a {v4.H_A[p]} + μ_h {theta[ns + 2 + k]:+.3f})")

    models, cam_entry = {}, None
    for name, r_ in results.items():
        extra = dict(nll=r_["nll"], aic=r_["aic"], cv_nll=r_["cv_nll"], cv_cov95=r_["cov95"], cv_cov99=r_["cov99"], n_pairs=n_pairs,
                     method="two_stage", stage1=dict(mu_h=dict(zip(v4.POSES, map(float, mu1))), **st))
        if r_["spec"].kind == "cam":
            cam_entry = v4.entry_from_theta(r_["spec"], r_["theta"], dict(extra, cam_ids=cam_ids))
            continue
        models[name] = v4.entry_from_theta(r_["spec"], r_["theta"], extra)
    out = out_dir / "sigma_he_kai_ver5.json"
    best_readable = min(models, key=lambda n: models[n]["cv_nll"])
    print(f"JSON の selected(phase3 が読めるモデルの中で CV nll 最小): {best_readable}")
    out.write_text(json.dumps(dict(selected=best_readable, frames=frames, models=models, cam_experimental=cam_entry),
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nJSON: {out}")
    print("※ 2 段階: μ_h は最小二乗(段階 1)、σ は μ_h を固定した最尤(段階 2)。CV・ブートストラップは牛の名前単位で、段階 1・2 をやり直している。")


if __name__ == "__main__":
    main()