"""
eval_idf1_det_ver17.py  (配置: research/phase5/、同じフォルダに sort_iou_tracker_ver1.py と kalman_bev_tracker_ver1.py が必要)  ※ver10 を残したまま、別ファイル

変更(ver17): 検出への牛の名前付け(GT と検出の対応づけ)を、IoU の貪欲法からハンガリー法に変えた(NAME_ASSIGN=greedy で ver16 と同じ)。他は ver16 と同じ。出力名は idf1_det_ver17_...。
変更(ver16): 比較手法 B の有効範囲を、先行研究(Aou ら、VISAPP 2025)の方法にした。ver15 は残したまま、別ファイル。
  Aou らの方法(論文の 3.1(b)、3.2(ii)): 基準面(高さ Ch)への射影の Jacobian のフロベニウスノルムを HE(Homography Error)とし、その近似として、
    画素の周囲 8 近傍の画素を床面に射影したときの、元の画素の射影位置からの距離の平均を使う(式 9、10)。検出 bbox の中心の HE が閾値 T_HE 未満の検出だけを使う。分散は使わない。
  ここでの実装: 魚眼なので、歪み補正前の画像の画素で HE を計算する(論文は補正後の座標)。単位は [m/px]。画像中心から外側へ、HE が T_HE 以上になる手前までを有効範囲とする
    多角形にする(he_kai の多角形と同じ作り方。範囲は画像中心に対して星形)。Ch は IDF1DET_BASE_H(B の高さ。0 以下のときは ZONE_HEIGHT_M)。
  閾値: AOU_HE_THRS(カンマ区切り、[m/px]。既定 0.01,0.02,0.03,0.05)。論文は T_HE をデータセットごとに調整している(0.5 と 1.0)が、単位が書かれておらず、この値はそのまま使えない。
    そのため、複数の閾値で評価して比べる。最初に、カメラごとの半径別の HE と、閾値ごとの有効範囲の面積を表示する(閾値を決める目安)。
  B のジョブ(iou@...)は、閾値ごとに 'iou_t0.10_HE0.02' のような別の手法として評価する(IoU 統合 + SORT は ver15 と同じ)。元の B(orig の範囲)も残すには AOU_KEEP_BASE=1。
  既定値の変更(環境変数なしで、そのまま実行できる): IDF1DET_BASE_H の既定を 0.9(ver14 は 1.45)、HE_SIGMA_JSON の既定を sigma_he_kai_ver5.json(ver14 は ver4)にした。
    実行: uv run python ./phase5/eval_idf1_det_ver17.py   (手法の既定は iou@0.10 euclid maha_h_valid)
  euclid と maha_h_valid は ver15 と同じ。出力の最後の「指標一覧(全体)」が、従来手法(閾値ごと)と提案手法の比較表。出力名は idf1_det_ver16_...。

変更(ver15): 出力する指標を増やした(評価の規則・追跡器は ver14 と同じ。ver14 は残したまま、別ファイル)。
  追加: R(再現率 = 検出できた GT の割合)、P(適合率 = 検出のうち正しい割合)、F1(= 2PR/(P+R))。motmetrics の recall / precision を使う(IDR / IDP とは別物)。
  R / P / F1 は、(フレーム, カメラ)ごとの名前での対応(ID は問わない)で数えた「検出の良さ」。IDR / IDP / IDF1 は、ID まで含めた対応(動画全体で 1 対 1)で数える。
  既存の指標: IDF1, IDP, IDR, IDTP, IDFP, IDFN, IDSw, MOTA, FP, FN, DetA, AssA, HOTA。
  出力の最後に、全体(層=全体)の指標一覧を手法ごとに表示し、idf1_det_summary_all.csv にも保存する(抄録・論文の表用)。
  出力名は idf1_det_ver15_...。
  未検出の扱い(IDF1DET_SKIP_MISSED_SEEN): 既定 0 = 他のカメラで検出できていても、そのカメラの未検出は IDFN に数える(鳥瞰図全体で見る標準の数え方)。1 にすると、他のカメラで検出済みの未検出を外す(ver6〜8 と同じ)。

変更(ver14): 従来手法 B(IoU 統合)の想定高さを、論文どおり「姿勢に関わらず 1 つの高さ」にした。ver13 は残したまま、別ファイル。
  ver13 まで: B も姿勢(立つ・伏せ)ごとの高さ(height_for(pose))で、bbox の 4 点を逆投影していた。
  ver14: B のときだけ、立つ・伏せの両方を IDF1DET_BASE_H [m](既定 1.45)にする。距離・マハラノビス(euclid, maha_h_valid)は、これまでの高さのまま。
  IDF1DET_BASE_H=0 にすると ver13 と同じ(姿勢別の高さ)。
  B の有効範囲(ORIG_AS)の高さ(ZONE_HEIGHT_M)は変えていない。出力名は idf1_det_ver14_...。
  高さを変えるので、YOLO の逆投影の点は、高さごとに別にキャッシュされる(キーに高さが入っている)。

変更(ver13): 問題 1(GT の bbox がなく牛が検出された)の除外を、ID 基準にした。ver12 は残したまま、別ファイル。
  ver12 まで: 名前なしの検出のうち、最も近い牛 g* が「このカメラに GT bbox がない牛」で 1.5 m 以内なら、ID に関係なく外していた(統合の失敗も隠れる)。
  ver13: 上の条件に加えて、別のカメラに「名前が g* の検出」があり、その検出と同じ ID(統合・追跡の結果)の場合だけ外す。
         ID が違う(統合に失敗した)、または別のカメラに g* の検出がない場合は、外さず IDFP に残す。
  IDF1DET_ELSEWHERE_ID=1(既定)で ID 基準。0 にすると ver12 と同じ(位置だけ)。
  ID 基準の既定の形(距離を使わない): 名前のない検出 i と同じ ID で、別のカメラに名前のある検出 j があり、
    j の牛がこのカメラには GT bbox が無い場合だけ、i を外す。牛 1 頭につき 1 つ(その牛にいちばん近い検出)。距離 1.5 m も最近傍の牛も使わない。
  IDF1DET_ELSEWHERE_NEAR=1 にすると、最も近い牛が 1.5 m 以内、という条件も加える(ver13 の最初の形)。
  出力名は idf1_det_ver13_...。追加の件数: 「ID が違うので残した」「別のカメラに g* の検出がないので残した」。

変更(ver12): 指標に MOTA、IDSw、DetA、AssA、HOTA(ID の入れ替わり回数)を追加。内訳の FP(num_false_positives)、FN(num_misses)も CSV に出す。評価の規則と追跡器は ver11 と同じ。
  MOTA = 1 - (FN + FP + IDSw) / GT 延べ数。(フレーム, カメラ) ごとの検出単位。ver9 の除外・追加の規則が FP、FN にも効く。名前なし検出は FP、未検出は FN。
  DetA = TP / (TP + FN + FP)。AssA = TP それぞれについて、(その検出の ID と牛の組が一緒に出た回数) / (その ID の検出数 + その牛の検出数 - 組の回数) を平均したもの。HOTA = sqrt(DetA * AssA)。
    TP は、(フレーム, カメラ)ごとに名前(牛)で対応した検出(ID は問わない)。つまり DetA は ID に依らず、AssA は、検出できた牛について ID の一貫性だけを見る。
    HOTA は、IoU の閾値を 0.05〜0.95 で平均するが、ここは名前での対応なので、閾値は 1 つだけ(IoU 0.3 の名前付けは評価の規則)。
  出力名は idf1_det_ver12_...。

eval_idf1_det_ver11.py の説明(以下は ver11 のまま):
変更(ver11): 追跡器に kalman を追加(距離ベースの ReIDBevTracker + Kalman。保持フレーム数は KF_MAX_MISSED、既定 5)。
  IDF1DET_TRACKER_IOU / IDF1DET_TRACKER_OTHER = orig / sort_iou / kalman。出力名は idf1_det_ver11_...。評価の規則は ver10 と同じ。
  kalman の設定は kalman_bev_tracker_ver1.py の環境変数(KF_MAX_MISSED, KF_R, KF_Q_POS, KF_Q_VEL, KF_P_VEL)。

eval_idf1_det_ver10.py の説明(以下は ver10 のまま):

変更(ver10): 追跡器を選べるようにした(評価の規則は ver9 と同じ)。
  IDF1DET_TRACKER_IOU   = orig(既定、ver9 と同じ距離ベースの ReIDBevTracker) / sort_iou(IoU ベースの SORT + Kalman。山本先生の論文の追跡)
                          → 統合が IoU の手法(B。ジョブ名 iou@...)の追跡器
  IDF1DET_TRACKER_OTHER = orig(既定) / sort_iou  → それ以外の手法(euclid、maha など)の追跡器
  sort_iou のとき、クラスタごとに矩形(同じ個体の矩形の平均)を作って追跡器に渡す。矩形は baseline_iou_ver1.det_polygon(論文の式 8〜11)から作る。
  SORT の設定は sort_iou_tracker_ver1.py の環境変数(SORT_IOU_THR 既定 0.1、SORT_MAX_AGE 既定 1 など)。
  出力: baseline_out/idf1_det_ver11_<IDF1DET_RANGE>_<IoU の追跡器>_<その他の追跡器>/idf1_det_strata.csv(IDF1DET_OUT_DIR で変更可)
  両方 orig にすると、ver9 と同じ値になる(確認用)。
  最後に、sort_iou で矩形が作れず代用の正方形を使ったクラスタ数を表示する。

eval_idf1_det_ver9.py の説明: ※ver8 を残したまま、別ファイル

変更(ver9):
  1. GT_OUT_ZONE(名前の牛 X の GT が有効範囲の外にある検出)の扱い: IDF1DET_ADD_OUT_ZONE_GT=1(既定)
     検出は範囲で絞ったまま、TP の判定は全 GT で行う。範囲外でも名前が付いた検出の牛 X を、そのカメラ・フレームの GT 一覧に加える。
     → ID が X に対応づけられた ID と同じなら TP。別の牛の ID なら IDFP と IDFN の両方(誤統合を隠さない)。
     IDFN の母集団は範囲内のまま(検出されなかった範囲外の牛は数えない)。検出された境界の牛だけが GT に加わるので、再現率がわずかに高く出る偏りがある。
     0 にすると ver8 の方式(IDF1DET_GT_OUT_ZONE_ID_CHECK と IDF1DET_DROP_GT_OUT_ZONE で決まる)に戻る。
  2. 未検出の扱い: IDF1DET_SKIP_MISSED_SEEN の既定を 0 にした。他のカメラで検出できていても、そのカメラの未検出は IDFN に数える(標準の定義)。
     1 にすると、他のカメラで検出済みの未検出を外す(ver6〜8 と同じ)。補足の比較用。
  ver8 と同じ値を出すには: IDF1DET_ADD_OUT_ZONE_GT=0 IDF1DET_SKIP_MISSED_SEEN=1
  出力: baseline_out/idf1_det_ver9_<IDF1DET_RANGE>/idf1_det_strata.csv

eval_idf1_det_ver8.py の説明: ※ver7 の GT_OUT_ZONE の扱いを、厳しい基準に変更(ver7 は残したまま、別ファイル)

変更(ver8): GT が範囲外の検出(名前の牛 X の GT が、そのカメラ・フレームで有効範囲の外)の扱い。
  ver7: 無条件に仮説から外す(境界の誤統合も隠れる)。
  ver8(IDF1DET_GT_OUT_ZONE_ID_CHECK=1、既定): 検出の ID が「X に対応づけられた ID」と同じ場合だけ外す(範囲内なら TP だったもの)。
        ID が別(誤統合・分割)なら、仮説に残して IDFP に数える。X に対応づけられた ID が無い(どのフレームでも範囲内に入らない)場合も、残す。
        X に対応づけられた ID は、範囲内の GT だけで全フレームを通して決める(IDTP 最大の 1 対 1、ハンガリー法)。motmetrics の対応づけと同じ基準だが、
        同点のときの選び方が違う可能性がある(近似)。そのため、評価は全フレームの処理後にまとめて行う(2 段階)。
  IDF1DET_GT_OUT_ZONE_ID_CHECK=0 にすると、ver7 と同じ値になる(確認用)。
  最後に、外した件数(ID が正しい)と、残した件数(ID が別 / 対応づけられた ID なし)を分けて表示する。
  出力: baseline_out/idf1_det_ver8_<IDF1DET_RANGE>/idf1_det_strata.csv
  以降は ver7 の説明(ver7 のファイル名の記述は、ver8 のものとして読む)。

eval_idf1_det_ver7.py の説明: ※ver6 に、除外で隠れていた二重検出と、GT が範囲外の検出の扱いを直す 3 つの変更を追加

追加(ver7): ver6 の除外(IGNORE_ELSEWHERE / SKIP_MISSED_SEEN)の問題点を直す。
  1. IDF1DET_ONE_PER_COW=1(既定): 「GT がこのカメラにない牛」を、床座標を持つ仮想の GT とみなし、名前なし検出と距離(NEAR_GT_M 以内)で
     ハンガリー法により 1 対 1 に対応づける。対応づいた検出(牛 1 頭につき 1 つ)だけを外し、残りの重複は IDFP のまま残す。0 で ver6 と同じ(該当する検出を全部外す)。
  2. IDF1DET_KEEP_OVERLAP=1(既定): このカメラの GT bbox と IoU 0.3 以上で重なる名前なし検出(二重検出の候補、NONAME_TAKEN)は外さない。
     床座標で最も近い牛が別の牛でも、画像の重なりを優先する。0 で ver6 と同じ。
  3. IDF1DET_DROP_GT_OUT_ZONE=1(既定): 検出に付いた名前の牛の GT が、このカメラの有効範囲の外にある検出を、仮説から外す
     (GT が範囲外なら、その検出も評価しない。境界での検出と GT の床座標のずれによる IDFP を無くす)。0 で ver6 と同じ。
  3 つとも 0 にし、ver6 の環境変数も同じにすると、ver6 と同じ値になる(確認用)。
  以降は ver6 の説明(ver6 のファイル名の記述は、ver7 のものとして読む)。

ver6 の説明: eval_idf1_det_ver6.py

追加(ver6): 検出器や GT のラベル付けの都合で生じる、統合と関係のない IDFP / IDFN を数えないための 2 つの除外。
  1. IDF1DET_IGNORE_ELSEWHERE=1(既定): 名前の付かなかった検出のうち、床座標が GT の牛(全カメラの GT から作った牛ごとの位置)から
     NEAR_GT_M(既定 1.5 m)以内にあり、その最も近い GT の牛が「このカメラのタイルには GT を持たない」ものは、仮説から外す(IDFP に数えない)。
     牛はいるが、GT がそのカメラのタイルに付いていない(別のカメラ側にだけ GT がある)場合を想定。
     近くの GT の牛がこのカメラにも GT を持つ場合は、bbox のずれや二重検出なので残す。IDF1DET_ZERO_IOU=1 で、IoU 0 の条件も加える。
  2. IDF1DET_SKIP_MISSED_SEEN=1(既定): GT の牛が、あるカメラで名前の付いた検出を持たない(未検出、または名前が付かなかった)場合、
     同じフレームの他のカメラで、その牛の名前が付いた検出があれば、そのカメラ・フレームの GT を外す(IDFN に数えない)。
     検出は出たが ID が違う場合(誤統合・分割)は、名前が付いているので外さず、IDFN のまま残す。IDF1DET_ZERO_IOU=1 で、
     「GT bbox と重なる検出が 1 つもない」という条件も加える。
  3. IDF1DET_DROP_UNNAMED=1(既定 0): 名前なしの検出を全部、仮説から外す(1 より優先)。検出器の誤検出も IDF1 に入らなくなるので、名前なし検出の件数は別に報告すること。
  1 と 2 を 0 にすると、ver5 と同じ値になる(確認用)。除外した件数は、手法ごとに最後に表示する。
  出力: baseline_out/idf1_det_ver6_<IDF1DET_RANGE>/idf1_det_strata.csv

ver5 の説明:
追加(ver5): 従来の有効範囲(orig)は、許容できるピクセル誤差の表(半径 300 px ごとの誤差の平均)から決めていた。
  これを、HE(改) と同じ分散の基準(k·e <= eps、e = 位置の分散の最大固有値の平方根)に置き換える。ただし B・euclid は高さの誤差を扱わないので、
  検出誤差(σ_px(r)² × J Jᵀ)だけにする(σ_h = 0)。これを px_var と呼ぶ。he_kai は、これに高さ誤差(σ_h² × g gᵀ)を足したもの。
  IDF1DET_RANGE: px_var(既定、全モード共通) / he_kai(全モード共通、ver4 と同じ) / per_mode(手法ごと。B・euclid の範囲は IDF1DET_ORIG_AS、既定 px_var)
  最初に、orig / px_var / he_kai のカメラごとの面積を表示する(範囲の大きさの比較用)。eps と k は maha_h_valid と同じ値(hk.EPS_VALID_M / hk.K_SIGMA)。
  出力: baseline_out/idf1_det_ver5_<IDF1DET_RANGE>/idf1_det_strata.csv
  以降の説明は ver4 のもの。

eval_idf1_det_ver4.py の説明: ※ver3 に「全モード共通の有効範囲」を追加(統合方式だけの違いを見るアブレーション)

追加(ver4): 検出の絞り込みと GT の絞り込みの両方を、全モードで同じ HE(改) の有効範囲(maha_h_valid と同じ多角形)にする(IDF1DET_RANGE=he_kai、既定)。
  手法ごとの範囲だと GT 延べ数が手法で違い(B/euclid 32004、maha 29969)、範囲の差が結果に混ざるため。これで GT 延べ数は全モードで同じになる。
  従来の B / euclid は元の範囲(orig)で動かす手法なので、この評価は「同じ範囲で比べたときの統合方式の違い」(アブレーション)として扱う。
  想定高さは各モードのまま(B・euclid は standing 0.80 / lying 0.55、maha は推定高さ)。
  IDF1DET_RANGE=per_mode にすると、ver3 と同じ(手法ごとの範囲)で、出力は idf1_det_ver4_per_mode/ に分ける。
  以降の説明は ver3 のもの。

eval_idf1_det_ver3.py の説明: ※ver2 に「重なり範囲 / 単眼範囲」の層別を追加し、動きの層は牛単位だけにした

検出単位の IDF1(誤統合・統合し損ねが IDFP / IDFN に出る IDF1)を、層ごとに計算する。
IDF1 の定義・統合・追跡・名前付けは ver1 と同じ(ver1 の関数を import して使う)。1回の実行で全層・全モードを出す。

層(GT の牛の BEV 位置だけから決める。手法には依存しない):
  全体            : すべて(ver1 の結果と一致する確認用)
  動いた牛 / 動かない牛 : 牛単位。全期間で GT の位置が STRAT_ACTIVE_M [m] 以上動いた牛 / それ以外
  重なり範囲 / 単眼範囲 : フレーム単位。その牛の GT 位置が 2 台以上のカメラの有効範囲に入る / 1 台以下
                         (有効範囲は STRAT_RANGE の多角形。全モード共通で固定。eval_stratified_ver2.py と同じ)
  上の組み合わせ  : 動いた牛×重なり範囲 / 動いた牛×単眼範囲 / 動かない牛×重なり範囲 / 動かない牛×単眼範囲
  (ver2 のフレーム単位の「動く牛 / 静止牛」は外した)

層の作り方: 各層で (フレーム, 牛の名前) が層に入るものだけを GT に残し、仮説側は「名前が付いた検出のうち、その名前が層に入るもの」だけを残して、
  ver1 と同じく motmetrics で IDF1 を計算し直す。名前が付かなかった検出(YOLO の誤検出など)は「全体」にだけ数える。
読み方の注意:
  ・層をまたぐ誤統合(例: 重なり範囲の牛と単眼範囲の牛が同じクラスタ)は、各層では片方の牛の検出しか残らないため、どちらの層にも出ない(「全体」にだけ出る)。
    層の IDFP / IDFN の合計は全体と一致しない。
  ・フレーム単位の層(重なり / 単眼)は、牛の軌跡が層の出入りで途切れるので、IDF1 は残ったフレームだけで計算される。
  ・GT延べ数が小さい層は値が不安定。手法ごとの有効範囲が違うので、GT延べ数は手法で違う(全手法で揃える対応は未実装)。

使い方(research/ で):
    HE_POSE_CONSTRAINT=0 uv run python ./phase5/eval_idf1_det_ver5.py iou@0.10 euclid maha_h_valid
環境変数: ver1 と同じ + IDF1DET_RANGE(he_kai 既定 / per_mode) / STRAT_ACTIVE_M(既定2.0) / STRAT_RANGE(重なり判定の有効範囲、既定は共通範囲に合わせる)
出力: research/phase5/baseline_out/idf1_det_ver5_<IDF1DET_RANGE>/idf1_det_strata.csv
"""

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import baseline_iou_ver1 as bl
import render_bev_baseline_ver1 as rb


def _assign_names_hungarian(gts, dets, thr=rb.NAME_IOU):
    """ver17: GT と検出の名前付けを、貪欲法ではなく IoU のハンガリー法(総和最大の 1 対 1)にする。
    IoU が thr 未満の組は採用しない。{gt番号: det番号}"""
    if not gts or not dets:
        return {}
    iou = np.array([[rb._iou_box(g, d["bbox_local"]) for d in dets] for g in gts], dtype=np.float64)
    r, c = linear_sum_assignment(-iou)
    return {int(gi): int(di) for gi, di in zip(r, c) if iou[gi, di] >= thr}


if os.environ.get("NAME_ASSIGN", "hungarian") == "hungarian":   # NAME_ASSIGN=greedy で ver16 と同じ
    rb.assign_names = _assign_names_hungarian
from eval_idf1_det_ver1 import IdMap, add_cam_frame, fuse_points, track_ids_for
from record_idf1_det_events_ver1 import NEAR_GT_M, best_iou, gt_boxes_by_cam, nearest_gt_world

COMMON_RANGE = os.environ.get("IDF1DET_RANGE", "per_mode")     # px_var: 全モード共通・検出誤差だけの分散(既定) / he_kai: 全モード共通・検出誤差+高さ誤差 / per_mode: 手法ごと
ORIG_AS = os.environ.get("IDF1DET_ORIG_AS", "px_var")         # per_mode のとき、B・euclid の範囲(orig)を何に置き換えるか。orig にすると従来の表の範囲
TRACKER_IOU = os.environ.get("IDF1DET_TRACKER_IOU", "sort_iou")        # 統合が IoU の手法(B)の追跡器: orig / sort_iou
TRACKER_OTHER = os.environ.get("IDF1DET_TRACKER_OTHER", "kalman")    # それ以外の手法の追跡器: orig / sort_iou
for _t in (TRACKER_IOU, TRACKER_OTHER):
    if _t not in ("orig", "sort_iou", "kalman"):
        raise SystemExit(f"追跡器 {_t} は非対応(orig / sort_iou / kalman)")
OUT_ROOT = Path(os.environ.get("IDF1DET_OUT_DIR", os.path.join(THIS_DIR, "baseline_out", f"idf1_det_ver17_{COMMON_RANGE}_{TRACKER_IOU}_{TRACKER_OTHER}")))
IGNORE_ELSEWHERE = os.environ.get("IDF1DET_IGNORE_ELSEWHERE", "1") == "1"     # 名前なしで GT が別カメラ側にだけある検出を、仮説から外す
DROP_UNNAMED = os.environ.get("IDF1DET_DROP_UNNAMED", "0") == "1"             # 名前なしの検出を全部仮説から外す(IGNORE_ELSEWHERE より優先)。統合・追跡には使い、IDF1 の数え方からだけ外す
ONE_PER_COW = os.environ.get("IDF1DET_ONE_PER_COW", "1") == "1"                 # 仮想 GT(このカメラに GT が無い牛)と名前なし検出を 1 対 1 に対応づけ、牛 1 頭につき 1 つだけ外す
KEEP_OVERLAP = os.environ.get("IDF1DET_KEEP_OVERLAP", "1") == "1"               # このカメラの GT と IoU 0.3 以上で重なる名前なし検出は外さない(二重検出の候補)
DROP_GT_OUT_ZONE = os.environ.get("IDF1DET_DROP_GT_OUT_ZONE", "1") == "1"       # 名前の牛の GT が範囲外の検出を、仮説から外す
GT_OUT_ZONE_ID_CHECK = os.environ.get("IDF1DET_GT_OUT_ZONE_ID_CHECK", "1") == "1"   # ver8: 上の検出のうち、ID が X に対応づけられた ID と同じものだけ外す(違えば IDFP に残す)。0 で ver7(無条件に外す)
ZERO_IOU = os.environ.get("IDF1DET_ZERO_IOU", "0") == "1"                      # 1 にすると、除外の条件に「GT bbox と IoU 0(少しも重ならない)」を加える(ver6 の最初の版の条件)
SKIP_MISSED_SEEN = os.environ.get("IDF1DET_SKIP_MISSED_SEEN", "0") == "1"      # ver9: 既定 0(未検出は IDFN に数える)
BASE_H = float(os.environ.get("IDF1DET_BASE_H", "0.9"))      # ver16: 既定を 0.9 に変更(ver14 は 1.45)。B(IoU 統合)の想定高さ [m]。立つ・伏せ共通。0 で姿勢別(ver13 と同じ)
AOU_THRS = [float(v) for v in os.environ.get("AOU_HE_THRS", "0.01,0.02,0.03,0.05").split(",") if v.strip()]       # ver16: 先行研究(Aou ら)の HE の閾値 T_HE [m/px]
AOU_KEEP_BASE = os.environ.get("AOU_KEEP_BASE", "0") == "1"                          # ver16: 元の B(orig の範囲)も評価する
ELSEWHERE_NEAR = os.environ.get("IDF1DET_ELSEWHERE_NEAR", "0") == "1"      # ver13: 1 にすると、最も近い牛(1.5 m 以内)の条件も使う。既定 0(使わない)
ELSEWHERE_ID = os.environ.get("IDF1DET_ELSEWHERE_ID", "1") == "1"      # ver13: 問題 1 の除外を ID 基準にする(1 既定)。0 で ver12 と同じ
ADD_OUT_ZONE_GT = os.environ.get("IDF1DET_ADD_OUT_ZONE_GT", "1") == "1"         # ver9: 範囲外でも名前が付いた検出の牛を、そのフレームの GT 一覧に加える     # 検出が出なかった GT を、他カメラで検出できていれば外す
ACTIVE_M = float(os.environ.get("STRAT_ACTIVE_M", 2.0))
STRAT_RANGE = os.environ.get("STRAT_RANGE", COMMON_RANGE if COMMON_RANGE in ("he_kai", "px_var") else "he_kai")


class PxOnlyModel:
    """検出誤差(画素ノイズ σ_px)だけの分散で有効範囲を作るためのラッパー。高さ誤差 σ_h は 0 にする。
    build_valid_polygons が使うのは sigma_px(r) と sigma_h_max() だけ"""

    def __init__(self, model):
        self._m = model

    def sigma_px(self, r):
        return self._m.sigma_px(r)

    def sigma_h_max(self):
        return 0.0
METRICS = ["idf1", "idp", "idr", "idtp", "idfp", "idfn", "num_objects", "num_predictions", "mota", "num_switches", "num_false_positives", "num_misses", "recall", "precision"]
STRATA_ORDER = ["全体", "動いた牛", "動かない牛", "重なり範囲", "単眼範囲",
                "動いた牛×重なり", "動いた牛×単眼", "動かない牛×重なり", "動かない牛×単眼"]


def gt_series(frame_indices, rf, poses, xml_dir, image_dir):
    """全フレームの GT の牛の位置 {名前: [(サンプル番号, フレーム番号, xy)]}(処理するフレームだけ。YOLO は使わない)"""
    series = defaultdict(list)
    k = 0
    for fi in frame_indices:
        xml_path = xml_dir / f"{rf.frame_name(fi)}.xml"
        image_path = image_dir / f"{rf.frame_name(fi)}.jpg"
        if not (image_path.exists() and xml_path.exists()):
            continue
        per_cam = rf.gt_world_points_per_camera(rf.parse_voc_annotation(xml_path), poses, rf.IMAGE_WIDTH_PX)
        for items in per_cam.values():
            for it in items:
                series[it["name"]].append((k, fi, np.asarray(it["world_xy"], dtype=np.float64)))
        k += 1
    return series


_NB8 = np.array([[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]], dtype=np.float64)


def _he_at(uv, p, fx, fy, cx, cy, xi, alpha, height_m):
    """Aou ら(式 10): 画素 uv(N,2) の HE = 8 近傍の画素を床面(高さ height_m の面)に射影したときの、uv の射影位置からの距離の平均 [m/px]。
    戻り値: (HE (N,), 有効フラグ (N,), uv の射影位置 (N,2))"""
    from Mootrack_core import unproject_to_floor
    n = len(uv)
    pts = np.concatenate([uv] + [uv + d for d in _NB8])
    xy, v = unproject_to_floor(pts, p.R, p.t, fx, fy, cx, cy, xi, alpha, floor_z=-height_m)
    xy0 = xy[:n]
    ok = v[:n].copy()
    disp = []
    for k in range(8):
        sl = slice((k + 1) * n, (k + 2) * n)
        ok &= v[sl]
        disp.append(np.linalg.norm(xy[sl] - xy0, axis=1))
    return np.mean(disp, axis=0), ok, xy0


def _radius_grid():
    try:
        from compute_acceptable_fisheye_radius import MAX_RADIUS_PX, RADIUS_STEP_PX
    except Exception:
        MAX_RADIUS_PX, RADIUS_STEP_PX = 1800, 10
    return int(RADIUS_STEP_PX), int(MAX_RADIUS_PX)


def build_aou_he_polygons(poses, cam_ids, get_intrinsics_fn, thr, height_m, n_angles=144, verbose=True):
    """先行研究(Aou ら)の有効範囲: HE < thr [m/px] を満たす範囲の多角形(世界座標)。cam_id -> (M, 2)。
    画像中心から外側へ、各方向で最初に HE >= thr になる手前までを有効とする(he_kai の多角形と同じ作り方)。"""
    step, rmax = _radius_grid()
    ang = 2.0 * np.pi * np.arange(n_angles) / n_angles
    polygons = {}
    for cid in cam_ids:
        p = poses[cid]
        fx, fy, cx, cy, xi, alpha = get_intrinsics_fn(cid)
        alive = np.ones(n_angles, dtype=bool)
        last_xy = np.zeros((n_angles, 2))
        last_r = np.zeros(n_angles)
        for r in range(step, rmax + 1, step):
            uv = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)
            he, ok, xy0 = _he_at(uv, p, fx, fy, cx, cy, xi, alpha, height_m)
            alive &= ok & (he < thr)
            if not alive.any():
                break
            last_xy[alive] = xy0[alive]
            last_r[alive] = r
        keep = last_r > 0
        polygons[cid] = last_xy[keep]
        if verbose:
            rr = last_r[keep]
            msg = f"平均 {rr.mean():.0f}px (最小 {rr.min():.0f} / 最大 {rr.max():.0f})" if keep.any() else "有効範囲なし"
            print(f"  {cid}: Aou らの有効範囲 (HE < {thr:g} m/px, 高さ {height_m} m) 半径 {msg} -> 多角形点数={int(keep.sum())}")
    return polygons


def he_profile(poses, cam_ids, get_intrinsics_fn, height_m, radii=(0, 300, 600, 900, 1200, 1500)):
    """カメラごとの、画像中心からの半径別の HE の平均 [m/px](閾値を決める目安)"""
    ang = 2.0 * np.pi * np.arange(36) / 36
    out = {}
    for cid in cam_ids:
        p = poses[cid]
        fx, fy, cx, cy, xi, alpha = get_intrinsics_fn(cid)
        row = []
        for r in radii:
            uv = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)
            he, ok, _ = _he_at(uv, p, fx, fy, cx, cy, xi, alpha, height_m)
            row.append(float(he[ok].mean()) if ok.any() else float("nan"))
        out[cid] = row
    return out


def build_flags(series, strat_polys):
    """overlap[(フレーム番号, 名前)] = GT 位置が 2 台以上のカメラの有効範囲に入るか / active = 動いた牛の名前の集合 / all_names"""
    from curved_zone_utils_ver1 import point_in_polygon
    overlap, active = {}, set()
    for name, ser in series.items():
        pts = np.array([p for _, _, p in ser])
        if float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1))) >= ACTIVE_M:
            active.add(name)
        for k, fi, p in ser:
            overlap[(fi, name)] = sum(point_in_polygon(p, poly) for poly in strat_polys.values()) >= 2
    return overlap, active, set(series)


def main():
    import motmetrics as mm
    import pandas as pd
    from ultralytics import YOLO

    jobs = bl.parse_args(sys.argv[1:] or ["iou@0.10", "euclid", "maha_h_valid"])
    import render_bev_trajectory_he_kai_ver6 as rv
    rf, ym, hk = rv.rf, rv.ym, bl.hk
    import yolo_cache_ver1                      # ver17: 検出済みの YOLO 結果を再利用(YOLO_CACHE=0 で無効)
    yolo_cache_ver1.enable(rf)
    from Mootrack_core import (CAM_IDS, ROT_FMT, apply_camera_overrides, filter_outside_floorplan_bounds, load_floorplan,
                               get_intrinsics, resolve_poses, union_find_clusters)
    from curved_zone_utils_ver1 import N_ANGLES, ZONE_HEIGHT_M, build_camera_polygons, filter_by_curved_zone, get_adjacent_pairs
    from he_kai_sigma_model_ver1 import build_valid_polygons, load_model

    rf.USE_POSE_CONSTRAINT = os.environ.get("HE_POSE_CONSTRAINT", "0") == "1"      # 既定 OFF
    print(f"姿勢別統合制約: {'ON' if rf.USE_POSE_CONSTRAINT else 'OFF'} / フレーム {rv.FRAME_START}〜{rv.FRAME_END} 刻み {rv.FRAME_STEP} / B の方式: {bl.BASE_STYLE}")
    print(f"層分け: 動いた牛 = 全期間で {ACTIVE_M} m 以上 / 重なり範囲 = 2台以上の有効範囲({STRAT_RANGE})に入る")

    import gt_ignore_ver1 as gi
    gt_ignore_state = gi.apply(ym)

    os.environ.setdefault("HE_SIGMA_MODEL", "const")
    json_path = os.environ.get("HE_SIGMA_JSON") or str(Path(rf.OUTPUT_DIR) / "bev_calibration_refined" / "sigma_he_kai_ver5.json")      # ver16: 既定を ver5(2 段階推定)に変更(ver14 は ver4)
    if not Path(json_path).exists():
        raise SystemExit(f"σ の JSON がありません: {json_path}\nHE_SIGMA_JSON でパスを指定してください")
    model = load_model(json_path)
    print(model.describe())

    regions, cameras_json, real_w, real_h = load_floorplan(rf.FLOORPLAN_JSON_PATH)
    poses = resolve_poses(apply_camera_overrides(cameras_json), root="Area1", fmt=ROT_FMT)
    hk._YM, hk._MODEL = ym, model
    hk.setup_poses(poses)
    bl.MAP_WH = (real_w, real_h)
    orig_heights = (rf.STANDING_HEIGHT_M, rf.LYING_HEIGHT_M)

    adjacent_pairs = get_adjacent_pairs(CAM_IDS)
    poly_cache = {}
    aou_height = BASE_H if BASE_H > 0 else ZONE_HEIGHT_M          # ver16: Aou らの基準面の高さ Ch

    def get_poly(kind):
        """有効範囲の多角形 {カメラ: 点列}。orig: 許容ピクセル誤差の表(300px 毎の誤差平均) / he_kai: 検出誤差+高さ誤差の分散 / px_var: 検出誤差だけの分散"""
        if kind not in poly_cache:
            if kind == "orig":
                poly_cache[kind] = build_camera_polygons(poses, CAM_IDS, get_intrinsics, height_m=ZONE_HEIGHT_M, n_angles=N_ANGLES)
            elif kind == "he_kai":
                poly_cache[kind] = build_valid_polygons(poses, CAM_IDS, get_intrinsics, model, hk.EPS_VALID_M, hk.K_SIGMA,
                                                        height_m=ZONE_HEIGHT_M, n_angles=N_ANGLES)
            elif kind == "px_var":
                poly_cache[kind] = build_valid_polygons(poses, CAM_IDS, get_intrinsics, PxOnlyModel(model), hk.EPS_VALID_M, hk.K_SIGMA,
                                                        height_m=ZONE_HEIGHT_M, n_angles=N_ANGLES)
            elif kind.startswith("aou_he@"):
                poly_cache[kind] = build_aou_he_polygons(poses, CAM_IDS, get_intrinsics, float(kind.split("@")[1]), aou_height, N_ANGLES)
            else:
                raise SystemExit(f"有効範囲 {kind} は非対応")
        return poly_cache[kind]

    exclude = getattr(ym, "EXCLUDE_GT_NAMES", set())

    plans = []
    for name, thr, hk_mode in jobs:
        if hk_mode is None:
            plans.append(dict(name=name, kind="iou", thr=thr, heights=bl.BASE_HEIGHTS, polygons="orig"))
        else:
            cfg = hk.MODES[hk_mode]
            if cfg.get("zone") or cfg.get("gate") or cfg.get("rescue"):
                raise SystemExit(f"{hk_mode} は非対応(zone/gate/rescue 系)")
            plans.append(dict(name=name, kind=cfg["match"], thr=None, heights=cfg["heights"], polygons=cfg["polygons"]))
    expanded = []
    for p in plans:                 # ver16: B(IoU 統合)は、Aou らの有効範囲(閾値ごと)の手法に置き換える
        if p["kind"] != "iou" or not AOU_THRS:
            expanded.append(p)
            continue
        if AOU_KEEP_BASE:
            expanded.append(p)
        for t_ in AOU_THRS:
            q = dict(p)
            q["name"] = f"{p['name']}_HE{t_:g}"
            q["he_thr"] = t_
            expanded.append(q)
    plans = expanded
    if COMMON_RANGE in ("he_kai", "px_var"):
        print(f"注意: IDF1DET_RANGE={COMMON_RANGE} でも、Aou らの範囲の手法(_HE...)は、自分の範囲で絞る(GT 延べ数が手法ごとに違う)")
    polys = {}
    for p in plans:
        if p.get("he_thr") is not None:
            polys[p["name"]] = get_poly(f"aou_he@{p['he_thr']:g}")
        elif COMMON_RANGE in ("he_kai", "px_var"):    # 全モード共通: 検出の絞り込みも GT の絞り込みも、同じ範囲にする
            polys[p["name"]] = get_poly(COMMON_RANGE)
        elif p["polygons"] in ("he_kai", "orig"):    # per_mode: 手法ごとの範囲。orig は ORIG_AS(既定 px_var)に置き換える
            polys[p["name"]] = get_poly("he_kai" if p["polygons"] == "he_kai" else ORIG_AS)
        else:
            raise SystemExit(f"{p['name']}: 有効範囲 {p['polygons']} は非対応")

    def area(poly):
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    print("\n有効範囲の面積 [m2](カメラごと):")
    kinds = ["orig", "px_var", "he_kai"] + [f"aou_he@{t_:g}" for t_ in AOU_THRS]
    print("  " + "".join(f"{k:>13}" for k in ["camera"] + kinds))
    for cid in CAM_IDS:
        print("  " + f"{cid:>13}" + "".join(f"{area(get_poly(k)[cid]):>13.1f}" if len(get_poly(k)[cid]) >= 3 else f"{'-':>13}" for k in kinds))
    print(f"  (px_var / he_kai の基準: k·e <= eps, k={hk.K_SIGMA}, eps={hk.EPS_VALID_M} m。px_var は高さ誤差 σ_h を 0 にしたもの)")
    radii = (0, 300, 600, 900, 1200, 1500)
    print(f"\nAou らの HE [m/px](高さ {aou_height} m の面。画像中心からの半径別の平均。閾値を決める目安):")
    print("  " + f"{'camera':>10}" + "".join(f"{'r=' + str(r_):>10}" for r_ in radii))
    for cid, row in he_profile(poses, CAM_IDS, get_intrinsics, aou_height, radii).items():
        print("  " + f"{cid:>10}" + "".join(f"{v_:>10.4f}" for v_ in row))
    print()

    xml_dir, image_dir = Path(rf.XML_DIR), Path(rf.IMAGE_DIR)
    frame_indices = list(range(rv.FRAME_START, rv.FRAME_END + 1, rv.FRAME_STEP))

    # 先に全フレームの GT の位置から、動き別の層を決める(手法に依存しない)
    series = gt_series(frame_indices, rf, poses, xml_dir, image_dir)
    strat_polys = get_poly(STRAT_RANGE)
    overlap, active, all_names = build_flags(series, strat_polys)
    n_ov = sum(1 for v in overlap.values() if v)
    print(f"GT の牛 {len(all_names)} 頭(動いた牛 {len(active)} 頭) / 牛×フレーム {len(overlap)} 件(重なり範囲 {n_ov} / 単眼範囲 {len(overlap) - n_ov}、範囲={STRAT_RANGE})")
    is_act = lambda n: n in active
    is_ov = lambda fi, n: overlap.get((fi, n), False)
    known = lambda fi, n: (fi, n) in overlap
    preds = {
        "全体":             lambda fi, n: True,
        "動いた牛":         lambda fi, n: is_act(n),
        "動かない牛":       lambda fi, n: n in all_names and not is_act(n),
        "重なり範囲":       lambda fi, n: is_ov(fi, n),
        "単眼範囲":         lambda fi, n: known(fi, n) and not is_ov(fi, n),
        "動いた牛×重なり":   lambda fi, n: is_act(n) and is_ov(fi, n),
        "動いた牛×単眼":     lambda fi, n: is_act(n) and known(fi, n) and not is_ov(fi, n),
        "動かない牛×重なり": lambda fi, n: n in all_names and not is_act(n) and is_ov(fi, n),
        "動かない牛×単眼":   lambda fi, n: n in all_names and not is_act(n) and known(fi, n) and not is_ov(fi, n),
    }

    yolo_model = YOLO(rf.YOLO_WEIGHTS_PATH)
    cache = {}
    accs = {(p["name"], s): mm.MOTAccumulator(auto_id=True) for p in plans for s in STRATA_ORDER}
    gt_maps = {p["name"]: IdMap(1_000_000) for p in plans}
    hyp_maps = {p["name"]: IdMap(10_000_000) for p in plans}
    from sort_iou_tracker_ver1 import SortIouTracker, cluster_rects
    trk_kind = {p["name"]: (TRACKER_IOU if p["kind"] == "iou" else TRACKER_OTHER) for p in plans}
    from kalman_bev_tracker_ver1 import make_kalman_tracker
    def _mk(kind):
        if kind == "sort_iou":
            return SortIouTracker()
        if kind == "kalman":
            return make_kalman_tracker(rv, real_w, real_h)
        return rv.make_tracker(real_w, real_h)
    trackers = {p["name"]: _mk(trk_kind[p["name"]]) for p in plans}
    print("追跡器: " + " / ".join(f"{n}={k}" for n, k in trk_kind.items()))
    rect_fallback = defaultdict(int)
    stats = {p["name"]: defaultdict(int) for p in plans}
    pending = {p["name"]: [] for p in plans}
    n_frames = 0

    for frame_idx in frame_indices:
        xml_path = xml_dir / f"{rf.frame_name(frame_idx)}.xml"
        image_path = image_dir / f"{rf.frame_name(frame_idx)}.jpg"
        if not (image_path.exists() and xml_path.exists()):
            continue
        gt_objects = rf.parse_voc_annotation(xml_path)
        gt_per_cam_all = rf.gt_world_points_per_camera(gt_objects, poses, rf.IMAGE_WIDTH_PX)
        gt_boxes = gt_boxes_by_cam(gt_objects, CAM_IDS, rf.IMAGE_WIDTH_PX / len(CAM_IDS), exclude)
        _acc = defaultdict(list)
        for _items in gt_per_cam_all.values():
            for _it in _items:
                if _it["name"] not in exclude:
                    _acc[_it["name"]].append(np.asarray(_it["world_xy"], dtype=float))
        gt_world = {n_: [float(v) for v in np.mean(ps, axis=0)] for n_, ps in _acc.items()}
        n_frames += 1

        for p in plans:
            rv.set_heights(p["heights"], orig_heights, model)
            if p["kind"] == "iou" and BASE_H > 0:
                rf.STANDING_HEIGHT_M = rf.LYING_HEIGHT_M = BASE_H          # ver14: B は 1 つの高さ
            key = (frame_idx, round(rf.STANDING_HEIGHT_M, 4), round(rf.LYING_HEIGHT_M, 4))
            if key not in cache:
                cache[key] = rf.yolo_world_points_per_camera_with_pose(yolo_model, image_path, poses)
            per_camera = {cid: [dict(it) for it in items] for cid, items in cache[key].items()}
            filtered = filter_by_curved_zone(rf.deduplicate_per_camera(per_camera, rf.DEDUP_IOU_THRESHOLD), polys[p["name"]])
            filtered = filter_outside_floorplan_bounds(filtered, real_w, real_h, margin_m=0.0, verbose=False)
            gt_in_zone = filter_by_curved_zone(gt_per_cam_all, polys[p["name"]])

            covs = None
            if p["kind"] == "iou":
                clusters = rb.fuse_iou_detail(filtered, adjacent_pairs, p["thr"], rf.USE_POSE_CONSTRAINT, ym.height_for)["clusters"]
            else:
                if p["kind"] == "maha":
                    covs = {(cid, i): hk.det_covariance(cid, it, ym.height_for) for cid, items in filtered.items() for i, it in enumerate(items)}
                    accepted, _ = hk.match_mahalanobis(filtered, adjacent_pairs, covs, rf.USE_POSE_CONSTRAINT)
                else:
                    accepted = rf.match_zone_pose_constrained(filtered, adjacent_pairs, rf.DIST_THR_FUSION_M, rf.USE_POSE_CONSTRAINT)
                    if isinstance(accepted, tuple) and len(accepted) == 2 and isinstance(accepted[1], int):
                        accepted = accepted[0]
                accepted = [(a[0], a[1]) for a in accepted]
                keys = [(cid, i) for cid, items in filtered.items() for i in range(len(items))]
                groups = defaultdict(list)
                if keys:
                    roots = union_find_clusters(keys, accepted)
                    for k in keys:
                        groups[roots[k]].append(k)
                clusters = list(groups.values())

            fused = fuse_points(clusters, filtered, covs)
            if trk_kind[p["name"]] == "sort_iou":
                def _det_rect(cid_, it_, _hf=ym.height_for):
                    poly = bl.det_polygon(cid_, it_, _hf(it_.get("pose")))       # 論文の式 8〜11 の矩形(shapely の box)。射影できなければ None
                    return None if poly is None else poly.bounds
                rects_, n_fb = cluster_rects(clusters, filtered, _det_rect)
                rect_fallback[p["name"]] += n_fb
                for fp_, r_ in zip(fused, rects_):
                    fp_["rect"] = r_
            outputs = trackers[p["name"]].update(fused)
            tids = track_ids_for(fused, outputs)
            hyp_of = {}
            for ci_, mem in enumerate(clusters):
                for k in mem:
                    hyp_of[k] = tids[ci_] if tids[ci_] is not None else f"noid:{frame_idx}:{ci_}"
            names = rb.detection_names(gt_objects, filtered, CAM_IDS, rf.IMAGE_WIDTH_PX, exclude)

            st = stats[p["name"]]
            cam_data = {}
            cam_names = {c_: [names.get((c_, i_)) for i_ in range(len(filtered.get(c_, [])))] for c_ in CAM_IDS}      # 全カメラの検出の名前と ID(ver13: 別のカメラの検出を見る)
            cam_hyp = {c_: [hyp_of[(c_, i_)] for i_ in range(len(filtered.get(c_, [])))] for c_ in CAM_IDS}
            for cid in CAM_IDS:
                items = filtered.get(cid, [])
                n_det = len(items)
                gt_names = [it["name"] for it in gt_in_zone.get(cid, [])]
                det_names = [names.get((cid, i)) for i in range(n_det)]
                hyp_ids = [hyp_of[(cid, i)] for i in range(n_det)]
                alive = list(range(n_det))
                out_zone = []
                if ADD_OUT_ZONE_GT:
                    zone_set = set(gt_names)
                    extra = list(dict.fromkeys(det_names[i] for i in alive if det_names[i] is not None and det_names[i] not in zone_set))
                    st["added_out_zone_gt"] += len(extra)
                    gt_names = gt_names + extra            # 検出された範囲外の牛だけ、GT 一覧に加える(IDFN の母集団は範囲内のまま)
                elif DROP_GT_OUT_ZONE:
                    zone_set = set(gt_names)
                    out_zone = [i for i in alive if det_names[i] is not None and det_names[i] not in zone_set]
                    if not GT_OUT_ZONE_ID_CHECK:           # ver7: 無条件に外す
                        st["dropped_gt_out_zone"] += len(out_zone)
                        oz_set = set(out_zone)
                        alive = [i for i in alive if i not in oz_set]
                        out_zone = []                      # ver8: 外すかどうかは、全フレームの処理後に、ID の対応づけを見て決める
                if DROP_UNNAMED:
                    st["dropped_unnamed"] += sum(1 for n in det_names if n is None)
                    alive = [i for i in alive if det_names[i] is not None]
                elif IGNORE_ELSEWHERE and gt_world:
                    here = {nm for nm, _ in gt_boxes[cid]}
                    virtual = {n_: pos for n_, pos in gt_world.items() if n_ not in here}      # このカメラに GT bbox が無い牛(床座標だけを持つ仮想の GT)
                    cand, cand_cow = [], {}
                    id_mode = ELSEWHERE_ID and not ELSEWHERE_NEAR       # ver13 の既定: 距離を使わず、同じ ID の別カメラの検出の名前だけで決める
                    for i in alive:
                        if det_names[i] is not None:
                            continue
                        if id_mode:
                            cows = sorted({cam_names[c2][j] for c2 in CAM_IDS if c2 != cid for j in range(len(cam_names[c2]))
                                           if cam_names[c2][j] is not None and cam_hyp[c2][j] == hyp_ids[i]}, key=str)
                            if not cows:
                                st["kept_elsewhere_noid"] += 1        # 同じ ID で名前のある検出が、別のカメラにない(統合の失敗など): 残す(IDFP)
                                continue
                            cows = [n_ for n_ in cows if n_ in virtual]
                            if not cows:
                                st["kept_elsewhere_hasgt"] += 1       # その牛はこのカメラにも GT がある(重複など): 残す(IDFP)
                                continue
                            near_n = cows[0]
                        else:
                            near_n, near_m = nearest_gt_world(items[i]["world_xy"], gt_world)
                            if near_n is None or near_m > NEAR_GT_M or near_n not in virtual:
                                continue
                        iou_here = best_iou(items[i]["bbox_local"], gt_boxes[cid])[0]
                        if KEEP_OVERLAP and iou_here >= rb.NAME_IOU:
                            st["kept_overlap"] += 1
                            continue
                        if ZERO_IOU and iou_here > 0:
                            continue
                        if ELSEWHERE_ID and not id_mode:               # 距離も使う版(ver13 の最初の形): 別のカメラで名前が near_n の検出が、同じ ID のときだけ外す
                            others = [(c2, j) for c2 in CAM_IDS if c2 != cid for j in range(len(cam_names[c2])) if cam_names[c2][j] == near_n]
                            if not others:
                                st["kept_elsewhere_noname"] += 1
                                continue
                            if not any(cam_hyp[c2][j] == hyp_ids[i] for c2, j in others):
                                st["kept_elsewhere_diffid"] += 1
                                continue
                        cand.append(i)
                        cand_cow[i] = near_n
                    if ONE_PER_COW and cand and id_mode:               # 牛 1 頭につき 1 つだけ外す(その牛の位置にいちばん近い検出)
                        best = {}
                        for i in cand:
                            d = float(np.hypot(items[i]["world_xy"][0] - virtual[cand_cow[i]][0], items[i]["world_xy"][1] - virtual[cand_cow[i]][1]))
                            if cand_cow[i] not in best or d < best[cand_cow[i]][0]:
                                best[cand_cow[i]] = (d, i)
                        drop = {i for _, i in best.values()}
                        st["kept_dup"] += len(cand) - len(drop)
                    elif ONE_PER_COW and cand and virtual:
                        vn = list(virtual)
                        cost = np.full((len(cand), len(vn)), 1e6)
                        for a, i in enumerate(cand):
                            xy = items[i]["world_xy"]
                            for b, n_ in enumerate(vn):
                                d = float(np.hypot(xy[0] - virtual[n_][0], xy[1] - virtual[n_][1]))
                                if d <= NEAR_GT_M:
                                    cost[a, b] = d
                        rows_, cols_ = linear_sum_assignment(cost)
                        drop = {cand[a] for a, b in zip(rows_, cols_) if cost[a, b] <= NEAR_GT_M}
                        st["kept_dup"] += len(cand) - len(drop)      # 牛 1 頭につき 1 つを超える検出(重複): IDFP のまま残す
                    else:
                        drop = set(cand)
                    st["ignored_unnamed"] += len(drop)
                    alive = [i for i in alive if i not in drop]
                cam_data[cid] = (gt_names, det_names, hyp_ids, alive, items, out_zone)
            named_in = {cid: {n for n in cd[1] if n is not None} for cid, cd in cam_data.items()}
            for cid in CAM_IDS:
                gt_names, det_names, hyp_ids, alive, items, out_zone = cam_data[cid]
                if SKIP_MISSED_SEEN:
                    kept = []
                    for n in gt_names:
                        if n not in named_in[cid] and any(n in named_in[c2] for c2 in CAM_IDS if c2 != cid):
                            box = next((b for nm, b in gt_boxes[cid] if nm == n), None)
                            iou_max = max((rb._iou_box(box, it["bbox_local"]) for it in items), default=0.0) if box is not None else 0.0
                            if not ZERO_IOU or iou_max <= 0:
                                st["skipped_missed"] += 1
                                continue
                        kept.append(n)
                    gt_names = kept
                pending[p["name"]].append((frame_idx, cid, gt_names, det_names, hyp_ids, alive, out_zone))      # 評価は、全フレームの処理後にまとめて行う
            st = stats[p["name"]]
            st["clusters"] += len(clusters)
            st["mixed_clusters"] += sum(1 for mem in clusters if len({names[k] for k in mem if names.get(k)}) >= 2)
        rv.set_heights("orig", orig_heights, model)
        if n_frames % 20 == 0:
            print(f"  {n_frames} フレーム処理済み (直近 {rf.frame_name(frame_idx)})")

    # ---- 2 段階目: 牛 X に対応づけられた ID を決め、GT が範囲外の検出を、ID が正しいものだけ外してから、評価する ----
    for p in plans:
        pn = p["name"]
        st = stats[pn]
        cnt = defaultdict(int)       # (ID, 牛の名前) → 範囲内の GT と名前が一致した検出の数(IDTP の候補)
        for fi, cid, g_names, d_names, h_ids, alive, oz in pending[pn]:
            gset = set(g_names)
            for i in alive:
                n = d_names[i]
                if n is not None and n in gset:
                    cnt[(h_ids[i], n)] += 1
        cow2id = {}
        hyps = sorted({h for h, _ in cnt}, key=str)
        cows = sorted({n for _, n in cnt}, key=str)
        if hyps and cows:
            hi = {h: a for a, h in enumerate(hyps)}
            ci = {n: b for b, n in enumerate(cows)}
            mat = np.zeros((len(hyps), len(cows)))
            for (h, n), v in cnt.items():
                mat[hi[h], ci[n]] = v
            r_, c_ = linear_sum_assignment(-mat)             # IDTP が最大になる ID と牛の 1 対 1
            for a, b in zip(r_, c_):
                if mat[a, b] > 0:
                    cow2id[cows[b]] = hyps[a]
        for fi, cid, g_names, d_names, h_ids, alive, oz in pending[pn]:
            drop = set()
            for i in oz:
                n = d_names[i]
                if n not in cow2id:
                    st["kept_out_zone_noid"] += 1            # X に対応づけられた ID が無い: 残す(IDFP)
                elif cow2id[n] == h_ids[i]:
                    drop.add(i)                              # ID が正しい: 範囲内なら TP だったので、外す
                    st["dropped_gt_out_zone"] += 1
                else:
                    st["kept_out_zone_wrong"] += 1           # ID が別の牛のもの: 残す(IDFP)
            alive_f = [i for i in alive if i not in drop]
            for s in STRATA_ORDER:
                pr = preds[s]
                g = [n for n in g_names if pr(fi, n)]
                keep = [i for i in alive_f if s == "全体" or (d_names[i] is not None and pr(fi, d_names[i]))]
                add_cam_frame(accs[(pn, s)], g, [d_names[i] for i in keep], [h_ids[i] for i in keep], gt_maps[pn], hyp_maps[pn])

    mh = mm.metrics.create()
    rows = []
    for p in plans:
        for s in STRATA_ORDER:
            r = mh.compute(accs[(p["name"], s)], metrics=METRICS, name=p["name"]).iloc[0].to_dict()
            rows.append(dict(mode=p["name"], 層=s, **{k: float(v) for k, v in r.items()}))
    def hota_parts(acc):
        ev = acc.mot_events
        ev = ev[ev["Type"].isin(["MATCH", "SWITCH", "FP", "MISS"])]
        tp = ev[ev["Type"].isin(["MATCH", "SWITCH"])]
        n_tp, n_fp, n_fn = len(tp), int((ev["Type"] == "FP").sum()), int((ev["Type"] == "MISS").sum())
        if n_tp == 0:
            return float("nan"), float("nan"), float("nan")
        gt_cnt = ev["OId"].dropna().value_counts()                 # 牛ごとの GT 検出数(TP + FN)
        pr_cnt = ev["HId"].dropna().value_counts()                 # ID ごとの検出数(TP + FP)
        pair = tp.groupby(["OId", "HId"]).size()
        assa = sum(c * c / (gt_cnt[o] + pr_cnt[h] - c) for (o, h), c in pair.items()) / n_tp
        deta = n_tp / (n_tp + n_fn + n_fp)
        return deta, assa, float(np.sqrt(deta * assa))
    for r_ in rows:
        r_["deta"], r_["assa"], r_["hota"] = hota_parts(accs[(r_["mode"], r_["層"])])
        pr_, rc_ = r_["precision"], r_["recall"]
        r_["f1"] = (2 * pr_ * rc_ / (pr_ + rc_)) if (pr_ == pr_ and rc_ == rc_ and (pr_ + rc_) > 0) else float("nan")
    df = pd.DataFrame(rows)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_ROOT / "idf1_det_strata.csv", index=False)

    print(f"\n{'=' * 70}\n■ 検出単位の IDF1 の層別 (大きいほど良い、{n_frames} フレーム)\n{'=' * 70}")
    print(df.pivot(index="層", columns="mode", values="idf1").reindex(STRATA_ORDER)[[p["name"] for p in plans]].to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\n{'=' * 70}\n■ MOTA (大きいほど良い)\n{'=' * 70}")
    print(df.pivot(index="層", columns="mode", values="mota").reindex(STRATA_ORDER)[[p["name"] for p in plans]].to_string(float_format=lambda v: f"{v:.4f}"))
    for key, label in (("idp", "IDP(ID まで含めた適合率)"), ("idr", "IDR(ID まで含めた再現率)"), ("precision", "P(適合率。検出のうち正しい割合。ID は問わない)"),
                       ("recall", "R(再現率。検出できた GT の割合。ID は問わない)"), ("f1", "F1 = 2PR/(P+R)(ID は問わない)"),
                       ("deta", "DetA(検出の良さ。ID に依らない)"), ("assa", "AssA(対応づけの良さ。検出できた牛の ID の一貫性)"), ("hota", "HOTA = sqrt(DetA * AssA)")):
        print(f"\n■ {label}")
        print(df.pivot(index="層", columns="mode", values=key).reindex(STRATA_ORDER)[[p["name"] for p in plans]].to_string(float_format=lambda v: f"{v:.4f}"))
    summary_cols = [("idf1", "IDF1"), ("idp", "IDP"), ("idr", "IDR"), ("idtp", "IDTP"), ("idfp", "IDFP"), ("idfn", "IDFN"), ("num_switches", "IDSW"), ("mota", "MOTA"),
                    ("recall", "R"), ("precision", "P"), ("f1", "F1"), ("deta", "DetA"), ("assa", "AssA"), ("hota", "HOTA"), ("num_false_positives", "FP"), ("num_misses", "FN"),
                    ("num_objects", "GT延べ数")]
    allrows = df[df["層"] == "全体"].set_index("mode")
    summary = pd.DataFrame({lab: allrows[key] for key, lab in summary_cols}).T
    summary = summary[[p["name"] for p in plans]]
    summary.to_csv(OUT_ROOT / "idf1_det_summary_all.csv", encoding="utf-8-sig")
    print(f"\n{'=' * 70}\n■ 指標一覧(全体、{n_frames} フレーム)。抄録・論文の表用\n{'=' * 70}")
    count_rows = {"IDTP", "IDFP", "IDFN", "IDSW", "FP", "FN", "GT延べ数"}
    shown = summary.astype(object)
    for lab in shown.index:
        shown.loc[lab] = [f"{int(v)}" if lab in count_rows else f"{v:.4f}" for v in summary.loc[lab]]
    print(shown.to_string())
    print("\n■ 層ごとの IDSw / FP / FN (MOTA の内訳。手法の順は上と同じ)")
    for s_ in STRATA_ORDER:
        sub = df[df["層"] == s_]
        print(f"{s_:<8} " + "  ".join(f"{r['mode']}:{int(r['num_switches'])}/{int(r['num_false_positives'])}/{int(r['num_misses'])}" for _, r in sub.iterrows()))
    print("\n■ 層ごとの GT延べ数(検出単位) と (IDFP / IDFN)")
    for s in STRATA_ORDER:
        sub = df[df["層"] == s]
        print(f"{s:<8} GT延べ(手法別) " + "/".join(str(int(v)) for v in sub["num_objects"]) + "   "
              + "  ".join(f"{r['mode']}:{int(r['idfp'])}/{int(r['idfn'])}" for _, r in sub.iterrows()))
    print(f"\n除外(ver6): IGNORE_ELSEWHERE={int(IGNORE_ELSEWHERE)}(近さ {NEAR_GT_M} m) SKIP_MISSED_SEEN={int(SKIP_MISSED_SEEN)} DROP_UNNAMED={int(DROP_UNNAMED)} / ver7: ONE_PER_COW={int(ONE_PER_COW)} KEEP_OVERLAP={int(KEEP_OVERLAP)} DROP_GT_OUT_ZONE={int(DROP_GT_OUT_ZONE)} / ver8: GT_OUT_ZONE_ID_CHECK={int(GT_OUT_ZONE_ID_CHECK)} / ver9: ADD_OUT_ZONE_GT={int(ADD_OUT_ZONE_GT)}")
    for p in plans:
        print(f"  {p['name']}: 仮説から外した名前なし検出 {stats[p['name']]['ignored_unnamed']} 件 / 名前なしを全部外した件数 {stats[p['name']]['dropped_unnamed']} 件 / 外した未検出 GT(他カメラで検出済み) {stats[p['name']]['skipped_missed']} 件")
        print(f"    ver7: 重複として残した {stats[p['name']]['kept_dup']} 件 / IoU 0.3 以上で重なるので外さなかった {stats[p['name']]['kept_overlap']} 件 / GT が範囲外で外した {stats[p['name']]['dropped_gt_out_zone']} 件")
        print(f"    ver13: 問題 1 で、同じ ID の別のカメラの検出に名前がないので残した {stats[p['name']]['kept_elsewhere_noid']} 件 / その牛はこのカメラにも GT があるので残した {stats[p['name']]['kept_elsewhere_hasgt']} 件 (ID 基準={int(ELSEWHERE_ID)}、距離条件={int(ELSEWHERE_NEAR)})")
        print(f"    ver9: 範囲外でも名前が付いた検出の牛を GT 一覧に加えた件数(牛×カメラ×フレーム) {stats[p['name']]['added_out_zone_gt']} 件")
        print(f"    ver8: GT が範囲外の検出のうち、ID が正しくて外した {stats[p['name']]['dropped_gt_out_zone']} 件 / ID が別の牛で残した(IDFP) {stats[p['name']]['kept_out_zone_wrong']} 件 / 対応づけられた ID が無くて残した {stats[p['name']]['kept_out_zone_noid']} 件")
    print(f"\nver15 B の想定高さ: {BASE_H if BASE_H > 0 else '姿勢別(ver13 と同じ)'}")
    print("\nver13 追跡器: " + " / ".join(f"{n}={trk_kind[n]}" + (f"(矩形が作れず代用の正方形 {rect_fallback[n]} クラスタ)" if trk_kind[n] == "sort_iou" else "") for n in trk_kind))
    print("\n誤統合クラスタ(全体): " + "  ".join(f"{p['name']}:{stats[p['name']]['mixed_clusters']}/{stats[p['name']]['clusters']}" for p in plans))
    print(f"保存: {OUT_ROOT / 'idf1_det_strata.csv'} / {OUT_ROOT / 'idf1_det_summary_all.csv'}")
    gi.report(gt_ignore_state)


if __name__ == "__main__":
    main()