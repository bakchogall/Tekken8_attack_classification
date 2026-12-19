# p6_report_figures.py
# 보고서 그림 만들기 (results/*.json 을 읽어 results/fig_*.png 로 저장)
#   사용: python scripts/p6_report_figures.py
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
RES = os.path.join(BASE, "results")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ("Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "NanumGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
# 그래프에 실험 번호와 함께 적을 짧은 이름
NAMES = {"E0": "베이스라인", "E1": "공격 순간만", "E3c": "공격자 기준\n특징", "F1": "마네킹 기준\n한 장면",
         "F2": "마네킹 기준\n0.5초", "G1": "닿는 순간\n규칙", "G2": "높이 2개\n순서형", "T1": "시간축\n모델",
         "T2": "T1 +\nYOLO", "T3": "T2 + 마네킹\n반응 (최종)"}
lab = lambda k: f"{k}\n{NAMES[k]}"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc"); ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=INK2); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def progress():
    c = load("contact_experiments.json"); f = load("final_experiments.json")
    rows = []
    for k in ("E0", "E1", "E3c", "F1", "F2"):
        r = c["E0~F2"][k]
        rows.append((k, r["5겹"]["clip_acc"], r["캐릭터빼기"]["clip_acc"]))
    for k in ("G1", "G2", "T1", "T2", "T3"):
        rows.append((k, f[k]["fold"]["acc"], f[k]["char"]["acc"]))
    x = np.arange(len(rows)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.bar(x - w / 2 - 0.01, [r[1] * 100 for r in rows], w, color=BLUE, label="5겹 교차검증")
    ax.bar(x + w / 2 + 0.01, [r[2] * 100 for r in rows], w, color=ORANGE, label="캐릭터 하나씩 빼기")
    ax.axhline(33.3, color=GRAY, ls="--", lw=1.2); ax.text(-0.45, 29.5, "찍기 33%", color=INK2, ha="left", fontsize=10)
    for i in (0, len(rows) - 1):
        ax.text(x[i] - w / 2, rows[i][1] * 100 + 1, f"{rows[i][1] * 100:.0f}", ha="center", color=INK, fontsize=10)
        ax.text(x[i] + w / 2, rows[i][2] * 100 + 1, f"{rows[i][2] * 100:.0f}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(x, [lab(r[0]) for r in rows], fontsize=9.5); ax.set_ylim(0, 80); ax.set_ylabel("정확도 (%)", color=INK2)
    ax.axvspan(-0.5, 2.5, color="#f4f4f4", zorder=0); ax.axvspan(7.5, 9.5, color="#eaf2fc", zorder=0)
    ax.text(1, 75, "공격자 몸 기준 (3D)", ha="center", color=INK2); ax.text(5, 75, "마네킹 높이 기준 (MediaPipe 2D)", ha="center", color=INK2)
    ax.text(8.5, 75, "YOLO 골격", ha="center", color=INK2)
    style(ax); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_progress.png"), dpi=200); plt.close(fig)


def balance():
    f = load("final_experiments.json")
    keys = ("G2", "T1", "T2", "T3"); cls = ("상단", "중단", "하단"); cols = (BLUE, ORANGE, AQUA)
    x = np.arange(len(keys)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for i, (c, col) in enumerate(zip(cls, cols)):
        v = [f[k]["fold"]["per_class"][i] * 100 for k in keys]
        ax.bar(x + (i - 1) * (w + 0.02), v, w, color=col, label=c)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1) * (w + 0.02), vi + 1, f"{vi:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [lab(k).replace("\n", " ", 1) for k in keys], fontsize=9.5); ax.set_ylim(0, 95); ax.set_ylabel("클래스별 정확도 (%)", color=INK2)
    style(ax); ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_balance.png"), dpi=200); plt.close(fig)


def cm_cv():
    # 참고: 혼동 행렬 저장 (보고서 템플릿의 코드). 교차검증(5겹 x 시드 3개)에서 모은 예측
    from sklearn.metrics import ConfusionMatrixDisplay
    f = load("final_experiments.json")
    for key, title in (("G2", "G2 높이 2개 + 순서형 (MediaPipe)"), ("T3", "T3 최종 모델 (YOLO)")):
        cm = np.array(f[key]["fold"]["cm"])
        ConfusionMatrixDisplay(cm, display_labels=["High", "Middle", "Low"]).plot(cmap="Blues", colorbar=False)
        plt.title(f"{title} 5겹 x 시드 3개"); plt.tight_layout()
        plt.savefig(os.path.join(RES, f"fig_cm_{key}.png"), dpi=200); plt.close()


def time_weights():
    t = load("time_weights.json")
    if not t:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(t["frames"], t["weights"], 0.7, color=BLUE)
    ax.set_xticks(t["frames"]); ax.set_xlabel("닿는 순간(0)으로부터의 프레임 (30fps)", color=INK2); ax.set_ylabel("시간 가중치", color=INK2)
    style(ax); fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_time_weights.png"), dpi=200); plt.close(fig)


def threshold():
    r = load("react_threshold.json")
    if not r:
        return
    th = sorted(r, key=float); x = [float(t) for t in th]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(x, [r[t]["90"]["fold"]["acc"] * 100 for t in th], "-o", color=BLUE, lw=2, ms=6, label="5겹 교차검증")
    ax.plot(x, [r[t]["90"]["char"]["acc"] * 100 for t in th], "-o", color=ORANGE, lw=2, ms=6, label="캐릭터 하나씩 빼기")
    f = load("final_experiments.json")
    ax.axhline(f["T2-all"]["fold"]["acc"] * 100, color=BLUE, ls=":", lw=1); ax.axhline(f["T2-all"]["char"]["acc"] * 100, color=ORANGE, ls=":", lw=1)
    ax.text(x[-1], f["T2-all"]["fold"]["acc"] * 100 - 2.2, "T2 (점선)", ha="right", color=INK2, fontsize=9)
    ax.axvline(0.20, color=GRAY, lw=1); ax.text(0.205, 47, "선택 0.20", color=INK2, fontsize=9)
    ax.set_xlabel("마네킹 반응 기준 (마네킹 키 대비 자세 변화)", color=INK2); ax.set_ylabel("정확도 (%) · 영상 90개", color=INK2)
    ax.set_ylim(45, 75); style(ax); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_threshold.png"), dpi=200); plt.close(fig)


def test_posture():
    """닿는 순간 공격 캐릭터의 골반 높이 (마네킹 키 기준): 학습 영상(회색)과 테스트 영상(Law, Lili)"""
    import sys, glob, csv
    sys.path.insert(0, HERE); import tekken_contact as T
    pp = os.path.join(RES, "test_predictions.csv")
    if not os.path.exists(pp):
        return
    pred = {r["name"]: r["pred"] for r in csv.DictReader(open(pp, encoding="utf-8-sig"))}

    def hip(path):
        c = T.Clip(path)
        if not c.ok:
            return None
        q = T.to_ruler(c.A[c.f3], c.R)
        return q[[23, 24], 1].mean(), q[0, 1] < q[[23, 24], 1].mean()   # 골반 높이, 머리가 골반보다 아래(뒤집힘)
    KR = {"High": "상단", "Middle": "중단", "Low": "하단"}
    # 이름을 적을 오답 (공격자 자세와 판정이 어긋난 7개): 영상 이름 → (글자, 세로 위치 조정)
    LABEL = {"Lili_DelayClock": ("DelayClock (뒤집힘) → 상단", 0), "Lili_Matterhorn": ("Matterhorn (뒤집힘) → 하단", 0),
             "Lili_Allongé": ("Allongé · BrokenHeart → 하단", -3), "Law_One-inch": ("One-inch → 하단", 6),
             "Lili_LowKick": ("Lili LowKick → 상단", 8), "Law_DragonChargeKick": ("DragonChargeKick → 중단", -8)}
    GX = 2.0                                                                   # 클래스 사이 간격
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    for i0, c in enumerate(T.CLASSES):
        i = i0 * GX
        v = [h for h in (hip(p) for p in glob.glob(os.path.join(BASE, "data", "raw_keypoints", c, "*.npz"))) if h]
        y = np.array([h[0] for h in v])
        ax.scatter(i - 0.3 + rng.uniform(-0.08, 0.08, len(y)), y, s=14, color="#c9c9c9", zorder=2)
        ax.plot([i - 0.42, i - 0.18], [y.mean()] * 2, color=INK, lw=2, zorder=3)
        ax.text(i - 0.44, y.mean(), f"{y.mean():.2f}", ha="right", va="center", fontsize=9, color=INK, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
        for p in sorted(glob.glob(os.path.join(BASE, "data", "test_keypoints", c, "*.npz"))):
            n = os.path.basename(p)[:-4]; h = hip(p)
            if h is None:
                continue
            law = n.startswith("Law"); col = BLUE if law else ORANGE; ok = pred.get(n) == c
            xx = i + (0.0 if law else 0.16) + rng.uniform(-0.03, 0.03)
            ax.scatter(xx, h[0], s=46, marker="o" if law else "D", zorder=4,
                       facecolor=col if ok else "white", edgecolor=col, linewidth=1.8)
            if not ok and n in LABEL:
                ax.annotate(LABEL[n][0], (i + 0.16, h[0]), xytext=(10, LABEL[n][1]), textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    ax.set_xticks([0, GX, 2 * GX], ["정답 상단", "정답 중단", "정답 하단"], fontsize=11)
    ax.set_xlim(-0.75, 2 * GX + 1.0); ax.set_ylabel("닿는 순간 공격자 골반 높이", color=INK2)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", ls="", color="#c9c9c9", label="학습 영상 (가로선 = 평균)"),
          Line2D([], [], marker="o", ls="", color=BLUE, label="Law 맞음"), Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.8, label="Law 틀림"),
          Line2D([], [], marker="D", ls="", color=ORANGE, label="Lili 맞음"), Line2D([], [], marker="D", ls="", mfc="white", mec=ORANGE, mew=1.8, label="Lili 틀림")]
    style(ax); ax.legend(handles=hd, frameon=False, fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_test_posture.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    progress(); balance(); cm_cv(); time_weights(); threshold(); test_posture()
    print("저장: results/fig_*.png")
