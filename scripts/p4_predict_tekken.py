# p4_predict_tekken.py
# 최종 모델(checkpoints/final_model.pth)로 테스트 영상의 판정 높이를 예측하고 채점한다.
#   사용: python scripts/p4_predict_tekken.py
#   입력: data/test_keypoints/<정답 클래스>/*.npz  (p1_create_raw_keypoints_tekken_yolo.py 가 data/test_videos 에서 만든 것)
#   출력: results/test_predictions.csv   영상별 정답, 예측, 클래스별 확률, 그룹
#         results/test_results.json      전체 / 아는 캐릭터의 새 기술(known) / 처음 보는 캐릭터(unknown) 정확도
#         results/confusion_matrix.png   혼동 행렬 (보고서 템플릿의 저장 코드)
# 그룹: 캐릭터 이름(파일 이름의 '_' 앞)이 학습 영상에 있으면 known, 없으면 unknown.
# 테스트 영상은 학습·모델 선택에 쓰지 않고, 최종 모델이 정해진 뒤 이 파일로 한 번만 평가한다.
import os, sys, glob, csv, json
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, torch
import tekken_contact as T

TEST_DIR = os.path.join(BASE, "data", "test_keypoints")
MODEL_PATH = os.path.join(BASE, "checkpoints", "final_model.pth")
OUT_DIR = os.path.join(BASE, "results")


def load_model(path=MODEL_PATH):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = T.TempOrd(); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32), ck


def predict_clip(npz_path, m, mean, std):
    """영상 하나 → (예측 클래스 이름, [상단, 중단, 하단] 확률, Clip). 마네킹 기준을 못 재면 (None, None, clip)"""
    clip = T.Clip(npz_path)
    if not clip.ok:
        return None, None, clip
    x = (T.feat_t3(clip, False)[0] - mean) / std
    prob = T.predict(m, x[None])[0]
    return T.CLASSES[int(prob.argmax())], prob, clip


def main():
    m, mean, std, ck = load_model()
    train_chars = {n.split("_")[0] for n in ck["train_clips"]}
    rows = []
    for c in T.CLASSES:
        for p in sorted(glob.glob(os.path.join(TEST_DIR, c, "*.npz"))):
            n = os.path.basename(p)[:-4]
            pred, prob, _ = predict_clip(p, m, mean, std)
            group = "known" if n.split("_")[0] in train_chars else "unknown"
            if pred is None:
                print(f"  ⚠ {n}: 마네킹 기준을 잴 수 없어 예측하지 못함 (틀린 것으로 셈)")
                prob = np.full(3, np.nan)
            rows.append(dict(name=n, group=group, true=c, pred=pred or "none",
                             p_high=prob[0], p_middle=prob[1], p_low=prob[2]))
    if not rows:
        print("data/test_keypoints 에 테스트 좌표가 없습니다. 먼저 p1_create_raw_keypoints_tekken_yolo.py 를 실행하세요.")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "test_predictions.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def acc(rs):
        return (sum(r["true"] == r["pred"] for r in rs) / len(rs)) if rs else None
    res = {}
    for g, rs in [("all", rows), ("known", [r for r in rows if r["group"] == "known"]),
                  ("unknown", [r for r in rows if r["group"] == "unknown"])]:
        res[g] = dict(n=len(rs), acc=acc(rs),
                      per_class={c: acc([r for r in rs if r["true"] == c]) for c in T.CLASSES})
        a = res[g]["acc"]
        print(f"{g:8s} {len(rs):3d}개  정확도 {('-' if a is None else f'{a:.3f}')}  " +
              "  ".join(f"{c} {('-' if v is None else f'{v:.2f}')}" for c, v in res[g]["per_class"].items()))
    json.dump(res, open(os.path.join(OUT_DIR, "test_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 참고: 혼동 행렬 저장 (보고서 템플릿의 코드)
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    class_names = T.CLASSES
    y_true = [r["true"] for r in rows]; y_pred = [r["pred"] if r["pred"] in class_names else "none" for r in rows]
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot()
    plt.title("Test set (T3)")
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"))
    print("저장: results/test_predictions.csv, results/test_results.json, results/confusion_matrix.png")


if __name__ == "__main__":
    main()
