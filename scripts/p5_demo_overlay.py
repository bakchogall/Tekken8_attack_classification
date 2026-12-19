# p5_demo_overlay.py
# 데모 영상 만들기: 테스트 영상 위에 공격 캐릭터 골격, 마네킹 높이 기준선, 닿는 순간, 예측과 확률, 정답 여부를 그린다.
#   사용: python scripts/p5_demo_overlay.py
#   입력: data/test_videos/<정답 클래스>/*.mp4 + data/test_keypoints/<정답 클래스>/*.npz + checkpoints/final_model.pth
#   출력: demo/demo_all.mp4   (처음에 클래스 이름 화면 + 모든 테스트 영상을 이어 붙인 것, 30fps, 1280x720)
#   표시: 노란 골격 = 공격 캐릭터 (YOLO)
#         파란 가로선 = 마네킹 높이 기준 (아래부터 발 0, 0.5, 머리 1)
#         흰 원 = 모델이 찾은 닿는 순간의 공격 부위
#         왼쪽 위 = 예측(닿는 순간부터 표시), 정답, 상단·중단·하단 확률 막대. 맞으면 초록, 틀리면 빨강
#   영상 하나만: python scripts/p5_demo_overlay.py --video 영상.mp4 --npz 좌표.npz [--true High]
import os, sys, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, cv2
import tekken_contact as T
from p4_predict_tekken import load_model, predict_clip

VIDEO_DIR = os.path.join(BASE, "data", "test_videos")
KP_DIR = os.path.join(BASE, "data", "test_keypoints")
OUT_DIR = os.path.join(BASE, "demo")
SIZE = (1280, 720)
CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28)]
GREEN, RED, WHITE, GRAY, YELLOW, BLUE = (70, 210, 70), (60, 60, 235), (255, 255, 255), (150, 150, 150), (0, 220, 255), (230, 160, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, s, org, scale, color, th=2):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), th + 4, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, th, cv2.LINE_AA)


def fit(img):
    h, w = img.shape[:2]; s = min(SIZE[0] / w, SIZE[1] / h)
    r = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    y, x = (SIZE[1] - r.shape[0]) // 2, (SIZE[0] - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def render(video_path, npz_path, true_label, m, mean, std):
    """영상 하나 → 30fps 로 맞춘 결과 프레임 목록"""
    pred, prob, clip = predict_clip(npz_path, m, mean, std)
    z = np.load(npz_path); y_off = None
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; step = max(1, int(round(fps / T.TARGET_FPS)))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); y_off = H - int(z["image_size"][1])
    ok_pred = pred is not None and (true_label is None or pred == true_label)
    col = GREEN if ok_pred else RED
    frames = []; fi = -1; last = None
    while True:
        ok, frame = cap.read(); fi += 1
        if not ok:
            break
        if fi % step:
            continue
        t = fi // step                                     # 30fps 기준 프레임 번호
        h, w = frame.shape[:2]; ch = h - y_off
        to_px = lambda p: (p * [w, ch] + [0, y_off]).astype(int)
        if clip.R is not None:                             # 마네킹 높이 기준선
            R = clip.R; x0 = int(R["front"] * w)
            for v, lab in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
                yy = int((R["ankle"] - v * R["H"]) * ch) + y_off
                cv2.line(frame, (x0 - int(0.03 * w), yy), (x0 + int(0.12 * w), yy), BLUE, 2, cv2.LINE_AA)
                put(frame, lab, (x0 + int(0.125 * w), yy + 8), 0.7 * h / 720, BLUE, 2)
        if t in clip.A:
            last = clip.A[t]
        if last is not None:                               # 공격 캐릭터 골격
            p = to_px(last)
            for a, b in CONN:
                cv2.line(frame, tuple(p[a]), tuple(p[b]), YELLOW, max(2, int(4 * h / 720)), cv2.LINE_AA)
        s = h / 720.0
        shown = clip.ok and t >= clip.f3
        if clip.ok and abs(t - clip.f3) <= 4 and clip.f3 in clip.A:     # 닿는 순간 표시
            q = to_px(clip.A[clip.f3])[clip.j3]
            cv2.circle(frame, tuple(q), int(26 * s), WHITE, max(2, int(4 * s)), cv2.LINE_AA)
        x1, y1 = int(560 * s), int(300 * s)
        frame[0:y1, 0:x1] = (frame[0:y1, 0:x1] * 0.35).astype(np.uint8)
        if shown and pred is not None:
            put(frame, f"Prediction: {pred}", (int(25 * s), int(65 * s)), 1.5 * s, col, max(2, int(3 * s)))
            if true_label:
                put(frame, f"Answer: {true_label}   {'CORRECT' if ok_pred else 'WRONG'}", (int(25 * s), int(115 * s)), 1.0 * s, col, max(2, int(2 * s)))
            for i, (c, v) in enumerate(zip(T.CLASSES, prob)):
                y = int((150 + i * 45) * s); xb = int(25 * s); bw = int(300 * s)
                cv2.rectangle(frame, (xb, y), (xb + bw, y + int(30 * s)), GRAY, 1)
                cv2.rectangle(frame, (xb, y), (xb + int(bw * v), y + int(30 * s)), col if c == pred else GRAY, -1)
                put(frame, f"{c} {100 * v:.0f}%", (xb + bw + int(10 * s), y + int(25 * s)), 0.8 * s, WHITE, max(1, int(2 * s)))
        elif pred is None:
            put(frame, "No mannequin reference", (int(25 * s), int(65 * s)), 1.0 * s, RED, 2)
        else:
            put(frame, "Watching...", (int(25 * s), int(65 * s)), 1.2 * s, WHITE, max(2, int(2 * s)))
        put(frame, os.path.splitext(os.path.basename(video_path))[0], (int(25 * s), h - int(25 * s)), 0.8 * s, WHITE, 2)
        frames.append(fit(frame))
    # 결과를 잠깐 멈춰 보여 주기 (마지막 프레임 1초)
    if frames:
        frames += [frames[-1]] * 30
    return frames, pred


def title_card():
    img = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    put(img, "Tekken 8 attack height: High / Middle / Low", (90, 300), 1.4, WHITE, 3)
    put(img, "Unseen test videos", (90, 380), 1.0, GRAY, 2)
    return [img] * 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video"); ap.add_argument("--npz"); ap.add_argument("--true")
    a = ap.parse_args()
    m, mean, std, _ = load_model()
    os.makedirs(OUT_DIR, exist_ok=True)
    if a.video:
        out = os.path.join(OUT_DIR, os.path.splitext(os.path.basename(a.video))[0] + "_demo.mp4")
        wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), T.TARGET_FPS, SIZE)
        for f in render(a.video, a.npz, a.true, m, mean, std)[0]:
            wr.write(f)
    else:
        out = os.path.join(OUT_DIR, "demo_all.mp4")
        wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), T.TARGET_FPS, SIZE)
        for f in title_card():
            wr.write(f)
        for c in T.CLASSES:
            for v in sorted(glob.glob(os.path.join(VIDEO_DIR, c, "*.mp4"))):
                n = os.path.splitext(os.path.basename(v))[0]
                npz = os.path.join(KP_DIR, c, n + ".npz")
                if not os.path.exists(npz):
                    print("  좌표 없음, 건너뜀:", n); continue
                frames, pred = render(v, npz, c, m, mean, std)   # 영상 하나씩 바로 써서 메모리를 아낀다
                print(f"  {n}: 정답 {c}, 예측 {pred}")
                for f in frames:
                    wr.write(f)
    wr.release()
    print("저장:", out)


if __name__ == "__main__":
    main()
