# p1_create_raw_keypoints_tekken_yolo.py
# 철권 영상에서 "공격 캐릭터"와 "마네킹"의 화면 관절 좌표를 YOLO 포즈 모델로 뽑아 .npz 로 저장한다.
#
#   data/raw_videos/<클래스>/*.mp4   →  data/raw_keypoints/<클래스>/*.npz   (학습용)
#   data/test_videos/<클래스>/*.mp4  →  data/test_keypoints/<클래스>/*.npz  (테스트용)
#
# 왜 MediaPipe 대신 YOLO 를 쓰나:
#   공격 순간 프레임 58개를 눈으로 확인했더니 MediaPipe 골격은 19개(33%)가 틀렸다
#   (웅크린 자세에서 골격이 쪼그라듦, 마네킹 쪽으로 넘어감, 긴 의상에서 엉킴).
#   같은 58개에서 YOLO11x-pose 는 약 6개(10%)만 틀렸다.
#
# 저장 형식은 p1_create_raw_keypoints_tekken_v4.py 와 같다. (관절 번호도 MediaPipe 33개 번호로 맞춤)
#   - YOLO 관절 17개를 MediaPipe 번호 자리에 넣는다. (어깨 11/12, 팔꿈치 13/14, 손목 15/16,
#     골반 23/24, 무릎 25/26, 발목 27/28, 코 0). 손가락·발끝처럼 YOLO 에 없는 관절은 가장 가까운 관절 값으로 채운다.
#   - YOLO 는 3D 좌표를 주지 않으므로 data 의 x, y 에는 화면 좌표를, z 에는 0 을 넣는다.
#     (분류에 쓰는 contact_features.py 는 화면 좌표(image)와 마네킹 좌표(mannequin)만 쓴다.)
#   - 30fps 로 맞춰서 처리한다. 60fps 영상은 2프레임마다 1장만 인식한다 (프레임 번호는 원래 번호 그대로 저장).
#
# 공격 캐릭터 / 마네킹 구분: v4 와 같다 (위치 + 옷 색 히스토그램). 영상 시작 때 공격 캐릭터는 왼쪽(1P).
# 위쪽 22%(HUD) 자르기, 검은 프레임 건너뛰기도 v4 와 같다.
#
# 필요한 것: pip install ultralytics  (모델 파일 models/yolo11x-pose.pt 는 처음 실행 때 자동으로 받아짐)
#   openvino 가 설치되어 있으면 (pip install openvino) CPU 에서 약 7배 빠른 형식으로 한 번 변환해서 쓴다.
# 이미 .npz 가 있는 영상은 건너뛴다 (다시 처리하려면 그 .npz 를 지우면 됨).

import os
import shutil
import tempfile
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # final_project 폴더
TRAIN_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
MODEL_PT = os.path.join(ROOT, "models", "yolo11x-pose.pt")
MODEL_OV = os.path.join(ROOT, "models", "yolo11x-pose_openvino_model")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")

# ---------------- 설정 ----------------
TARGET_FPS = 30          # 이 fps 로 맞춰서 인식
IMGSZ = 960              # YOLO 입력 크기 (640 보다 960 이 하이킥 다리·웅크린 자세를 더 잘 잡음)
IMGSZ_OV = (448, 960)    # openvino 변환 때 고정 입력 크기 (1920x843 화면 → 960x421 → 448 로 채움)
DET_CONF = 0.15          # 사람 검출 최소 확신도 (낮게 두고, 아래 구분 단계에서 고름)
CROP_TOP = 0.22          # 위쪽 이 비율만큼 잘라냄 (HUD 제거)
BLACK_FRAME_MEAN = 8     # 평균 밝기가 이보다 어두우면 검은 프레임으로 보고 건너뜀
MIN_INSIDE = 0.6         # 관절 중 화면 안에 있는 비율이 이보다 작으면 후보에서 제외
DUP_DIST = 0.04          # 골반 중심이 이 거리(화면 비율)보다 가까운 두 골격은 같은 사람으로 봄
POS_W = 0.5              # 짝지을 때 위치 거리의 가중치 (겉모습 거리 0~1 에 더함)
SEP = 0.2                # 두 사람이 이 거리보다 떨어져 있을 때만 겉모습 기억을 갱신
EMA = 0.1                # 겉모습 기억 갱신 속도

# YOLO(COCO 17개) 관절 → MediaPipe 33개 번호. 값은 YOLO 번호.
TO_MP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 4, 9: 0, 10: 0,
         11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10, 17: 9, 18: 10, 19: 9, 20: 10, 21: 9, 22: 10,
         23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16, 29: 15, 30: 16, 31: 15, 32: 16}
MP_IDX = np.array([TO_MP[i] for i in range(33)])

CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28)]


def open_video(video_path):
    """영상 열기. 경로의 한글 때문에 실패하면 임시 폴더(영문 경로)에 복사해서 다시 연다."""
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        return cap, None
    tmp_path = os.path.join(tempfile.gettempdir(), "p1_yolo_tmp_video" + os.path.splitext(video_path)[1])
    shutil.copyfile(video_path, tmp_path)
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    return cap, tmp_path


def load_model():
    """openvino 형식이 있으면 그것을, 없으면 openvino 가 설치된 경우 변환해서, 아니면 원래 모델을 쓴다."""
    os.makedirs(os.path.dirname(MODEL_PT), exist_ok=True)
    if os.path.isfile(os.path.join(MODEL_OV, "yolo11x-pose.xml")):
        print("모델: YOLO11x-pose (openvino)")
        return YOLO(MODEL_OV, task="pose"), IMGSZ_OV
    model = YOLO(MODEL_PT)                     # 파일이 없으면 자동으로 받아짐
    try:
        import openvino  # noqa: F401
        out = model.export(format="openvino", imgsz=IMGSZ_OV, half=False, dynamic=False)
        if out and os.path.abspath(out) != os.path.abspath(MODEL_OV) and os.path.isdir(out):
            shutil.move(out, MODEL_OV)
        if not os.path.isfile(os.path.join(MODEL_OV, "yolo11x-pose.xml")):
            raise RuntimeError("openvino 변환 실패")
        print("모델: YOLO11x-pose (openvino 로 변환해서 사용)")
        return YOLO(MODEL_OV, task="pose"), IMGSZ_OV
    except Exception:
        shutil.rmtree(MODEL_OV, ignore_errors=True)       # 변환이 중간에 실패했으면 지우고 원래 모델 사용
        print("모델: YOLO11x-pose (pytorch)")
        return model, IMGSZ


def detect(model, imgsz, frame):
    """한 프레임에서 사람들을 찾아 MediaPipe 33개 번호의 (x, y, 확신도) 배열 목록으로 돌려준다 (x, y 는 0~1)."""
    h, w = frame.shape[:2]
    r = model.predict(frame, imgsz=imgsz, conf=DET_CONF, verbose=False)[0]
    out = []
    if r.keypoints is None or len(r.keypoints) == 0:
        return out
    xy = r.keypoints.xy.cpu().numpy(); cf = r.keypoints.conf.cpu().numpy()
    for k in range(len(xy)):
        p = np.zeros((33, 3), np.float32)
        p[:, 0] = xy[k][MP_IDX, 0] / w
        p[:, 1] = xy[k][MP_IDX, 1] / h
        p[:, 2] = cf[k][MP_IDX]
        out.append(p)
    return out


def hipc(p):
    return p[[23, 24], :2].mean(0)


def inside(p):
    return float(((p[:, 0] >= 0) & (p[:, 0] <= 1) & (p[:, 1] >= 0) & (p[:, 1] <= 1)).mean())


def hist_of(hsv, p, w, h):
    """팔다리·몸통 부분의 색 분포 (공격 캐릭터와 마네킹을 겉모습으로 구분하기 위함)"""
    xy = np.clip((p[:, :2] * [w, h]).astype(np.int32), [0, 0], [w - 1, h - 1])
    m = np.zeros((h, w), np.uint8)
    for a, b in CONN:
        cv2.line(m, tuple(int(v) for v in xy[a]), tuple(int(v) for v in xy[b]), 255, max(6, w // 60))
    cv2.fillConvexPoly(m, cv2.convexHull(xy[[11, 12, 24, 23]]), 255)
    hst = cv2.calcHist([hsv], [0, 1, 2], m, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    s = hst.sum()
    return (hst / s).astype(np.float32) if s > 0 else None


def bd(a, b):
    if a is None or b is None:
        return 0.5
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def extract(video_path, out_path, model, imgsz):
    cap, tmp_path = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / TARGET_FPS)))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    y0 = int(H * CROP_TOP)

    tA = tM = None; pA = pM = None            # 겉모습 기억, 직전 골반 위치 (A=공격 캐릭터, M=마네킹)
    rows, img_rows, chosen, m_rows = [], [], [], []
    fi = -1; n_used = 0
    while True:
        fi += 1
        if fi % step:                          # 30fps 로 맞추기: 건너뛸 프레임은 읽기만 함
            if not cap.grab():
                break
            continue
        ret, frame = cap.read()
        if not ret:
            break
        frame = frame[y0:]
        n_used += 1
        if frame.mean() < BLACK_FRAME_MEAN:    # 검은 프레임: 건너뛰고 처음 상태로
            tA = tM = pA = pM = None
            continue
        h, w = frame.shape[:2]
        dets = detect(model, imgsz, frame)
        valid = []
        for k, p in enumerate(dets):
            if inside(p) < MIN_INSIDE:
                continue
            if any(np.hypot(*(hipc(p) - hipc(dets[q]))) < DUP_DIST for q in valid):
                continue
            valid.append(k)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        Hs = {k: hist_of(hsv, dets[k], w, h) for k in valid}
        a = None; m = None
        if tA is None:
            if len(valid) >= 2:                # 두 명이 보이는 첫 프레임: 왼쪽 = 공격 캐릭터
                o = sorted(valid, key=lambda k: hipc(dets[k])[0])
                a, m = o[0], o[-1]
                tA, tM = Hs[a], Hs[m]; pA, pM = hipc(dets[a]), hipc(dets[m])
            elif len(valid) == 1 and hipc(dets[valid[0]])[0] < 0.5:
                a = valid[0]
        else:
            def cost(k, who):
                t, pp = (tA, pA) if who == "A" else (tM, pM)
                return bd(Hs[k], t) + POS_W * float(np.hypot(*(hipc(dets[k]) - pp)))
            if len(valid) >= 2:
                best = None
                for i in valid:
                    for j in valid:
                        if i != j:
                            s = cost(i, "A") + cost(j, "M")
                            if best is None or s < best[0]:
                                best = (s, i, j)
                _, a, m = best
                if np.hypot(*(hipc(dets[a]) - hipc(dets[m]))) > SEP:
                    if Hs[a] is not None and Hs[m] is not None:
                        tA = (1 - EMA) * tA + EMA * Hs[a]; tM = (1 - EMA) * tM + EMA * Hs[m]
                pA, pM = hipc(dets[a]), hipc(dets[m])
            elif len(valid) == 1:
                k = valid[0]
                if cost(k, "A") < cost(k, "M"):
                    a = k; pA = hipc(dets[k])
                else:
                    m = k; pM = hipc(dets[k])

        if m is not None and tA is not None:
            m_rows.append([fi] + dets[m].reshape(-1).tolist())     # 프레임, (x, y, 확신도) x 33
        if a is not None:
            p = dets[a]; chosen.append([fi, a])
            for i in range(33):
                rows.append([fi, i, p[i, 0], p[i, 1], 0.0, p[i, 2]])
            img_rows.extend(p[:, :2].tolist())

    cap.release()
    if tmp_path and os.path.exists(tmp_path):
        os.remove(tmp_path)
    if not rows:
        print("  ⚠ 공격 캐릭터를 찾지 못해 저장하지 않았습니다.")
        return
    np.savez(out_path, data=np.array(rows, dtype=np.float64),
             image=np.asarray(img_rows, dtype=np.float32),
             image_size=np.array([W, H - y0], dtype=np.int32),
             chosen=np.asarray(chosen, dtype=np.int32),
             fps=np.float32(fps),
             mannequin=np.asarray(m_rows, dtype=np.float32).reshape(-1, 1 + 33 * 3))
    print(f"  📌 저장: {os.path.basename(out_path)}  (30fps 기준 {n_used}프레임 중 공격 캐릭터 {len(chosen)}, 마네킹 {len(m_rows)})")


def process_folder(video_root, keypoint_root, title, model, imgsz):
    if not os.path.isdir(video_root):
        print(f"\n===== {title}: 폴더 없음 ({video_root}) =====")
        return
    class_dirs = sorted(d for d in os.listdir(video_root) if os.path.isdir(os.path.join(video_root, d)))
    print(f"\n===== {title}: 클래스 폴더 {len(class_dirs)}개 {class_dirs} =====")
    for cls in class_dirs:
        in_dir = os.path.join(video_root, cls)
        out_dir = os.path.join(keypoint_root, cls)
        os.makedirs(out_dir, exist_ok=True)
        videos = sorted(f for f in os.listdir(in_dir) if f.lower().endswith(VIDEO_EXTS))
        print(f"\n[{cls}] 영상 {len(videos)}개")
        for f in videos:
            name = os.path.splitext(f)[0]
            out_path = os.path.join(out_dir, f"{name}.npz")
            if os.path.exists(out_path):
                print(f"  - 이미 처리됨, 건너뜀: {f}")
                continue
            print(f"  - 처리 중: {f}")
            extract(os.path.join(in_dir, f), out_path, model, imgsz)


def main():
    model, imgsz = load_model()
    process_folder(TRAIN_VIDEO_DIR, RAW_KEYPOINT_DIR, "학습용 영상", model, imgsz)
    process_folder(TEST_VIDEO_DIR, RAW_TEST_DIR, "테스트용 영상", model, imgsz)
    print("\n완료!")


if __name__ == "__main__":
    main()
