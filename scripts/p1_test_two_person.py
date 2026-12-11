# p1_test_two_person.py
# [시험용] MediaPipe Tasks PoseLandmarker 로 한 화면에서 두 명을 인식하고,
# 그중 "공격 캐릭터"를 골라 관절 좌표를 저장한다. (교수님 제안 2번 방법 시험)
#
# 기존 파일(p1_create_raw_keypoints*.py)은 건드리지 않는다.
#   입력 : data/raw_videos/tekken_test/*.mp4
#   출력 : data/test_two_person/<영상이름>.npz          (기존 .npz 와 같은 형식: data, image, image_size
#                                                        + n_poses, chosen)
#          data/test_two_person/<영상이름>_overlay.mp4  (눈으로 확인용: 두 명의 골격을 모두 그리고
#                                                        선택된 쪽은 초록, 선택 안 된 쪽은 빨강)
#   (data/raw_keypoints 와 다른 폴더라서 기존 학습 데이터와 섞이지 않는다.)
#
# 기존 방식과 달리 "마네킹 지우기"와 "처음 고정(가리기)"은 쓰지 않는다. (두 명 인식만으로 되는지 보기 위해)
# 위쪽 22%(HUD) 자르기와 검은 프레임 건너뛰기는 기존과 같게 한다.
#
# 공격 캐릭터 고르는 방법:
#   1) 처음(또는 검은 프레임 뒤)에는 골반이 화면 왼쪽에 있는 사람(1P)을 고른다.
#   2) 이후에는 직전 프레임에서 고른 사람의 골반 위치와 가장 가까운 사람을 고른다.
#   3) 가장 가까운 사람도 직전 위치에서 MAX_JUMP(화면 가로 비율)보다 멀면 그 프레임은 건너뛴다.
#      (엉뚱한 사람으로 넘어가는 것보다 프레임을 비우는 쪽이 낫다는 판단)
#
# 필요한 것: 모델 파일 models/pose_landmarker_heavy.task (final_project 폴더 아래 models 폴더)

import os
import shutil
import tempfile
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # final_project 폴더

VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos", "tekken_test")
OUT_DIR = os.path.join(ROOT, "data", "test_two_person")
MODEL_PATH = os.path.join(ROOT, "models", "pose_landmarker_heavy.task")

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")

CROP = (0.22, 1.0, 0.0, 1.0)      # (위, 아래, 왼쪽, 오른쪽) 비율. 위쪽 22%(HUD)만 자름 (기존과 동일)
BLACK_FRAME_MEAN = 8              # 평균 밝기가 이 값보다 어두우면 검은 프레임으로 보고 건너뜀 (기존과 동일)
NUM_POSES = 2
MAX_JUMP = 0.25                   # 직전 골반 위치에서 이 비율(화면 가로 기준)보다 멀면 같은 사람이 아니라고 봄
FORCE_RECOMPUTE = True            # True 이면 이미 있는 결과도 다시 만든다 (시험용 폴더라서 덮어써도 됨)

LEFT_HIP, RIGHT_HIP = 23, 24
CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]

os.makedirs(OUT_DIR, exist_ok=True)


def open_video(video_path):
    """영상 열기. 경로의 한글 때문에 실패하면 임시 폴더(영문 경로)에 복사해서 다시 연다."""
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        return cap, None
    tmp_path = os.path.join(tempfile.gettempdir(), "p1_two_tmp_video" + os.path.splitext(video_path)[1])
    shutil.copyfile(video_path, tmp_path)
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    return cap, tmp_path


def make_landmarker():
    """영상마다 새로 만든다 (앞 영상의 추적 정보가 섞이지 않게).
    경로에 한글이 있어도 되도록 모델 파일을 바이트로 읽어서 넘긴다."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"모델 파일이 없습니다: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        buf = f.read()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=buf),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=NUM_POSES,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def hip_center(norm_landmarks):
    """한 사람의 골반 중심(화면 비율 좌표)"""
    a, b = norm_landmarks[LEFT_HIP], norm_landmarks[RIGHT_HIP]
    return np.array([(a.x + b.x) / 2.0, (a.y + b.y) / 2.0])


def choose_person(centers, prev_center):
    """centers: 사람별 골반 중심 리스트. 고른 사람의 번호를 돌려준다 (없으면 None).
    prev_center 가 없으면 가장 왼쪽 사람, 있으면 직전 위치와 가장 가까운 사람(MAX_JUMP 이내일 때만)."""
    if not centers:
        return None
    if prev_center is None:
        return int(np.argmin([c[0] for c in centers]))
    dists = [float(np.hypot(*(c - prev_center))) for c in centers]
    j = int(np.argmin(dists))
    return j if dists[j] <= MAX_JUMP else None


def draw_person(img, norm_landmarks, color):
    h, w = img.shape[:2]
    pts = [(int(l.x * w), int(l.y * h)) for l in norm_landmarks]
    for a, b in CONN:
        cv2.line(img, pts[a], pts[b], color, 3)
    for i in range(11, 33):
        cv2.circle(img, pts[i], 6, color, -1)


def process_video(video_path, name):
    cap, tmp_path = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    top, bottom, left, right = CROP
    y0, y1, x0, x1 = int(H * top), int(H * bottom), int(W * left), int(W * right)
    cw, ch = x1 - x0, y1 - y0

    tmp_overlay = os.path.join(tempfile.gettempdir(), f"{name}_overlay_tmp.mp4")
    writer = cv2.VideoWriter(tmp_overlay, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cw // 2, ch // 2))

    pose_rows, image_rows, n_poses_rows, chosen_rows = [], [], [], []
    prev_center = None
    frame_idx = 0
    n_two = n_one = n_zero = n_skipped_far = 0
    jumps = []                                   # (프레임, 골반 이동 거리)
    landmarker = make_landmarker()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = frame[y0:y1, x0:x1]
        if frame.mean() < BLACK_FRAME_MEAN:      # 검은 프레임: 건너뛰고 추적 다시 시작 (프레임 번호는 유지)
            prev_center = None
            frame_idx += 1
            continue

        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(frame_idx * 1000.0 / fps)    # 프레임 번호 기준이라 항상 증가
        res = landmarker.detect_for_video(mp_img, ts_ms)

        poses = res.pose_landmarks               # 사람별 화면 좌표 랜드마크 리스트
        worlds = res.pose_world_landmarks        # 사람별 3D(골반 기준, 미터) 랜드마크 리스트
        n = len(poses)
        n_poses_rows.append([frame_idx, n])
        centers = [hip_center(p) for p in poses]
        j = choose_person(centers, prev_center)

        if n == 2:
            n_two += 1
        elif n == 1:
            n_one += 1
        else:
            n_zero += 1
        if n > 0 and j is None:
            n_skipped_far += 1

        vis = frame.copy()
        for k, p in enumerate(poses):
            draw_person(vis, p, (0, 255, 0) if k == j else (0, 0, 255))
        cv2.putText(vis, f"{name} f{frame_idx} people={n} chosen={'-' if j is None else j}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        writer.write(cv2.resize(vis, (cw // 2, ch // 2)))

        if j is not None:
            if prev_center is not None:
                jumps.append((frame_idx, float(np.hypot(*(centers[j] - prev_center)))))
            prev_center = centers[j]
            chosen_rows.append([frame_idx, j])
            for i, lm in enumerate(worlds[j]):
                pose_rows.append({"frame": frame_idx, "landmark": i,
                                  "x": lm.x, "y": -lm.y, "z": lm.z, "visibility": lm.visibility})
            for lm in poses[j]:
                image_rows.append([lm.x, lm.y])
        frame_idx += 1

    landmarker.close()
    writer.release()
    cap.release()
    if tmp_path and os.path.exists(tmp_path):
        os.remove(tmp_path)

    if os.path.exists(tmp_overlay):
        shutil.copyfile(tmp_overlay, os.path.join(OUT_DIR, f"{name}_overlay.mp4"))
        os.remove(tmp_overlay)

    detected = len({r["frame"] for r in pose_rows})
    print(f"  전체 {frame_idx}프레임: 2명 {n_two} / 1명 {n_one} / 0명 {n_zero} 프레임, "
          f"공격 캐릭터 저장 {detected}프레임, 위치가 멀어서 건너뜀 {n_skipped_far}프레임")
    if jumps:
        top3 = sorted(jumps, key=lambda t: -t[1])[:3]
        print("  골반이 가장 크게 움직인 프레임(프레임, 화면 비율): " +
              ", ".join(f"({f}, {d:.2f})" for f, d in top3))

    if not pose_rows:
        print("  ⚠ 공격 캐릭터를 고르지 못해 npz 를 저장하지 않았습니다.")
        return
    df = pd.DataFrame(pose_rows)
    out_path = os.path.join(OUT_DIR, f"{name}.npz")
    np.savez(out_path, data=df.to_numpy(),
             image=np.asarray(image_rows, dtype=np.float32),
             image_size=np.array([cw, ch], dtype=np.int32),
             n_poses=np.asarray(n_poses_rows, dtype=np.int32),
             chosen=np.asarray(chosen_rows, dtype=np.int32))
    print(f"  📌 저장: {out_path}")


def main():
    videos = sorted(f for f in os.listdir(VIDEO_DIR) if f.lower().endswith(VIDEO_EXTS))
    print(f"영상 {len(videos)}개: {videos}")
    for f in videos:
        name = os.path.splitext(f)[0]
        if not FORCE_RECOMPUTE and os.path.exists(os.path.join(OUT_DIR, f"{name}.npz")):
            print(f"- 이미 처리됨, 건너뜀: {f}")
            continue
        print(f"- 처리 중: {f}")
        process_video(os.path.join(VIDEO_DIR, f), name)
    print("\n완료! 결과 폴더:", OUT_DIR)


if __name__ == "__main__":
    main()
