# p1_create_raw_keypoints.py
# 영상(mp4 등)에서 사람의 3D 관절 좌표(33개)를 뽑아 .npz 파일로 저장한다.
#
# [수정 요약]
#  1. 동작(클래스)별 폴더 구조로 저장하도록 변경
#     data/raw_videos/<동작이름>/*.mp4   →  data/raw_keypoints/<동작이름>/*.npz   (학습용)
#     data/test_videos/<동작이름>/*.mp4  →  data/test_keypoints/<동작이름>/*.npz  (테스트용)
#     (p2_create_dataset.py가 raw_keypoints 안의 "동작별 폴더"를 읽기 때문)
#  2. 내 컴퓨터에 있는 영상을 처리하는 것을 기본으로 변경 (유튜브 다운로드는 선택)
#  3. 영상마다 포즈 모델을 새로 만들어, 앞 영상의 추적 정보가 다음 영상에 섞이지 않게 함
#  4. 경로에 한글이 있어 OpenCV가 영상을 못 여는 경우, 임시 폴더에 복사해서 다시 시도
#  5. 이미 처리한 영상은 건너뜀 (다시 처리하려면 해당 .npz를 지우면 됨)
#  6. [점프/앉기 구분용] 화면 속 관절 위치(2D, 0~1 비율)와 영상 크기도 함께 저장
#     npz 안에 "image"(행마다 img_x, img_y), "image_size"(가로, 세로)로 따로 저장 →
#     기존 "data" 형식은 그대로라 p1_2, p2, p3, p4 는 수정 없이 동작

import os
import shutil
import tempfile
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # final_project 폴더

# 입력: 동작별 폴더에 넣은 영상
TRAIN_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
# 출력: 동작별 폴더로 저장되는 관절 좌표
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")

for d in (TRAIN_VIDEO_DIR, TEST_VIDEO_DIR, RAW_KEYPOINT_DIR, RAW_TEST_DIR):
    os.makedirs(d, exist_ok=True)

mp_pose = mp.solutions.pose


def open_video(video_path):
    """영상 열기. 경로의 한글 때문에 실패하면 임시 폴더(영문 경로)에 복사해서 다시 연다."""
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        return cap, None

    tmp_path = os.path.join(tempfile.gettempdir(), "p1_tmp_video" + os.path.splitext(video_path)[1])
    shutil.copyfile(video_path, tmp_path)
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    return cap, tmp_path


def extract_3d_keypoints(video_path, out_dir, name):
    """영상 1개 → 프레임마다 33개 관절의 (x, y, z, visibility) → .npz 저장"""
    cap, tmp_path = open_video(video_path)
    pose_rows = []
    image_rows = []                      # [추가] 화면 속 위치 (pose_rows 와 같은 순서)
    frame_idx = 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # [수정] 영상마다 새 모델 (추적 정보 초기화)
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,          # 가장 정확한(느린) 모델
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose_model:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            if res.pose_world_landmarks and res.pose_landmarks:      # 사람이 감지된 프레임만 저장
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,           # flip for unity-like coords (위쪽이 +)
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })
                for lm in res.pose_landmarks.landmark:           # [추가] 화면 속 위치 (0~1 비율)
                    image_rows.append([lm.x, lm.y])
            frame_idx += 1

    cap.release()
    if tmp_path and os.path.exists(tmp_path):
        os.remove(tmp_path)

    if not pose_rows:
        print(f"  ⚠ 사람이 감지되지 않아 건너뜀: {os.path.basename(video_path)}")
        return

    df = pd.DataFrame(pose_rows)
    detected = df["frame"].nunique()
    out_path = os.path.join(out_dir, f"{name}.npz")
    np.savez(out_path, data=df.to_numpy(),
             image=np.asarray(image_rows, dtype=np.float32),          # [추가] (행 수, 2)
             image_size=np.array([width, height], dtype=np.int32))    # [추가] 영상 가로, 세로
    print(f"  📌 저장: {out_path}  (전체 {frame_idx}프레임 중 {detected}프레임 감지)")


def process_folder(video_root, keypoint_root, title):
    """video_root/<동작이름>/영상들 → keypoint_root/<동작이름>/*.npz"""
    class_dirs = sorted(d for d in os.listdir(video_root)
                        if os.path.isdir(os.path.join(video_root, d)))
    print(f"\n===== {title}: 동작 폴더 {len(class_dirs)}개 {class_dirs} =====")
    if not class_dirs:
        print(f"  ⚠ 동작별 폴더가 없습니다. {video_root} 안에 동작 이름으로 폴더를 만들고 영상을 넣어 주세요.")
        return

    for cls in class_dirs:
        in_dir = os.path.join(video_root, cls)
        out_dir = os.path.join(keypoint_root, cls)
        os.makedirs(out_dir, exist_ok=True)
        videos = sorted(f for f in os.listdir(in_dir) if f.lower().endswith(VIDEO_EXTS))
        print(f"\n[{cls}] 영상 {len(videos)}개")

        for f in videos:
            name = os.path.splitext(f)[0]
            if os.path.exists(os.path.join(out_dir, f"{name}.npz")):
                print(f"  - 이미 처리됨, 건너뜀: {f}")
                continue
            print(f"  - 처리 중: {f}")
            extract_3d_keypoints(os.path.join(in_dir, f), out_dir, name)


# ---------------- (선택) 유튜브 영상 다운로드 ----------------
def download_youtube(url, class_name):
    """유튜브 영상을 data/raw_videos/<class_name>/ 에 저장. (pip install pytubefix 필요)"""
    from pytubefix import YouTube
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    out_dir = os.path.join(TRAIN_VIDEO_DIR, class_name)
    os.makedirs(out_dir, exist_ok=True)
    yt.streams.filter(file_extension="mp4").first().download(output_path=out_dir, filename=f"{name}.mp4")
    print(f"🎬 Downloaded → {out_dir}\\{name}.mp4")


# 유튜브에서 받고 싶을 때만 채우기: ("동작이름", "주소")
YOUTUBE_LIST = [
    ("정권지르기", "https://www.youtube.com/shorts/q1ywE1Uw7gY"),
    ("정권지르기", "https://www.youtube.com/shorts/7sV97LhJMjs"),
    ("정권지르기", "https://www.youtube.com/shorts/a_SZV8G0Ejw"),
    ("정권지르기", "https://www.youtube.com/shorts/WY65dIo458g"),
    ("정권지르기", "https://www.youtube.com/shorts/K9OgdOmFaAk"),
    ("정권지르기", "https://www.youtube.com/shorts/Ulser6tGXxY"),
    # ("forehand", "https://youtube.com/shorts/4cXq-NPj4Gc"),
]


def main():
    for cls, url in YOUTUBE_LIST:
        download_youtube(url, cls)

    process_folder(TRAIN_VIDEO_DIR, RAW_KEYPOINT_DIR, "학습용 영상")
    process_folder(TEST_VIDEO_DIR, RAW_TEST_DIR, "테스트용 영상")
    print("\n완료!")


if __name__ == "__main__":
    main()