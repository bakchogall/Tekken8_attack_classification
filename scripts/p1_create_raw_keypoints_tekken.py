# p1_create_raw_keypoints.py
# 영상(mp4 등)에서 사람의 3D 관절 좌표(33개)를 뽑아 .npz 파일로 저장한다.
#
# [철권용 수정] 게임 영상에서는 HUD(위쪽 초상화)나 상대 캐릭터에 모델이 붙는 문제가 있어서
#   - 영상 일부만 잘라서(크롭) 사람 감지에 사용: CROP_BY_CLASS / CROP_BY_VIDEO 에서 설정 (선택)
#   - 처음 몇 프레임만 상대 캐릭터를 가려서 공격 캐릭터를 먼저 고정: LOCK_BY_CLASS / LOCK_BY_VIDEO
#   - 완전히 검은 프레임은 건너뛰고(프레임 번호는 유지) 추적을 다시 시작
#   - 회색·흰색 마네킹을 화면에서 지워서(어두운 배경색으로 칠함) 추적이 마네킹으로 넘어가는 것을 방지: DUMMY_MASK_BY_CLASS / DUMMY_MASK_BY_VIDEO
#   - 화면 속 위치(image)와 영상 크기(image_size)는 크롭된 영역 기준으로 저장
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

MODEL_COMPLEXITY = 2          # 0/1/2 (2가 가장 정확하지만 느림)

# [크롭] (위, 아래, 왼쪽, 오른쪽) 비율 0~1. 설정이 없으면 크롭하지 않음
#   영상 위쪽에 HUD(초상화)가 남아 있을 때만 위쪽을 자르세요. 예: {"tekken_test": (0.22, 1.0, 0.0, 1.0)}
#   이미 직접 편집(크롭)한 영상은 비워 두세요.
# 우선순위: 영상 이름(CROP_BY_VIDEO) > 동작 폴더 이름(CROP_BY_CLASS)
CROP_BY_CLASS = {"tekken_test": (0.22, 1.0, 0.0, 1.0)}   # 위쪽 22%(HUD)만 자름
CROP_BY_VIDEO = {}

# [처음 고정] 처음 몇 프레임만 화면 오른쪽(상대 캐릭터)을 검게 가려서 공격 캐릭터를 먼저 고정한다.
#   (가림 시작 위치 비율, 가릴 프레임 수). 한번 캐릭터를 잡으면 이후에는 가리지 않아도 캐릭터를 계속 따라간다.
#   검은 프레임 뒤에는 추적이 끊기므로 다시 처음처럼 가린다. 영상 크기는 그대로라서 캐릭터는 잘리지 않는다.
LOCK_BY_CLASS = {"tekken_test": (0.70, 15)}
LOCK_BY_VIDEO = {}
BLACK_FRAME_MEAN = 8          # 화면 평균 밝기가 이 값보다 어두우면 검은 프레임으로 보고 건너뜀

# [마네킹 지우기] 마네킹은 회색/흰색(채도가 낮은 색)이라 붉은 배경·바닥과 구별된다.
#   공격 캐릭터가 마네킹과 겹칠 때 추적이 마네킹으로 넘어가는 문제를 막기 위해, 관절을 찾기 전에 마네킹 부분을 어두운 배경색으로 칠한다.
#   True 이면 적용. 우선순위: 영상 이름(DUMMY_MASK_BY_VIDEO) > 동작 폴더 이름(DUMMY_MASK_BY_CLASS)
#   (이미 처리된 영상은 건너뛰므로, 다시 처리하려면 해당 .npz 를 지우세요)
DUMMY_MASK_BY_CLASS = {"tekken_test": True}
DUMMY_MASK_BY_VIDEO = {}
DUMMY_SAT_MAX = 50            # 채도가 이 값보다 낮고
DUMMY_VAL_MIN = 60            # 밝기가 이 값보다 높은 부분을 마네킹 후보로 봄
DUMMY_OPEN = 21               # 이보다 얇은 부분(캐릭터 옷의 흰 줄무늬 등)은 후보에서 제외 (픽셀)
DUMMY_MIN_AREA = 0.012        # 화면 대비 이 비율보다 작은 덩어리는 제외
DUMMY_FILL_BGR = (60, 10, 40) # 칠할 배경색 (어두운 붉은색)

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


def dummy_mask(frame):
    """마네킹(채도 낮은 큰 회색/흰색 덩어리)에 해당하는 픽셀을 255로 표시한 마스크를 돌려준다."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < DUMMY_SAT_MAX) & (hsv[..., 2] > DUMMY_VAL_MIN)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DUMMY_OPEN, DUMMY_OPEN)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    out = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > DUMMY_MIN_AREA * m.size:
            out[labels == i] = 255
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))


def extract_3d_keypoints(video_path, out_dir, name, crop=None, lock=None, remove_dummy=False):
    """영상 1개 → 프레임마다 33개 관절의 (x, y, z, visibility) → .npz 저장"""
    cap, tmp_path = open_video(video_path)
    pose_rows = []
    image_rows = []                      # [추가] 화면 속 위치 (pose_rows 와 같은 순서)
    frame_idx = 0
    since_start = 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if crop:                                              # 크롭 영역 (픽셀)
        top, bottom, left, right = crop
        y0, y1, x0, x1 = int(height * top), int(height * bottom), int(width * left), int(width * right)
        width, height = x1 - x0, y1 - y0                  # 저장하는 영상 크기도 크롭 기준

    # [수정] 영상마다 새 모델 (추적 정보 초기화)
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=MODEL_COMPLEXITY,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose_model:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if crop:
                frame = frame[y0:y1, x0:x1]
            if frame.mean() < BLACK_FRAME_MEAN:               # 검은 프레임은 건너뜀 (프레임 번호는 유지)
                frame_idx += 1
                since_start = 0                               # 추적이 끊기므로 다시 처음처럼
                continue
            if remove_dummy:                                  # 마네킹을 어두운 배경색으로 칠함
                frame = frame.copy()
                frame[dummy_mask(frame) > 0] = DUMMY_FILL_BGR
            if lock and since_start < lock[1]:                # 처음 몇 프레임만 상대(오른쪽)를 가림
                frame = frame.copy()
                frame[:, int(frame.shape[1] * lock[0]):] = 0
            since_start += 1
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
            crop = CROP_BY_VIDEO.get(name, CROP_BY_CLASS.get(cls))
            lock = LOCK_BY_VIDEO.get(name, LOCK_BY_CLASS.get(cls))
            dummy = DUMMY_MASK_BY_VIDEO.get(name, DUMMY_MASK_BY_CLASS.get(cls, False))
            info = (f" 크롭 {crop}" if crop else "") + (f" 처음고정 {lock}" if lock else "") + (" 마네킹지우기" if dummy else "")
            print(f"  - 처리 중: {f}" + (f"  ({info.strip()})" if info else ""))
            extract_3d_keypoints(os.path.join(in_dir, f), out_dir, name, crop, lock, dummy)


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