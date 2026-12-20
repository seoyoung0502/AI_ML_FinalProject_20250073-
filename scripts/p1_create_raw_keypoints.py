"""직접 촬영한 영상 한 편을 키포인트 파일 한 개로 변환한다."""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
EXTENSIONS = {".mp4", ".mov", ".m4v"}


def extract(video):
    capture = cv2.VideoCapture(str(video))
    rows = []
    frame_id = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {video}")
        # 영상의 회전 메타데이터를 첫 프레임을 읽기 전에 적용한다.
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        # 영상마다 추적기를 새로 시작해 앞 영상의 자세가 섞이지 않게 한다.
        with mp.solutions.pose.Pose(model_complexity=1) as pose:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_world_landmarks:
                    points = result.pose_world_landmarks.landmark
                    if len(points) != 33:
                        raise ValueError(f"33개 관절을 읽을 수 없습니다: {video}")
                    for index, p in enumerate(points):
                        rows.append((frame_id, index, p.x, -p.y, p.z, p.visibility))
                frame_id += 1
    finally:
        capture.release()
    detected = len(rows) // 33
    if detected < 30:
        raise ValueError(f"{video.name}: {frame_id}프레임 중 {detected}개에서 자세 검출. "
                         "전신이 보이는 영상으로 검출 프레임을 30개 이상 확보하세요.")
    data = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"키포인트에 유효하지 않은 좌표가 있습니다: {video}")
    return data


def convert_folder(source, destination):
    videos = sorted(p for p in source.glob("*/*")
                    if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not videos:
        raise SystemExit(f"{source}/동작이름/ 폴더에 촬영한 MP4 또는 MOV 파일을 넣으세요.")
    outputs = set()
    for video in videos:
        output = destination / video.parent.name / (video.stem + ".npz")
        if output in outputs:
            raise ValueError(f"같은 동작 폴더에서 영상 이름이 겹칩니다: {video}")
        outputs.add(output)
        data = extract(video)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, data=data)
        print(f"{output.relative_to(DATA)} 저장 완료 ({len(data) // 33}프레임)")


if __name__ == "__main__":
    convert_folder(DATA / "raw_videos", DATA / "raw_keypoints")
    convert_folder(DATA / "test_videos", DATA / "test_keypoints")
