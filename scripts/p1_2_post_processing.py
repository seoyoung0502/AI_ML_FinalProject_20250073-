"""키포인트를 프레임별로 묶고 손·무릎·발의 최저점을 바닥 높이에 맞춘다."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
CONTACT_IDS = [15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 31, 32]
MIN_VISIBILITY = 0.5


def normalize_height(path, *, include_tracking=False):
    with np.load(path, allow_pickle=False) as archive:
        rows = archive["data"]
    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) % 33 or len(rows) < 30 * 33:
        raise ValueError(f"30프레임 이상의 33관절 키포인트가 필요합니다: {path}")
    if not np.issubdtype(rows.dtype, np.number) or not np.isfinite(rows).all():
        raise ValueError(f"유효하지 않은 숫자가 있습니다: {path}")
    # 열 순서: frame, landmark, x, y, z, visibility
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    frames = rows[order].reshape(-1, 33, 6)
    if (np.any(frames[:, :, 0] != frames[:, :1, 0])
            or np.any(np.diff(frames[:, 0, 0]) <= 0)
            or np.any(frames[:, :, 1] != np.arange(33))):
        raise ValueError(f"프레임 번호 또는 관절 순서가 잘못되었습니다: {path}")
    motion = frames[:, :, 2:5].astype(np.float32)
    ground_y = motion[:, CONTACT_IDS, 1].min(axis=1)
    motion[:, :, 1] -= ground_y[:, None]
    if include_tracking:
        return motion, frames[:, 0, 0].astype(np.int64), frames[:, :, 5]
    return motion


def interpolate_ankle_gaps(ankles, visibility, frame_ids):
    """Fill short low-visibility runs between two observed ankle positions."""
    corrected = ankles.copy()
    for side in range(ankles.shape[1]):
        low_visibility = visibility[:, side] < MIN_VISIBILITY
        boundaries = np.flatnonzero(np.diff(np.r_[False, low_visibility, False]))
        for start, stop in boundaries.reshape(-1, 2):
            if start == 0 or stop == len(ankles) or stop - start > 2:
                continue
            left = start - 1
            if np.any(np.diff(frame_ids[left:stop + 1]) != 1):
                continue
            fraction = (frame_ids[start:stop] - frame_ids[left]) / (frame_ids[stop] - frame_ids[left])
            corrected[start:stop, side] = ankles[left, side] + fraction[:, None] * (
                ankles[stop, side] - ankles[left, side]
            )
    return corrected


def convert_folder(source, destination):
    files = sorted(source.glob("*/*.npz"))
    if not files:
        raise SystemExit(f"{source}/동작이름/ 에 키포인트 .npz 파일을 넣으세요.")
    for path in files:
        motion = normalize_height(path)
        output = destination / path.parent.name / (path.stem + ".npy")
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, motion)
        print(f"{output.relative_to(DATA)} 저장 완료 {motion.shape}")


if __name__ == "__main__":
    convert_folder(DATA / "raw_keypoints", DATA / "processed" / "train_val")
    convert_folder(DATA / "test_keypoints", DATA / "processed" / "test")
