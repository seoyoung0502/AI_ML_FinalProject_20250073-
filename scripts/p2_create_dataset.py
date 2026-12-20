import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .p1_2_post_processing import MIN_VISIBILITY, interpolate_ankle_gaps, normalize_height
else:
    from p1_2_post_processing import MIN_VISIBILITY, interpolate_ankle_gaps, normalize_height

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed" / "train_val"
OUTPUT_DIR = ROOT / "data" / "dataset"
RAW_DIR = ROOT / "data" / "raw_keypoints"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42
FEATURE_MODES = ("baseline", "camera-ankle", "body-ankle", "body-ankle-interpolated")
SHOULDER_IDS = [11, 12]
HIP_IDS = [23, 24]
ANKLE_IDS = [27, 28]
READY_SEARCH_FRAMES = 15
READY_SAMPLE_COUNT = 5


def experiment_path(base, feature_mode):
    return base if feature_mode == "baseline" else base / feature_mode


def ankle_movement(motion, frame_ids, visibility, missing_before, feature_mode):
    reference_joints = SHOULDER_IDS + HIP_IDS
    initial_visibility = visibility[:READY_SEARCH_FRAMES, reference_joints]
    ready = np.flatnonzero((initial_visibility >= MIN_VISIBILITY).all(axis=1))[:READY_SAMPLE_COUNT]
    if len(ready) < READY_SAMPLE_COUNT:
        raise ValueError("Five reliable shoulder/hip poses are needed in the first 15 detected frames.")

    hips = motion[:, HIP_IDS].mean(axis=1)
    shoulder_center = motion[ready][:, SHOULDER_IDS].mean(axis=1)
    torso = (shoulder_center - hips[ready]).mean(axis=0)
    lateral = (motion[ready, HIP_IDS[1]] - motion[ready, HIP_IDS[0]]).mean(axis=0)
    torso_length = np.linalg.norm(torso)
    hip_width = np.linalg.norm(lateral)
    if min(torso_length, hip_width) < 1e-6:
        raise ValueError("Cannot build body axes from a degenerate torso or hip width.")
    lateral = lateral / hip_width
    up = torso - (torso @ lateral) * lateral
    up_length = np.linalg.norm(up)
    if up_length < 1e-6:
        raise ValueError("Cannot build body axes from parallel hip and torso directions.")
    up = up / up_length
    body_axes = np.stack((lateral, up, np.cross(lateral, up)))

    ankles = (motion[:, ANKLE_IDS] - hips[:, None, :]) / torso_length
    if feature_mode == "body-ankle-interpolated":
        ankles = interpolate_ankle_gaps(ankles, visibility[:, ANKLE_IDS], frame_ids)
    movement = np.diff(ankles, axis=0, prepend=ankles[:1])
    movement[missing_before] = 0
    if feature_mode != "camera-ankle":
        movement = movement @ body_axes.T
    return movement.reshape(len(motion), 6)


def create_sequences(motion, feature_mode="baseline", *, frame_ids=None, visibility=None):
    """Create overlapping windows with 99 baseline or 105 ankle-enriched features."""
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature mode: {feature_mode}")
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Expected (T, 33, 3) keypoints, got {motion.shape}.")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf.")
    if len(motion) < SEQ_LENGTH:
        raise ValueError(f"Need at least {SEQ_LENGTH} detected frames, got {len(motion)}.")

    missing_before = np.zeros(len(motion), dtype=bool)
    if frame_ids is not None:
        if frame_ids.shape != (len(motion),) or not np.isfinite(frame_ids).all():
            raise ValueError("Frame IDs must align with the video poses.")
        frame_steps = np.diff(frame_ids)
        if np.any(frame_steps <= 0):
            raise ValueError("Frame IDs must be increasing.")
        missing_before[1:] = frame_steps != 1

    features = motion.reshape(len(motion), 99)
    if feature_mode != "baseline":
        if frame_ids is None or visibility is None or visibility.shape != motion.shape[:2]:
            raise ValueError("Ankle features require aligned frame IDs and joint visibility.")
        if not np.isfinite(visibility).all():
            raise ValueError("Joint visibility contains NaN or Inf.")
        movement = ankle_movement(motion, frame_ids, visibility, missing_before, feature_mode)
        features = np.concatenate((features, movement), axis=1)

    windows = []
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        stop = start + SEQ_LENGTH
        if not missing_before[start + 1:stop].any():
            windows.append(features[start:stop])
    if not windows:
        raise ValueError(f"Need {SEQ_LENGTH} consecutive detected frames in a window.")
    return windows


def load_video_sequences(path, feature_mode="baseline", *, raw_root=None):
    motion = np.load(path, allow_pickle=False)
    frame_ids = visibility = None
    if raw_root is not None:
        source = (raw_root / path.parent.name / path.name).with_suffix(".npz")
        if source.is_file():
            normalized, frame_ids, visibility = normalize_height(source, include_tracking=True)
            if not np.array_equal(normalized, motion):
                raise ValueError(f"{path} differs from its raw keypoints; run post-processing again.")
    if feature_mode != "baseline" and frame_ids is None:
        raise ValueError(f"Missing raw keypoints for ankle features: {path.name}")
    windows = create_sequences(motion, feature_mode, frame_ids=frame_ids, visibility=visibility)
    return motion, windows


def split_video_paths(paths, rng):
    """Reserve whole source videos for validation before creating windows."""
    paths = list(paths)
    rng.shuffle(paths)
    n_val = min(len(paths) - 1, max(1, round(len(paths) * VAL_RATIO)))
    return paths[n_val:], paths[:n_val]


def read_fixed_validation(manifest, class_names):
    names = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("The validation manifest must be a JSON list of relative .npy paths.")
    validation = {name: [] for name in class_names}
    for name in names:
        path = Path(name)
        if (path.is_absolute() or len(path.parts) != 2
                or path.parts[0] not in validation or path.suffix != ".npy"):
            raise ValueError(f"Invalid validation video path: {name}")
        selected = validation[path.parts[0]]
        if path.name in selected:
            raise ValueError(f"Duplicate validation video: {name}")
        selected.append(path.name)
    if any(not choices for choices in validation.values()):
        raise ValueError("The validation manifest must represent every class.")
    return validation


def build_dataset(feature_mode="baseline", *, validation_manifest=None):
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Run p1_2_post_processing.py first. Missing {INPUT_DIR}")
    class_dirs = sorted(path for path in INPUT_DIR.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"Provide at least two action classes in {INPUT_DIR}.")

    labels = {path.name: index for index, path in enumerate(class_dirs)}
    fixed_validation = (
        read_fixed_validation(Path(validation_manifest), labels)
        if validation_manifest is not None else None
    )
    rng = np.random.default_rng(SEED)
    windows = {"train": [], "val": []}
    targets = {"train": [], "val": []}
    validation_videos = []

    for class_dir in class_dirs:
        # p1_2 saves exactly one .npy per source recording under its class.
        paths = sorted(class_dir.glob("*.npy"))
        if len(paths) < 2:
            raise ValueError(f"{class_dir.name} needs at least two distinct training/validation videos.")
        if fixed_validation is None:
            train_paths, val_paths = split_video_paths(paths, rng)
        else:
            by_name = {path.name: path for path in paths}
            selected = fixed_validation[class_dir.name]
            missing = set(selected) - set(by_name)
            if missing:
                raise FileNotFoundError(f"{class_dir.name}: missing validation videos {sorted(missing)}")
            val_paths = [by_name[name] for name in selected]
            train_paths = [path for path in paths if path.name not in selected]
            if not train_paths:
                raise ValueError(f"{class_dir.name}: the manifest leaves no training videos.")
        validation_videos.extend(path.relative_to(INPUT_DIR).as_posix() for path in val_paths)
        for split, selected in (("train", train_paths), ("val", val_paths)):
            print(f"{class_dir.name} {split}: {', '.join(path.name for path in selected)}")
            for path in selected:
                try:
                    _, sequences = load_video_sequences(path, feature_mode, raw_root=RAW_DIR)
                except ValueError as error:
                    raise ValueError(f"{path}: {error}") from error
                windows[split].extend(sequences)
                targets[split].extend([labels[class_dir.name]] * len(sequences))

    output_dir = experiment_path(OUTPUT_DIR, feature_mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        samples = np.asarray(windows[split], dtype=np.float32)
        label_ids = np.asarray(targets[split], dtype=np.int64)
        np.save(output_dir / f"X_{split}.npy", samples)
        np.save(output_dir / f"y_{split}.npy", label_ids)
        print(f"{split}: {len(samples)} windows of shape {samples.shape[1:]}")
    with (output_dir / "labels.json").open("w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2, ensure_ascii=False)
    (output_dir / "validation_videos.json").write_text(
        json.dumps(validation_videos, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Labels: {labels}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a video-level training and validation dataset.")
    parser.add_argument("--features", choices=FEATURE_MODES, default="baseline")
    parser.add_argument("--validation-manifest", type=Path,
                        help="reuse the listed whole videos for validation")
    args = parser.parse_args()
    build_dataset(args.features, validation_manifest=args.validation_manifest)
