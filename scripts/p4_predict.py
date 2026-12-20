import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .p2_create_dataset import FEATURE_MODES, experiment_path, load_video_sequences
    from .p3_train_mlp import ActionMLP, window_shape
else:
    from p2_create_dataset import FEATURE_MODES, experiment_path, load_video_sequences
    from p3_train_mlp import ActionMLP, window_shape


ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "dataset" / "labels.json"
CHECKPOINT = ROOT / "checkpoints" / "best_mlp.pth"
TEST_DIR = ROOT / "data" / "processed" / "test"
TRAIN_VAL_DIR = ROOT / "data" / "processed" / "train_val"
TRAIN_RAW_DIR = ROOT / "data" / "raw_keypoints"
TEST_RAW_DIR = ROOT / "data" / "test_keypoints"
RESULTS = ROOT / "results"


def predict_video(model, path, feature_mode="baseline", *, raw_root=None):
    motion, windows = load_video_sequences(path, feature_mode, raw_root=raw_root)
    if not len(windows):
        raise ValueError(f"{path.name} needs a usable 30-frame window.")
    inputs = torch.from_numpy(np.asarray(windows, dtype=np.float32))
    with torch.inference_mode():
        # Each source video contributes one vote to the confusion matrix.
        probabilities = model(inputs).softmax(dim=1).mean(dim=0)
    return motion, probabilities


def save_results(matrix, class_names, output_dir=RESULTS, evaluation_name="held-out videos"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    correct = int(matrix.trace())
    total = int(matrix.sum())
    accuracy = correct / total

    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.axis("off")
    ax.set_title(f"Accuracy on {evaluation_name}")
    ax.text(0.5, 0.58, f"{accuracy:.1%}", ha="center", va="center",
            fontsize=38, transform=ax.transAxes)
    ax.text(0.5, 0.24, f"{correct} of {total} videos classified correctly",
            ha="center", va="center", transform=ax.transAxes)
    fig.savefig(output_dir / "accuracy.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    size = max(5, len(class_names) * 0.85)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    plot = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(plot, ax=ax, label="Videos")
    positions = range(len(class_names))
    ax.set_xticks(positions, labels=class_names, rotation=35, ha="right")
    ax.set_yticks(positions, labels=class_names)
    ax.set(xlabel="Predicted action", ylabel="Actual action",
           title=f"Confusion matrix on {evaluation_name}")
    threshold = matrix.max() / 2
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center",
                color="white" if count > threshold else "black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def test_files(class_names):
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Missing {TEST_DIR}. Run keypoint post-processing first.")
    extra = sorted(p.name for p in TEST_DIR.iterdir()
                   if p.is_dir() and not p.name.startswith(".") and p.name not in class_names)
    if extra:
        raise ValueError(f"Test class names missing from labels.json: {', '.join(extra)}")

    files = []
    for name in class_names:
        clips = sorted((TEST_DIR / name).glob("*.npy"))
        if not clips:
            raise FileNotFoundError(f"Add a held-out video for {name} and run "
                                    f"post-processing. Expected {TEST_DIR / name}/*.npy")
        files.extend(clips)
    return files


def validation_files(manifest, class_names):
    names = json.loads(manifest.read_text(encoding="utf-8"))
    paths = [Path(name) for name in names]
    for path in paths:
        if (path.is_absolute() or len(path.parts) != 2
                or path.parts[0] not in class_names or path.suffix != ".npy"):
            raise ValueError(f"Invalid validation video path: {path}")
    if len(set(paths)) != len(paths) or {path.parts[0] for path in paths} != set(class_names):
        raise ValueError(f"Expected distinct validation videos for every class in {manifest}.")
    return [TRAIN_VAL_DIR / path for path in paths]


def evaluate(model, class_names, *, feature_mode="baseline", validation_manifest=None):
    output_dir = experiment_path(RESULTS, feature_mode)
    if validation_manifest is None:
        files = test_files(class_names)
        source_dir, raw_root = TEST_DIR, TEST_RAW_DIR
        split_name, evaluation_name = "Test", "held-out videos"
    else:
        files = validation_files(validation_manifest, class_names)
        source_dir, raw_root = TRAIN_VAL_DIR, TRAIN_RAW_DIR
        split_name, evaluation_name = "Validation", "validation videos"
        output_dir /= "validation"

    matrix = np.zeros((len(class_names), len(class_names)), dtype=int)
    for path in files:
        actual_name = path.parent.name
        _, probabilities = predict_video(model, path, feature_mode, raw_root=raw_root)
        predicted_id = int(probabilities.argmax().item())
        matrix[class_names.index(actual_name), predicted_id] += 1
        print(f"{path.relative_to(source_dir)}  actual={actual_name}  "
              f"predicted={class_names[predicted_id]}")

    print(f"{split_name} accuracy: {matrix.trace()}/{matrix.sum()} = "
          f"{matrix.trace() / matrix.sum():.1%}")
    save_results(matrix, class_names, output_dir, evaluation_name)
    print(f"Saved {output_dir / 'accuracy.png'} and {output_dir / 'confusion_matrix.png'}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate videos or replay one prediction.")
    parser.add_argument("--features", choices=FEATURE_MODES, default="baseline")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--demo", type=Path, help="processed .npy keypoints of a single video")
    action.add_argument("--validation", action="store_true",
                        help="evaluate the saved validation videos instead of the held-out test set")
    args = parser.parse_args()

    data_dir = experiment_path(LABELS.parent, args.features)
    labels_path = data_dir / LABELS.name
    checkpoint = experiment_path(CHECKPOINT.parent, args.features) / CHECKPOINT.name
    if not labels_path.is_file() or not checkpoint.is_file():
        parser.exit(1, "Run p2_create_dataset.py and p3_train_mlp.py first. "
                       "Use the same --features option in all three steps.\n")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    class_names = sorted(labels, key=labels.get)
    model = ActionMLP(input_size=int(np.prod(window_shape(args.features))), num_classes=len(class_names))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    if args.demo is None:
        manifest = data_dir / "validation_videos.json" if args.validation else None
        if manifest is not None and not manifest.is_file():
            parser.exit(1, f"Missing {manifest}. Rebuild the corresponding dataset with p2.\n")
        evaluate(model, class_names, feature_mode=args.features, validation_manifest=manifest)
        return

    path = ROOT / args.demo
    if not path.is_file():
        parser.exit(1, f"Demo keypoint file does not exist: {path}\n")
    resolved_demo = path.resolve()
    raw_root = None
    if resolved_demo.is_relative_to(TRAIN_VAL_DIR):
        raw_root = TRAIN_RAW_DIR
    elif resolved_demo.is_relative_to(TEST_DIR):
        raw_root = TEST_RAW_DIR
    motion, probabilities = predict_video(model, path, args.features, raw_root=raw_root)
    predicted = int(probabilities.argmax().item())
    print(f"Predicted action: {class_names[predicted]} ({probabilities[predicted].item():.1%})")
    sys.path.insert(0, str(ROOT))
    from utils.viser_test import PoseViser

    viewer = PoseViser(fps=30)
    viewer.server.gui.add_text("Predicted action", initial_value=class_names[predicted], disabled=True)
    print("Open the Viser address printed above. Press Ctrl+C in this terminal to finish.")
    viewer.play_sequence(motion)


if __name__ == "__main__":
    main()
