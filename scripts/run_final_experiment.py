"""Reproduce the fixed video split and compare four input feature conditions."""
from contextlib import redirect_stdout
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

if __package__:
    from . import p1_2_post_processing as post
    from . import p2_create_dataset as dataset
    from . import p3_train_mlp as train
    from . import p4_predict as predict
else:
    import p1_2_post_processing as post
    import p2_create_dataset as dataset
    import p3_train_mlp as train
    import p4_predict as predict

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIXED_VALIDATION = ROOT / "data/splits/validation.json"
LABELS = ("front_kick", "high_block", "roundhouse_kick")
TRAIN_ADDITIONS = tuple(f"{label}/yt_{label}_06.npy" for label in LABELS)


def relative_names(paths, root):
    return [path.relative_to(root).as_posix() for path in paths]


def evaluate(model, names, mode, paths, raw_root, processed_root, output, title):
    matrix = np.zeros((len(names), len(names)), dtype=int)
    predictions = []
    for path in paths:
        label = path.parent.name
        _, probabilities = predict.predict_video(model, path, mode, raw_root=raw_root)
        source = (raw_root / label / path.name).with_suffix(".npz")
        _, frame_ids, visibility = post.normalize_height(source, include_tracking=True)
        _, windows = dataset.load_video_sequences(path, mode, raw_root=raw_root)
        window_starts = [
            start for start in range(0, len(frame_ids) - dataset.SEQ_LENGTH + 1, dataset.STRIDE)
            if np.all(np.diff(frame_ids[start:start + dataset.SEQ_LENGTH]) == 1)
        ]
        if len(windows) != len(window_starts):
            raise ValueError(f"Window frame IDs do not align for {path}.")
        with torch.inference_mode():
            scores_by_window = model(torch.from_numpy(np.asarray(windows, dtype=np.float32))).softmax(dim=1)
        if not torch.equal(probabilities, scores_by_window.mean(dim=0)):
            raise ValueError(f"Reported probability does not match the demo rule for {path}.")
        predicted = int(probabilities.argmax())
        matrix[names.index(label), predicted] += 1
        predictions.append({
            "video": path.relative_to(processed_root).as_posix(),
            "actual": label,
            "predicted": names[predicted],
            "predicted_probability": float(probabilities[predicted]),
            "scores": {name: float(score) for name, score in zip(names, probabilities)},
            "detected_frames": len(frame_ids),
            "low_visibility_ankle_frames": {
                "left": int((visibility[:, 27] < post.MIN_VISIBILITY).sum()),
                "right": int((visibility[:, 28] < post.MIN_VISIBILITY).sum()),
            },
            "window_count": len(windows),
            "window_scores": [
                {"first_frame": int(frame_ids[start]),
                 "last_frame": int(frame_ids[start + dataset.SEQ_LENGTH - 1]),
                 "scores": {name: float(score) for name, score in zip(names, scores)}}
                for start, scores in zip(window_starts, scores_by_window)
            ],
        })
    total = int(matrix.sum())
    correct = int(matrix.trace())
    predict.save_results(matrix, names, output_dir=output, evaluation_name=title)
    print(f"{mode} {title}: {correct}/{total} ({correct / total:.1%})", flush=True)
    return {"correct": correct, "total": total, "accuracy": correct / total,
            "confusion_matrix": matrix.tolist(), "predictions": predictions}


def verify_inputs():
    split = dataset.read_fixed_validation(FIXED_VALIDATION, LABELS)
    paths = sorted(dataset.INPUT_DIR.glob("*/*.npy"))
    validation = [
        dataset.INPUT_DIR / name / item
        for name, items in split.items() for item in items
    ]
    test = predict.test_files(LABELS)
    training = sorted(set(paths) - set(validation))
    counts = {
        name: {
            "train": sum(path.parent.name == name for path in training),
            "validation": sum(path.parent.name == name for path in validation),
            "test": sum(path.parent.name == name for path in test),
        } for name in LABELS
    }
    if counts != dict.fromkeys(LABELS, {"train": 5, "validation": 1, "test": 1}) or len(paths) != 18:
        raise ValueError(f"Expected 5 train + 1 validation + 1 test per class, got {counts}")
    if not set(validation).issubset(paths) or not set(TRAIN_ADDITIONS).issubset(
        relative_names(training, dataset.INPUT_DIR)
    ):
        raise ValueError("Missing fixed validation clips or newly added training clips.")
    hashes = {}
    for root, clips in ((dataset.RAW_DIR, paths), (predict.TEST_RAW_DIR, test)):
        for path in clips:
            source = (root / path.parent.name / path.name).with_suffix(".npz")
            with np.load(source, allow_pickle=False) as archive:
                digest = hashlib.sha256(archive["data"].tobytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate source pose arrays: {source} and {hashes[digest]}")
            hashes[digest] = source
    return counts, training, validation, test


def main():
    counts, training, validation, test = verify_inputs()
    validation_names = relative_names(validation, dataset.INPUT_DIR)
    torch.set_num_threads(1)
    metrics = {}
    models = {}
    checkpoints = {}
    for mode in dataset.FEATURE_MODES:
        dataset.build_dataset(mode, validation_manifest=FIXED_VALIDATION)
        tensors = dataset.experiment_path(dataset.OUTPUT_DIR, mode)
        recorded = json.loads((tensors / "validation_videos.json").read_text(encoding="utf-8"))
        if recorded != validation_names:
            raise ValueError(f"{mode} did not use the fixed validation videos.")
        results = dataset.experiment_path(RESULTS, mode)
        results.mkdir(parents=True, exist_ok=True)
        with (results / "training.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log):
                train.main(mode)
        label_map = json.loads((tensors / "labels.json").read_text(encoding="utf-8"))
        names = tuple(sorted(label_map, key=label_map.get))
        if names != LABELS:
            raise ValueError(f"{mode}: unexpected class mapping {label_map}.")
        checkpoint = dataset.experiment_path(train.MODEL_DIR, mode) / "best_mlp.pth"
        model = train.ActionMLP(input_size=int(np.prod(train.window_shape(mode))), num_classes=len(names))
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        models[mode] = model
        checkpoints[mode] = checkpoint
        result = evaluate(model, names, mode, validation, dataset.RAW_DIR, dataset.INPUT_DIR,
                          results / "validation", "validation videos")
        lines = (results / "training.log").read_text(encoding="utf-8").splitlines()
        epochs = [line for line in lines if line.startswith("Epoch ")]
        best_epoch = max(epochs, key=lambda line: float(line.rsplit("Val Acc: ", 1)[1]))
        result["best_epoch"] = int(best_epoch.split()[1].split("/")[0])
        result["best_window_validation_accuracy"] = float(best_epoch.rsplit("Val Acc: ", 1)[1])
        for split in ("train", "val"):
            labels = np.load(tensors / f"y_{split}.npy", allow_pickle=False)
            key = "training_windows" if split == "train" else "validation_windows"
            result[key] = int(len(labels))
            result[f"{key}_by_class"] = {name: int((labels == label_map[name]).sum()) for name in names}
        metrics[mode] = result

    # Choose using validation videos, then evaluate once on the fixed independent set.
    selected = max(dataset.FEATURE_MODES, key=lambda mode: metrics[mode]["correct"])
    independent = evaluate(
        models[selected], LABELS, selected, test, predict.TEST_RAW_DIR, predict.TEST_DIR,
        dataset.experiment_path(RESULTS, selected), "held-out test videos",
    )
    checkpoint = checkpoints[selected]
    independent["checkpoint"] = checkpoint.relative_to(ROOT).as_posix()
    independent["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    independent["pose_preprocessing"] = "Recorded with rotation metadata applied before pose extraction."
    summary = {
        "development_counts": {name: counts[name]["train"] + counts[name]["validation"] for name in LABELS},
        "split_counts": counts,
        "original_split_seed": 43,
        "split_definition": "Reuse the original validation list; all three new source videos enter training.",
        "training_seed": 42,
        "training_epochs": train.EPOCHS,
        "labels": list(LABELS),
        "training_videos": relative_names(training, dataset.INPUT_DIR),
        "validation_videos": validation_names,
        "independent_test_videos": relative_names(test, predict.TEST_DIR),
        "new_training_videos": list(TRAIN_ADDITIONS),
        "selection_rule": "Highest video-level validation accuracy; ties favor simpler input features.",
        "validation": metrics,
        "selected": selected,
        "independent_test": independent,
    }
    path = RESULTS / "experiment_summary.json"
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"FINAL_MODE={selected}\nFINAL_SUMMARY={path}", flush=True)


if __name__ == "__main__":
    main()
