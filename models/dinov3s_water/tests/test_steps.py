"""Step tests for dinov3s-water.

Each test runs the real @step entrypoint against toy OAM chips + GeoJSON labels.
Telemetry sinks (zenml/mlflow) are no-ops via models/conftest.py. The encoder is
built without pretrained weights (tests pass `base_model_weights=""`), so no
network downloads are needed.
"""

from pathlib import Path
from typing import Any


def test_split_dataset(toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any]) -> None:
    from models.dinov3s_water.pipeline import split_dataset

    info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=base_hyperparameters,
    )
    assert info["strategy"] == "spatial"
    assert info["val_ratio"] > 0
    assert info["train_count"] > 0
    assert info["val_count"] > 0
    assert len(info["train_chip_names"]) == info["train_count"]
    assert len(info["val_chip_names"]) == info["val_count"]
    assert set(info["train_chip_names"]).isdisjoint(info["val_chip_names"])


def test_train_model(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
) -> None:
    from models.dinov3s_water.pipeline import split_dataset, train_model

    info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=base_hyperparameters,
    )
    hp = {**base_hyperparameters, "epochs": 1}
    model = train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights="",
        hyperparameters=hp,
        split_info=info,
        num_classes=2,
    )
    assert model is not None
    assert hasattr(model, "parameters")
    assert next(model.parameters()).device.type == "cpu"


def test_evaluate_model(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
) -> None:
    from models.dinov3s_water.pipeline import evaluate_model, split_dataset, train_model

    info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=base_hyperparameters,
    )
    hp = {**base_hyperparameters, "epochs": 1}
    model = train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights="",
        hyperparameters=hp,
        split_info=info,
        num_classes=2,
    )
    metrics = evaluate_model.entrypoint(
        trained_model=model,
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=hp,
        split_info=info,
        num_classes=2,
    )
    assert set(metrics) >= {"pixel_iou", "pixel_precision", "pixel_recall", "pixel_f1"}
    for key in ("pixel_iou", "pixel_precision", "pixel_recall", "pixel_f1"):
        assert 0.0 <= metrics[key] <= 1.0


def test_export_onnx(base_hyperparameters: dict[str, Any]) -> None:
    import onnx

    from models.dinov3s_water.pipeline import build_model, export_onnx

    model = build_model(num_classes=2, encoder_weights=None, freeze_encoder=True)
    onnx_bytes = export_onnx.entrypoint(
        trained_model=model,
        hyperparameters=base_hyperparameters,
        num_classes=2,
    )
    assert isinstance(onnx_bytes, bytes)
    loaded = onnx.load_from_string(onnx_bytes)
    assert len(loaded.graph.input) == 1
    assert len(loaded.graph.output) == 1
