"""dinov3s-water: frozen DINOv3 ViT-S/16 + UperNet decoder for binary surface-water segmentation."""

import json
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import ONNXMaterializer

MODEL_NAME = "dinov3s-water"
CHIP_SIZE = 256
NUM_CLASSES = 2
BACKGROUND = 0
WATER = 1
# ViT-S/16 blocks whose patch features feed the decoder (same recipe as dinov3s_buildings).
SEG_OUT_INDICES = (2, 5, 8, 11)
# DINOv3 LVD-1689M pretraining transform: ImageNet mean/std on [0, 1] RGB.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_INFERENCE_PARAMS: dict[str, Any] = {
    "confidence_threshold": 0.5,
    "min_area_px": 32,
}


# --------------------------------------------------------------------------- #
# Pre/post processing (referenced from stac-item.json)                        #
# --------------------------------------------------------------------------- #


def preprocess(image_path: Any) -> Any:
    """RGB GeoTIFF chip to a (1, 3, 256, 256) float32 tensor, ImageNet-normalised for DINOv3."""
    return _read_chip(image_path)[None]


def water_probability(logits: Any) -> Any:
    """Per-pixel water probability from (2, H, W) background/water logits."""
    import numpy as np

    logits = np.asarray(logits)
    if logits.ndim == 4:
        logits = logits[0]
    # Softmax over two channels is the sigmoid of the logit difference.
    return 1.0 / (1.0 + np.exp(logits[BACKGROUND] - logits[WATER]))


def postprocess(
    logits: Any,
    confidence_threshold: float = DEFAULT_INFERENCE_PARAMS["confidence_threshold"],
) -> Any:
    """Turn (2, H, W) background/water logits into a uint8 water mask."""
    import numpy as np

    return (water_probability(logits) >= confidence_threshold).astype(np.uint8)


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """ONNX inference over a directory of chips; returns water polygons as GeoJSON in WGS84."""
    import rasterio
    from affine import Affine
    from pyproj import CRS, Transformer
    from rasterio.features import geometry_mask, shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as shapely_transform

    threshold = float(params.get("confidence_threshold", DEFAULT_INFERENCE_PARAMS["confidence_threshold"]))
    min_area_px = int(params.get("min_area_px", DEFAULT_INFERENCE_PARAMS["min_area_px"]))
    input_name = session.get_inputs()[0].name
    chip_paths = _chip_paths(input_images[IMAGE_INPUT])
    if not chip_paths:
        msg = f"No georeferenced (.tif) chips found in {input_images[IMAGE_INPUT]}"
        raise FileNotFoundError(msg)

    features: list[dict[str, Any]] = []
    for chip_path in chip_paths:
        with rasterio.open(chip_path) as src:
            transform = src.transform
            crs = src.crs or CRS.from_epsg(4326)
            width, height = src.width, src.height
            # No-data detection runs on the same resized grid the model sees.
            resized = src.read([1, 2, 3], out_shape=(3, CHIP_SIZE, CHIP_SIZE))
        # Exact-RGB(0,0,0) is a safe no-data proxy: real dark water/shadow never hits it.
        nodata = (resized == 0).all(axis=0)
        # The model consumes a CHIP_SIZE x CHIP_SIZE tensor; scale the geotransform to it
        # so polygons stay aligned even when the source chip is not CHIP_SIZE pixels.
        vec_transform = transform * Affine.scale(width / CHIP_SIZE, height / CHIP_SIZE)
        to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        logits = session.run(None, {input_name: preprocess(chip_path)})[0][0]
        probability = water_probability(logits)
        mask = postprocess(logits, threshold)
        mask[nodata] = 0  # no-data regions hallucinate confident water — never vectorize them
        for geom, _ in shapes(mask, mask=mask.astype(bool), transform=vec_transform):
            inside = geometry_mask([geom], out_shape=mask.shape, transform=vec_transform, invert=True)
            valid = inside & ~nodata
            if int(valid.sum()) < min_area_px:
                continue
            polygon = shapely_transform(lambda x, y, _z=None, t=to_wgs84: t.transform(x, y), shape(geom))
            properties = {"class": WATER, "confidence": round(float(probability[valid].mean()), 4)}
            features.append({"type": "Feature", "properties": properties, "geometry": mapping(polygon)})
    return {"type": "FeatureCollection", "features": features}


# --------------------------------------------------------------------------- #
# Data helpers                                                                 #
# --------------------------------------------------------------------------- #

_OAM_TILE = re.compile(r"^OAM-(\d+)-(\d+)-(\d+)\.tiff?$")


def _read_chip(image_path: Any) -> Any:
    """Read an RGB chip as a (3, 256, 256) float32 tensor scaled to [0, 1] then normalised."""
    import numpy as np
    import rasterio

    with rasterio.open(image_path) as src:
        rgb = src.read([1, 2, 3], out_shape=(3, CHIP_SIZE, CHIP_SIZE)).astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    return (rgb - mean) / std


def _chip_paths(chips_href: str) -> list[Path]:
    chips = resolve_directory(chips_href)
    return [chips] if chips.is_file() else sorted(chips.rglob("*.tif"))


def _labels_path(dataset_labels: str) -> Path:
    """The labels GeoJSON: a file path or the first *.geojson inside the labels directory."""
    labels = Path(resolve_directory(dataset_labels))
    if labels.is_file():
        return labels
    matches = sorted(labels.glob("*.geojson"))
    if not matches:
        msg = f"No GeoJSON labels found under {labels}"
        raise FileNotFoundError(msg)
    return matches[0]


def _burn_masks(chips_dir: Path, labels_path: Path, out_dir: Path) -> Path:
    """Rasterise water polygons per chip into 0/1 masks, reprojecting labels to the chip CRS.

    Labels are expected to be polygons already (waterway centre-lines are buffered during
    dataset construction, per the data recipe in the model README).
    """

    import rasterio
    from pyproj import CRS, Transformer
    from rasterio.features import rasterize
    from shapely.geometry import shape
    from shapely.ops import transform as shapely_transform

    out_dir.mkdir(parents=True, exist_ok=True)
    label_geoms = [shape(f["geometry"]) for f in json.loads(labels_path.read_text())["features"]]
    for chip_path in sorted(Path(chips_dir).glob("*.tif")):
        with rasterio.open(chip_path) as src:
            crs = src.crs or CRS.from_epsg(4326)
            pixel = abs(src.transform.a)
            geoms = label_geoms
            if crs != CRS.from_epsg(4326):
                to_chip_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
                geoms = [shapely_transform(to_chip_crs.transform, g) for g in label_geoms]
            # Line labels (OSM waterways) become thin polygons before rasterising.
            geoms = [g if g.geom_type not in ("LineString", "MultiLineString") else g.buffer(1.5 * pixel) for g in geoms]
            mask = rasterize(
                ((g, WATER) for g in geoms),
                out_shape=(src.height, src.width),
                transform=src.transform,
                fill=BACKGROUND,
                dtype="uint8",
                all_touched=True,
            )
            profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", compress="deflate")
        with rasterio.open(out_dir / chip_path.name, "w", **profile) as dst:
            dst.write(mask, 1)
    return out_dir


def _chip_dataset(chips_dir: Path, masks_dir: Path, chip_names: list[str]) -> Any:
    """A torch Dataset over (normalised chip, burned mask) pairs."""
    import numpy as np
    import rasterio
    import torch
    from torch.utils.data import Dataset

    class _ChipPairs(Dataset):
        def __init__(self, items: list[tuple[Path, Path]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[Any, Any]:
            chip_path, mask_path = self.items[idx]
            with rasterio.open(mask_path) as src:
                mask = src.read(1, out_shape=(CHIP_SIZE, CHIP_SIZE)).astype(np.int64)
            return torch.from_numpy(_read_chip(chip_path)), torch.from_numpy(mask)

    items = [(Path(chips_dir) / name, Path(masks_dir) / name) for name in chip_names]
    return _ChipPairs(items)


# --------------------------------------------------------------------------- #
# Model                                                                        #
# --------------------------------------------------------------------------- #

_MODEL_CLASSES: tuple[type, type] | None = None


def _model_classes() -> tuple[type, type]:
    """(UperNetDecoder, WaterSegmenter), defined lazily so this module imports without torch."""
    global _MODEL_CLASSES
    if _MODEL_CLASSES is None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class PyramidPooling(nn.Module):
            """PPM on the deepest ViT feature (UperNet's last stage).

            Pools the fixed CHIP_SIZE / patch grid with static AvgPool kernels:
            AdaptiveAvgPool2d is not ONNX-exportable on this graph.
            """

            def __init__(self, in_ch: int, mid_ch: int, feat_size: int = CHIP_SIZE // 16) -> None:
                super().__init__()
                self.stages = nn.ModuleList(
                    nn.Sequential(
                        nn.AvgPool2d(kernel_size=feat_size // size, stride=feat_size // size),
                        nn.Conv2d(in_ch, mid_ch, 1, bias=False),
                        nn.BatchNorm2d(mid_ch),
                        nn.ReLU(inplace=True),
                    )
                    for size in (1, 2, 4, 8)
                )
                self.bottleneck = nn.Sequential(
                    nn.Conv2d(in_ch + 4 * mid_ch, in_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(in_ch),
                    nn.ReLU(inplace=True),
                )

            def forward(self, x: Any) -> Any:
                h, w = x.shape[-2:]
                outs = [x]
                for stage in self.stages:
                    outs.append(F.interpolate(stage(x), size=(h, w), mode="bilinear", align_corners=False))
                return self.bottleneck(torch.cat(outs, dim=1))

        class UperNetDecoder(nn.Module):
            """FPN over four ViT block features (all 1/16) + PPM, upsampled x16 to chip size."""

            def __init__(self, in_ch: int = 384, num_classes: int = NUM_CLASSES, mid_ch: int = 128) -> None:
                super().__init__()
                self.ppm = PyramidPooling(in_ch, mid_ch)
                self.laterals = nn.ModuleList(nn.Conv2d(in_ch, mid_ch, 1) for _ in range(4))
                self.smooths = nn.ModuleList(
                    nn.Sequential(
                        nn.Conv2d(mid_ch, mid_ch, 3, padding=1, bias=False),
                        nn.BatchNorm2d(mid_ch),
                        nn.ReLU(inplace=True),
                    )
                    for _ in range(4)
                )
                # Four x2 upsampling stages: 1/16 -> 1/8 -> 1/4 -> 1/2 -> full resolution.
                self.ups = nn.ModuleList(
                    nn.Sequential(
                        nn.Conv2d(mid_ch, mid_ch, 3, padding=1, bias=False),
                        nn.BatchNorm2d(mid_ch),
                        nn.ReLU(inplace=True),
                    )
                    for _ in range(4)
                )
                self.head = nn.Conv2d(mid_ch, num_classes, 3, padding=1)

            def forward(self, feats: list[Any]) -> Any:
                feats = list(feats)
                feats[-1] = self.ppm(feats[-1])
                laterals = [lat(x) for lat, x in zip(self.laterals, feats, strict=True)]
                for i in (2, 1, 0):
                    laterals[i] = laterals[i] + F.interpolate(
                        laterals[i + 1], size=laterals[i].shape[-2:], mode="bilinear", align_corners=False
                    )
                x = self.smooths[0](laterals[0])
                for up in self.ups:
                    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
                    x = up(x)
                return self.head(x)

        class WaterSegmenter(nn.Module):
            """Frozen DINOv3 encoder + UperNet decoder producing (B, 2, H, W) logits."""

            def __init__(self, encoder: Any, decoder: Any, frozen: bool = True) -> None:
                super().__init__()
                self.encoder = encoder
                self.decoder = decoder
                self.frozen = frozen
                if frozen:
                    self.encoder.requires_grad_(False)

            def forward(self, x: Any) -> Any:
                if self.frozen:
                    with torch.no_grad():
                        feats = self.encoder.get_intermediate_layers(x, n=list(SEG_OUT_INDICES), reshape=True)
                else:
                    feats = self.encoder.get_intermediate_layers(x, n=list(SEG_OUT_INDICES), reshape=True)
                return self.decoder(feats)

        _MODEL_CLASSES = (UperNetDecoder, WaterSegmenter)
    return _MODEL_CLASSES


def _load_encoder(weights: str | Path | None) -> Any:
    """DINOv3 ViT-S/16 (LVD-1689M, distilled) via the pinned dinov3 package; random init when no weights."""
    from dinov3.hub.backbones import dinov3_vits16

    if weights:
        return dinov3_vits16(pretrained=True, weights=str(weights))
    return dinov3_vits16(pretrained=False)


def _download_checkpoint(url: str) -> Path:
    from upath import UPath

    local = Path(tempfile.mkdtemp()) / UPath(url).name
    local.write_bytes(UPath(url).read_bytes())
    return local


def _load_state_flexible(model: Any, state: dict[str, Any]) -> str:
    """Load either a full WaterSegmenter checkpoint or a bare DINOv3 encoder state dict."""

    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    _, unexpected = model.load_state_dict(state, strict=False)
    if len(state) - len(unexpected) > 0:
        return f"loaded {len(state) - len(unexpected)} full-model keys"
    _, unexpected = model.encoder.load_state_dict(state, strict=False)
    return f"loaded {len(state) - len(unexpected)} encoder keys"


def build_model(
    num_classes: int = NUM_CLASSES,
    encoder_weights: str | None = None,
    freeze_encoder: bool = True,
) -> Any:
    """Assemble the WaterSegmenter: frozen DINOv3 ViT-S/16 encoder + UperNet decoder."""
    decoder_cls, segmenter_cls = _model_classes()
    encoder = _load_encoder(encoder_weights)
    return segmenter_cls(encoder=encoder, decoder=decoder_cls(num_classes=num_classes), frozen=freeze_encoder)


def _segmentation_loss(logits: Any, targets: Any) -> Any:
    """Cross-entropy plus soft dice on the water class."""
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)[:, WATER]
    water_target = (targets == WATER).to(probs.dtype)
    intersection = (probs * water_target).sum()
    return ce + (1.0 - 2.0 * intersection / (probs.sum() + water_target.sum() + 1.0))


# --------------------------------------------------------------------------- #
# ZenML steps                                                                 #
# --------------------------------------------------------------------------- #


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Spatial block split on OAM x-y-z tile coords; seeded random fallback for other names."""
    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    chip_names = sorted(p.name for p in Path(chips_dir).glob("*.tif"))

    val_ratio = float(hyperparameters.get("val_ratio", 0.2))
    seed = int(hyperparameters.get("split_seed", 42))
    block_size = int(hyperparameters.get("block_size", 4))
    train_names, val_names = _spatial_split(chip_names, val_ratio, seed, block_size)

    info = {
        "strategy": "spatial",
        "val_ratio": val_ratio,
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train_names),
        "val_count": len(val_names),
        "train_chip_names": train_names,
        "val_chip_names": val_names,
        "description": (
            f"Spatial block split on OAM-x-y-z tile coords: chips grouped into "
            f"(x // {block_size}, y // {block_size}) blocks, whole blocks assigned to train or val. "
            "Non-OAM filenames fall back to a seeded random split."
        ),
    }
    log_metadata(metadata={"fair/split": info})
    return info


def _spatial_split(chip_names: list[str], val_ratio: float, seed: int, block_size: int) -> tuple[list[str], list[str]]:
    tiles: dict[str, tuple[int, int]] = {}
    rest: list[str] = []
    for name in chip_names:
        match = _OAM_TILE.match(name)
        if match:
            tiles[name] = (int(match.group(1)), int(match.group(2)))
        else:
            rest.append(name)

    train: list[str] = []
    val: list[str] = []
    if tiles:
        blocks: dict[tuple[int, int], list[str]] = defaultdict(list)
        for name, (x, y) in tiles.items():
            blocks[(x // block_size, y // block_size)].append(name)
        keys = sorted(blocks)
        random.Random(seed).shuffle(keys)
        target = len(tiles) * val_ratio
        for key in keys:
            if len(val) < target:
                val.extend(blocks[key])
            else:
                train.extend(blocks[key])
    if rest:
        shuffled = sorted(rest)
        random.Random(seed).shuffle(shuffled)
        cut = round(len(shuffled) * val_ratio)
        val.extend(shuffled[:cut])
        train.extend(shuffled[cut:])
    return sorted(train), sorted(val)


@step
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[Any, "trained_model"]:
    """Fine-tune the UperNet decoder (frozen DINOv3 encoder) on the train split only."""
    import mlflow
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(int(split_info["seed"]))
    freeze_encoder = bool(hyperparameters.get("freeze_encoder", True))
    model = build_model(num_classes=num_classes, freeze_encoder=freeze_encoder)
    if base_model_weights:
        state = torch.load(_download_checkpoint(base_model_weights), map_location="cpu", weights_only=False)
        log_metadata(metadata={"fair/weights_load": _load_state_flexible(model, state)})

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    masks_dir = Path(tempfile.mkdtemp()) / "masks"
    _burn_masks(chips_dir, _labels_path(dataset_labels), masks_dir)
    train_ds = _chip_dataset(chips_dir, masks_dir, split_info["train_chip_names"])
    loader = DataLoader(train_ds, batch_size=int(hyperparameters.get("batch_size", 8)), shuffle=True)

    epochs = max(int(hyperparameters.get("epochs", 15)), 1)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(hyperparameters.get("learning_rate", 5e-5)),
        weight_decay=float(hyperparameters.get("weight_decay", 0.01)),
    )
    scheduler = None
    if hyperparameters.get("scheduler", "cosine") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    max_grad_norm = float(hyperparameters.get("max_grad_norm", 1.0))

    model.train()
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        for epoch in range(epochs):
            running = 0.0
            for images, targets in loader:
                optimizer.zero_grad()
                loss = _segmentation_loss(model(images), targets)
                loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                optimizer.step()
                running += float(loss)
            mlflow.log_metric("train_loss", running / max(len(loader), 1), step=epoch)
            if scheduler is not None:
                scheduler.step()
    return model.cpu()


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int = NUM_CLASSES,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Water-class pixel metrics on the spatial val split (reconstructed from split_info)."""
    import torch

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    masks_dir = Path(tempfile.mkdtemp()) / "masks"
    _burn_masks(chips_dir, _labels_path(dataset_labels), masks_dir)
    val_ds = _chip_dataset(chips_dir, masks_dir, split_info["val_chip_names"])

    model = trained_model.cpu().eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for i in range(len(val_ds)):
            images, targets = val_ds[i]
            pred = model(images.unsqueeze(0)).argmax(dim=1)[0]
            gt = targets == WATER
            tp += int(((pred == WATER) & gt).sum())
            fp += int(((pred == WATER) & ~gt).sum())
            fn += int(((pred != WATER) & gt).sum())

    metrics = {
        "pixel_iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "pixel_precision": tp / (tp + fp) if tp + fp else 0.0,
        "pixel_recall": tp / (tp + fn) if tp + fn else 0.0,
    }
    denom = metrics["pixel_precision"] + metrics["pixel_recall"]
    metrics["pixel_f1"] = 2 * metrics["pixel_precision"] * metrics["pixel_recall"] / denom if denom else 0.0
    log_evaluation_results(metrics)
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
    num_classes: int = NUM_CLASSES,
) -> Annotated[bytes, "onnx_model"]:
    """Export the full model (frozen encoder + decoder) to a single ONNX file."""
    import onnx
    import torch

    chip_size = int(hyperparameters.get("chip_size", CHIP_SIZE))
    dummy = torch.randn(1, 3, chip_size, chip_size)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "model.onnx")
        torch.onnx.export(
            trained_model.cpu().eval(),
            (dummy,),
            path,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=18,
        )
        onnx.checker.check_model(path)
        return Path(path).read_bytes()


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    """ONNX inference through `predict`, the same path as live serving."""
    from fair.serve.base import load_session

    return predict(load_session(model_uri), input_images, inference_params)


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    split_info = split_dataset(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
    )
    trained = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=num_classes,
    )
    evaluate_model(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=num_classes,
    )
    export_onnx(trained_model=trained, hyperparameters=hyperparameters, num_classes=num_classes)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> None:
    run_inference(
        model_uri=model_uri,
        input_images=input_images,
        inference_params=inference_params,
    )
