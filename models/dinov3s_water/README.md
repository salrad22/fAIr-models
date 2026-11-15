# dinov3s_water

Binary surface-water segmentation for the fAIr platform: rivers, lakes, ponds,
reservoirs, and flood extent from high-resolution RGB imagery, output as
GeoJSON polygons.

## Overview

`dinov3s-water` detects surface water in ≥ 30 cm GSD RGB aerial/satellite
imagery (OpenAerialMap is the primary target) to assist mappers in tracing and
updating OSM water features, and to provide a first-pass flood-extent layer for
disaster response. Predictions are aids for human review — never ground truth.

## Architecture

- **Encoder:** DINOv3 ViT-S/16 (LVD-1689M, distilled, ~21M params), **frozen**.
  Patch features from blocks 2, 5, 8, 11 feed the decoder. Input:
  256×256 RGB chips, ImageNet-normalised.
- **Decoder:** UperNet-style (PPM on the deepest feature + 4-level FPN + ×16
  upsampling head), ~13M params — this is the only part that trains.
- **Output:** 2-channel logits (background / water) → threshold → vectorised
  polygons in WGS84 with `class` and `confidence` properties.
- **Runtime:** ONNX export of the full graph; live serving needs no torch.

The frozen-backbone design keeps fine-tuning cheap (CPU-feasible on small
sets), suiting both the fAIr platform finetuning loop and contributors on
modest hardware.

## Pretrained source

| Component | Source | License |
| --- | --- | --- |
| Encoder | [DINOv3 ViT-S/16](https://arxiv.org/abs/2508.10104), LVD-1689M pretraining | DINOv3 License |
| Decoder | Training on auto-generated OSM water labels (`natural=water`, `waterway=*`, `landuse=reservoir`) rasterised over OpenAerialMap and NAIP imagery. **In progress** — the `checkpoint` asset in `stac-item.json` currently points at the encoder weights and will be replaced by the published decoder checkpoint. | Code Apache-2.0; labels ODbL (© OpenStreetMap contributors); NAIP public domain; OAM per-layer (verify per upload) |

Labels are expected as polygons; waterway centre-lines are buffered during
dataset construction (see the project data recipe) so thin rivers remain
learnable.

## Training

`training_pipeline` performs a spatial block split (never random — whole
OAM tile blocks are held out), fine-tunes the decoder on the train split with
CE + dice loss, evaluates water-class pixel IoU/precision/recall/F1 on the val
split, and exports ONNX. Hyperparameters are declared in `stac-item.json`
under `mlm:hyperparameters`.

## Limitations

- **OSM label noise:** stale, incomplete, or missing water in LMICs — the
  decoder inherits these gaps; the manually reviewed QC subset exists to
  quantify them.
- **Seasonal / turbidity variation** changes water appearance; flood water is
  often brown, not blue.
- **Shadowed water:** dark roofs, tree canopy, and cloud shadow can be
  mistaken for water (and vice versa).
- **Flood domain shift:** water appears where OSM has never mapped it. Flood
  validation data (Copernicus EMS) is never trained on and is the honest test
  of generalisation.
- **Resolution:** trained at 0.2–0.6 m GSD; behaviour at coarser resolutions
  is not yet characterised.

Metrics will be reported honestly (per-geography where feasible, with
documented failure cases). No performance claims are made until the
evaluation runs are complete.

## Evaluation plan

- Pixel IoU / precision / recall / F1 on held-out, geographically disjoint
  OAM and NAIP regions (spatial block split).
- Polygon-level quality via `polymetrics` on the held-out reference.
- A separate flood-event validation set (Copernicus EMS post-disaster
  imagery) that the model never trains on.

## License

Pipeline code and decoder weights: Apache-2.0. The frozen DINOv3 encoder
weights are used under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
(declared as `other` in `stac-item.json` with both license links attached).

## Citation

- Siméoni et al., *DINOv3*, 2025. [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)

## Status / TODO before PR

- [ ] Train the decoder on the OAM + NAIP dataset build (per project plan)
- [ ] Handle nodata/nodata-adjacent tiles: FLAIR baseline testing showed uniform
      gray (mosaic edge) tiles get classified as water with high confidence —
      `preprocess` must mask or flag nodata pixels before inference
- [ ] Publish decoder checkpoint and ONNX to Hugging Face; update the
      `checkpoint` / `model` asset hrefs in `stac-item.json`
- [ ] Fill in real evaluation metrics (never fabricated) after validation
- [ ] Run `just lint`, `just test`, `just validate`, and `just example dinov3s_water`
- [ ] Run `polymetrics` against the held-out reference and include results in the PR
