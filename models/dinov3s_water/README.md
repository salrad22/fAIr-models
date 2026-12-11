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

- Frozen encoder: **26,472,846 float parameters** in the ONNX graph
  (batch-norm folded); only the decoder trains, which keeps fine-tuning
  cheap — CPU-feasible on small sets, suited to the fAIr finetuning loop
  and contributors on modest hardware.

## Pretrained source

| Component | Source | License |
| --- | --- | --- |
| Encoder | [DINOv3 ViT-S/16](https://arxiv.org/abs/2508.10104), LVD-1689M pretraining | DINOv3 License |
| Decoder | Trained on human-QC'd OSM water labels (auto-generated from `natural=water`, `waterway=*`, `landuse=reservoir`, corrected through several hand-label review rounds) rasterised over OpenAerialMap imagery. The final checkpoint is a grouped-split retrain; publication to Hugging Face pending. | Code Apache-2.0; labels ODbL (© OpenStreetMap contributors); OAM per-layer (CC-BY layers only, verified per upload) |

Labels are expected as polygons; waterway centre-lines are buffered during
dataset construction (see the project data recipe) so thin rivers remain
learnable.

## Training

`training_pipeline` performs a spatially grouped block split (never random —
whole OAM tile blocks are held out, train and val geographically disjoint),
fine-tunes the decoder on the train split with CE + dice loss, evaluates
water-class pixel IoU/precision/recall/F1 on the val split, and exports ONNX.
Hyperparameters are declared in `stac-item.json` under `mlm:hyperparameters`.

## Training & model selection notes

- Decoder-only training on human-QC'd OSM water labels over OpenAerialMap
  imagery; several label-correction rounds (mislabeled water-in-land,
  over-wide river buffers, stale labels) preceded the final training run.
- **Spatial leakage guard:** earlier runs whose validation chips overlapped
  training regions produced inflated scores. All checkpoints from that regime
  were **discarded** and training was redone with the grouped, region-disjoint
  split — the published checkpoint is the product of that clean retrain.
- Selection happened on AOIs **geographically disjoint from every training
  region**, including 2–8 cm UAV imagery as a deliberate domain-shift test,
  compared threshold-matched across 0.4 / 0.5 / 0.6 (calibration can differ
  between runs; a shared threshold makes comparisons unfair).
- OSM water labels systematically over-mark (shore objects inside water
  polygons), so scores against OSM are a **weak reference**: the final pick
  was made by human review of prediction overlays, not by the metric table.
- No-data (exact-black) pixels are excluded from the training loss, the
  metrics, and vectorisation — uniform black tiles otherwise produce
  confident water hallucinations.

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
  OAM regions (spatial block split).
- Bake-off on out-of-region UAV AOIs (2–8 cm GSD, incl. a winter fen and mine
  pits as domain-shift stress tests), judged by threshold-matched metrics and
  human review of prediction overlays.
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

- [x] Train the decoder on the OAM dataset build — final grouped-split retrain done (checkpoint pending publication)
- [x] Handle nodata tiles: exact-black pixels masked in `predict` before vectorisation
- [ ] Publish decoder checkpoint and ONNX to Hugging Face; update the
      `checkpoint` / `model` asset hrefs in `stac-item.json`
- [ ] Fill in real evaluation metrics (never fabricated) after validation
- [ ] Run `just lint`, `just test`, `just validate`, and `just example dinov3s_water`
- [ ] Run `polymetrics` against the held-out reference and include results in the PR
