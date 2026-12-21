# Model card: STANDING vs WALKING still-image classifier

Pre-registered design: `docs/DECISIONS.md`, D8. Fitted by `scripts/fit_final_model.py`; loaded with `har.infer.load_model`.

**Test status: not yet evaluated.** The 50-image test split has not been read. It will be evaluated once, following D8, and the results will be added here without changing the model.

## Files

| File | Contents | Size |
|---|---|---|
| `har_crop.pt` | Primary model (mode "crop"): full state_dict (MobileNetV3-Large features + 960->1 head) and config | 12.09 MB |
| `har_full_head.pt` | Secondary model (mode "full"): head only (960->1) and config; the backbone is rebuilt from torchvision `IMAGENET1K_V2` | 0.01 MB |

```python
from har.infer import load_model, predict_image
model = load_model(Path("models/final/har_crop.pt"), "crop")
p_walking = predict_image(model, pil_image, box_xywh)   # walking if p_walking > 0.5
```

## Model

- Backbone: MobileNetV3-Large, torchvision weights `IMAGENET1K_V2`, frozen. It produces a 960-d feature vector (the avgpool output, before torchvision's classifier).
- Head: one linear layer 960 -> 1. This is an L2 logistic regression with class_weight balanced, fitted on standardised features. The StandardScaler is folded into the layer's weights.
- Output: P(walking) = sigmoid(logit). Threshold 0.5. Labels: 0 = standing, 1 = walking.
- Regularisation strength C was chosen by 5-fold grouped log-loss CV on the training data:

  | Mode | Chosen C | Training-set accuracy (training fit, not an estimate) |
  |---|---|---|
  | crop | 0.01 | 1.000 |
  | full | 0.001 | 0.914 |

- No end-to-end fine-tuning. The fine-tuning tried in protocol v1 overfit (D7).

## Training data

- 209 images: 126 standing, 83 walking. This is the pooled train+val of `data/manifests/splits.csv`; the per-image fold assignment is in `data/manifests/cv_folds.csv`.
- Source: MS COCO 2017. 206 images come from train2017 and 3 from val2017; each has exactly one annotated person.
- Selection had two stages:
  1. Automatic: both ankles visible; person box at least 35% of image height and at least 8% of image area; captions that say standing or walking.
  2. Manual: a single reviewer (the owner) labelled each candidate (D5, D6).
- Each image is used twice in training: as it is and horizontally flipped (418 rows).
- Images are not redistributed; only COCO ids are committed.

## Preprocessing

- Crop mode:
  - Grow the person box (x, y, w, h) by 15% of w on the left and right and 15% of h on the top and bottom.
  - Clamp to the image and crop.
  - Pad to a square with the ImageNet-mean colour (124, 116, 104).
  - Resize to 224x224 (bilinear) and apply ImageNet normalisation.
- Full mode: the same steps without the crop.
- Training used COCO annotation boxes. At deployment the box must come from a person detector.
- Preprocessing is deterministic; no augmentation is used apart from the flipped copies at training time.

## Cross-validated performance

Out-of-fold, 5-fold grouped stratified CV on the 209 images, from `experiments/cv_diagnostics.md`. Brackets are 95% bootstrap CIs (2000 resamples). These numbers estimate the fitting procedure. The saved heads themselves are fitted on all 209 images. The nested CV picked C = 0.001 in every crop fold, while the final fit on all data picked 0.01.

| Method | Accuracy | Balanced acc. | ROC AUC | Recall standing | Recall walking |
|---|---|---|---|---|---|
| **Frozen features, crop (primary)** | 0.713 [0.651, 0.770] | 0.706 [0.643, 0.766] | 0.792 [0.731, 0.848] | 0.738 [0.659, 0.811] | 0.675 [0.573, 0.772] |
| Frozen features, full (secondary) | 0.689 [0.627, 0.751] | 0.687 [0.623, 0.749] | 0.738 [0.669, 0.806] | 0.698 [0.618, 0.775] | 0.675 [0.577, 0.776] |
| Box width/height only | 0.660 [0.593, 0.722] | 0.640 [0.573, 0.704] | 0.693 [0.617, 0.762] | 0.738 [0.659, 0.813] | 0.542 [0.434, 0.646] |
| COCO keypoints (diagnostic) | 0.675 [0.612, 0.737] | 0.654 [0.587, 0.718] | 0.704 [0.628, 0.775] | 0.754 [0.675, 0.826] | 0.554 [0.444, 0.659] |
| Always standing | 0.603 [0.536, 0.670] | 0.500 | 0.500 | 1.000 | 0.000 |

## Intended use

- Interview demonstration. The model classifies one person in a still image or video frame as standing or walking.
- It suits research and educational use only.
- It is not for safety-critical, surveillance or commercial use.

## Licences

- Weights: torchvision is under the BSD 3-Clause licence. The ImageNet-1K pretraining data has its own terms, which are not recorded here (`docs/DATA_SOURCES.md`).
- Images: MS COCO 2017, used for research and educational purposes and not redistributed.
  - COCO annotations are CC BY 4.0.
  - Each image keeps its own Flickr licence. In the 209 training images: 148 have NonCommercial licences (ids 1-3), 59 have other CC 2.0 licences (ids 4-6) and 2 have id 7.
  - The fitted head is derived from these images, so the same research/educational restriction is applied to the model files.

## Limitations

- **Stills only.** The model sees one frame and has no motion information. On video it classifies each frame independently, so mid-stride poses and pauses are ambiguous.
- **Weak label ceiling.**
  - Labels come from caption-based selection plus one reviewer.
  - Many stills are ambiguous: even human-annotated keypoints reach only AUC 0.704 in CV.
  - CV balanced accuracy is about 0.71, with wide CIs.
- **Shortcuts.** The training images have context cues that correlate with the label, so the model may partly classify the scene rather than the pose.

  | Cue in caption | Walking | Standing |
  |---|---|---|
  | Umbrella | 19/83 | 11/126 |
  | Tennis | 8 | 0 |

  D8 reports umbrella and no-umbrella test subsets for this reason.
- **Overfit risk.** The crop head fits its training images perfectly (training accuracy 1.000). Only the CV numbers above, and later the test, are estimates.
- **Domain.**
  - The data is Flickr photos of a single, fairly large person with both ankles visible.
  - Crowds, small or occluded people, unusual viewpoints and other activities (running, sitting) are outside the training data.
  - Crop mode depends on the quality of the person box; results with detector boxes are pending.
- **Small data.** 209 training images and a 50-image test set; every estimate is uncertain at the level the CIs show.
