# Standing vs Walking from a Single Image: Technical Report

All numbers come from files in `experiments/` and `docs/`. Brackets are 95% bootstrap confidence intervals.

## 1. Problem

The task is to label a person in an image or video frame as **standing** or **walking**, and to run that label live on video. The hard part is that a single frame carries no motion. A walker caught with both feet down can look like a standing person, so the task is partly ambiguous before any model is involved.

## 2. Data and licences

- **Sources tried first.** Three sources were tried before the final one:
  - HMDB51's "stand" class shows people *standing up*, not standing still (D1).
  - CAVIAR shows tiny people from a ceiling camera (median box 23 px; D4).
  - Recording our own clips was not possible for this submission (D5).
- **Source used.** The final data come from **MS COCO 2017** (D5, D6).
- **Candidate selection.** A script picked images with exactly one annotated person, both ankles visible, a large enough box, and captions saying "standing" or "walking": 481 candidates.
- **Review.**
  - An AI-assisted first pass reviewed 421 of them.
  - The owner spot-checked 30 of these decisions: 28 agreed and 2 were borderline.
  - Result: 117 walking and 151 standing keepers.
- **Shortcuts.** Umbrellas were a known shortcut: 34 of 117 walking keepers mention one in a caption, against 16 of 151 standing keepers. Tennis courts appear only with walkers. The split therefore caps both.
- **Final split.**
  - **Train+val:** 209 images (126 standing, 83 walking).
  - **Test:** 50 images (25 per class), held out until the very end.
- **Licences.** COCO annotations are CC BY 4.0. Each image keeps its own Flickr licence, many of them NonCommercial. The images are used for research and education only and are never committed or redistributed.

## 3. Method

1. **Crop.** Enlarge the person box by 15% on each side, pad it to a square and resize it to 224x224.
2. **Features.** Pass the crop through **MobileNetV3-Large** pretrained on ImageNet, frozen. It returns a 960-number feature vector.
3. **Head.** One linear layer turns the features into the probability of "walking".
   - The layer is fitted as an L2-regularised logistic regression with balanced class weights, on the 209 images plus their mirror images.
   - The regularisation strength comes from grouped 5-fold cross-validation.
   - The feature standardisation is folded into the layer's weights, so the saved model is a plain PyTorch network.
4. **Detector (video only).** A person detector supplies the box: `fasterrcnn_mobilenet_v3_large_320_fpn`. It was picked by a rule written before any measurement: the fastest candidate with person recall of at least 0.95. Its recall was 1.000 on the 209 images.
5. **Smoothing.** An exponential moving average smooths the per-frame probability.

The whole design, including how the test would be scored, was written down and committed before the test images were read (D8).

## 4. Experiments, including the failures

- **Protocol v1: end-to-end training failed** (D7, `experiments/summary.md`).
  - Twelve runs either trained a 1.23M-parameter head or fine-tuned the last backbone blocks on 167 images, with checkpoints chosen on a 42-image validation set.
  - In all 12 runs the validation loss was lowest after the first epoch and rose afterwards: the model memorised the training images.
  - Mean validation accuracy was 0.500-0.587, below simply answering "standing" (0.595).
- **Protocol v2: grouped cross-validation** (D7).
  - Model selection moved to 5-fold cross-validation on all 209 images, and the model became the frozen-backbone version above.
  - Diagnostics compared frozen crop features, frozen full-image features, a one-number box-shape baseline (box width / height), human-annotated COCO keypoints (as an upper-bound probe, not usable on video) and always-standing.
- **Other checks.**
  - Square crops were dropped because they cut into standing people more often than walking people.
  - Detector boxes changed the label of about 2% of training images compared with the hand-drawn boxes (`experiments/detector_comparison.md`).

## 5. Results

**Cross-validation, 209 images, out-of-fold** (`experiments/cv_diagnostics.md`):

| Method | Accuracy | ROC AUC |
|---|---|---|
| Frozen features, crop | 0.713 [0.651, 0.770] | 0.792 [0.731, 0.848] |
| Frozen features, full image | 0.689 [0.627, 0.751] | 0.738 [0.669, 0.806] |
| COCO keypoints (diagnostic) | 0.675 [0.612, 0.737] | 0.704 [0.628, 0.775] |
| Box width/height | 0.660 [0.593, 0.722] | 0.693 [0.617, 0.762] |
| Always standing | 0.603 [0.536, 0.670] | 0.500 |

**Test, 50 images, evaluated once** (`experiments/test_results.md`):

| Variant | Accuracy | ROC AUC |
|---|---|---|
| Crop, annotated boxes (primary) | 0.760 [0.640, 0.880] | 0.856 [0.742, 0.950] |
| Crop, detector boxes | 0.740 [0.620, 0.860] | 0.874 [0.768, 0.960] |
| Full image | 0.740 [0.620, 0.860] | 0.821 [0.689, 0.929] |
| Box width/height | 0.780 [0.660, 0.880] | 0.810 [0.673, 0.925] |
| Always standing | 0.500 [0.360, 0.640] | 0.500 |

**What the test shows:**
- The model is clearly better than guessing.
- It is **not** clearly better than the box-shape baseline. The baseline's test accuracy is slightly higher and the model's AUC slightly higher, and the intervals overlap almost completely.
- Crop and full image are indistinguishable: the accuracy difference on the same images is 0.020 [-0.100, 0.140].

## 6. Error analysis

The 12 test errors were reviewed after the results were fixed. Nothing was changed in response.

- **Walking called standing (6):** three clear mid-stride walkers, two dark low-contrast photos, and one ambiguous label (a baseball player holding a bat).
- **Standing called walking (6):** umbrellas, a suitcase, wide baseball stances, and a back view in front of a train.
- **Patterns:**
  - Props push predictions towards walking.
  - Darkness pushes them towards standing.
  - Sport scenes appear in both error types.
- **Umbrellas (small n).** 2 of the 6 standing errors have an umbrella caption, while only 5 of the 25 standing test images do. That fits the shortcut concern but is far too small to prove it.

## 7. Limitations

- **Single frames carry no motion.** The accuracy of every method sits between about 0.65 and 0.78. Even human-annotated keypoints reach only 0.675 in CV, which points to a ceiling set by stills and labels.
- **Weak labels.** They come from captions plus an AI-assisted review and a 30-image spot check.
- **Optimistic detector boxes.** The detector was trained on COCO train2017, which contains 49 of the 50 test images.
- **Video domain.** On HMDB51 walk clips (D9, `experiments/video_domain_check.md`), walking was recognised in only 0.218 of frames.
  - Distant, full-body walkers did much better: 0.705 when the person filled less than 40% of the frame height.
  - Close-ups did worst: 0.153.
- **Speed** (`experiments/video_fps.md`). On an Apple M4, crop mode ran at about 15 FPS (detector included) and full-image mode at 78-91 FPS.

## 8. Future work

- **Motion.** Use temporal information: features over several frames, or optical flow between frames, which show movement directly.
- **Pose.** Add pose estimation (leg angles, stride width) as features, taken from a pose model at inference time.
- **Leg-region crops.** Crop the leg region so the model attends to the legs rather than props and background.
- **Data.** Collect more data with better labels: own video clips, several annotators, and clear rules for borderline poses.
- **Calibration.** Calibrate the probabilities (for example with temperature scaling, checked with reliability plots), so that the confidence shown on screen means what it says.
