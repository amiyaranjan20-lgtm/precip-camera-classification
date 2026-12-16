# Precipitation Type Classification from Field Camera Video

CEE 6570 Computer Vision, Fall 2026, Utah State University
Amiya Ranjan Sahoo (amiya.sahoo@usu.edu)

This repository classifies frames from fixed field cameras in northern Utah into **no precipitation, fog, rain and snow**.
Two models are compared and combined:

* **MobileNetV3-Large** on the RGB frame
* **ResNet-34** on a **streak image** (five frames 1 s apart, the still background removed, after Jin et al., 2026)

Each frame is classified in two stages: Stage 1 decides whether precipitation is falling; Stage 2 decides rain or snow,
and Stage 2b decides fog or clear. All models are tested on storms they did not see during training
(5-fold cross-validation split by storm). A random split of the same frames is run for comparison.

## Results (5 storm folds, mean ± SD)

| | Macro-F1 | Accuracy |
|---|---|---|
| Stage 1, MobileNetV3 (RGB) | 0.907 ± 0.066 | |
| Stage 1, ResNet-34 (streak) | 0.917 ± 0.038 | |
| Stage 2 (rain/snow), MobileNetV3 | 0.721 ± 0.168 | |
| Stage 2 (rain/snow), ResNet-34 | 0.736 ± 0.201 | |
| **Final system (4 classes)**: MobileNetV3 for Stage 1 and fog, ResNet-34 for rain/snow | **0.751 ± 0.048** | **0.783 ± 0.066** |
| Same system with a random split of the frames | 0.987 | 0.988 |

## Data

The frame dataset is on Box: **Frames_v1_dataset.zip** (0.9 GB), link: `https://usu.box.com/shared/static/j22so0d1o2zrn54lve0shdle9co74zzr.zip`.
The notebooks download and unzip it automatically in Google Colab. It contains:

| Folder / file | Content |
|---|---|
| `train_pool/{no_precip,fog,rain,snow}/` | 2,297 labelled frames (1280 x 720) from 46 storms and days |
| `streak/` | streak image of every frame (640 x 360 PNG; channel 1 = Sobel, the model input) |
| `test_phone/`, `test_unusable/` | held-out tests: iPhone clips, and frames with water or snow on the lens |
| `splits.csv` | label, storm, station, day/night, greyscale and storm fold of every training frame |
| `frame_index.csv` | all extracted frames with their video, time and role |
| `streak_index.csv` | streak image of each frame, share of streak pixels, frozen-video flag |

The raw videos are not public. Steps 1 to 5 below need them; steps 6 to 9 run from the zip alone.

## Steps

| Step | File | What it does | Output |
|---|---|---|---|
| 1 | `scripts/1_inventory_videos.py` | list all videos (duration, fps, start time, colour/greyscale) | `data/labels/video_inventory.csv` |
| 2 | `scripts/2_extract_dataset.py` | label every second of video (AtmosVUE sensor; gauge and Logan airport during the sensor gap; manual labels), choose balanced frames, extract them | `Frames_v1/train_pool`, `test_*`, `frame_index.csv` |
| 3 | `scripts/3_make_review_sheets.py` | one image sheet per storm to check the labels by eye (run between the dry run and the real run of step 2) | `review_sheets/`, `data/labels/event_review.csv` |
| – | by hand | every frame checked; wrong frames moved to the right class folder, faint or blurred frames to `test_unusable/`, fog frames to `train_pool/fog/` | |
| 4 | `scripts/4_make_splits.py` | assign whole storms to 5 folds | `splits.csv` |
| 5 | `scripts/5_extract_streaks.py` (uses `streak_preview.py`) | streak image of every frame | `streak/`, `streak_index.csv` |
| 6 | `notebooks/6_mobilenet_rgb.ipynb` | MobileNetV3, Stages 1, 2 and 2b, 5 storm folds | `models_rgb_fog/.../oof_predictions.csv` |
| 7 | `notebooks/7_resnet34_streak.ipynb` | ResNet-34 on streak images, Stages 1 and 2, 5 storm folds | `models_resnet34_streak/oof_predictions.csv` |
| 8 | `notebooks/8_combine_results.ipynb` | combine the two models (systems A, B, C), final scores and all figures | `figures/` |
| 9 | `notebooks/9_random_split.ipynb` | the same training with a random split of the frames | `models_random_split/predictions.csv` |

The label files used in step 2 are in `data/labels/`. The saved test predictions are in `results/`,
so notebook 8 also runs without retraining.

## Running in Google Colab

1. Open a notebook from `notebooks/` in Colab (File → Open notebook → GitHub, paste this repository's URL).
2. Runtime → Change runtime type → **T4 GPU**.
3. Run all cells. Section 0 downloads the data from Box.

Training times on a MacBook GPU: notebook 6 about 50 min, notebook 7 about 70 min, notebook 9 about 2.5 h.
Results can differ slightly on another GPU.

## Running locally

```
pip install -r requirements.txt
```
Section 0 of each notebook uses the path of my external drive when not in Colab; change `FRAMES` there to your own copy of `Frames_v1`.

## References

* Jin, Y. et al. (2026). Video-based rainfall opportunistic sensing in hydrology: A lightweight machine learning approach. *Water Resources Research*, 62, e2025WR041953.
* Wang, X. et al. (2025). Surveillance camera-based deep learning framework for high-resolution near surface precipitation type observation. *Atmospheric Measurement Techniques*, 18, 5457–5484.
* Howard, A. et al. (2019). Searching for MobileNetV3. *ICCV*.
* He, K. et al. (2016). Deep residual learning for image recognition. *CVPR*.
