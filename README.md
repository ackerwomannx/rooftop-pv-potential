# Rooftop PV potential

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25586764.svg)](https://doi.org/10.5281/zenodo.25586764)
[![Dataset DOI](https://img.shields.io/badge/dataset-10.5281%2Fzenodo.25573424-blue)](https://doi.org/10.5281/zenodo.25573424)

Segment rooftops in aerial or satellite images, estimate the orientation of each roof, and
compute its photovoltaic generation potential. The repository includes everything needed to
retrain the models on imagery of your own area.

The method compares three open-source CNNs: YOLO26n-seg and two U-Nets, with MobileNetV2 and
ResNet50 encoders. Each is first trained on aerial images of one city, then fine-tuned with a
small annotated set from the area of interest.

![Annotation and the instances predicted by the three models after fine-tuning](docs/comparison_test.png)

*Test tiles of the Porto Alegre dataset: annotation and predictions after fine-tuning, one colour
per instance. Imagery © Maxar Technologies, Maxar Open Data Program, CC BY-NC 4.0.*

This code accompanies a final course project in Engineering Physics (UFRGS, 2026); see
[Citation](#citation). The annotated dataset used for fine-tuning and testing is published
separately:

> **Porto Alegre Rooftop Instance Segmentation (Maxar WorldView-3)**,
> [doi:10.5281/zenodo.25573424](https://doi.org/10.5281/zenodo.25573424): 149 tiles, 689
> rooftop polygons, ridge and flat-roof annotations.

## What it does

```
image (north-up, known metres per pixel)
  → rooftop instances          YOLO26n-seg, or a U-Net + connected components
  → orientation of each roof   flat or pitched; ridge axis; azimuth of each face
  → monthly energy             E_m = A · η · H_t · PR, with H_t transposed to each face
```

- **Segmentation.** YOLO gives one mask per roof. The U-Nets give a single rooftop/background
  mask, split into instances by connected components, so adjoining roofs merge. In the thesis
  this is why YOLO was selected: after fine-tuning, the three models had a similar pixel IoU
  (about 0.68), but YOLO's mask mAP50 was 0.680, against 0.27 and 0.29 for the U-Nets.
- **Orientation.** The image does not record roof tilt, so tilt is an input (16.7° by default,
  10° to 20° being typical). From the image, the routine decides whether a roof is flat, from the
  brightness contrast between its halves, and finds the ridge axis of pitched roofs.
- **Energy.** Monthly irradiation on each face comes from the site's monthly global and diffuse
  horizontal irradiation, through a clear-sky profile and the Hay-Davies transposition (pvlib).
  Faces pointing to the pole and faces under 10 m² are left out. No shading or obstacles are
  subtracted, so the result is a technical potential, an upper bound.

![Prediction on a test tile](docs/prediction_example.png)

*`scripts/predict.py` output: roof outlines, ridge axis (red), F = flat, the selected roof in
yellow. Imagery © Maxar Technologies, Maxar Open Data Program, CC BY-NC 4.0.*

## Install

Python 3.12. Install PyTorch first, with the CUDA build for your GPU
([pytorch.org](https://pytorch.org/get-started/locally/)), then the rest:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The thesis ran on a GTX 1650 (4 GB) with 8 GB of RAM: batch 4, one data-loader process. The
defaults of the scripts keep those settings; raise `--batch` and `--workers` if you have more.

## Quick start with the Porto Alegre dataset

Download the dataset from [Zenodo](https://doi.org/10.5281/zenodo.25573424) and unzip it into
`data/`, so that the file `data/porto-alegre-rooftops-maxar/data.yaml` exists.

**Fine-tune from the public pre-trained weights** (COCO for YOLO, ImageNet for the U-Net
encoders). This is the fastest way to see the whole pipeline work:

```bash
python scripts/train.py --arch yolo --data data/porto-alegre-rooftops-maxar/data.yaml \
    --finetune --out runs/finetune/yolo
```

Note that the thesis did not evaluate this shortcut: it fine-tuned from models first trained
on aerial images (next section). Expect it to need more epochs and to reach a different score.

At the end, the best checkpoint is scored on the test split. Then run it on an image:

```bash
python scripts/predict.py --image data/porto-alegre-rooftops-maxar/images/test/jlm_040.png \
    --gsd 0.305 --weights runs/finetune/yolo/seed0/weights/best.pt
```

## Reproducing the thesis

**1. Base training on aerial images of Christchurch, New Zealand** (0.075 m per pixel). Download
the Kaggle dataset
[Aerial/Satellite Images of Rooftops with Labels](https://www.kaggle.com/datasets/slyveinweeb/aerialsatellite-images-of-rooftops-with-labels)
(Apache 2.0) and convert it to the YOLO layout with the spatial split of the thesis (1176 training
and 495 validation tiles):

```bash
python scripts/prepare_source_dataset.py --images <kaggle>/images/images --masks <kaggle>/label/label \
    --out data/christchurch-rooftops
```

Then train each architecture with three seeds: imgsz 320, batch 4, AdamW, lr 0.002, fp32, up to
100 epochs with early stopping (patience 15):

```bash
python scripts/train.py --arch yolo              --data data/christchurch-rooftops/data.yaml --seeds 0 1 2 --out runs/base/yolo
python scripts/train.py --arch unet-mobilenet_v2 --data data/christchurch-rooftops/data.yaml --seeds 0 1 2 --out runs/base/unet-mobilenet_v2
python scripts/train.py --arch unet-resnet50     --data data/christchurch-rooftops/data.yaml --seeds 0 1 2 --out runs/base/unet-resnet50
```

**2. Fine-tuning on Porto Alegre.** Seed N starts from the base weights of seed N, with
imgsz 384 and lr 0.0005:

```bash
python scripts/train.py --arch yolo --data data/porto-alegre-rooftops-maxar/data.yaml \
    --init runs/base/yolo --finetune --seeds 0 1 2 --out runs/finetune/yolo
```

Do the same for the two U-Nets. `runs/finetune/<arch>/metrics.json` gets the test scores per seed
and their mean and standard deviation.

**3. How much fine-tuning helped.** Score the base weights on the same test split:

```bash
python scripts/evaluate.py --arch yolo --weights runs/base/yolo --data data/porto-alegre-rooftops-maxar/data.yaml --split test
```

**4. Orientation, against the annotated ridges and flat roofs:**

```bash
python scripts/evaluate_orientation.py --weights runs/finetune/yolo/seed0/weights/best.pt \
    --data data/porto-alegre-rooftops-maxar/data.yaml \
    --annotations data/porto-alegre-rooftops-maxar/orientation_annotations.json --split val
```

**5. Figures and energy.**
- **Comparison figure:** `scripts/compare_figure.py` draws the side-by-side figure above.
- **Energy:** `scripts/predict.py` with a folder as `--image` sums the potential of every tile.
- **Irradiance check:** `scripts/check_irradiance.py` verifies the irradiance chain against the
  Atlas Brasileiro de Energia Solar.

With the thesis checkpoints, this code gives the values below. Small differences can appear
when retraining on other hardware or library versions.

| Test split, Porto Alegre (25 tiles, 141 roofs) | Mask mAP50 | Pixel IoU |
| :- | -: | -: |
| YOLO26n-seg, base (no fine-tuning) | 0.072 ± 0.027 | 0.263 ± 0.042 |
| YOLO26n-seg, fine-tuned | 0.680 ± 0.017 | 0.672 ± 0.016 |
| U-Net MobileNetV2, fine-tuned | 0.268 ± 0.028 | 0.687 ± 0.015 |
| U-Net ResNet50, fine-tuned | 0.285 ± 0.046 | 0.684 ± 0.022 |

Mean ± SD over 3 seeds. The orientation results are on the validation split, with the YOLO
masks:
- **Ridge axis:** mean error of 12.4° on 31 gable roofs. 87% of them are within 15°.
- **Flat-roof detection:** balanced accuracy of 0.58. This step is unreliable.
- **Energy:** on the 25 test tiles, the estimated total is 3.9% below the reference computed from
  the annotated polygons, with a per-tile correlation of 0.87.

## Using it on your own area

A model trained on one city's images rarely works on another's: on the Porto Alegre test split,
the base models stayed below a mean mAP50 of 0.11. A small local set fixes most of this: 102
training tiles were enough here. The dataset README on Zenodo describes how that set was built,
and the same steps apply to your area:

1. **Imagery** that you may use for machine learning. Check the licence first. Maxar Open Data,
   national or municipal orthophotos, and open aerial programmes are options. The Google Maps
   Platform terms forbid training or testing models on its imagery.
2. **Tiles and split.** Cut fixed-size tiles (50 m worked here), and split them into train,
   validation and test by spatial blocks, not tile by tile.
3. **Annotation.** One polygon per roof, exported in the YOLO segmentation format: Roboflow, CVAT
   and Label Studio all do this. Put the result in the layout of `data.yaml` (`images/<split>`,
   `labels/<split>`).
4. **Fine-tuning** with `scripts/train.py --finetune`, from your base weights or from the public
   pre-trained ones.
5. **Input size.** The model reads roof size in pixels. `--finetune` uses imgsz 384, which for
   50 m tiles means 0.13 m of ground per input pixel. `predict.py --imgsz auto` keeps that scale
   for images of any extent. If your tiles cover another extent, set `--imgsz` in both
   steps so that the scale matches.
6. **Flat-roof threshold.** The brightness contrast depends on the sensor. Annotate ridges and
   flat roofs on a few validation and test tiles, in the format of `orientation_annotations.json`.
   Then read `best_threshold` from `scripts/evaluate_orientation.py` on one split, and check it
   on the other with `--flat-threshold`.
7. **Site file.** Copy `configs/porto_alegre.yaml` and set the location and the 12 monthly
   values of global and diffuse horizontal irradiation. NASA POWER or PVGIS give them for any
   location. Then run `scripts/check_irradiance.py`.

## Running on a single image

`scripts/predict.py` needs only an image file and its ground sampling distance, with no API
keys and no geocoding. Put the image in `input/` (any north-up crop, e.g. exported from QGIS):

```bash
python scripts/predict.py --image input/my_area.png --gsd 0.30 --weights <best.pt> \
    --site configs/porto_alegre.yaml --point 410 388
```

- **`--point X Y` (optional):** picks the roof at that pixel, or the nearest one within 10 m,
  for example the building at the centre of a crop. That roof is reported on its own.
- **Output:** written to `output/<image name>/`:
  - an annotated PNG;
  - a JSON with every roof: type, ridge axis, faces, module area, and monthly and annual kWh;
  - the totals.
- **Edge roofs:** a roof that touches the image border is flagged, because part of it may be cut
  off. Use a larger crop around the building of interest.

## Repository layout

```
rooftops/            package
  data.py            datasets in the YOLO layout; masks for the U-Nets
  models.py          loading, inference, connected components, merging YOLO duplicates
  training.py        training and fine-tuning (YOLO and U-Nets), seeds, resuming
  evaluation.py      common protocol: COCO mask mAP and pixel metrics
  orientation.py     flat/pitched, ridge axis, faces
  energy.py          irradiance on each face and E_m
  viz.py             figures
scripts/             command-line entry points (each has --help)
configs/             site and system parameters
input/               put your own images here
```

## Limitations

- **One case study.** It was tested in a single neighbourhood, with 25 test tiles annotated by
  one person.
- **Adjoining roofs.** Rows of semi-detached houses remain the main source of segmentation
  error, for YOLO too.
- **Scale of use.** The per-tile error (median 18%) is much larger than the error of the total
  (4%). Estimates are fit for screening at block or neighbourhood scale, not for sizing a system
  on a single house.
- **Assumptions:**
  - roof tilt is an assumption, not a measurement;
  - compound roofs are split into four equal faces;
  - flat-roof detection is unreliable;
  - the image must be north-up.

## Citation

If you use this code, please cite it and the thesis, and the dataset if you use it as well:

> Ackermann, I. O. (2026). *Rooftop PV potential: rooftop instance segmentation, roof orientation
> and photovoltaic potential from aerial or satellite images* [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.25586764

> Ackermann, I. O. (2026). *Comparação entre redes neurais convolucionais para segmentação de
> telhados e estimativa do potencial fotovoltaico* [Comparison of convolutional neural networks
> for rooftop segmentation and photovoltaic potential estimation]. Final course project
> (Engineering Physics), Universidade Federal do Rio Grande do Sul, Porto Alegre.

> Ackermann, I. O. (2026). *Porto Alegre Rooftop Instance Segmentation (Maxar WorldView-3)*
> [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25573424

## Licence

- **Code:** MIT licence, see `LICENSE`.
- **Example images in `docs/`:** these are derived from Maxar imagery and are under CC BY-NC 4.0.
  The dataset on Zenodo carries the same licence.
