# Sky-CMWRN

Code and CSV annotations for the Sky-CMWRN outdoor weather recognition system.

The SPD, WCID, and NSLSD image files are distributed through the unified
[Zenodo release](https://doi.org/10.5281/zenodo.25493922). This repository keeps
the source code and the CSV annotations used by the data loaders.

## Repository layout

- `Sky_CMWRN/`: training, testing, inference, and desktop application code.
- `datasets/`: CSV annotations used by the loaders.
- `datasets/sky_labels.csv`: SPD sky-visibility labels.
- `datasets/weather_dataset.csv`: WCID weather and scene labels.
- `datasets/nosky_tendency_labels.csv`: NSLSD scene-lighting labels for 5,705 images.

The image files for all three datasets are included in the Zenodo release rather
than in the GitHub repository. The release archive contains the SPD `no_sky`
images, the shared `weather` images used by SPD and WCID, and the NSLSD images.

## Environment

Python 3.9 or newer is recommended. Install the main dependencies with:

```bash
pip install torch torchvision pandas pillow numpy scikit-learn tqdm matplotlib opencv-python PySide6 xlsxwriter
```

The loaders resolve paths relative to this repository. For a different data location, set
`SKY_CMWRN_DATA_ROOT` to a directory containing `no_sky`, `weather`, or `noskyto`.

## Run the desktop system

```bash
python -m Sky_CMWRN.run_weather_studio
```

The application loads model weights from the corresponding local model
directories. The image data and model weights are managed separately from this
source-code repository.

## Reproducibility

Dataset splitting uses the random seed specified in each loader. The NSLSD loader uses
150 test images and 100 validation images per class, with the remaining annotated images
used for training.
