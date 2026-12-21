# Sky-CMWRN

Code and image datasets for the Sky-CMWRN outdoor weather recognition system.

## Repository layout

- `Sky_CMWRN/`: training, testing, inference, and desktop application code.
- `datasets/`: CSV annotations used by the loaders.
- `SPD/`: SPD images (`no_sky` and `weather`).
- `WCID/`: WCID images (`weather`).
- `NSLSD/`: NSLSD images and `datasets/nosky_tendency_labels.csv` labels.

The NSLSD annotation file contains 5,705 image records, matching the 5,705 images in `NSLSD/`.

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

The application loads the bundled model weights from the corresponding model directories.

## Reproducibility

Dataset splitting uses the random seed specified in each loader. The NSLSD loader uses
150 test images and 100 validation images per class, with the remaining annotated images
used for training.
