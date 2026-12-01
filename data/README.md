# Data

The data are **not included** in this repository. They come from the Kaggle competition
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
(García Ling et al., 2022). Under the competition rules they may be used for non-commercial purposes only,
including academic research and education, so they are not redistributed here.

## 1. Download

Accept the competition rules on Kaggle, then download the full archive (about 30 GB, most of it photos):

```bash
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -p data/
mv data/h-and-m-personalized-fashion-recommendations.zip data/hm_fashion_recommendations.zip
```

Extract the three CSV files into `data/hm_metadata/`:

```bash
unzip data/hm_fashion_recommendations.zip articles.csv customers.csv transactions_train.csv -d data/hm_metadata/
```

## 2. Prepare (run once)

```bash
python scripts/optimize.py        # CSV -> Parquet (31.8 million transactions), a few minutes
python scripts/prepare_photos.py  # photos -> 32 x 48 grey-scale pixels in one Parquet file; reads the zip directly
```

The notebook's last photo figure reads small colour copies from `photos_colour.zip`. Create it once:

```bash
cd data && zip -rq photos_colour.zip photos_colour && cd ..
```

## Expected layout

```
data/
├── hm_fashion_recommendations.zip   # Kaggle archive (photos are read from it)
├── hm_metadata/                     # the three CSV files
├── hm_parquet/                      # articles, customers, transactions, photos (.parquet)
├── photos_colour/                   # small colour copies, only for looking at photos
└── photos_colour.zip
```

The notebook writes its figures and tables to `data/figures/` and `data/tables/`.

## Google Colab

In Colab the notebook mounts Google Drive and expects the same files, plus `requirements.txt`,
in `MyDrive/hm_fashion_recommendations/`.
