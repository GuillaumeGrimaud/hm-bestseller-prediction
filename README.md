# Predicting First-Season Bestsellers at H&M

**Can H&M tell, before it buys, which new articles will sell?** This project uses H&M's public Kaggle data
(31.8 million purchases, 105,542 articles, 1.37 million customers) to predict an article's purchases in its
first 180 days, and whether it becomes a bestseller, from information fixed **before launch**.
A second part predicts which customers buy again.

Individual project, *Business Analytics Using Python* (Prof. Xitong Li), HEC Paris, autumn 2026.
Full write-up: [report (PDF)](report/HM_Analytics_Report.pdf) · [slides (PDF)](report/HM_Analytics_Slides.pdf) ·
[notebook](notebooks/hm_analytics.ipynb)

## Business problem

In 2018 H&M reported USD 4.3 billion of unsold stock, "higher than planned", and linked weak sales to
"imbalances in the assortment". Clothes are ordered months before sales are known. A forecast made before the
buying decision could help decide **what** to prioritise and **how much** to order. The project tests which of
the two decisions the forecasts are precise enough to support.

## Key results (held-out test products)

| Question | Model | Result |
|---|---|---|
| How many units will a new article sell in 180 days? | Lasso on 190 pre-launch features | Test R² **0.65** on log purchases (CV 0.65), but typical error is a factor of ~3 up or down |
| Will it be a top-10% bestseller in its index group? | XGBoost (vs. logistic regression, Naive Bayes, tree, random forest) | Test AUC **0.85**; the top 10% ranked per group capture **42%** of bestsellers vs. 10% at random |
| Which customers buy again within 180 days? | K-means segments + Gaussian Naive Bayes | CV AUC **0.83** from recency, shopping days and online share |

**Business conclusion.** The scores are useful to *prioritise* articles for review before buying, not to set
order quantities. Catalogue position (index group, section, product type) carries most of the signal
(CV R² 0.62 alone); colour range adds 2.4 points; description text adds almost nothing; photos help the
regression only on articles that have one, and may not exist before launch.

<p align="center">
  <img src="figures/roc_test.png" width="45%" alt="ROC curve of XGBoost on test products">
  <img src="figures/xgboost_feature_importance.png" width="50%" alt="Top 15 XGBoost feature importances">
</p>

## Methodological choices

The main risk in this kind of project is an evaluation that looks better than real-world performance.
The design addresses it explicitly:

- **Comparable target.** Purchases in each article's first 180 days after its first recorded sale (the median
  article makes 97.6% of its first-year purchases in that window). Articles already on sale before the data
  start ("old stock") are excluded by keeping first sales from 1 January 2019, with a sensitivity check.
- **Split by product, not by article.** Colour variants of one product share a description; splitting them
  across train and test would leak near-copies. 20% of products (9,069 articles) are held out.
- **No test information in training.** Bestseller thresholds (90th percentile per index group) are computed on
  training articles only. Scaling and resampling (SMOTE, over/undersampling) sit inside scikit-learn /
  imbalanced-learn pipelines, so they are fitted on the training folds only.
- **Test set used once.** All model and hyperparameter choices use 5-fold cross-validation grouped by product;
  each chosen model is scored once on the test products. CV and test results agree (R² 0.6484 vs. 0.6485).
- **Overfitting made visible.** Product-name dummies reach an in-sample R² of 0.98 but −0.04 in CV, so they are
  dropped. A decision tree's CV AUC peaks at depth 8 while training AUC keeps rising.
- **Metrics for an imbalanced target.** AUC for model comparison (a "no bestseller" rule is already 90%
  accurate), then precision, recall and F1 at a threshold chosen on out-of-fold predictions.
- **Stated limits.** No stock levels (low sales may mean sold out), no costs or margins, a random product split
  rather than a later season, and COVID store closures in April 2020.

## Methods covered

Linear regression (OLS, log transformations, stepwise selection, Lasso, Ridge, AIC/BIC) · classification
(logistic regression, multinomial and Gaussian Naive Bayes, decision tree, random forest, XGBoost) · class
imbalance (SMOTE, resampling, Youden and F1 thresholds) · grid and random search · K-means (elbow,
silhouette) · LDA topic modelling on product descriptions (NLTK, gensim) · PCA on product photos
(eigenimages) and photo clusters.

## Repository structure

```
├── notebooks/hm_analytics.ipynb   # full analysis, with outputs (200 cells)
├── scripts/
│   ├── optimize.py                # CSV -> Parquet, run once (31.8m transactions)
│   └── prepare_photos.py          # product photos -> 32 x 48 grey-scale pixel table, run once
├── report/                        # final report and presentation (PDF)
├── figures/                       # figures used in this README
├── data/README.md                 # how to download and prepare the data (not included)
└── requirements.txt               # exact package versions (Python 3.13)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download and prepare the data: see data/README.md
cd notebooks && jupyter notebook hm_analytics.ipynb
```

The notebook also runs in Google Colab (it mounts Google Drive; see `data/README.md`).
Random seeds are fixed. A full run takes a long time because of the hyperparameter searches.

**Notes on this public version.** Outputs are from the original run; figures embedded in the notebook were
recompressed to keep the file small. One figure showing original H&M product photos in colour was removed,
because the photos belong to the Kaggle data.

## Data and license

Data: García Ling, C., ElizabethHMGroup, FridaRim, inversion, Ferrando, J., Maggie, neuraloverflow, & xlsrln
(2022). *H&M Personalized Fashion Recommendations*. Kaggle. Used under the competition rules for
non-commercial, academic purposes only, and not redistributed here.

Code: MIT License (see [LICENSE](LICENSE)).

Tools: Python, Jupyter, Google Colab, Visual Studio Code, Claude Code.
