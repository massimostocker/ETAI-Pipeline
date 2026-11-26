# Massimo Stocker -- ETAI project (COMPAS two-year recidivism)

## Overview

This is my pipeline for the ETAI course. We predict whether someone gets rearrested within two years (`two_year_recid`) using ProPublica's COMPAS data, the same data behind the 2016 investigation into the risk score US courts used for bail and sentencing. I started from Sofia's repo (https://github.com/sofiacper/ETAI-Pipeline) and every week I copy in what she changes in class and then play around with it myself.

The goal here is less the prediction itself than whether the model is equally fair to everyone. For that reason `race` is never a feature: it is used only at the end to check false positive rates and compare them with COMPAS's own score. The full data dictionary is in `data/README.md`.

Summary after week 7: the honest accuracy of nearly every model tried sits around 0.67-0.68, regardless of model complexity or amount of tuning. The sections below argue that the limit is the data, not the models.

## Project structure

```
.
├── main.py                  # entry point: trains, evaluates and saves the model
├── predict.py               # entry point: predicts a new CSV with the saved model (week 10; it also scores anomalies if the model has that step, week 11)
├── config.yaml              # every setting lives here
├── requirements.txt
├── src/
│   ├── data.py              # loading
│   ├── preprocessing.py     # cleaning, imputation/encoding/scaling recipe, anomaly score, locked test set split (weeks 3-4, 10-11)
│   ├── model.py             # all the models, the feature selector + build_pipeline() = preprocessing + anomaly score + selection + model in one estimator (weeks 5-8, 11)
│   ├── evaluate.py          # cross-validation, metrics, out-of-fold reports, fairness check, paired test (weeks 4-7)
│   ├── tuning.py            # Optuna tuning + nested cross-validation (week 5)
│   └── results.py           # saves the report of each run + the scoreboard row (week 7)
├── results/                 # made automatically: one report per run + runs.csv (not in git)
├── models/                  # made automatically: model.joblib, the final fitted pipeline (not in git)
└── data/
    ├── compas_two_year_recidivism.csv
    ├── compas_new_people.csv   # 20 people without the target, to try predict.py
    └── README.md
```

## Pipeline progress (week by week)

This is the log of what changed each week and what I did on top of it. The "what I did myself" parts are my own experiments, the rest is what Sofia showed in class.

### Week 2 -- baseline

Starting point: one train/test split, `dropna()` for missing values, one-hot encoding, logistic regression, and a first fairness check (false positive rate by race, ours vs COMPAS). The weak spots are on purpose: it throws away rows, it judges the model on one single split, and it has no idea what is going on with the data.

### Week 3 -- EDA and preprocessing

Before touching the model we diagnosed the data (`01_eda_introduction`). What came out of it:

- `priors_count` and `prior_offenses` were read as text because of placeholder tokens like `-`. Same story with `?` and `n/a` in `race` and `sex`. Those are missing values in disguise, so they become `NaN`.
- Impossible values (age -3, decile score 23, negative juvenile counts, 250 priors) also become `NaN`. "Impossible but not missing" is still missing.
- Missingness is tested instead of guessed: chi-square plus Cramér's V of each "was it missing" flag against the other categorical columns. `age`, `juv_fel_count`, `race`, `sex` come out MCAR (nothing explains who is missing). `priors_count` and `c_charge_degree` are tied to `age_cat`, so I treat them as MNAR.
- Duplicates: 72 exact duplicate rows, all with a repeated `id`. I check both ways (whole row and `id`) because one check alone can miss a typo'd duplicate.
- Redundant columns: `prior_offenses` and `age_in_months` are exact copies (r = 1.00) of `priors_count` and `age`. `juvenile_total` is the sum of the three `juv_*` columns, which only VIF catches. All three dropped.
- Preprocessing got built as a recipe (`src/preprocessing.py`): clean, impute depending on the mechanism, encode, scale. For the two MNAR columns I impute **and** keep a `_was_missing` flag so the model can still see the pattern.
- The encoder/scaler pair was picked with a grid over 15 repeated splits and checked against the runner-up with a paired comparison. Sofia flagged herself that this grid isn't leak-safe, we only did it that way for this week, and from week 4 it's decided inside the pipeline.

The details of every decision are in the "Preprocessing decisions" table below.

### Week 4 -- cross-validation and the locked test set

This week changed the most. The one-line rule behind it: *from the split onward, held-out rows imitate the future, so anything that learns from data may only look at training rows.*

- **Locked test set**: 20% of the data (stratified, seed 42) is set aside by `split_dev_test()` and never scored by the pipeline, not for fitting, not for tuning, not for choosing. Everything else is the development set. I don't touch `test_set` in the config anymore, a new seed would silently give me a different, already-peeked test set.
- **Stratified 5-fold CV of the whole pipeline** on the development set. Whole pipeline means imputer, encoder, scaler and model are all re-fitted inside every fold, otherwise the validation fold has already influenced the preprocessing and the score is quietly too good. I report each fold, mean ± std and the train-validation gap (a big gap = memorising).
- Out-of-fold predictions: every row is predicted by the model that did not train on it, and the classification report and fairness check use those.
- Target encoding is now sklearn's `TargetEncoder` (it cross-fits, so a row's own label never leaks into its own encoding). Robust scaling because the count columns have a few extreme values.
- Two fixes in cleaning: real `NaN`s in categorical columns were being turned into the text `"nan"` (a fake category, so 229 `c_charge_degree` gaps were never imputed or flagged), fixed by adding `"nan"` to `placeholder_tokens`. And `clean_dataset()` no longer drops rows, duplicates are removed by a separate `drop_duplicate_rows()` on training data only, because on new data every row needs a prediction.
- Added `dummy` (always predicts the majority class) as the floor to beat, and `random_forest`.

### Week 5 -- hyperparameter tuning

- New `src/tuning.py`: **Optuna** with a seeded TPE sampler. Each trial is a 5-fold CV of the whole pipeline on the development set, same folds for every trial.
- **Nested CV** for the honest number: the whole tuning is repeated inside each outer fold and scored on the outer fold it never saw. The best trial's score is shown next to it as an "optimism check", because the best of many noisy scores is always a bit lucky (winner's curse).
- The final model is the tuned pipeline refit on all development rows.
- `build_pipeline()` in `model.py` (preprocessing + model in one place), `tuning` section in the config, `optuna` in `requirements.txt`.

How to read the three tables of a tuned run: table 1 is one tree with fixed settings (CV), table 2 is the nested CV (the honest score of "tune, then refit"), table 3 / the tuning report is the Optuna search on the whole development set that picks the settings I actually keep. If table 3's best trial is much better than the nested score, the tuned parameters were partly lucky. If they're close, the settings are fine.

### Week 6 -- ensembles

- `random_forest` (many trees on bootstrap samples with random features per split, averaged), `oblique_random_forest` (each tree splits on random linear combinations of features, built with `SparseRandomProjection` inside `BaggingClassifier`) and `adaboost` (shallow trees one after another, each focusing on what the last ones got wrong).
- Search spaces for all three. I don't tune `n_estimators` for the forests, more trees never overfit, they only cost time. AdaBoost is the opposite, its number of rounds does overfit, so there it gets tuned together with the learning rate and the depth of the base trees.
- `corrected_paired_test()` in `evaluate.py` (Nadeau & Bengio). Plain t-tests on CV folds are too optimistic because the folds share most of their training rows, this one corrects for that.
- Sofia showed that a fully grown forest is *not* the best forest on this data. The trees all memorise the same noisy people, so averaging doesn't remove it. Limiting `min_samples_leaf` fixes most of it.

### Week 7 -- gradient boosting and evaluating with probabilities

- Three new models in `_MODELS`: `gradient_boosting` (each new shallow regression tree fits the residual of the log-loss left by the previous ones), `hist_gradient_boosting` (same idea on binned features, much faster and handles missing values itself) and `naive_bayes` (a quick baseline). Search spaces for all three.
- The evaluation now keeps out-of-fold **probabilities**, not just yes/no labels, and reports eight metrics: accuracy, balanced accuracy, precision, recall, F1, F-beta (beta 2), ROC-AUC and average precision. One of them is the **selection metric** (`cv.selection_metric`) that Optuna maximises and runs are ranked by. I picked ROC-AUC, see below.
- `build_scorers()` in `evaluate.py`, and the classification report now has a confusion matrix.
- **Scoreboard**: every `python main.py` adds a row to `results/runs.csv` with the model, its settings, the score on each fold, the no-model floor and the untuned score of the same model. That way I can compare any two runs with `corrected_paired_test()`.
- The printed output is shorter now, the full tables go to the file in `results/`.
- No new packages this week.

### Week 8 -- XGBoost and feature selection

- **XGBoost** added as a model (`xgboost` in `_MODELS`, needs `pip install xgboost`, and on a Mac `brew install libomp` if the import fails). It is the same boosting idea as last week, but it has extra brakes that act while each tree is being built: `gamma` (a split has to improve the loss by at least this much), `min_child_weight`, `reg_lambda` (L2) and `reg_alpha` (L1). Its defaults are aggressive (depth 6, learning rate 0.3), so I don't run it untuned. Search space for all of them is in `config.yaml`.
- **Feature selection**, as a learned step in the pipeline. `VoteSelector` in `model.py` lets three models vote: a random forest and gradient boosting vote for features with above-average importance, an L1 logistic regression votes for features it doesn't shrink to zero. A feature stays if it gets at least `min_votes` of the three votes. Because it looks at the labels, it sits **inside** the pipeline between `prep` and `model`, so it is re-fitted on the training rows of every fold. If I selected on all the data first, I would leak, same trap as with every other learned step. It is switched on in the new `feature_selection` section of the config.
- `min_votes` is a hyperparameter like any other. With tuning on it is added to the model's search space (`select__min_votes`), so nested CV gives the honest score for "tune the model *and* how much to select".
- **Cache**: the selector fits three models every time, so tuning would refit it in every trial. `main.py` makes a temporary folder (`tempfile.mkdtemp`) and gives it to the pipeline as `memory`, so a step that was already fitted on the same rows with the same settings is reused. It changes the cost, not the result. The folder is deleted at the end of the run.
- `main.py` prints which features the final model kept, the scoreboard has a `feature_selection` column, and the header of the file in `results/` shows the selection setting.
- `xgboost` added to `requirements.txt`. The evaluation itself is unchanged: same folds, same metrics, ROC-AUC as the selection metric.

**Experiment: does feature selection pay off?** I ran XGBoost tuned twice (15 trials, nested 5-fold CV, same folds), once with `feature_selection.enabled: true` and once with `false`.

| | Selection on | Selection off |
|---|---|---|
| Features the final model uses | 2 of 10: `age`, `priors_count` | all 10 |
| Untuned ROC-AUC | 0.721 ± 0.013 | 0.724 ± 0.017 |
| Tuned, nested CV ROC-AUC | 0.725 ± 0.013 | 0.728 ± 0.013 |
| Chosen `select__min_votes` | 1 | n/a |

`corrected_paired_test()` on the five fold scores (selection off minus selection on): mean difference +0.003, ahead in 5 of 5 folds, t = 1.94, p = 0.124.

So the smaller model is about as good. Using all ten features was ahead in every fold, but only by 0.0003 to 0.005, and with 5 folds the corrected test can't tell that apart from noise (p = 0.12). The selector kept only `age` and `priors_count`: no other feature got a single vote, which is why `min_votes` 1 and 2 give the same two features here and the choice of `min_votes` hardly matters. I read that as one more sign that the limit is the information in the data: almost everything the models can use sits in those two columns. If I had to explain the model to someone, or wanted it faster, I'd keep selection on, since it costs at most about 0.003 ROC-AUC. If I only cared about the highest score, I'd leave it off, because it was never behind, even though I can't prove the gain is real.

### Week 10 -- missing values and a pipeline that can predict

- The numeric imputer is now a setting (`preprocessing.imputation.numeric_strategy`): `median`, `mean`, `knn` (`KNNImputer`), `iterative` (MICE, one completed dataset) or `random_forest` (the missForest idea: `IterativeImputer` with a random forest per column). The numeric columns are scaled *before* they are imputed (KNN needs one scale). None of the imputers looks at the target, and they are all fitted on the training rows of each fold, so they also run on new data. The scoreboard and the report record the imputer.
- `main.py` saves the final fitted pipeline to `models/model.joblib` (`output.model_path`, overwritten each run, not in git).
- New `predict.py`: cleans a new CSV with the same rules as the training data (no rows dropped) and writes one row per input row. `data/compas_new_people.csv` has 20 made-up people to try it, with the nasty cases on purpose (a `?`, missing ages, an unseen category `X`, a duplicated person).
- `joblib` added to `requirements.txt`. I merged the new settings into my own `config.yaml` by hand instead of overwriting it, so my comments, `n_trials: 15`, `feature_selection` off and my logistic regression search space stay.

**Experiment: which imputer?** XGBoost with the default hyperparameters (`tuning.enabled: false`, feature selection off, the same folds), one run per imputer, each compared with `median` using `corrected_paired_test()` (`test_train_ratio` 1/4):

| Imputer | ROC-AUC (mean ± std) | Difference vs median | Folds won | p-value | Run time |
|---|---|---|---|---|---|
| median | 0.7240 ± 0.0174 | -- | -- | -- | 3 s |
| knn | 0.7250 ± 0.0150 | +0.0010 | 3 of 5 | 0.658 | 5 s |
| iterative | 0.7237 ± 0.0179 | -0.0002 | 2 of 5 | 0.933 | 3 s |
| random_forest | 0.7230 ± 0.0160 | -0.0010 | 1 of 5 | 0.385 | 38 s |

(Run time is the whole `main.py` run with tuning off, not just the imputer.)

I compared five ways of filling in missing numbers: median, mean, KNN, iterative and random forest. Median got a ROC-AUC of 0.7240. KNN was +0.0010 better (p = 0.658), iterative was −0.0002, and random forest was −0.0010 while taking about 38 seconds per run. None of these differences is significant, so I kept the **median**. It is the simplest and fastest, and the smarter imputers had nothing to gain: they only look at the other numeric columns, and in COMPAS those columns say little about each other. So guessing a missing value from them is not much better than using the middle value.

**Predicting new data:**
```bash
python main.py
python predict.py data/compas_new_people.csv predictions.csv
```
`main.py` has to run first so `models/model.joblib` exists. The output has one row per input row with `id`, `probability` (of reoffending within two years) and `prediction` (1 if the probability is at least 0.5). With the 20 test people it writes 20 rows: the `?` in `priors_count`, the missing ages and the unseen category `X` just get imputed or encoded, and the duplicated person (900015 and 900016) is kept twice, with the same probability. `predictions.csv` is not in git.

### Week 11 -- outliers and an anomaly score

- An *invalid* value (age -3) already becomes a gap in week 3. An *anomaly* is different: a person whose combination of values is unusual, even if every value is valid. They are real people, so I don't delete them (a deployed model can't delete a person either). Instead the pipeline can add one more column, `anomaly_score` (higher = more unusual).
- New `AnomalyScore` class in `src/preprocessing.py`: an Isolation Forest or a Local Outlier Factor (`novelty=True`, so it can also score new people), fitted on the training rows of each fold. `build_pipeline()` puts it right after `prep` when `anomaly.method` in the config is `isolation_forest` or `lof` (`none` is the default). The scoreboard and the report record the method. `predict.py` didn't change: the saved pipeline already contains the fitted detector.
- I merged the new `anomaly` section into my own `config.yaml` (method `none`) and added `models/` and `predictions.csv` to `.gitignore`.

**My guess, written before running anything:**

> I think the anomaly score will improve the model, because it gives the model one more dimension that is correlated with behaviour. It's like a social-profiling value: how much someone differs from most people, which mostly means they have problems with the law. With the same idea I'd say yes to the second question too: the more someone is an outlier, the more likely they are to reoffend.

**Check 1: are the most unusual people more likely to reoffend?** I fitted the preprocessor on the 5771 development rows (as in `12_outliers.ipynb`), scored them with both detectors (LOF with `n_neighbors` 20) and compared the top 5% most unusual people with everybody else. The reoffending rate of all development rows is 45.1%.

| Detector | Top 5% (people) | Reoffend rate, top 5% | Reoffend rate, the rest | Correlation of score and outcome |
|---|---|---|---|---|
| Isolation Forest | 290 | 58.3% | 44.4% | +0.077 |
| LOF (k = 20) | 289 | 51.6% | 44.7% | +0.019 |

**Check 2: does the score improve the model?** XGBoost with the default hyperparameters (tuning off, feature selection off, imputer median, same folds), each run compared with `none` using `corrected_paired_test()` (`test_train_ratio` 1/4):

| `anomaly.method` | ROC-AUC (mean ± std) | Difference vs none | Folds won | p-value |
|---|---|---|---|---|
| none | 0.7240 ± 0.0174 | -- | -- | -- |
| isolation_forest | 0.7204 ± 0.0153 | -0.0036 | 1 of 5 | 0.294 |
| lof | 0.7193 ± 0.0168 | -0.0046 | 0 of 5 | 0.078 |

I checked that `python predict.py data/compas_new_people.csv predictions.csv` still writes 20 rows, also with the model saved by the LOF run. I put `anomaly.method` back to `none` and tuning back on, and re-ran `main.py` so the saved model is the final one.

My guess was that the anomaly score would improve the model, because it adds a new dimension, a kind of "social profiling" value of how different someone is from most people. I also guessed that the more someone is an outlier, the more likely they are to reoffend. **The second part was right, the first was wrong.** The 5% most unusual people do reoffend more: 58.3% vs 44.4% for everyone else with Isolation Forest, and 51.6% vs 44.7% with LOF. But adding the score did not improve the model. ROC-AUC went down slightly with both methods (Isolation Forest −0.0036, p = 0.294; LOF −0.0046, p = 0.078), and neither change is significant, so I kept `anomaly.method: none`.

The anomaly score is calculated from the same columns the model already uses: priors, juvenile counts and age. The unusual people reoffend more *because* they have many priors or juvenile records, and XGBoost already learns that directly from those columns. So the score is a summary of information the model already has. It adds nothing new, only a little noise. A feature can be related to the target and still be useless to the model, if the model can already see what it is made of.

## What I tried myself (weeks 5-6)

These are experiments on top of the class material. The first rows are nested CV on the development set with accuracy as the metric (this was before the ROC-AUC switch). The rows from "Week 3" on were run after the switch, so they report ROC-AUC (tuned, 15 trials, unless it says untuned). The locked test set was never used.

| What I changed | What happened |
|---|---|
| Baseline decision tree, tuned | nested accuracy 0.675 ± 0.020 |
| Random forest, tuned | 0.682 ± 0.017 |
| Logistic regression (I added a `C` search space) | 0.671 ± 0.015 |
| Different metric for tuning (balanced accuracy, F1, ROC-AUC) | the recall vs false-positive trade-off moved, the accuracy barely did. F1 picked a very shallow tree. |
| `class_weight: balanced` | recall went up to about 0.62, but so did the false positive rate for every group (roughly 0.24 up to 0.38 for the larger groups; the very small groups, n=6 and n=21, were lower and too small to trust). So it's a choice about which mistake you prefer, not a free improvement. |
| Removing `sex` / `age_cat` | no visible effect |
| Other encoders (onehot, ordinal, count) | no visible effect |
| More trials (60) and more inner folds (10) | plateaus at about 0.68 |
| Week 3: mean instead of median imputation (tree) | ROC-AUC 0.713 vs 0.710, nothing really |
| Week 3: removing the `_was_missing` flags | tree 0.711, logistic regression 0.718 (same as with them). The flags don't seem to help here |
| Week 4: standard scaler instead of robust (logistic regression) | identical, 0.718 |
| Week 4: 10 outer folds instead of 5 (logistic regression) | same mean, 0.718, but the std went up from 0.014 to 0.020 |
| Week 4: one-hot encoder instead of target (tree) | 0.718 vs 0.710. Slightly better, but inside the std so I kept target encoding |
| Week 5: 5 trials vs 40 trials (tree) | 0.712 vs 0.715, 15 gave 0.710. Trial count doesn't matter much for the tree |
| Week 6: `min_samples_leaf` in the random forest, untuned | 1: 0.684, 20: 0.727, 60: 0.726. The leaf size matters, more than anything else I changed |
| Week 6: AdaBoost with depth-3 base trees instead of stumps, untuned | 0.719 vs 0.723 for stumps, not better |
| Week 7: gradient boosting `subsample` 0.7, and `learning_rate` 0.05 with 300 trees, untuned | 0.728 and 0.726 vs 0.727 for the defaults |
| Week 7: `class_weight: balanced` in HistGradientBoosting, untuned | 0.717, same as without. Makes sense, it changes the threshold more than the ranking |

**Conclusion:** five very different models all end up at about 0.68, and more tuning doesn't move it. The limit is therefore most likely the information in the 10 features, not the model or the tuning. This matches the week 6 notebook.

## Preprocessing decisions

*(From the week 3 EDA notebook, `01_eda_introduction`. Walkthrough of the recipe: `02_preprocessing`.)*

| Column(s) | Issue found | Mechanism | What was done |
|---|---|---|---|
| `age` | 2.0% missing | MCAR | median impute, no indicator |
| `juv_fel_count` | 3.0% missing | MCAR | median impute, no indicator |
| `priors_count` | ~7% missing (incl. placeholder tokens) | MNAR, tied to `age_cat` | median impute + `priors_count_was_missing` flag |
| `c_charge_degree` | 3.2% missing | MNAR, tied to `age_cat` | mode impute + `c_charge_degree_was_missing` flag |
| `race` | ~1% missing (placeholder tokens) | MCAR | mode impute, no indicator (it is not a model feature anyway) |
| `sex` | ~1.5% missing (incl. placeholder tokens) | MCAR | mode impute, no indicator |
| `age`, `decile_score`, `juv_fel_count`, `priors_count` | invalid values (out of range or negative) | domain rule | converted to `NaN` before imputation |
| `sex`, `race`, `c_charge_degree`, `score_text` | inconsistent spelling (casing, abbreviations) | data entry | one spelling per category |
| whole rows | 72 exact duplicates, all with a repeated `id` | data entry | dropped (training data only, before the split) |
| `prior_offenses`, `age_in_months`, `juvenile_total` | redundant (r = 1.00, or an exact sum that only VIF catches) | multicollinearity | dropped |
| `id`, `decile_score`, `score_text`, `race` | not model inputs | | kept aside: COMPAS's own score only for comparison, `race` only for the fairness check |

**Encoder and scaler:** target encoding (one compact column per feature, and sklearn's version cross-fits so it doesn't leak) and robust scaling (median/IQR, so the few extreme counts don't set the scale). Trees don't need scaling at all, but I keep one recipe for every model. The other options (`onehot`, `ordinal`, `count`, `none`, `standard`, `minmax`) are a one-line change in the config.

One thing I still did not do: my own engineered features (for example priors per year of adulthood) from the challenges. I tried KNN imputation in week 10 (no gain, see above). Engineered features are the first thing I'd try next, because if the limit is the information in the features, that's where a gain could come from.

## Model evaluation

**Locked test set + stratified 5-fold CV.** The test set (20%) is never scored in the pipeline. Everything is decided on the development set, with CV of the whole pipeline. I report mean ± std over the folds, not a single split, because one 75/25 split can easily move by several accuracy points, which is more than most of the improvements I'm trying to measure.

**Selection metric: ROC-AUC.** All eight metrics are reported, but tuning maximises one. I chose ROC-AUC before comparing models because COMPAS is a risk score that is used to *rank* people, and ROC-AUC scores the ranking without deciding on a threshold. Picking the threshold is a separate decision. The other metrics depend on the 0.5 cut-off. If the question were "never miss a reoffender" I'd use a recall-heavy F-beta instead, and the "best" model would be a different one (Sofia showed that F-beta 2 picks a shallow tree that flags a lot more people but ranks worse). Another reason: ROC-AUC uses the whole ranking, so it separates models more clearly than accuracy, where the fold-to-fold noise is bigger.

**Comparing two models.** I only call a winner when the corrected paired test on the same folds says so. With 5 folds, a gap of around one point is usually just noise.

```python
import pandas as pd
from src.evaluate import corrected_paired_test

runs = pd.read_csv("results/runs.csv")
folds = [c for c in runs.columns if c.startswith("fold_")]
corrected_paired_test(runs.loc[0, folds], runs.loc[1, folds], test_train_ratio=1 / 4)   # 5 folds: 1 / (5 - 1)
```

**The scoreboard.** `results/runs.csv` has one row per run. Two runs are only comparable if they used the same data, cleaning and folds, so if I change any of those I delete the file and start again.

| Model | Untuned (ROC-AUC) | Tuned, nested CV (ROC-AUC) | No-model floor |
|---|---|---|---|
| Dummy | 0.500 | n/a | 0.500 |
| Logistic regression | 0.718 | 0.718 ± 0.014 | 0.500 |
| Naive Bayes | 0.685 | 0.705 ± 0.011 | 0.500 |
| Decision tree | 0.612 | 0.710 ± 0.010 | 0.500 |
| Random forest | 0.684 | 0.727 ± 0.016 | 0.500 |
| Oblique random forest | 0.686 | 0.727 ± 0.015 | 0.500 |
| AdaBoost | 0.723 | 0.727 ± 0.015 | 0.500 |
| Gradient boosting | 0.727 | 0.728 ± 0.015 | 0.500 |
| HistGradientBoosting | 0.717 | 0.727 ± 0.016 | 0.500 |
| XGBoost, no selection | 0.724 | 0.728 ± 0.013 | 0.500 |
| XGBoost, selection on (2 features) | 0.721 | 0.725 ± 0.013 | 0.500 |

(All numbers come from one run per model with 15 Optuna trials, nested 5-fold CV, in `results/runs.csv`. The tuned column is the nested CV score, mean ± std over the 5 outer folds.)

## Hyperparameter tuning

With `tuning.enabled: true`, `python main.py` does two things:

1. **Nested CV**: for each of the 5 outer folds, a full Optuna study on the outer-training rows only (each trial is a 5-fold CV of the whole pipeline), refit the best candidate and score it on the outer fold. That's the honest estimate.
2. **Tuning on the whole development set**: the same study once on every development row. Those hyperparameters are what the final model uses.

The best trial's score is printed too but it's optimistic (maximum of noisy scores), so I report the nested one. The search spaces live in `config.yaml` under `tuning.search_spaces`, one per model, with names like `model__max_depth`. Cost is `(cv.n_splits + 1) x n_trials x tuning.n_splits` fits. For the ensembles that's minutes, so I use `n_trials: 5` while testing and 15 for the real runs.

I added a `logistic_regression` search space (just `C`, log scale 0.001 to 100) which isn't in Sofia's repo. I also wrote a cheat sheet in `config.yaml` with sensible ranges for each model's parameters so I don't have to look them up every time.

## Models

Set `model.type` in `config.yaml`. Each one has an example of its params in the comments and its own search space.

| `model.type` | What it is | What the tuner chooses |
|---|---|---|
| `dummy` | always predicts the majority class | nothing (it's the floor) |
| `logistic_regression` | linear model | `C` (my addition) |
| `naive_bayes` | Gaussian Naive Bayes, fast baseline | `var_smoothing` |
| `decision_tree` | one tree | `max_depth`, `min_samples_leaf`, `criterion` |
| `random_forest` | many trees, bootstrap + random features, averaged | `max_depth`, `min_samples_leaf`, `max_features` |
| `oblique_random_forest` | same, but splits on random combinations of features | tree depth and leaf size, `n_components` |
| `adaboost` | shallow trees in sequence, re-weighting the rows it got wrong | base-tree depth, `n_estimators`, `learning_rate` |
| `gradient_boosting` | trees in sequence, each fitted to the gradient of the loss | `n_estimators`, `learning_rate`, `max_depth`, `min_samples_leaf`, `subsample` |
| `hist_gradient_boosting` | same on binned features, faster, handles missing values | `max_iter`, `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` |
| `xgboost` | boosting with extra brakes inside every split (`gamma`, `min_child_weight`, L1/L2) | `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda`, `reg_alpha`, `gamma` |

Forests are about independent trees averaged (they fix variance, more trees never hurt). Boosting is about trees built one after another (it fixes bias, but more rounds *can* overfit, so rounds, learning rate and depth are tuned together).

## Best model

The nested CV ROC-AUC of the tuned models falls into three groups. Random forest, oblique random forest, AdaBoost, gradient boosting and HistGradientBoosting all land at 0.727-0.728, within 0.001 of each other, far below the fold-to-fold std of about 0.015. `corrected_paired_test()` cannot separate them (gradient boosting vs random forest: p = 0.62, vs HistGradientBoosting: p = 0.46). Logistic regression (0.718), the tree (0.710) and Naive Bayes (0.705) sit one to two points lower. The test does separate logistic regression from gradient boosting (gap 0.010, p = 0.005), so with only 5 folds I read that as a small but real difference. Against the tree the gap is larger (0.018) but borderline (p = 0.056).

So the models are not all tied: the five ensembles are, and the simpler ones are slightly worse. Among the five I would pick the simplest, since I can't claim any of them is better. I'd take the random forest, which has the fewest interacting settings to tune. The number to report for it is its nested CV score, 0.727 ± 0.016, never the best-trial score and never anything from the test set. The practical gain over logistic regression is about one point of ROC-AUC. If readability mattered more than that point, logistic regression would be a defensible choice, and I'd say so openly.

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run.

**When `requirements.txt` changes** (a week adds a package, e.g. week 5 added `optuna`), reinstall once, with the venv active: `pip install -r requirements.txt`. Otherwise `python main.py` fails with `ModuleNotFoundError`. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Environment Troubleshooting

Two Windows issues come up often enough to note here -- if you hit either, this saves you re-diagnosing it from scratch.

**PowerShell blocks the venv activation script, every new terminal.** The `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` line above only fixes it for that one terminal window -- close it and it's back. For a fix that actually sticks across sessions, run this **once**, instead:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
If it still doesn't stick (common on locked-down school/lab machines with a Group Policy that resets it on every logon), skip PowerShell entirely: use **Git Bash** (`source venv/Scripts/activate`) or **cmd.exe** (`venv\Scripts\activate.bat`) instead -- neither is affected by PowerShell's execution policy.

**Windows blocks the terminal/Python from reading or writing files in Documents (or Desktop/Pictures).** Shows up as an "Access is denied" error, or a silent failure to create/update a file, only when the project sits inside one of those folders. Two independent settings can cause this -- check both:
- **Windows Security -> Virus & threat protection -> Manage ransomware protection** -- turn off **Controlled folder access**, or add your terminal/Python/editor to its allowed-apps list.
- **Settings -> Privacy & security -> File system** -- make sure the terminal/Python has access.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, cleans the data (week 3), locks the final test set away, cross-validates preprocessing + model on the development set (week 4), tunes the hyperparameters if `tuning.enabled` is on (week 5, minutes instead of seconds for the ensembles of week 6), and prints, in order:
- the model, the selection metric and the CV design, plus the size of the development set and of the locked test set (which is **not** used)
- **default hyperparameters**: CV score on the selection metric, the train-validation gap and the no-model floor
- with tuning on, **tuning**: the nested CV score (the honest one) and the chosen hyperparameters
- **all metrics**: mean ± std of every metric
- **scoreboard**: this run next to the earlier runs on the same data and metric, best first
- the final model (refit on all development rows), where the full report was saved and where the model was saved for `predict.py`

The imputer (week 10) and the anomaly score (week 11) are `config.yaml` settings: `preprocessing.imputation.numeric_strategy` and `anomaly.method`. To compare two settings, switch `tuning.enabled` off so each run takes seconds, run `python main.py` once per setting, and compare the fold scores of the two runs in `results/runs.csv` with `corrected_paired_test()`.

The per-fold tables, the tuning report, the confusion matrix, the classification report and the false-positive-rate-by-race comparison with COMPAS's own score go to the results file.

All of this is also saved to a timestamped file in `results/` (e.g. `results/run_20261023_213517.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

To predict new people with the model that was just saved (week 10):
```bash
python predict.py data/compas_new_people.csv predictions.csv
```

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Push to GitHub via Terminal

Standard workflow, from the project's root folder, with the venv active:
```bash
git add .
git commit -m "short description of what changed"
git push
```

**If `git push` asks for a password and rejects your normal GitHub password:** GitHub no longer accepts account passwords for git over HTTPS -- you need a **Personal Access Token (PAT)** instead.
1. On GitHub: **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** -> **Generate new token**, with at least `repo` scope.
2. When `git push` prompts for a password, paste the token instead (username stays your GitHub username).
3. So you're not asked every time: `git config --global credential.helper manager` (Windows, usually already set up by Git for Windows) or `git config --global credential.helper store` (caches it in plaintext -- fine on a personal machine, not a shared one).

Alternative: set up an SSH key once (`ssh-keygen -t ed25519`, then add the public key under **GitHub -> Settings -> SSH and GPG keys**) and use the repo's SSH remote URL (`git@github.com:...`) instead of HTTPS -- no token to manage or renew.

## Dataset

See `data/README.md`.
