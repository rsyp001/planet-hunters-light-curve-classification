# Planet Hunters: Star Classification from Light Curves

Classifying 25,000 stars into 8 types from 27 days of telescope brightness readings using a feature-engineering and gradient-boosting pipeline. Built for ML Challenge Hack4Hack 2026 (Round 1).

## Highlights

- **Macro-F1 of 0.651 on a hidden test set** drawn from a different observing sector than the training data.
- Extracted approximately 100 hand-engineered time-series features, covering transit detection, frequency analysis, dip characteristics, centroid shifts, flare and glitch detection.
- Trained a LightGBM classifier with class weighting, camera-grouped cross-validation, and techniques to handle train-test distribution shift.

## The Problem

A space telescope records each star's brightness every 30 minutes. A planet crossing its star causes a tiny, repeating dip in brightness. However, eclipsing stars, background binaries, starspots, pulsations, flares, and instrument glitches can produce similar patterns.

Each star is represented by 1,315 brightness readings, along with image-position and stellar metadata, and must be classified into one of eight categories:

`planet` · `eclipsing_binary` · `background_binary` · `starspots` · `pulsating_star` · `flare_star` · `instrument_glitch` · `quiet_star`

The evaluation metric is **Macro-F1**, which gives equal importance to all classes, including rare ones.

## Results

| Evaluation | Macro-F1 |
|---|---:|
| **Hidden test set (private leaderboard)** | **0.651** |
| 5-fold cross-validation on training data | 0.709 (0.719 with tuned class thresholds) |

The tuned figure is slightly optimistic, because the thresholds were tuned on the same out-of-fold predictions they are scored on.

The hidden test set comes from a different observing sector, with different instrument behaviour and noise characteristics. This distribution shift likely contributed to the lower test score compared with cross-validation.

## Approach

| Stage | What it does | Why |
|---|---|---|
| Clean | Normalize each star by its median, subtract the per-camera/CCD median curve, and remove slow trends using a 2-day rolling median. | Makes stars comparable and removes instrument noise shared across a camera chip. |
| Extract features | Generate approximately 100 time-series and astrophysical features per star. | Captures patterns that distinguish different stellar classes. |
| Train | LightGBM multiclass classifier with class weights, early stopping, and 5-fold cross-validation grouped by camera/CCD. | Handles tabular features effectively and accounts for camera-level grouping during validation. |
| Handle shift | Screen features for train-test distribution differences, rank-normalize drifted features within each sector, and drop thruster-timing features. | Reduces reliance on sector-specific instrument behaviour. |
| Decide | Tune class-specific probability multipliers using out-of-fold predictions. | Optimizes predictions for the Macro-F1 evaluation metric. |

### Features

| Signal | Features | Separates |
|---|---|---|
| Brightness statistics | Spread, skew, kurtosis, percentiles, outlier fractions | Dippers, flarers, and noisy stars |
| Frequency content | FFT band powers and peaks, harmonic ratio, autocorrelation | Starspots (days) vs pulsations (hours) |
| Transit search | Box Least Squares period, depth, duration, SNR | Planets and eclipsing binaries vs other classes |
| Dip vetting | Odd/even depth, secondary eclipse, U vs V shape, dip-to-dip consistency | Planets vs eclipsing binaries |
| Centroid shift | Image-position changes during brightness dips | Background binaries vs planets |
| Flares and glitches | Flare runs and decay, jumps, orbit-to-orbit differences | Flare stars and instrument glitches |
| Stellar properties | Magnitude, temperature, gravity, radius, contamination | Additional stellar context |

## Repository

```text
features.py          Cleaning and feature extraction
train.py             Cross-validation, drift handling, threshold tuning, submission
requirements.txt     Dependencies
run_colab.ipynb      End-to-end pipeline in Google Colab, with outputs
results/
  submission.csv     Predictions submitted to the contest
```

## Run It

The competition dataset is not included in this repository. Place the dataset files in one folder, then run:

```bash
pip install -r requirements.txt

# Point DATA at the folder with the competition files
export DATA=/path/to/data          # Linux / macOS
# set DATA=C:\path\to\data         # Windows (Command Prompt)

python features.py test            # extract features
python features.py train
python train.py                    # train, evaluate, write submission.csv
```

Feature extraction takes approximately 16 minutes on one CPU core.

Tested on Python 3.13 (Google Colab).

## Limitations

- **Class-level performance:** Starspots (F1 0.57) and planets (F1 0.61) remain challenging classes, with frequent confusion with quiet stars, particularly for faint and noisy targets.
- **Distribution shift:** The drift-handling approach did not fully resolve differences between training and test sectors. Test predictions still showed a higher proportion of starspots than the training distribution.

## Future Improvements

- Explore noise-weighted transit detection to improve planet identification.
- Experiment with 1D CNNs on folded light curves and combine their predictions with gradient-boosting models.
- Tune class-specific probability thresholds using a separate validation split.
