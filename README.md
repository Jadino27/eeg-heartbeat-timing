<div align="center">

# 🫀 Cross-subject heartbeat detection from EEG

**The time of every heartbeat, read from scalp EEG alone, with one model shared by all subjects.**

[**Defense slides (PDF)**](slides/thesis-defense.pdf) · [Results](#results) · [Data](#data) · [Running the experiments](#running-the-experiments)

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![CUDA](https://img.shields.io/badge/trained_on-NVIDIA_Tesla_T4-76B900?logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

![System architecture: minimally filtered EEG, shared decoder CW-7, rhythm tracker, ensemble vote](docs/images/architecture.png)

</div>

Code of the MSc thesis *Design and Experimentation of Cross-Subject Heartbeat Detection from EEG Signals*
(University of Pisa, 2026).

## How it works

The method recovers the time of each heartbeat from minimally filtered 128-channel scalp EEG, with one model
shared by all subjects and no ECG of the subject at hand:

| Step | What it does |
|---|---|
| **1. CW-7** | a shared mixture decoder of lagged linear filters, maps the EEG to a one-channel cardiac estimate ŷ |
| **2. Rhythm tracker** | a hidden Markov model of the heart rhythm, turns ŷ into a tracked estimate ŷ′ whose peaks mark the beats |
| **3. Ensemble vote** | five decoders, each followed by the tracker, vote on every beat, and the system abstains where they disagree |

Performance is measured as R-peak timing error against the recorded ECG (beats within 50 ms, mean over subjects),
in a subject-wise 5-fold cross-validation and on a held-out test set.

| A faint trace of each heartbeat reaches the EEG | The rhythm tracker keeps the peaks that follow the rhythm |
|---|---|
| ![EEG and ECG recorded together, and the EEG averaged on the R-peaks of the ECG](docs/images/cardiac-trace.png) | ![Synthetic example of the rhythm tracker: a tall noise peak is removed, a low beat is kept](docs/images/rhythm-tracker.png) |
| one subject; dotted lines: R-peaks of the ECG | synthetic example; dotted lines: ECG beats, not seen by the tracker |

## Results

Figures from the [defense slides](slides/thesis-defense.pdf); the numbers are computed from the result files in
`cluster_results/` and `eda_output/`.

| Setting | Beats within 50 ms |
|---|---|
| Chance level (our own output, shifted 2–20 s in time) | 14.0 % |
| CW-7 alone, 5-fold cross-validation on 69 subjects | 52.0 % |
| CW-7 + rhythm tracker, 5-fold cross-validation on 69 subjects | **60.8 %** (95 % interval 54.4–67.1 %) |
| the 54 subjects whose single beats stand out from the noise | 68.6 % |
| held-out test set, 12 untouched subjects | 59.3 % (a decoder fitted to each one's own ECG: 56.2 %) |

![Cross-validation on 69 subjects: chance, decoder and tracker, and the median timing error of each subject](docs/images/cross-validation.png)

The ensemble vote trades coverage for accuracy: over all 69 subjects, from a single model to the vote of five,
coverage goes from 91.9 % to 62.5 %, correct answers from 61.8 % to 74.5 % and spurious answers from 8.2 % to 2.1 %;
the accuracy is higher in 66 of 69 subjects.

![Ensemble vote on all 69 subjects: coverage, correct answers and spurious answers](docs/images/ensemble-vote.png)

## Slides

| File | Content |
|---|---|
| [`slides/thesis-defense.pdf`](slides/thesis-defense.pdf) | thesis defense (18 slides): problem, data, method, results, limitations |
| [`slides/graduation-talk.pdf`](slides/graduation-talk.pdf) | short graduation talk (5 minutes, 9 slides) |

## Data

The recordings (WP2 cohort, 128-channel EEG with a simultaneous ECG) belong to the study that collected them and are
**not** distributed here. The code expects them in a directory `WP2/` with, per subject, `<sid>_raw.mat` (EEG),
`<sid>_prepro.mat` (EEG after the dataset's standard preprocessing, not used by the final pipeline) and `<sid>.mat`
(ECG and annotated R-peaks).

The repository does include the protocol files and the result files:

| Path | Content |
|---|---|
| `data/sync_table.json` | EEG–ECG synchronization offset of each subject and reliability flags |
| `data/split_sync.json` | training, validation and test subjects of the single split |
| `data/exclusion.json` | per-beat d′ criterion and the resulting subject groups |
| `data/cv5_folds.json` | the five folds of the subject-wise cross-validation |
| `cluster_results/`, `eda_output/` | result files (JSON) from which every number of the thesis is computed |

Subjects are identified only by pseudonymous codes (P010, …); clinical and demographic fields have been removed
from every per-subject record.

## Installation

Python 3.10 and, for training, a CUDA GPU (the experiments ran on an NVIDIA Tesla T4).

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Layout

| Path | Content |
|---|---|
| `src/data/` | reading the recordings, synchronization, preprocessing, datasets |
| `src/models/` | CW-7 (`mixture_decoder.py`), rhythm tracker (`rhythm_tracker.py`), vote (`beat_vote.py`), and the models of the explored approaches |
| `src/training/`, `src/evaluation/` | training loops, conditions and scoring |
| `src/main_*.py` | command-line entry points |
| `scripts/` | experiment scripts: cross-validation (`cv5_*.py`), ensembles (`loso_ensemble.py`, `cv5_cw7_vote.py`), vote sensitivity, ICA baseline, scoring of the estimates (`cv5_condition_score.py`, `split_condition_score.py`); `scripts/cluster/` holds the shell pipelines used on the GPU server |
| `tests/` | unit tests |
| `slides/` | the defense slides and the graduation talk, as PDF |

Each script documents its inputs, outputs and usage in its docstring.

## Running the experiments

The steps below reproduce the final pipeline in the order in which it was run (Appendix A of the thesis lists all
fifteen experiments with their run times). Each step reads the outputs of the steps before it. All commands run from
the root of the repository; `$DATA` is the directory that holds the recordings (`$DATA/WP2`) and the derived arrays.
The shell pipelines in `scripts/cluster/` chain the steps of each experiment, skip every step whose output exists and
stop at the first error. Steps 8 and 10–14 (per-beat d′ criterion, baselines, failure analysis, ensembles, vote
sensitivity) are single scripts whose usage is given in their docstrings.

### 1. Synchronization and preprocessing

```bash
python3 -m src.data.estimate_sync --data-dir $DATA/WP2 --split data/split_tiered.json \
    --output data/sync_table.json --workers 5
python3 -m src.data.preprocess --data-dir $DATA/WP2 \
    --output-dir $DATA/processed_cardio_sync \
    --split-file data/split_tiered.json --sync-table data/sync_table.json --unreliable skip
python3 scripts/verify_resync.py --data-dir $DATA/processed_cardio_sync \
    --output eda_output/sync/verify_resync.json
```

### 2. Per-subject ECG-calibrated decoders

```bash
python3 scripts/bcg_template_oracle.py --data-dir $DATA/WP2 --no-cross \
    --sync-table data/sync_table.json --output-dir eda_output/bcg_atlas_sync
python3 -m src.data.make_virtual_channel --data-dir $DATA/WP2 --channel yhat \
    --fits-dir eda_output/bcg_atlas_sync/fits --split data/split_sync.json \
    --sync-table data/sync_table.json --train-keep-frac 0.7 \
    --output-dir $DATA/processed_cardio_sync_yhat \
    --heldout-dir $DATA/processed_cardio_sync_yhat_trainheld
```

`scripts/make_cw5_eval_windows.py` then fixes the evaluation windows of the validation and test subjects once; every later model is scored on them.

### 3. Shared linear decoder

```bash
python3 scripts/pooled_decoder.py --data-dir $DATA/processed_cardio_sync \
    --split data/split_sync.json --eval-windows $DATA/cw5_sync/eval_windows.json \
    --fits-dir eda_output/bcg_atlas_sync/fits --output-dir eda_output/pooled_decoder
python3 scripts/pooled_crossfit.py --data-dir $DATA/processed_cardio_sync \
    --split data/split_sync.json --pooled-dir eda_output/pooled_decoder \
    --output-dir $DATA/processed_cardio_sync_pooledcf \
    --heldout-dir $DATA/processed_cardio_sync_pooledcf_trainheld
```

### 4. CW-7

```bash
python3 scripts/mixture_decoder_cv.py --K 1 2 4 8 --spectral 0 --out eda_output/cw7/cv_K.json
python3 -m src.main_mixture_decoder --data-dir $DATA/processed_cardio_sync \
    --split-file data/split_sync.json \
    --crossfit $DATA/processed_cardio_sync_pooledcf/crossfit_decoders.npz \
    --fits-dir eda_output/bcg_atlas_sync/fits --K 4 --spectral-weight 0.0 \
    --logdir runs/cw7/final --checkpoint-dir checkpoints/cw7/final
```

With `--fold k`, `src.main_mixture_decoder` trains without the training subjects of inner fold k; these models give the out-of-fold estimates of step 5 and, in the cross-validation, the members of the CW-7 ensemble. `--seed` (default 0) seeds PyTorch, NumPy and the window sampler.

### 5. Rhythm tracker fit

```bash
python3 scripts/crossfit_yhat_train.py --out-dir $DATA/cw7_crossfit_yhat
python3 scripts/rhythm_tracker_fit.py --yhat-dir $DATA/cw7_crossfit_yhat \
    --out eda_output/rhythm/fit.json
```

The fit exits with status 2 when the cross-validated gain of the tracker is below one percentage point (stopping rule fixed before the run).

### 6. Generator (CW-4b-sync, explored approach)

```bash
python3 -m src.main_diffusion --data-dir $DATA/processed_cardio_sync_yhat \
    --eeg-channels 1 --concat-cond --t-high-frac 0.5 --t-high-min 900 \
    --logdir runs/cw4b_sync --checkpoint-dir checkpoints/cw4b_sync \
    --epochs 200 --patience 30 --batch-size 32 --lr 1e-4 --weight-decay 1e-2 \
    --diffusion-T 1000 --cfg-drop-prob 0.3 --ddim-steps 50 --cfg-scale 1.0 \
    --ema-decay 0.9999 --warmup-steps 1000 --val-samples 32 --batches-per-epoch 450 \
    --prediction-type v --clamp-range 10.0
```

### 7. Conditions, generated windows and R-peak error

```bash
python3 -m src.evaluation.make_encoder_condition --data-dir $DATA/processed_cardio_sync \
    --yhat-dir $DATA/processed_cardio_sync_yhat --split-file data/split_sync.json \
    --eval-windows $DATA/cw5_sync/eval_windows.json \
    --params-dir $DATA/cw5_sync/oracle_params --set test --method mixture \
    --mixture-checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
    --rhythm-params eda_output/rhythm/fit.json --rhythm-kind tracker \
    --check-against $DATA/processed_cardio_sync_cw7_test \
    --output-dir $DATA/processed_cardio_sync_rhythm_test
python3 -m src.main_eval_diffusion --data-dir $DATA/processed_cardio_sync_rhythm_test \
    --checkpoint checkpoints/cw4b_sync/best_diffusion.pth \
    --output-dir evaluation_output/final_test_tracker --splits val \
    --cfg-scales 0.0 1.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples
python3 scripts/cw4b_peak_error.py \
    --samples evaluation_output/final_test_tracker/samples_val.npz --labels unseen-test \
    --split data/split_sync.json --output-dir eda_output/final_test/test_tracker
```

Without the two `--rhythm-*` options the condition is the estimate of CW-7 alone; `--method pooled` selects the shared linear decoder. `--check-against` asserts that the tracked condition is computed from the same ŷ as the stored CW-7 condition. A condition folder stores its subjects under the name `val`, so a folder of test subjects is read with `--splits val`. `--seed 42` fixes, per subject, the evaluation windows and the initial noise.

### 9. Subject-wise cross-validation

`scripts/cv5_folds.py` assigns the folds and `scripts/cv5_build_data.py` builds the data of every fold; the shell pipelines in `scripts/cluster/` (`cv5_*.sh`) run steps 3–7 in each fold. Windows and noise are seeded by the subject identifier (`--window-seed-mode sid`). The summary over folds runs on the result files alone:

```bash
python3 scripts/cv5_summary.py --root cluster_results/cv5
```

### 15. Scoring of the estimates

```bash
python3 scripts/split_condition_score.py --out eda_output/split_condition/split_condition_score.json
python3 scripts/cv5_condition_score.py --out eda_output/cv5_condition/condition_score.json
```

## Tests

```bash
python3 -m pytest tests/
```

## Built with

Python 3.10, PyTorch 2.7.1 (CUDA 11.8 wheels), NumPy, SciPy, scikit-learn 1.7.2, pandas, h5py, Matplotlib,
TensorBoard and pytest (see `requirements.txt`).

## Credits

MSc thesis of Jad Mahmoud, Master's Degree in Artificial Intelligence and Data Engineering, Department of Information
Engineering, University of Pisa (academic year 2025/2026). Supervisors: Prof. Mario G. C. A. Cimino and
Dr. Guido Gagliardi. The recordings belong to the WP2 study that collected them. All figures in this README come
from the [defense slides](slides/thesis-defense.pdf).

## License

MIT, see `LICENSE`.
