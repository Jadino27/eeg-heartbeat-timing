# Cross-subject heartbeat detection from EEG

Code of the MSc thesis *Design and Experimentation of Cross-Subject Heartbeat Detection from EEG Signals*
(University of Pisa, 2026).

The method recovers the time of each heartbeat from minimally filtered 128-channel scalp EEG, with one model
shared by all subjects and no ECG of the subject at hand:

1. **CW-7**, a shared mixture decoder of lagged linear filters, maps the EEG to a one-channel cardiac estimate ŷ;
2. a **rhythm tracker** (a hidden Markov model of the heart rhythm) turns ŷ into a tracked estimate ŷ′ whose
   peaks mark the beats;
3. an **ensemble vote**: five decoders, each followed by the tracker, vote on every beat, and the system abstains
   where they disagree.

Performance is measured as R-peak timing error against the recorded ECG (beats within 50 ms, mean over subjects),
in a subject-wise 5-fold cross-validation and on a held-out test set.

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
python3 -m venv venv && source venv/bin/activate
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

The order of the experiments and the exact commands are given in Appendix A of the thesis. Each script documents
its inputs, outputs and usage in its docstring, for example:

```bash
python3 scripts/cv5_condition_score.py --out eda_output/cv5_condition/condition_score.json
python3 scripts/split_condition_score.py --out eda_output/split_condition/split_condition_score.json
```

## Tests

```bash
python3 -m pytest tests/
```

## License

MIT, see `LICENSE`.
