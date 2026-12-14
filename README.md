# Prior scene context and the neural dynamics of face detection (EEG)

Analysis code for the EEG experiment of *Prior Scene Context Shapes the Neural
Dynamics of Face Detection* (Tasliyurt-Celebi, Kaiser & Dobs). Participants
saw natural scenes containing one face, on the left or the right, each preceded
by either a faceless preview of the same scene or a grey screen, while they
detected faces. The code decodes the side of the face from the EEG, in the
broadband signal and in four frequency bands, and reproduces every reported EEG
number and figure from the published dataset.

Dataset: https://doi.org/10.5281/zenodo.25074710 (6.2 GB; downloaded by
`code/fetch_data.py`).

## Data

The dataset holds the cleaned epochs of the 43 participants as a BIDS
derivative, locked to target onset and, for Supplemental Note 2, to preview
onset, each with one trial table per participant; the decoding results and
statistics of this release as further derivatives; and, in `behaviour/`, the
trial table of the separate behavioural face-localisation study (N = 24) and
the preview-target pixel similarity of each scene.
`code/fetch_data.py` downloads it into `data/`; its `README.md` describes the
layout. To use a copy stored elsewhere, set `EEGFACES_DATA` to its path.

The data are pseudonymised: participants are numbered sub-01 to sub-43, and
recording dates, trigger annotations and laboratory file names are removed
(`code/export_data.py`; checked by `tests/test_release.py`).

The stimuli (the scenes with a face and their faceless previews) are not part
of this dataset; they are available on OSF:
https://doi.org/10.17605/OSF.IO/7WXQ4. Most scenes are adapted from
Places365, whose image copyright stays with the original owners. Only
`code/compute_pixel_similarity.py` reads the images, to compute
`behaviour/pixel_similarity.tsv`; every other analysis runs on the dataset
alone.

## Repository contents

```
code/
  eegfaces/            the analysis package; every parameter is in config.py
  run_*.py             one script per analysis, each runnable on its own
  fetch_data.py        downloads the dataset from Zenodo into data/
  reepoch_g0001.py     how sub-01 was re-epoched with the correct event codes
  export_data.py       how the laboratory's epoch files were turned into the dataset
  export_presentation.py  how the scene and its presentation order were added to the trial tables
  export_behaviour.py  how the behavioural result files were turned into data/behaviour/
  compute_pixel_similarity.py  preview-target pixel similarity from the stimulus images (on OSF)
  build_notebooks.py   regenerates the notebooks
notebooks/             one notebook per EEG figure (Fig. 2 and Fig. S5 are
                       written by run_behaviour.py)
figures/               every panel as PNG (300 dpi, RGB) and as vector PDF
tests/                 unit tests and checks of the released data (pytest)
generate_images.sh     writes Dockerfile and Singularity.def
```

Two folders are created locally and are not part of the repository:

* `data/`: the dataset, as downloaded from Zenodo.
* `derivatives/`: the results of rerunning an analysis, in the layout of
  `data/derivatives/`. The released results in `data/derivatives/` are not
  modified.

## Quick start

The environment is managed with [uv](https://docs.astral.sh/uv/); `uv.lock` pins
every package version.

```bash
uv sync
cd code
uv run python fetch_data.py
uv run python run_decoding.py --jobs 8          # long: see below
uv run python run_decoding_statistics.py
uv run python run_peak_analysis.py
uv run python run_evoked_responses.py
uv run python run_adaptation_correlation.py    # Supplemental Note 3
uv run python run_band_lateralization.py        # Supplemental Note 4
uv run python run_control_decoding.py --jobs 8  # Supplemental Notes 1-2
uv run python run_behaviour.py
```

Without uv, `pip install -r requirements.txt` installs the same pinned
versions, exported from `uv.lock`; then run the scripts with `python3`.

`run_decoding.py` is the expensive step: about 7 CPU-minutes per participant
and analysis, i.e. about 35 CPU-hours for the seven analyses (broadband, four
frequency bands, two induced-only controls), or 4 hours on 9 cores. It writes one
file per participant and analysis and skips those that exist, so it can be
interrupted and resumed, or restricted with `--analysis` and `--participants`.
The statistics scripts read a rerun's results from `derivatives/` where they
exist and the released ones otherwise, so they run in seconds on the released
results without rerunning the decoding.

Then open the notebooks (`uv run jupyter lab`). Each notebook writes its panels
to `figures/` and the numbers behind each panel to
`derivatives/source_data/<panel>.tsv` in the same call, so a figure and its
source data cannot disagree.

## Analyses

| Script | Manuscript |
|---|---|
| `run_behaviour.py` | behavioural face-localisation study (RT, accuracy, ANOVA, split-half reliabilities), Fig. 2; pixel similarity, Supplemental Note 5, Fig. S5 |
| `run_decoding.py`, `run_decoding_statistics.py` | Fig. 3b-f; Supplemental Note 4 |
| `run_band_lateralization.py` | Supplemental Note 4, Fig. S4c-d |
| `run_control_decoding.py` | Supplemental Notes 1 and 2, Figs. S1-S2 |
| `run_peak_analysis.py` | Supplemental Note 6 |
| `run_evoked_responses.py` | trial rejection (Methods); Supplemental Note 3, Fig. S3 |
| `run_adaptation_correlation.py` | GFP suppression vs decoding advantage, Supplemental Note 3 |

**Decoding.** Face side (left vs right) is decoded from single trials,
separately per participant and condition, with 10-fold cross-validation: a
linear SVM on 50 ms windows of all channels (broadband) and an SVM on Morlet
power (theta, alpha, beta, gamma). All parameters are set, with comments, in
`code/eegfaces/config.py`. **Broadband times are window centres**: a value at t
uses data from t - 22.5 ms to t + 22.5 ms.

**Statistics.** Cluster-based sign-permutation tests across time, against
chance and between conditions; effect sizes are Cohen's dz. Settings are in
`code/eegfaces/config.py`.

**Participants.** All 43 participants are analysed. sub-01 was re-epoched from
its continuous recording because its original epochs had been made with the
wrong event codes (`code/reepoch_g0001.py`; see the dataset README).

## Tests

```bash
uv run pytest
uv run codespell                # spelling, configured in .codespellrc
uv run flake8                   # PEP8, configured in .flake8
```

The same checks run on GitHub for every push to `main` and every pull request
(`.github/workflows/ci.yml`), the tests on Python 3.10 and 3.12.

`test_decoding.py`, `test_stats.py`, `test_export.py`, `test_paths.py` and
`test_behaviour.py` are unit tests on synthetic data: the removal of the evoked
response (leave-one-out), the window centring, balanced accuracy, the band classifier, the
cross-validation folds, reproducibility, chance-level accuracy on noise,
recovery of a signal where it is, the band-power filter, the cluster tests, how
the export matches epochs to triggers (including recording restarts and
boundaries), how the presentation order is read from the experiment logs, how
conditions are selected, and the behavioural ANOVA and paired tests.
`test_download.py` checks the download step; its test of the real Zenodo
record needs network access and is marked `zenodo`, so it is deselected by
default (`uv run pytest -m zenodo` runs it). `test_release.py` checks the released dataset: the
channels, time axis, baseline and event tags of every file, that the trial
tables agree with the epochs, that no identifying information remains, that the
decoding results are complete, and that the
released statistics are reproduced from the released results. It is skipped
when the dataset is absent.

## Containers

`Dockerfile` and `Singularity.def` build the same environment: the code, the
notebooks and the Python packages locked in `uv.lock`, on
`python:3.12-slim-bookworm`. Both are generated from one specification by
`bash generate_images.sh`, which runs
[Neurodocker](https://github.com/ReproNim/neurodocker) through uvx; edit the
script, not the recipes. The dataset is not part of either image.

```bash
docker build -t eegfaces .
docker run -p 8888:8888 -v "$PWD/data":/opt/eegfaces/data:ro eegfaces

apptainer build eegfaces.sif Singularity.def
apptainer exec --bind "$PWD":/opt/eegfaces eegfaces.sif \
    python /opt/eegfaces/code/run_evoked_responses.py
```

## How to cite

If you use this code or the dataset, please cite the article:

Tasliyurt-Celebi, S., Kaiser, D., & Dobs, K. Prior Scene Context Shapes the
Neural Dynamics of Face Detection. *Journal of Neurophysiology*.

and the dataset: https://doi.org/10.5281/zenodo.25074710. `CITATION.cff` holds
both in machine-readable form.

## License

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0.
