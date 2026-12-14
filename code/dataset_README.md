# Prior scene context and face detection: EEG dataset

Cleaned EEG epochs of the 43 participants of the EEG experiment in *Prior Scene
Context Shapes the Neural Dynamics of Face Detection* (Tasliyurt-Celebi,
Kaiser & Dobs), with the decoding results and statistics reported there. The
analysis code is at https://github.com/VCCN-lab/scene-context-face-detection-eeg.

## Experiment

Natural scenes containing one face, on the left or the right, were shown for
100 ms. Each was preceded by a faceless version of the same scene (preview) or
a grey screen (no preview) for 250 ms, followed by a 50 ms noise mask and a
500 ms fixation cross. Participants pressed a key when a scene contained no face
(foil trials, which are not part of this dataset). Every scene was shown once
as recorded and once horizontally mirrored, one version in each condition.

## Layout

```
participants.tsv                    participant IDs (sub-01 ... sub-43)
behaviour/                          the behavioural face-localisation study (N = 24;
                                    its own IDs sub-01 ... sub-24, not the EEG participants)
  trials.tsv, trials.json           every trial: condition, image, face side, response, RT
  participants.tsv                  counterbalancing list per participant
derivatives/
  preprocessed/
    sub-XX/eeg/
      sub-XX_task-facedetection_desc-preproc_epo.fif         target-locked epochs (MNE-Python)
      sub-XX_task-facedetection_trials.tsv                   every face trial
      sub-XX_task-facedetection_desc-previewlocked_epo.fif   preview-locked epochs
      sub-XX_task-facedetection_desc-previewlocked_trials.tsv
    task-facedetection_trials.json                     column descriptions
  decoding/<analysis>/sub-XX.npz    decoding accuracy per window or sample
  evoked/evoked_measures.npz        GFP and lateralization per participant
  stats/*.tsv                       the statistics reported in the paper
```

## Epochs

Recorded with 64 electrodes (Easycap, 10-10 system, Brain Products) at
1000 Hz, reference Fz. Band-pass 0.1-100 Hz; noisy channels interpolated;
re-referenced to the average; eye-movement components removed with ICA;
epochs from -100 to 1100 ms around target onset, baseline -100 to 0 ms;
epochs with a peak-to-peak amplitude above 300 uV on any channel rejected;
resampled to 200 Hz. 63 EEG channels, times -100 to 1095 ms, 0 = target
onset.

Each epoch carries a tag `<condition>/<image version>/<face side>`, e.g.
`preview/mirrored/left`. **The face side is the side of the screen** on which
the face appeared, after mirroring. Select trials with MNE's tag syntax, e.g.
`epochs["preview/left"]`.

The trial table lists every face trial in presentation order with its trigger,
condition, image version, face side and status: `kept` (in the epochs file),
`rejected` (with the channels that exceeded the threshold) or `not_epoched`
(never epoched; no trial in this release has this status). Each participant
saw 1568 face trials (196 of each of the eight types); in 17 participants
between 1 and 10 triggers were not recorded, and those trials are not listed.
Two further columns give the trial's `scene` (its number in the stimulus set)
and whether it was the `first` or `second` `presentation` of that scene; they
were read from the experiment's log files, whose trial sequence was matched to
the recorded triggers (code/export_presentation.py).

## Preview-locked epochs

For Supplemental Note 2, the same cleaned recordings were also epoched around
the onset of the preview (or grey screen): -100 to 695 ms, baseline -100 to
0 ms, the same rejection threshold (applied to this window, so the kept trials
differ from the target-locked ones), 200 Hz. The target followed at 800 ms.
They have their own trial table. Like its target-locked epochs (see below),
sub-01's preview-locked epochs were re-made from its continuous recording with
the correct event codes.

## Correction: sub-01

sub-01's recording consists of two joined pieces. When its epochs were first
made, MNE therefore numbered the trigger types in sequence instead of using
the trigger numbers, and with the other participants' code table the wrong
trigger types were epoched: one face trial type not at all and a foil type
instead. The epochs released here were re-made from its cleaned continuous
recording with the correct codes and otherwise exactly the original
procedure (code/reepoch_g0001.py, which also checks that the original epochs
are re-created when the original numbering is used; the same was done for its
preview-locked epochs). All eight trial types are
complete.

## Pseudonymisation

Participants are numbered in the order of their laboratory codes, which are
not part of the dataset; the mapping is not released. Recording dates and
times, trigger annotations (whose onsets are tied to the recording clock),
file names and the photodiode channel were removed, and the measurement
information was anonymised with MNE-Python. No demographic information is
included; the sample is described in the paper.

## Not included

The continuous recordings, the EEG participants' detection responses, the
experiment's log files (they hold initials and birthdays), and the scene
photographs. The
behavioural study's raw result files are not included either: they hold
initials, dates and demographics; behaviour/trials.tsv holds every trial.

## License

CC BY 4.0.
