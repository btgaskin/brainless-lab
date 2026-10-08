## Question

How does initial recurrent weight scale change the contributions of weight and target
adaptation across Tracking, Pong, CartPole and delayed cue?

## Motivation

Personal correspondence with [Marc Bacvanski](https://www.mbacvanski.xyz/) prompted this
investigation. He described observing that smaller initial weights could favour frozen
Falandays networks. That observation raises two related questions: which starting scales
support useful behaviour, and how much each local adaptation mechanism contributes there?

This study compares initialisation and adaptation under the declared BrainlessLab presets.
Marc's exact configuration and trial results have not been supplied.

## Model lineage and source mapping

The local mechanism follows Falandays, Nguyen and Spivey's
[2021 homeostasis-as-prediction model](https://doi.org/10.1016/j.brainres.2021.147578) and
the [resonance paper](https://doi.org/10.1007/s11571-023-09988-2), published online in
2023 and in Cognitive Neurodynamics 18 in 2024. The latter applies homeostatic reservoirs
to Tracking, Pong and wall avoidance. CartPole and delayed cue extend the mechanism
to other task interfaces.

The network integrates sensory input and previous spikes, fires at a threshold set by
its local target, and uses post-spike membrane error for weight and target adaptation.
Targets also change firing thresholds when recurrent weights are fixed.

| Setting | Archived task-source transcription | This study |
| --- | --- | --- |
| Tracking size and input weight | 200 nodes, 0.75 | 64 nodes, 1.875 |
| Tracking initial recurrent weights | connected normal draws centred on 0.75, spread 0.1 | draws centred on 1.875, spread 0.1, then multiplied by scale |
| Pong size and input weight | 500 nodes, 2.75 | 64 nodes, 1.875 |
| Pong initial recurrent weights | 25% inhibitory-centred draws, otherwise zero-centred draws | same mixture law, then multiplied by scale |
| Pong target adaptation rate | 0.1 | 0.01 when enabled |
| Leak, target floor and threshold multiplier | 0.25, 1 and 2 | 0.25, 1 and 2 |
| CartPole and delayed cue | additional interfaces | retained core task presets |

The source transcription is retained at
[revision d0fc756d](https://github.com/btgaskin/brainless-lab/blob/d0fc756d4efe23abbad79314574beb0d3500de61/test/oracle/authors_falandays.jl).
It is distinct from the resonance paper's general zero-mean, unit-spread weight
description. Scale 1 identifies each current preset's initial matrix. The retained
source-mapping note gives the full distributions and source references.

## Method

The coarse grid is 0, 0.01, 0.03, 0.1, 0.3, 1 and 3. Each multiplier scales only recurrent
weights, changing their initial mean and spread together while preserving paired wiring
and sensory projections. All reservoirs have 64 nodes. Input gain is 8 for CartPole
and 1 elsewhere. The standard model has leak 0.25, target floor 1 and link probability 0.1.

| Condition | Weight adaptation rate | Target adaptation rate |
| --- | ---: | ---: |
| Both adapting | 1 | 0.01 |
| Targets adapting | 0 | 0.01 |
| Weights adapting | 1 | 0 |
| Both frozen | 0 | 0 |

Each task has eight independently constructed wiring blocks and four fully reset trials
per block. Construction and world streams are shared across scales and conditions within
each task. Root seed is 2026100801; the partition is `initialisation-plasticity-exploration-v1`.

Scoring starts without warm-up. Tracking runs 2,000 ticks and Pong 7,200 ticks. CartPole
ends on physical failure or at 15,000 world steps, with 24 neural frames per action.
Delayed cue retains delays 8, 32 and 128 and scores its complete response window.

Two bounded refinement rounds can add two scales per task per round. Geometric midpoints
target primary-contrast crossings, intervals adjoining local extrema and large adjacent
changes, in that order. Decisions are recorded before execution. Refinement uses the
same eight blocks; it adds curve resolution. The maximum budget is 5,632 reservoir trials.

Analysis averages trials within each block and uses 5,000 shared block-bootstrap resamples,
seed 2026100802, for pointwise 95% intervals. The primary contrast is targets-adapting
minus both-adapting. Supporting contrasts measure target effects and the factorial interaction.
Adaptive point selection and the small block count shape interpretation of these intervals.

Execution uses CPU64, ordered sums, one CPU thread and summary recording. Task outcomes
retain native units, realised scoring windows and calibration status. Compatible physical
null calibrations contain 1,024 independent trajectories. Delayed cue uses analytic chance 0.5.
Failures remain visible and make the affected estimate unavailable.

## Results

Execution has not started. This is an authored report draft. The results section will
contain every sampled cell, uncertainty, paired contrasts and recorded refinement decisions.

## Interpretation

Interpretation will be authored after reviewing the recorded curves and paired comparisons.
The study asks how initial scale changes adaptation effects within each declared task.

## Retention and reproduction

The workspace will retain original attempts, exact plans, seeds, calibration inputs,
captured source, environments, compact trial tables and separately executed analysis
receipts. Summary recording requests no full trajectories. Export will include the
original run-data supplements and retained analysis inputs within the publication cap.

The eventual immutable revision will state which reproduction procedures are supplied
and which comparisons have actually been executed. Human review and merge publish it
through the existing BrainlessLab report routes.

## Next question

A linked freeze-timing study can compare continuing adaptation with freezing after a
shared initial adaptation period, scored over a common later interval.
