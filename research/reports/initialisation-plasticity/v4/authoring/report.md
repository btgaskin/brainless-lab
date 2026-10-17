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

These records use the earlier Bernoulli sensory and output wiring. The subsequent
fixed-degree port default is a separate setup change; these curves retain their
original networks and trial outcomes.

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

The study completed on 12 October 2026. Twelve scientific execution records retain
5,632 completed trials across 176 cells, with no failed trials. Each task has eleven
sampled scales and four adaptation conditions. A separate four-record smoke workflow
completed 64 diagnostic trials and checked the report/export pipeline.

The primary contrast below is targets-adapting minus both-adapting: it measures the
effect of freezing recurrent weights while target adaptation stays enabled. Positive
values favour frozen weights. Entries show raw differences and pointwise 95% paired
block-bootstrap intervals at three coarse-grid anchors.

| Task and native outcome | Scale 0.1 | Scale 1 | Scale 3 |
| --- | --- | --- | --- |
| Tracking: track_score | 0.138 [0.057, 0.215] | −0.282 [−0.402, −0.154] | −0.269 [−0.343, −0.170] |
| Pong: hit_rate | 0.233 [0.148, 0.318] | 0.212 [0.136, 0.293] | 0.184 [0.044, 0.318] |
| CartPole: fitness | 1.38 [−1.78, 5.72] | −0.78 [−4.53, 3.81] | −6.16 [−9.25, −2.91] |
| Delayed cue: recall_accuracy | 0 [0, 0] | 0.125 [−0.250, 0.438] | 0.125 [−0.188, 0.375] |

These intervals describe eight paired construction blocks. Refinement reused those
blocks and selected additional scales from their outcomes. Intervals are pointwise;
selected peaks and crossings require fresh-seed confirmation.

All sampled cells and attempted units are retained below. Outcome tables include raw
and normalised values, calibration status, scoring windows and failure counts. All
three physical-task calibration signatures matched. No invalid-denominator bootstrap
draws were recorded. Delayed cue uses its analytic chance reference of 0.5.

### Tracking

Frozen weights scored better at scale 0.1, while continuing weight adaptation scored
better at scales 1 and 3. Refinement placed the upper-scale mean sign reversal between
0.5477 and 0.7401. Both endpoint contrast intervals include zero, so that bracket
describes the sampled mean curve rather than a precisely located transition.

{{view:tracking-curves}}

{{view:tracking-contrasts}}

### Pong

Frozen weights scored better at all eleven sampled scales. The paired mean advantage
ranged from 0.132 to 0.267 in hit rate; every pointwise interval had a positive lower
endpoint. The advantage also appears at scale 1 and at zero initial recurrent weights.
Under this Pong preset, it extends beyond the small-initialisation region that motivated
the study. The both-frozen condition follows a similar high-scoring curve.

{{view:pong-curves}}

{{view:pong-contrasts}}

### CartPole

Most frozen-weight contrasts have intervals spanning zero. At scale 3, continued weight
adaptation improves the mean by 6.16 fitness units [2.91, 9.25]. Absolute performance
remains short-lived: recorded scoring windows span 7–236 world steps, and the largest
cell mean is 23.53. The matching random-action calibration mean is 21.96. A relative
advantage within this sweep therefore does not establish a reliable balancing controller.

{{view:cartpole-plank-easy-curves}}

{{view:cartpole-plank-easy-contrasts}}

### Delayed cue

Most primary contrasts have intervals spanning zero. At the adaptively selected scale
0.4054, targets-adapting accuracy is 0.656 [0.531, 0.781], and its paired advantage over
both-adapting is 0.281 [0.031, 0.531]. This is a candidate for fresh-seed checking.
At scale 0.1, all four conditions have identical recorded outcomes and zero paired
differences. The mixture of delays is retained; this analysis does not separate effects
by delay length.

{{view:delayed-cue-curves}}

{{view:delayed-cue-contrasts}}

### Refinement decisions

{{view:refinement-history}}

## Interpretation

Initialisation changes the contribution of weight adaptation, and the relationship
depends on the task. Tracking shows a reversal between useful small-scale frozen
networks and larger-scale networks that benefit from adapting weights. Pong favours
frozen weights throughout the tested range. CartPole and delayed cue provide narrower,
less consistent contrasts under these presets.

The two adaptation loops also have distinct effects. At Tracking scale 0.1, enabling
target adaptation with weights adapting changes the score by −0.103 [−0.200, −0.011].
The weight-by-target interaction is −0.130 [−0.243, −0.020]. In CartPole at scale 1,
enabling target adaptation while weights stay frozen adds 4.19 fitness units
[1.16, 8.59]. A single plasticity on/off label would combine these different conditions.

These comparisons test adaptation from trial start. They identify scale-dependent
performance and candidate operating ranges. The question of whether plasticity remains
useful after bringing a network into such a range needs a shared adaptation period
followed by timed freezing and a common later scoring window.

The settings are the declared 64-node BrainlessLab presets, with their fixed sensory
projections and direct task readouts. Tracking and Pong differ from the archived source
settings described above. These exploratory curves can be compared with Marc's
observation; reproducing his particular result requires his configuration and protocol.

## Retention and reproduction

The workspace retains original attempts, exact plans, seeds, calibration inputs,
captured source, environments, compact trial tables and separately executed analysis
receipts. Summary recording requests no full trajectories. Export includes the
original run-data supplements and retained analysis inputs within the publication cap.
The final analysis retains both refinement decisions and their complete dependency
closure, including frozen selections, source snapshots and authored plans.

Both retained refinement decisions were replayed against their frozen inputs and matched.
The simulation source and trial tables support specified reruns and reanalysis. An
independent scientific rerun and numerical comparison have not been executed. Human
review and merge publish the immutable report through the existing BrainlessLab routes.

## Next question

A linked freeze-timing study can compare continuing adaptation with freezing after a
shared initial adaptation period, scored over a common later interval.

## Complete outcome and contrast tables

These tables retain every sampled cell, calibration status and scoring window. The
paired contrast tables retain each estimate and its pointwise interval in native units.

### Tracking tables

{{view:tracking-outcomes}}

{{view:tracking-contrast-table}}

### Pong tables

{{view:pong-outcomes}}

{{view:pong-contrast-table}}

### CartPole tables

{{view:cartpole-plank-easy-outcomes}}

{{view:cartpole-plank-easy-contrast-table}}

### Delayed cue tables

{{view:delayed-cue-outcomes}}

{{view:delayed-cue-contrast-table}}
