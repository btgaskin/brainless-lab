# Initialisation and plasticity protocol, version 1

## Question and motivation

Marc Bacvanski reported, in personal correspondence, that smaller initial weights
could favour frozen networks in his Falandays experiments. This prompted a question:
how does initial recurrent weight scale change the contributions of weight and target
adaptation across tasks? His public website is https://www.mbacvanski.xyz/.

The study uses BrainlessLab's current Falandays core presets. Marc's particular
settings and results have not been supplied. His observation motivates our comparisons.
The source mapping in `source-map.md` explains their relationship to the Falandays papers.

## Fixed scientific choices

Use Tracking, Pong, CartPole Plank Easy and delayed cue. Each composition has 64 nodes.
Pong uses `pong_mixed` initialisation; other tasks use `excitatory`. CartPole input gain
is 8; other input gains are 1. Input weight is 1.875, leak 0.25, target minimum 1,
threshold multiplier 2 and Bernoulli link probability 0.1. Rectification, mask repair,
Dale source signs and noise are disabled. The copied core plan records the task options.

Multiply sampled recurrent weights by 0, 0.01, 0.03, 0.1, 0.3, 1 and 3. The multiplier
changes both the mean and spread of the initial recurrent distribution. Sensory weights,
output masks, recurrent masks and random draws remain paired. Zero initial weights leave
the connectivity mask in place, so an enabled weight rule can subsequently recruit them.

Cross weight adaptation rates 1/0 with target adaptation rates 0.01/0 from trial start.
Keep `learn_on=true` and express each condition through its two rates. Targets set spike
thresholds and the error used for weight updates; target adaptation therefore affects
network dynamics even when weights are frozen.

Use eight independent construction blocks, four reset trials per block, root seed
2026100801 and partition `initialisation-plasticity-exploration-v1`. Match construction
and world keys across scales and policies within each task. Full resets restore weights,
targets, membrane, spikes and adaptation flags. Independent blocks are the inferential units.

Warm-up is zero. Tracking scores 2,000 ticks; Pong scores 7,200. CartPole runs until
physical termination or 15,000 world steps, with 24 neural frames per step. Delayed cue
retains the default random mixture of delays 8, 32 and 128 and its complete response
window; the maximum episode horizon is 144 ticks. Retain realised scoring windows.

Use CPU64, strict ordered reduction, Philox host streams and disabled fast math.
Execution uses one CPU thread, batch capacity 128, 256 MiB managed memory allowance and
summary recording. These execution settings do not change the scientific protocol.
Reuse the frozen CPU physical-task calibrations only when the runner accepts the complete
signature. Retain analytic chance 0.5 for delayed cue. Calibration, later variance pilots,
confirmation and robustness have separate seed partitions.

## Bounded refinement

The coarse sweep contains 3,584 reservoir trials. Allow two rounds, each adding at most
two scales per task, for a maximum of 5,632 reservoir trials. Sample all four adaptation
policies at every added scale using the original eight-by-four paired units.

Rank positive adjacent scale intervals by: a strict sign crossing in targets-adapting
minus both-adapting performance; adjacency to a strict local peak or trough in any of
the four condition curves; then the largest absolute adjacent condition change.
Within each category sort by largest change, widest logarithmic interval and lower scale.
Use geometric midpoints. Zero is a separate control. An interval with an unavailable
endpoint is ineligible. Record the selection and input hashes before running its plan.

## Analysis and interpretation

Average trial outcomes within each wiring block. Bootstrap the eight complete paired
blocks using 5,000 shared resamples, Philox seed 2026100802 and percentile 95% intervals.
Intervals are pointwise exploratory descriptions, including for adaptively sampled cells.
They do not provide simultaneous coverage or a fresh-seed check of a selected winner.

Write Qwt for the outcome with weight adaptation w and target adaptation t enabled.
The primary frozen-weight contrast is Q01-Q11. Target effects are Q11-Q10 and Q01-Q00.
The factorial interaction is Q11-Q10-Q01+Q00. Calculate these from paired block values.
Any failed or incomplete trial makes its cell and dependent contrasts unavailable;
keep the original attempt and failure counts. Physical termination in CartPole is scored.

Keep native task outcome keys, raw values, normalised values, calibration status and
scoring windows together. Normalised physical outcomes retain independent model-block
and calibration-trajectory uncertainty through the runner. Signed adjustments may be negative.
Report each task separately and retain every sampled cell.

This first study describes scale-dependent performance and the interaction of two local
adaptation mechanisms. A linked freeze-after-adaptation study can later test their
continuing contribution after a shared initial adaptation period.

## Workflow and retention

Keep plans, attempts, analyses, decisions and dated interpretation in the workspace.
The smoke workspace uses a separate seed partition and explicitly diagnostic protocols.
Its short trajectories check the workflow and do not enter the scientific curves.

Assemble an ordinary Markdown report after exploration. Retain all supporting trial
tables, seeds, plans, calibration inputs, captured simulation source, actual environments,
analysis source snapshots and receipts. Summary recording requests no full trajectories.
Export an immutable revision for human review through a PR. A later correction receives
a new revision. Keep the report within the existing 25 MiB publication cap.
