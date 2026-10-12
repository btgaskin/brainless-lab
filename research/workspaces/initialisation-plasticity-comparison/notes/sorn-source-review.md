# Comparable SORN controls and source review

The original SORN paper combines STDP, synaptic normalisation and intrinsic plasticity:
[Lazar, Pipa and Triesch (2009)](https://doi.org/10.3389/neuro.10.023.2009).
This candidate protocol uses the current BrainlessLab implementation in
`python/src/brainlesslab/models/sorn.py`, rather than asserting author-trajectory parity.
The paper's temporal-pattern experiments and readout setup differ from these motor tasks.

## What the current implementation supports

`construct` samples each matrix, normalises its incoming rows to the configured
budget and stores the realised E→E sums as `c_e`. `_adapt` performs STDP on existing
E→E edges, prunes nonpositive edges and rescales positive rows to `c_e`.
Intrinsic plasticity changes excitatory thresholds using `eta_ip * (spike - H_ip)`.
Inhibitory weights and thresholds remain fixed. Output means use excitatory spikes.

`freeze_weights` switches off STDP, pruning and normalisation together, retaining
intrinsic plasticity. `freeze_plasticity` disables both branches. `eta_ip=0` supplies
the threshold-frozen, synaptically adapting condition. `eta_stdp=0` alone retains
normalisation and is a distinct potential normalisation-only control.

## Scale semantics

Positive `ee_row_sum` values change the E→E matrix and its maintained row-sum target.
For a fixed construction seed, they retain topology, other matrices, port selections
and initial thresholds. This is a persistent excitatory-strength budget sweep.
The other recurrent budgets stay fixed, so it also varies excitation relative to
the inhibitory feedback pathway. Call the axis exactly what it changes.

A direct initial-weight-only sweep would multiply E→E weights at construction
while keeping `c_e` fixed. Normalisation could then erase the scale difference after
the first synaptic update. The plan schema currently has no such independent axis;
it would require a separate additive implementation and construction checks.

`T_E_max` is an existing initial-threshold axis. Changing it preserves other draws
and scales the initial excitatory thresholds. With intrinsic adaptation enabled,
thresholds can subsequently move. This asks a related initial-excitability question.

## Why zero needs its own control

`_weights` consumes random weight draws only for positive budgets. Setting the E→E
budget to zero therefore shifts random draws for later matrices and thresholds.
Zero E→E strength also leaves E→I and I→E recurrence present. On the first active
synaptic update, initially zero E→E weights have zero prior spikes and zero STDP
increments, so their nonpositive edges are pruned. Pruned edges do not regrow.

These details make a zero E→E budget scientifically different from a cleanly paired
zero-all-recurrence control. The candidate grid excludes zero, and the preparation
script checks pairing across the positive scales. A separate zero control should
declare which pathways remain, preserve the intended random draws and expose pruning.

## Host checks performed while preparing

At 64 total nodes, the default ratio gives 53 excitatory and 11 inhibitory nodes.
Sampling ports at 6/53 produces six connections per sensory/output channel in the
checked initial states. Positive budgets preserve non-E→E states and scale E→E
weights. A host comparison at budgets 1, 0.1 and 0 verified that zero shifts inhibitory
weights and thresholds, while preserving the excitatory–inhibitory feedback pathway.
No neural or task dynamics were executed for this review.
