# Prepared Falandays–SORN comparison

These plans are prepared and checked. No simulations have been started.


# Candidate paired comparison protocol, version 1

## Question and operations

Compare recurrent scale × synaptic adaptation × intrinsic adaptation within SORN,
alongside fresh Falandays references. Four ordinary sweep plans cover Tracking and
Pong for each model. All plans have `evidence="planned"`. No dynamics have been run.

The candidate workload is five positive scales × four policies × 32 independent
wiring blocks × four full-reset trials × two tasks × two models = 10,240 trials.
Treat this as a reviewable full exploratory sweep, rather than a launched job.

## Construction and pairing

Each model has 64 total nodes. SORN's default inhibitory-to-excitatory ratio 0.2 gives
53 excitatory and 11 inhibitory nodes. Its sensory/output selections use only the
excitatory population. `p_input=p_output=6/53` gives six connections per active port.
Falandays uses fixed-degree ports at probability 0.1, also giving six per port.
Random identities and overlap remain model-specific. Per-node sensory load and
weight normalisation retain each model's declared rules.

Construction stays fixed within each task/model/block across policies and scales.
World streams are shared across models, scales and policies for corresponding
task/block/trial identities. Mechanism and construction keys distinguish the model
families. Equal block IDs pair task worlds; they do not identify equal connectomes.

Root seed is 2026101201; partition is `initialisation-plasticity-comparison-v1`.
It is disjoint from the original study and its workflow smoke partition. Preparation
checks that planned world seeds do not intersect the retained original trial seeds.
Later variance-pilot, tuning or confirmation phases need separate partitions.

## Axes and controls

The fixed positive grid is 0.03, 0.1, 0.3, 1 and 3. There is no adaptive refinement
in this candidate phase. For Falandays, scale changes `recurrent_init_scale` only.
For SORN it changes `ee_row_sum` only, retaining other recurrent budgets at 1.
The E→E budget changes initial weights and their future normalisation target.
Weights from E→I and I→E, input weights and initial thresholds remain paired across
the positive SORN grid. Preparation reconstructs and checks these properties.

| Policy | Synaptic adaptation | Intrinsic adaptation |
| --- | --- | --- |
| Both adapting | Active | Active |
| Thresholds adapting | `freeze_weights` | Active |
| Synapses adapting | Active | Intrinsic rate zero |
| Both frozen | `freeze_plasticity` | Frozen |

Freeze interventions are declared at **tick 1**, which the runner applies before
the first neural frame. Tick 0 is outside the current intervention schema.
SORN's synaptic branch combines STDP, pruning and row normalisation. Setting
`eta_stdp=0` leaves normalisation active, so it is not the synapses-frozen control.

Enabled native SORN rates are `eta_stdp=eta_ip=0.001`, with `H_ip=0.1`.
Falandays rates are weight 1 and target 0.01. Learning-rate units and update laws
remain model-specific. SORN's STDP increment is held fixed across row budgets;
its relative size therefore changes with the budget. A later rate-scaled control
could separate that interaction if it matters.

## Worlds, scoring and analysis

Tasks use their current default options, input gain 1, warm-up 0 and full horizons:
2,000 world ticks for Tracking and 7,200 for Pong, one neural frame per world tick.
Pair native `track_score` and `hit_rate` within their own tasks. Keep raw outcomes,
signed normalised values, scoring windows, calibration status and failures.

Before any run, verify matched physical calibration signatures and the declared
CPU64 runtime against the retained 1,024-trajectory calibration inputs. A calibration
mismatch requires a new disjoint calibration operation; never force the match.
Proposed execution is CPU64, ordered sums, one CPU thread, batch 128, 256 MiB managed
budget and summary recording. These execution choices do not change this protocol.
Use a separately specified diagnostic subset for full replay histories; summary
recording alone does not establish firing, weight or threshold trajectories.

Average the four trial outcomes within each independent wiring block. Primary
contrast is thresholds-adapting minus both-adapting, in native task units.
Supporting effects are both-adapting minus synapses-adapting; thresholds-adapting
minus both-frozen; and their factorial difference. Use shared block resampling
within task/model, 5,000 Philox samples, proposed analysis seed 2026101202.
Carry calibration uncertainty separately when presenting adjusted outcomes.

Treat the 32 independent blocks as inferential units. Keep every attempted cell;
any failed trial makes its full-cell estimate and dependent contrasts unavailable.
Report model-specific curves first. Shared task worlds permit paired comparisons,
but the different E/I populations, weight rules and initial thresholds remain part
of each model's mechanism. Cross-model scores do not establish a general capability.

## Follow-ups

Zero E→E row sum is a separate architectural control, beyond this positive grid.
An initial-only recurrent-weight scale with fixed normalisation target needs an
explicit new SORN construction parameter. A supported initial-state assay can instead
sweep `T_E_max` with other parameters held fixed; this varies initial excitability.
Timed freezing after a shared adaptation phase addresses continuing adaptation.
These follow-ups are design questions, not additional prepared simulations.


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


## Prepared operation plans

The standard plan files below retain the proposed settings and seeds.


### falandays-pong-scale.toml

```toml
format = "brainlesslab-plan"
format_version = 4
id = "falandays-pong-scale"
operation = "sweep"
question = "How do recurrent scale and local adaptation interact across Falandays and SORN?"
version = "1"
evidence = "planned"
diagnostic = false

[[targets]]
id = "s-0.03-both-adapting"
label = "both adapting, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-thresholds-adapting"
label = "thresholds adapting, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-synapses-adapting"
label = "synapses adapting, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-both-frozen"
label = "both frozen, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-adapting"
label = "both adapting, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-thresholds-adapting"
label = "thresholds adapting, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-synapses-adapting"
label = "synapses adapting, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-frozen"
label = "both frozen, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-adapting"
label = "both adapting, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-thresholds-adapting"
label = "thresholds adapting, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-synapses-adapting"
label = "synapses adapting, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-frozen"
label = "both frozen, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-adapting"
label = "both adapting, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-thresholds-adapting"
label = "thresholds adapting, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-synapses-adapting"
label = "synapses adapting, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-frozen"
label = "both frozen, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-adapting"
label = "both adapting, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-thresholds-adapting"
label = "thresholds adapting, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-synapses-adapting"
label = "synapses adapting, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-frozen"
label = "both frozen, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-falandays-construction"
mechanism_key = "pong-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "pong_mixed"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[evaluation]
blocks = 32
trials_per_block = 4
warmup = 0
construction_scope = "block"
root_seed = 2026101201
seed_partition = "initialisation-plasticity-comparison-v1"

[numerics]
dtype = "float64"
fast_math = false
reduction = "ordered"
rng = "philox-host-v1"
```


### falandays-tracking-scale.toml

```toml
format = "brainlesslab-plan"
format_version = 4
id = "falandays-tracking-scale"
operation = "sweep"
question = "How do recurrent scale and local adaptation interact across Falandays and SORN?"
version = "1"
evidence = "planned"
diagnostic = false

[[targets]]
id = "s-0.03-both-adapting"
label = "both adapting, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-thresholds-adapting"
label = "thresholds adapting, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-synapses-adapting"
label = "synapses adapting, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-both-frozen"
label = "both frozen, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.03
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-adapting"
label = "both adapting, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-thresholds-adapting"
label = "thresholds adapting, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-synapses-adapting"
label = "synapses adapting, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-frozen"
label = "both frozen, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.1
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-adapting"
label = "both adapting, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-thresholds-adapting"
label = "thresholds adapting, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-synapses-adapting"
label = "synapses adapting, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-frozen"
label = "both frozen, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 0.3
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-adapting"
label = "both adapting, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-thresholds-adapting"
label = "thresholds adapting, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-synapses-adapting"
label = "synapses adapting, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-frozen"
label = "both frozen, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 1.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-adapting"
label = "both adapting, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-thresholds-adapting"
label = "thresholds adapting, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-synapses-adapting"
label = "synapses adapting, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-frozen"
label = "both frozen, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-falandays-construction"
mechanism_key = "tracking-falandays-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "falandays"

[targets.composition.node.parameters]
port_wiring = "fixed_degree"
link_p = 0.1
input_weight = 1.875
weight_init_mode = "excitatory"
recurrent_init_scale = 3.0
lrate_wmat = 1.0
lrate_targ = 0.01

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[evaluation]
blocks = 32
trials_per_block = 4
warmup = 0
construction_scope = "block"
root_seed = 2026101201
seed_partition = "initialisation-plasticity-comparison-v1"

[numerics]
dtype = "float64"
fast_math = false
reduction = "ordered"
rng = "philox-host-v1"
```


### sorn-pong-scale.toml

```toml
format = "brainlesslab-plan"
format_version = 4
id = "sorn-pong-scale"
operation = "sweep"
question = "How do recurrent scale and local adaptation interact across Falandays and SORN?"
version = "1"
evidence = "planned"
diagnostic = false

[[targets]]
id = "s-0.03-both-adapting"
label = "both adapting, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-thresholds-adapting"
label = "thresholds adapting, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-synapses-adapting"
label = "synapses adapting, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-both-frozen"
label = "both frozen, scale 0.03"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-adapting"
label = "both adapting, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-thresholds-adapting"
label = "thresholds adapting, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-synapses-adapting"
label = "synapses adapting, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-frozen"
label = "both frozen, scale 0.1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-adapting"
label = "both adapting, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-thresholds-adapting"
label = "thresholds adapting, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-synapses-adapting"
label = "synapses adapting, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-frozen"
label = "both frozen, scale 0.3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-adapting"
label = "both adapting, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-thresholds-adapting"
label = "thresholds adapting, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-synapses-adapting"
label = "synapses adapting, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-frozen"
label = "both frozen, scale 1"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-adapting"
label = "both adapting, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-thresholds-adapting"
label = "thresholds adapting, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-synapses-adapting"
label = "synapses adapting, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-frozen"
label = "both frozen, scale 3"
pairing_key = "pong-comparison-worlds"
construction_key = "pong-sorn-construction"
mechanism_key = "pong-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "pong"

[targets.composition.task.options]

[evaluation]
blocks = 32
trials_per_block = 4
warmup = 0
construction_scope = "block"
root_seed = 2026101201
seed_partition = "initialisation-plasticity-comparison-v1"

[numerics]
dtype = "float64"
fast_math = false
reduction = "ordered"
rng = "philox-host-v1"
```


### sorn-tracking-scale.toml

```toml
format = "brainlesslab-plan"
format_version = 4
id = "sorn-tracking-scale"
operation = "sweep"
question = "How do recurrent scale and local adaptation interact across Falandays and SORN?"
version = "1"
evidence = "planned"
diagnostic = false

[[targets]]
id = "s-0.03-both-adapting"
label = "both adapting, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-thresholds-adapting"
label = "thresholds adapting, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-synapses-adapting"
label = "synapses adapting, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.03-both-frozen"
label = "both frozen, scale 0.03"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.03
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-adapting"
label = "both adapting, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-thresholds-adapting"
label = "thresholds adapting, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-synapses-adapting"
label = "synapses adapting, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.1-both-frozen"
label = "both frozen, scale 0.1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.1
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-adapting"
label = "both adapting, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-thresholds-adapting"
label = "thresholds adapting, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-synapses-adapting"
label = "synapses adapting, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-0.3-both-frozen"
label = "both frozen, scale 0.3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 0.3
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-adapting"
label = "both adapting, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-thresholds-adapting"
label = "thresholds adapting, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-synapses-adapting"
label = "synapses adapting, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-1-both-frozen"
label = "both frozen, scale 1"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 1.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-adapting"
label = "both adapting, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-thresholds-adapting"
label = "thresholds adapting, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_weights" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-synapses-adapting"
label = "synapses adapting, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = []

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.0

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[[targets]]
id = "s-3-both-frozen"
label = "both frozen, scale 3"
pairing_key = "tracking-comparison-worlds"
construction_key = "tracking-sorn-construction"
mechanism_key = "tracking-sorn-mechanism"
controller = "reservoir"
interventions = [
    { tick = 1, verb = "freeze_plasticity" },
]

[targets.composition]
count = 64
input_gain = 1

[targets.composition.node]
kind = "sorn"

[targets.composition.node.parameters]
inhibitory_fraction = 0.2
p_input = 0.11320754716981132
p_output = 0.11320754716981132
ee_row_sum = 3.0
eta_stdp = 0.001
eta_ip = 0.001

[targets.composition.task]
kind = "tracking"

[targets.composition.task.options]

[evaluation]
blocks = 32
trials_per_block = 4
warmup = 0
construction_scope = "block"
root_seed = 2026101201
seed_partition = "initialisation-plasticity-comparison-v1"

[numerics]
dtype = "float64"
fast_math = false
reduction = "ordered"
rng = "philox-host-v1"
```
