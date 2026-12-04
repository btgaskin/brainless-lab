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
