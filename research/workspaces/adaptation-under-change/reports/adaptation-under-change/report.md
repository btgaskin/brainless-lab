# Adaptation under change: rule reversals, timed freezing and structural lesions

## Findings and surprises

Local adaptation helps a reservoir reach and defend a viable operating regime, but it does not confer general flexibility under every form of mid-trial change. Across 44 paired conditions and 2,816 completed trials on 64-node reservoirs, three distinct results emerge.

First, timed weight freezing directly confirms the operating-range hypothesis on Tracking for Falandays at initial recurrent scale `1.0`. Freezing synaptic weights from tick 1 collapses raw `track_score` to `0.075` `[0.028, 0.127]`. Allowing 500 ticks of initial synaptic adaptation before freezing raises `track_score` to `0.485` `[0.398, 0.574]`, a paired gain of `+0.410` `[+0.339, +0.485]` over tick-1 freezing and `+0.018` `[−0.042, +0.076]` relative to always adapting (`0.467`). Once initial adaptation brings the network into a functional regime, continuing synaptic updates for the remaining 1,500 ticks adds no detectable tracking advantage.

Second, structural node lesions produce sharply regime-dependent effects rather than uniform degradation. On Tracking at Falandays scale `0.3`, active synaptic homeostasis reduces the relative loss from a 25% node lesion at tick 1,000 compared with tick-1 frozen weights (paired difference-in-differences `+0.035` `[+0.010, +0.060]`), although frozen weights still keep a higher absolute `track_score` (`0.481` vs `0.358`). On Pong, a 25% node lesion at tick 3,600 *increases* adapting Falandays `hit_rate` by `+0.039` `[+0.009, +0.070]` (from `0.478` to `0.517`).

Third, none of the five fixed-readout architectures adapts reliably above analytic chance (`0.50`) on hidden single or double rule reversals (`reversal_adaptation`). Three-factor reward modulation (`rstdp`, with `eta_rstdp = 0.04` and `plastic_inputs = true`) does not outperform unsupervised spiking LIF (`stdp_on = true`, `homeostasis_on = true`) or unplastic ESN (`spectral_radius = 0.9`). Every paired contrast between plastic models and ESN spans zero on both reversal protocols.

All 2,816 trials across four plans completed with zero failures under strict CPU64 ordered arithmetic (`philox-host-v1`). These are exploratory task results; they characterise specific 64-node compositions rather than general biological plasticity or cognitive capability.

## Motivation

The preceding recurrent-scale study (`initialisation-plasticity-comparison`) left a clear mechanism question open: when synaptic adaptation improves a poorly initialised network, does it act mainly during an early transient to establish a useful operating range, or does continuing adaptation keep helping throughout the trial? That study also tested fixed environments without mid-trial shocks.

This study probes three forms of mid-trial change under shared worlds and covered fixed-degree ports (six connections per sensory and output port):

- hidden binary cue-to-action rule reversals (`reversal_adaptation`, single and double reversals), comparing unsupervised homeostasis against three-factor reward modulation (`rstdp`) and an unplastic rate control (`esn`);
- timed weight freezing (`freeze_weights`) after an initial transient (`tick = 500` on Tracking; `tick = 1,800` on Pong) against always-adapting and frozen-from-start (`tick = 1`) baselines;
- sudden 25% structural node removal (`lesion_nodes`) at the trial midpoint (`tick = 1,000` on Tracking; `tick = 3,600` on Pong).

## Hidden rule reversals

In `reversal_adaptation`, each 96-round trial delivers an 8-tick binary cue, an 8-tick response window and an 8-tick feedback phase (`2,304` total ticks). The hidden cue-to-action mapping flips once (`reversal_range = [32, 64]`) or twice (`reversal_range = [24, 72]`), and `adaptation_accuracy` scores the 16 rounds following each reversal against analytic chance (`0.50`, upper bound `1.0`). Only `rstdp` consumes the task's scalar reward modulator (`+1` on correct rounds, `−1` on errors) via its decaying eligibility traces on recurrent and sensory weights.

{{view:reversal-comparison}}

Across 16 independent wiring blocks, every model remains clustered near chance:

- **Single reversal (`num_reversals = 1`)**: Falandays scores `0.485` `[0.423, 0.553]` (null-adjusted `−0.029`), SORN `0.509` `[0.444, 0.568]` (`+0.018`), unsupervised LIF `0.473` `[0.446, 0.500]` (`−0.055`), R-STDP `0.454` `[0.410, 0.501]` (`−0.092`), and static ESN `0.486` `[0.407, 0.566]` (`−0.027`).
- **Double reversal (`num_reversals = 2`)**: Falandays scores `0.476` `[0.449, 0.505]` (null-adjusted `−0.049`), SORN `0.497` `[0.477, 0.518]` (`−0.006`), unsupervised LIF `0.516` `[0.500, 0.533]` (`+0.032`), R-STDP `0.505` `[0.482, 0.526]` (`+0.010`), and static ESN `0.502` `[0.480, 0.526]` (`+0.005`).

The focal paired contrast `R-STDP − LIF (unsupervised)` is `−0.019` `[−0.074, +0.041]` on single reversal and `−0.011` `[−0.029, +0.007]` on double reversal. Every paired contrast against static ESN spans zero in both plans. Although LIF's double-reversal raw interval sits marginally at `[0.500, 0.533]`, its paired contrast against static ESN (`+0.014` `[−0.006, +0.035]`) includes zero and its single-reversal accuracy is `0.473`, consistent with sampling variation near chance across ten model-by-task cells.

This negative result isolates an architectural boundary. In the current `rstdp` implementation, three-factor modulation updates excitatory recurrent weights and sensory input weights, while the effector readout mask remains fixed and random. Under that fixed readout projection, scalar reward modulation at `eta_rstdp = 0.04` does not remap a hidden cue-to-action inversion within 16 post-reversal rounds.

## Timed weight freezing

The timed-freezing plans directly separate early operating-range formation from continuing synaptic plasticity. All Falandays conditions retain intrinsic target adaptation (`lrate_targ = 0.01`) while varying when recurrent weight updates stop (`freeze_weights` at tick `1`, tick `500` on Tracking, tick `1,800` on Pong, or never).

{{view:timed-freezing}}

On Tracking (`2,000` ticks), the two Falandays initial recurrent scales show opposite baseline regimes and complementary timed-freezing behaviour:

- **Falandays scale `1.0`**: Always adapting achieves native `track_score` `0.467` `[0.377, 0.557]`, whereas tick-1 freezing fails at `0.075` `[0.028, 0.127]` (paired contrast `freeze t=1 − adapting` = `−0.392` `[−0.456, −0.322]`). Freezing weights at tick `500` achieves `0.485` `[0.398, 0.574]`, outperforming tick-1 freezing by `+0.410` `[+0.339, +0.485]` and matching always adapting (`+0.018` `[−0.042, +0.076]`).
- **Falandays scale `0.3`**: Tick-1 freezing starts inside a productive regime and scores `0.521` `[0.429, 0.619]`, exceeding always adapting (`0.363` `[0.266, 0.460]`) by `+0.158` `[+0.064, +0.257]`. Freezing at tick `500` scores `0.390` `[0.290, 0.484]`, which sits below tick-1 freezing (`−0.131` `[−0.204, −0.055]`) and slightly above always adapting (`+0.027` `[−0.025, +0.079]`).

Taken together, the two scales give a sharp mechanistic answer. At scale `1.0`, the entire benefit of synaptic plasticity on Tracking occurs during the first 500 ticks as weights move into a working regime; continuing synaptic updates thereafter is unnecessary. At scale `0.3`, where initial weights already work well, the first 500 ticks of synaptic adaptation already pull the network most of the way down toward the always-adapting basin, and stopping updates at tick 500 yields at most a modest recovery.

On Pong (`7,200` ticks), Falandays at scale `0.3` preserves the same ordering in native `hit_rate`: `freeze t=1` (`0.531` `[0.486, 0.581]`), `freeze t=1800` (`0.498` `[0.464, 0.529]`), and `intact` always adapting (`0.478` `[0.432, 0.525]`). With 16 wiring blocks, each paired Pong freezing contrast spans zero (`freeze t=1 − intact`: `+0.053` `[−0.000, +0.107]`; `freeze t=1800 − intact`: `+0.020` `[−0.011, +0.051]`; `freeze t=1800 − freeze t=1`: `−0.033` `[−0.076, +0.009]`). SORN (`0.403–0.421`) and R-STDP (`0.257–0.264`) show negligible sensitivity to tick-1 or tick-1,800 weight freezing on Pong, with all paired contrasts close to zero.

## Mid-trial structural node lesions

At the midpoint of each trial (`tick = 1,000` on Tracking; `tick = 3,600` on Pong), `lesion_nodes` permanently silences 25% of reservoir nodes (16 of 64 units) for the remaining half of the episode. Paired intact and lesioned runs share the exact same wiring block, initial state, world stream and noise tape prior to the lesion tick.

{{view:lesion-recovery}}

On Tracking (`track_score`), mid-trial lesions distinguish buffering from absolute performance:

- **Falandays scale `0.3`**: Always-adapting networks lose almost nothing after the lesion (`0.363` to `0.358`; paired difference `−0.005` `[−0.032, +0.020]`), whereas tick-1 frozen networks drop reliably (`0.521` to `0.481`; `−0.040` `[−0.069, −0.015]`). The paired difference-in-differences contrast (`adapting − frozen` lesion impact) is `+0.035` `[+0.010, +0.060]`. Active synaptic adaptation therefore cushions the relative shock at scale `0.3`, yet the lesioned frozen network still outperforms the lesioned adapting network in absolute score (`0.481` vs `0.358`).
- **Falandays scale `1.0`**: Both adapting (`0.467` to `0.412`; `−0.055` `[−0.097, −0.013]`) and tick-1 frozen (`0.075` to `0.029`; `−0.046` `[−0.087, −0.002]`) networks lose comparable score after the lesion (difference-in-differences `−0.009` `[−0.061, +0.044]`).
- **SORN and static ESN**: Adapting SORN shows no lesion drop (`0.232` to `0.235`; `+0.003` `[−0.022, +0.027]`). Static ESN retains a strong baseline and shows a small, uncertain drop (`0.441` to `0.417`; `−0.025` `[−0.079, +0.026]`), showing that moderate redundancy alone provides partial lesion tolerance without any plasticity.
- **Spiking LIF and R-STDP**: Under default spiking gain (`input_scale = 1.0`, `v_thresh = 1.0`, `tau_m = 20.0`), plastic LIF (`0.0015`), static LIF (`0.0007`) and R-STDP (`0.0022`) all remain near zero on Tracking. Their lesion contrasts (`−0.0003` to `−0.0002`) are therefore floor-bounded and do not test active spiking recovery on Tracking.

On Pong (`hit_rate`), the surprise is Falandays at scale `0.3`: silencing 25% of nodes at tick `3,600` *raises* mean hit rate from `0.478` to `0.517`, a paired increase of `+0.039` `[+0.009, +0.070]`. SORN (`0.421` to `0.426`; `+0.005` `[−0.030, +0.041]`), R-STDP (`0.264` to `0.259`; `−0.005` `[−0.019, +0.009]`) and static ESN (`0.475` to `0.452`; `−0.023` `[−0.072, +0.016]`) all have intervals spanning zero. One plausible hypothesis for the Falandays Pong lesion gain is that removing 25% of excitatory recurrent units trims excess recurrent drive in an adapting network — consistent with the lower-scale advantage observed in `initialisation-plasticity-comparison` — but confirming that mechanism requires recording firing rates and recurrent weight norms across the lesion boundary.

## Construction, calibration and uncertainty

All four plans use fresh declared worlds from the disjoint seed partition `adaptation-under-change-v1` (root seeds `5201`–`5204`), 16 independent wiring blocks per condition, four full-reset trials per block, `N = 64` nodes and covered fixed-degree ports (six connections per port; SORN uses `p_input = p_output = 6 / 53` across its 53 excitatory nodes to match six expected port links). Within each plan, all models share identical world streams per block and trial; within each model family, intact, frozen and lesioned variants share identical initial wiring and mechanism noise streams.

All runs execute under strict CPU64 ordered arithmetic (`dtype = float64`, `fast_math = false`, `reduction = ordered`, `rng = philox-host-v1`, single CPU thread, batch capacity `64`). For statistical summaries, four reset trials are averaged within each independent wiring block before resampling the 16 blocks 5,000 times with a shared Philox generator (`seed = 520001`). Intervals are pointwise 95% percentile intervals.

Calibration status is reported explicitly by task:

- **Reversal tasks (`reversal-single`, `reversal-double`)**: Automatic analytic chance calibration (`null_mean = 0.5`, `upper_bound = 1.0`) is retained in both records and tables.
- **Tracking and Pong (`tracking-interventions`, `pong-interventions`)**: Outcomes are reported in native task units (`track_score` and `hit_rate`, `calibration_status = calibration_unavailable`). Earlier 1,024-trajectory calibrations in the repository correspond to an earlier runtime source hash and were deliberately not reused.

{{view:outcomes}}

{{view:contrasts}}

## Next questions

Three targeted follow-ups follow directly from these measurements:

1. **Plastic readouts for rule reversals**: Test whether adding a three-factor plastic readout layer enables `rstdp` to track hidden binary reversals above analytic chance, separating recurrent credit-assignment limits from fixed-readout bottlenecks.
2. **Gain-matched spiking baselines on Tracking**: Sweep `input_scale` and `readout_tau` for LIF and R-STDP on Tracking so intact spiking controllers operate well above floor before re-testing mid-trial lesions.
3. **Trajectory diagnostics across intervention boundaries**: Record neural activity, firing rates, thresholds and recurrent weight norms before and after tick-500 freezing and tick-3,600 lesions in Falandays to directly test whether the Pong lesion gain reflects reduced recurrent over-excitation.
