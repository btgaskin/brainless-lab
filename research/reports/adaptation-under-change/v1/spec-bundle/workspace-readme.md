# Adaptation under change: rule reversals, timed freezing and structural lesions

## Question

When a task or network changes mid-trial — through hidden rule reversals, timed weight freezing or sudden structural node lesions — when does unsupervised local homeostasis help, and when does three-factor reward modulation (`rstdp`) make a difference?

This workspace runs four paired CPU64 plans (`N = 64` nodes, covered fixed-degree ports with six connections per port, disjoint seed partition `adaptation-under-change-v1`, 16 independent wiring blocks × 4 full-reset trials per condition, 2,816 total trials):

1. `plans/reversal-single.toml`: `reversal_adaptation` (`num_reversals = 1`) across Falandays, SORN, unsupervised LIF (`stdp_on = true`, `homeostasis_on = true`), three-factor R-STDP (`eta_rstdp = 0.04`, `plastic_inputs = true`, `homeostasis_on = true`) and unplastic ESN (`spectral_radius = 0.9`).
2. `plans/reversal-double.toml`: `reversal_adaptation` (`num_reversals = 2`, `reversal_range = [24, 72]`) across the same five models.
3. `plans/tracking-interventions.toml`: `tracking` (2,000 ticks) testing timed weight freezing at tick 500 on Falandays (scales `0.3` and `1.0`) and mid-trial 25% node lesions at tick 1,000 across Falandays (adapting and frozen), SORN, LIF (plastic and static), R-STDP and ESN.
4. `plans/pong-interventions.toml`: `pong` (7,200 ticks) testing timed weight freezing at tick 1 and tick 1,800 and mid-trial 25% node lesions at tick 3,600 across Falandays (`scale = 0.3`), SORN, R-STDP and ESN.

## Interpretation

- **Hidden rule reversals (`reversal_adaptation`)**: All five models remain near analytic chance (`0.50`) on both single and double reversals across 16 post-reversal rounds. Neither unsupervised plasticity nor three-factor R-STDP outperforms static ESN or unsupervised LIF when effector readout masks remain fixed.
- **Timed weight freezing (`tracking` and `pong`)**: On Tracking at Falandays scale `1.0`, freezing weights at tick 500 recovers `+0.410` `[+0.339, +0.485]` over tick-1 freezing and matches always-adapting (`+0.018` `[−0.042, +0.076]`), directly supporting the operating-range hypothesis from the earlier scale comparison. At scale `0.3`, tick-1 freezing remains highest (`0.521`), and 500 ticks of initial synaptic adaptation already account for most of the drop toward always-adapting (`0.363`). Pong shows the same directional ordering for Falandays scale `0.3`, with wider intervals spanning zero.
- **Mid-trial 25% node lesions (`tracking` and `pong`)**: On Tracking at Falandays scale `0.3`, active synaptic plasticity buffers the relative lesion loss compared with tick-1 frozen weights (difference-in-differences `+0.035` `[+0.010, +0.060]`), though frozen weights retain higher absolute `track_score`. On Pong, lesioning 25% of nodes at tick 3,600 *raises* adapting Falandays `hit_rate` by `+0.039` `[+0.009, +0.070]`. SORN is insensitive to lesions on both tasks; default spiking LIF and R-STDP sit near floor on Tracking (`~0.001–0.002`) and near `0.26` on Pong.
- **Evidence boundary**: All results are exploratory task outcomes on 64-node reservoirs. Tracking and Pong report native uncalibrated outcomes; reversal tasks retain automatic analytic chance calibration.

## Next action

Test whether adding a plastic effector readout layer enables three-factor R-STDP to track hidden rule reversals above chance, calibrate spiking input gain for LIF and R-STDP on Tracking, and record firing-rate and weight trajectories across timed-freeze and lesion boundaries to verify the mechanism behind the Falandays Pong lesion gain.
