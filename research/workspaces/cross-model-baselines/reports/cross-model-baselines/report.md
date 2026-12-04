# Cross-model baselines: closed-loop control and dynamical capacity

## Findings and summary

Closed-loop physical control and offline-decoded dynamical capacity do not rank these reservoir families in the same order. Across 64-node reservoirs with matched six-connection ports under strict CPU64 arithmetic, unplastic Echo State Networks (ESN) dominate scalar memory and nonlinear prediction, whereas binary-spiking SORN matches or exceeds ESN on Pong despite having almost nine times lower linear memory capacity.

Within single families, parameter and plasticity settings also reverse direction across tasks. A lower spectral radius (`0.5` versus `0.9`) raises ESN Tracking scores by `+0.113` while lowering both NARMA-10 (`-0.015`) and Linear Memory Capacity (`-0.404`). Enabling local adaptation in Falandays improves Tracking (`+0.154`) and Pong (`+0.198`) relative to fully frozen Falandays, yet lowers NARMA-10 decoding (`-0.050`) by driving scalar-input activity near silence.

Under shared unit input gain and default membrane parameters, the spiking Leaky Integrate-and-Fire (LIF) baselines remain near the random-action null on Tracking and Pong and completely sub-threshold (zero spikes) on NARMA-10 and Linear Memory Capacity. All 2,304 trials across the four plans completed with zero failures; the results are exploratory baselines on fresh seed streams and do not establish general competence or biological equivalence.

## Motivation and question

BrainlessLab evaluates locally adapting reservoirs (`falandays` and `sorn`) alongside canonical reference models (`esn` and `lif`) inside one shared execution and seed-pairing protocol. Without cross-model baselines on identical task worlds, it is difficult to tell whether a task score reflects local adaptation, fixed recurrent dynamics or task-specific sensory-motor structure.

This study asks one bounded question: how do locally adapting reservoirs (`falandays`, `sorn`) compare against unplastic continuous-rate (`esn`) and spiking (`lif` static and plastic) baselines across two closed-loop physical control tasks (`tracking`, `pong`) and two offline-decoded dynamical capacity tasks (`narma10`, `linear_memory_capacity`)?

## Closed-loop physical control

Tracking scores angular alignment between a moving stimulus and a two-effector agent over 2,000 ticks (`track_score`, bounded above by `1.0`). Pong scores paddle interception over 7,200 ticks (`hit_rate`, bounded above by `1.0`). Each condition ran across 16 independent wiring blocks with four full-reset trials per block on paired world streams, evaluated against fresh 1,024-trajectory CPU64 random-action calibrations (`+0.0038 [-0.0026, +0.0105]` on Tracking; `+0.2646 [+0.2598, +0.2696]` on Pong).

{{view:closed-loop-baselines}}

On Tracking, `esn-sr05` achieves the highest mean raw `track_score` at `+0.6428 [+0.5304, +0.7467]` (normalised `+0.6414 [+0.5256, +0.7468]`), followed by `esn-sr09` at `+0.5302 [+0.4245, +0.6375]` (normalised `+0.5284`). The paired contrast `esn-sr09 - esn-sr05` is `-0.1126 [-0.2115, -0.0200]`, showing that faster recurrent decay favours Tracking under these direct ports. SORN reaches `+0.4258 [+0.3287, +0.5210]` adapting and `+0.3962 [+0.2727, +0.5070]` frozen (paired difference `+0.0296 [-0.0801, +0.1273]`). Falandays reaches `+0.2470 [+0.1623, +0.3249]` adapting versus `+0.0927 [+0.0030, +0.2100]` frozen, a paired adaptation gain of `+0.1543 [+0.0583, +0.2442]`. Both LIF conditions remain indistinguishable from the random-action null (`-0.0035` static; `-0.0028` plastic).

On Pong, SORN leads in raw `hit_rate`: `sorn-frozen` reaches `0.7039 [0.5844, 0.8164]` (normalised `+0.5974 [+0.4279, +0.7506]`) and `sorn-adapting` reaches `0.6109 [0.5489, 0.6719]` (normalised `+0.4709`). The paired difference `sorn-adapting - sorn-frozen` is `-0.0930 [-0.1947, +0.0085]`, spanning zero narrowly while matching the direction observed at excitatory row-sum budget `0.1` in the companion recurrent-scale study. Unplastic ESN reaches `0.5668 [0.4497, 0.6839]` at `sr = 0.5` and `0.5274 [0.4279, 0.6286]` at `sr = 0.9` (paired difference `-0.0394 [-0.1146, +0.0293]`). Adapting Falandays reaches `0.4297 [0.3912, 0.4709]` (normalised `+0.2245`), exceeding fully frozen Falandays (`0.2320 [0.2108, 0.2595]`, normalised `-0.0443`) by `+0.1977 [+0.1498, +0.2424]`. Because `falandays-frozen` disables both synaptic and activity-target adaptation (`learn_on = false`), its drop relative to `falandays-adapting` reflects the loss of homeostatic threshold control at `recurrent_init_scale = 0.3` rather than an advantage of synaptic plasticity alone. On Pong, enabling STDP and homeostasis in `lif-plastic` raises raw `hit_rate` by `+0.0412 [+0.0126, +0.0717]` over `lif-static` (`0.2553` versus `0.2141`), bringing it up to the random-action baseline (`normalised = -0.0127 [-0.0504, +0.0264]`).

{{view:closed-loop-outcomes}}

## Offline-decoded dynamical capacity

NARMA-10 tests tenth-order nonlinear temporal prediction from a scalar drive $u_t \sim \mathcal{U}(0, 0.5)$ over 300 ticks after a 50-tick washout, scored offline as $1 - \mathrm{NRMSE}$. Linear Memory Capacity tests linear reconstruction of delayed scalar inputs $u_{t-k}$ ($u_t \sim \mathcal{U}(-1, 1)$) across lags $k = 1 \dots 24$ over 300 ticks after a 50-tick washout, scored offline as Jaeger's $\mathrm{MC} = \sum_{k=1}^{24} r^2(k)$. Each condition ran across eight independent wiring blocks with ten full-reset trials per block, split into four fit, two validation and four evaluation whole trials. Feature standardisation used fit trials only, ridge regularisation was tuned on validation trials only, and evaluation trials stayed untouched by fitting and by the shifted-target permutation null. Offline decoder labels never enter the online reservoir loop.

{{view:dynamical-capacity}}

Continuous-rate ESN dominates both dynamical benchmarks by a wide margin. On NARMA-10, `esn-sr09` scores `+0.4708 [+0.4411, +0.4968]` and `esn-sr05` scores `+0.4563 [+0.4323, +0.4776]`, far above their shifted-target nulls (`-0.1025` and `-0.1018`). Unlike on Tracking, higher spectral radius helps: `esn-sr09 - esn-sr05` is `+0.0145 [+0.0076, +0.0219]`. On Linear Memory Capacity, `esn-sr09` reaches `6.8571 [6.7182, 7.0214]` (null `0.4049`) and `esn-sr05` reaches `6.4528 [6.2400, 6.6559]` (null `0.5718`), with paired contrast `+0.4043 [+0.2619, +0.5788]`.

Binary-spiking SORN clears its shifted-target null on both tasks, though at much lower capacity than ESN. On NARMA-10, `sorn-frozen` scores `+0.0837 [+0.0427, +0.1130]` and `sorn-adapting` scores `+0.0661 [+0.0181, +0.0986]` against nulls near `-0.051`; local adaptation slightly reduces decoded NARMA-10 accuracy (`-0.0176 [-0.0261, -0.0097]`). On Linear Memory Capacity, `sorn-adapting` reaches `0.7565 [0.5293, 0.9543]` and `sorn-frozen` reaches `0.7402 [0.4596, 0.9807]` against nulls near `0.21–0.23` (paired difference `+0.0163 [-0.0357, +0.0852]`).

Falandays shows weak scalar dynamical capacity under these single-channel drives. On NARMA-10, `falandays-frozen` scores `-0.0013 [-0.0427, +0.0262]` against its shifted null `-0.0492 [-0.0912, -0.0195]` (mean post-washout active fraction `0.9%`), whereas `falandays-adapting` drops to `-0.0508 [-0.0964, -0.0184]`, matching its null (`-0.0494`) as activity falls to `0.1%` (paired difference `-0.0496 [-0.0633, -0.0379]`). On Linear Memory Capacity, both Falandays variants sit just above their shifted nulls (`0.2251` adapting versus `0.1500` null; `0.2225` frozen versus `0.1169` null).

Both LIF conditions are completely silent (`0.0%` non-zero post-washout spikes) on both scalar tasks, yielding `MC = 0.0000` and NARMA-10 scores (`-0.0473`) identical to the shifted null. This outcome follows directly from the default LIF membrane equation: with `v_rest = 0`, `v_thresh = 1.0`, `tau_m = 20.0` and `input_scale = 1.0`, a scalar drive in `[0, 0.5]` has fixed point $v_\infty \le 0.5 < 1.0$, and a low-pass filtered zero-mean drive in `[-1, 1]` never reaches threshold within 300 ticks, even with homeostatic threshold decay (`eta_ip = 0.002`, `target_rate = 0.1`).

{{view:memory-capacity-curves}}

The per-lag memory decay curves explain the capacity gap cleanly. ESN starts near $r^2(1) \approx 0.95$ and retains readable signal past lag 20 ($r^2(24) > 0.12$), with `sr = 0.9` consistently above `sr = 0.5` across intermediate lags. SORN starts near $r^2(1) \approx 0.50$ and decays to baseline by lag 4. Falandays starts near $r^2(1) \approx 0.09$ and decays by lag 3. Default LIF remains identically zero at every lag.

{{view:dynamical-outcomes}}

## Paired contrasts and interpretation

Viewing all four tasks together clarifies two methodological boundaries. First, closed-loop motor control through fixed-degree direct ports and offline linear/nonlinear scalar decoding measure distinct dynamical properties. SORN's binary E/I population performs strongly on Pong (`0.61–0.70` hit rate) and respects Tracking (`0.40–0.43` track score) with fewer than four ticks of linear input memory. Conversely, ESN's high linear memory (`6.5–6.9`) and NARMA-10 accuracy (`0.46–0.47`) come from continuous `tanh` states that remain `99.8–100%` active on scalar inputs, without guaranteeing dominance on Pong.

Second, shared unit input gain (`input_gain = 1.0`) is not regime-equivalent across model equations. Continuous `tanh` units respond smoothly to arbitrarily small scalar drives, SORN initialises thresholds uniformly in `[0, 0.5]`, Falandays uses `input_weight = 1.875` with threshold `2.0`, and default LIF requires sustained input above `1.0` to spike at all. Comparing uncalibrated spiking LIF against continuous rate reservoirs under unit gain therefore exposes a genuine operating-regime mismatch rather than an upper limit on LIF capability.

{{view:paired-contrasts}}

## Protocol, provenance and limitations

All runs executed on CPU64 (`float64`, ordered reductions, `philox-host-v1`, `N = 64` nodes, `input_gain = 1.0`) using the fresh disjoint seed partition `cross-model-baselines-v1` (root seeds `5101–5104`, distinct from calibration seeds `95101–95102` and prior studies). Every sensory receptor and motor effector connected to six nodes (`port_wiring = "fixed_degree"` with `link_p = 0.1` in Falandays; `p_input = p_output = 6/53` across 53 excitatory nodes in SORN; `port_mode = "fixed_degree"` and `port_degree = 6` in ESN and LIF). Within each task, all eight conditions shared identical world seeds per `(block, trial)`, and within each model family the two variants shared identical per-block construction seeds and drive streams.

Two limitations bound interpretation. First, `narma10` and `linear_memory_capacity` records persist summary and seed provenance on disk while `analyses/analyse.py` re-executes the exact submitted plans with `recording = "rc_states"` to run `decode_continuous`, asserting exact trial-by-trial `(world_seed, wiring_id, status)` agreement with the attached records. Second, each model family was evaluated at prespecified reference settings (`recurrent_init_scale = 0.3` for Falandays, `ee_row_sum = 0.1` for SORN, `leak_rate = 0.3` for ESN, and default thresholds/gains for LIF) rather than per-task tuned hyperparameters. Results describe those declared operating points only.
