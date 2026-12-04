# Cross-model baselines: closed-loop control and dynamical capacity

## Question

How do locally adapting reservoirs (`falandays`, `sorn`) compare against canonical unplastic (`esn`) and spiking (`lif` static and plastic) baselines across closed-loop physical control (`tracking`, `pong`) and offline-decoded dynamical capacity (`narma10`, `linear_memory_capacity`) under shared worlds, matched six-connection ports and CPU64 arithmetic?

## Interpretation

- Closed-loop physical control and offline scalar dynamical capacity rank these four reservoir families differently.
- Unplastic ESN (`N = 64`, `leak_rate = 0.3`) leads Tracking (`+0.6428` at `sr = 0.5`; `+0.5302` at `sr = 0.9`), NARMA-10 (`+0.4708` at `sr = 0.9`) and Linear Memory Capacity (`6.8571` at `sr = 0.9`), with a within-family reversal favouring `sr = 0.5` on Tracking and `sr = 0.9` on scalar dynamical tasks.
- Binary-spiking SORN (`ee_row_sum = 0.1`) leads Pong (`0.7039` frozen, `0.6109` adapting) and achieves clear above-null Tracking (`0.4258` adapting) despite modest linear memory (`~0.75`, decaying by lag 4).
- Adapting Falandays (`recurrent_init_scale = 0.3`) clearly beats fully frozen Falandays on Tracking (`+0.1543`) and Pong (`+0.1977`), but local adaptation lowers NARMA-10 decoding (`-0.0496`) by reducing scalar-input firing to `0.1%`.
- Under shared `input_gain = 1.0` and default `LIFConfig` (`v_thresh = 1.0`, `tau_m = 20.0`, `input_scale = 1.0`), LIF stays near the random-action null on Tracking and Pong and completely sub-threshold (`0.0%` spikes) on NARMA-10 and Linear Memory Capacity.
- All 2,304 trials across the four attached records completed with zero failures. Results are exploratory reference baselines at declared operating points.

## Next action

Run an explicit input-gain and threshold-regime calibration sweep for spiking LIF reservoirs across both closed-loop and scalar dynamical tasks, and compare matched-activity regimes on a fresh seed partition.
