# Recorded observations, 12 October 2026

All twelve scientific plans completed: 5,632 completed trials, zero failures and
176 cells. Each task contains eleven scales, four adaptation conditions and eight
independent construction blocks with four fully reset trials per block. The separate
smoke workspace retains four records and 64 diagnostic trials.

`analyses/results-final.json` and `analyses/analysis-final.toml` retain the final results
and their procedure. The receipt binds twelve original record manifests, trial/seed
tables, recorded summaries, frozen selections and both refinement dependency closures.
Both recorded refinement selections replayed exactly before execution. The physical
calibration signatures matched; adjusted intervals record zero invalid-denominator draws.

The primary contrast is targets-adapting minus both-adapting in native outcome units.
Pointwise 95% intervals come from 5,000 shared resamples of the eight paired blocks.

- Tracking: scale 0.1 gives 0.138 [0.057, 0.215]; scale 1 gives
  −0.282 [−0.402, −0.154]. The upper-scale mean reversal lies between sampled
  scales 0.5477 and 0.7401; both endpoint intervals span zero.
- Pong: all eleven contrasts are positive, from 0.132 to 0.267. Every pointwise
  interval has a positive lower endpoint, including at zero and unit initial scale.
- CartPole: most primary intervals span zero. At scale 3 the contrast is
  −6.16 [−9.25, −2.91]. Recorded scoring windows are 7–236 world steps.
  The highest cell mean is 23.53; the matching random-action mean is 21.96.
- Delayed cue: most primary intervals span zero. At the selected scale 0.4054,
  targets-adapting accuracy is 0.656 [0.531, 0.781]; its paired advantage is
  0.281 [0.031, 0.531]. The analysis combines the declared delay mixture.

At Tracking scale 0.1, the target effect with weights adapting is
−0.103 [−0.200, −0.011]; the factorial interaction is −0.130 [−0.243, −0.020].
At CartPole scale 1, the target effect with frozen weights is 4.19 [1.16, 8.59].

These are exploratory paired results on the declared development partition. Added
points reuse the same blocks. Confirmation of a selected cell requires independent
seeds. A timed-freezing follow-up addresses continuing adaptation after a common
initial adaptation period.
