# Diagnostic workflow protocol

This separate workspace checks authoring, execution, attachment, analysis and reporting.
It uses the same four task interfaces and four weight/target adaptation combinations
as the scientific study, with four nodes, scales 0.1 and 1, two wiring blocks and one
reset trial per block. Root seed is 2026100800 and partition is
`initialisation-plasticity-smoke-v1`.

Every plan is explicitly diagnostic. Physical-task horizons are six ticks. Delayed cue
retains its complete default episode protocol, with a maximum horizon of 144 ticks.
Physical-task diagnostic outcomes have no empirical calibration. Delayed cue retains
its declared analytic chance reference.

These small records test the software workflow. The scientific workspace separately
declares eight blocks, four trials, full physical horizons and its own development seeds.
Smoke records must remain outside the scientific report's selection.

No simulations have started. Execute these plans only when the user resumes that work.
