# Construction review of the original study

This is a host-side diagnostic review of the recorded Bernoulli-wiring study,
performed before the fixed-degree default was introduced. It contributes no new
task trials or independent performance evidence.

The review reconstructed 1,408 initial states across twelve scientific records,
using each record's construction seed and model configuration. Construction and
world seeds matched jobs derived from the original plans. The model and evaluation
sources were checked against the captured package archives at the time of review.
Within each paired block, scales and adaptation policies preserve recurrent masks,
sensory weights, output selections, signs and initial membrane/spike/target states.
Only the recurrent multiplier changes the initial weight matrix. Membranes and
spikes start at zero; targets start at one. The recorded runtime restores complete
trial state, and equation/reset tests cover that implementation boundary.

## Port coverage and sensitivity

Tracking block 0 has no downstream node for receptor index 4, the fifth channel.
The first eye's +30-degree offset and the receptor's -44-degree offset produce a
-14-degree bearing. Receptor index 50 in the other eye encodes the same bearing and
has six downstream nodes. Every other Tracking receptor and every output is connected
in the eight recorded wirings. No disconnected sensory/output port was found among
the eight wirings of each other task.

Bernoulli sampling at 64 nodes and probability 0.1 gives 0.9^64 probability of an
empty port, and about 7.05% probability of at least one empty input among 62 channels.
Input connections stay fixed during adaptation. An empty output returns zero through
an explicit denominator guard. The affected block's output populations contain three
and eight nodes, illustrating additional variation in readout population size.

The descriptive primary-contrast sensitivity check retains target adaptation and
compares frozen recurrent weights with adapting weights:

| Initial scale | All eight blocks | Omitting block 0 |
| --- | ---: | ---: |
| 0.1 | 0.138254 | 0.156038 |
| 1 | -0.282007 | -0.263850 |

Omission changes the estimate but preserves the sign at these two anchors. Keep all
eight blocks in the original result; this check explains sensitivity to one wiring.
It does not attribute the wider variability to a single receptor.

The supporting inputs are the original plans, seed/trial tables, summaries and
captured model sources, retained in the report's full run-data supplements and
analysis inputs. The Tracking coarse record is
`tracking-coarse-20261011T133155Z-cc449ad5`. Its block/trial IDs identify the values
used in the table; average trials within each block before calculating the contrast.

## Subsequent construction policy

The fixed-degree policy implemented in ca8d9b8b gives six connections per active
Falandays port at 64 nodes and probability 0.1. It retains random identities and
overlap. Explicit Bernoulli mode preserves the earlier construction law.
No task outcomes from the fixed-degree follow-up are included in this report.
