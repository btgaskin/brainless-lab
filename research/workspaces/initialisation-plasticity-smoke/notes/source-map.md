# Mapping the study to Falandays sources

The model lineage starts with Falandays, Nguyen and Spivey (2021),
[Is prediction nothing more than multi-scale pattern completion of the future?](https://doi.org/10.1016/j.brainres.2021.147578).
The authors provide the language-model notebooks in
[HomeostasisModel](https://github.com/bfalandays/HomeostasisModel/tree/98d18c0736e3e24312e19fe6a7a47f4deb625e97).
The present tasks use motor readouts and binary task outcomes; they extend that lineage.

Falandays, Yoshimi, Warren and Spivey's
[A potential mechanism for Gibsonian resonance](https://doi.org/10.1007/s11571-023-09988-2)
was published online in 2023 and in Cognitive Neurodynamics 18 in 2024.
It applies homeostatic reservoirs to Tracking, Pong and wall avoidance. Its
[OSF repository](https://osf.io/6hqrt/) is the declared source of model code and data.
CartPole and delayed cue are BrainlessLab extensions of the local network mechanism.

## Equations

The current Python model retains leak integration, recurrent drive from previous spikes,
fixed sensory projections, a threshold twice the local target, subtraction of that
threshold after firing, local post-spike error, incoming-weight adjustment across
previously spiking neighbours and target adaptation with a floor of 1.
Default rates are weight adaptation 1 and target adaptation 0.01. Firing at exact
threshold equality follows the maintained Python equation contract and its tests.

The resonance paper's general architecture description specifies initial recurrent
normal weights with mean zero and standard deviation one. The archived BrainlessLab
transcription of its task scripts records task-specific initialisers. These are separate
source descriptions; the transcription is not an author-produced data artefact.

## Settings used here

| Setting | Archived task-source transcription | Current study |
| --- | --- | --- |
| Tracking node count | 200 | 64 |
| Tracking input weight | 0.75 | 1.875 |
| Tracking recurrent initialiser | normal mean 0.75, standard deviation 0.1 on connected edges | normal mean 1.875, standard deviation 0.1, then scale multiplier |
| Tracking target adaptation rate | 0.01 | 0.01 when enabled |
| Pong node count | 500 | 64 |
| Pong input weight | 2.75 | 1.875 |
| Pong recurrent initialiser | 25% normal mean −1, standard deviation 0.1; otherwise normal mean 0, standard deviation 0.2 | same mixture law, then scale multiplier |
| Pong target adaptation rate | 0.1 | 0.01 when enabled |
| Connectivity probability | 0.1 | 0.1 |
| Leak, target floor, threshold multiplier | 0.25, 1, 2 | 0.25, 1, 2 |
| CartPole | additional task interface | Plank Easy pulse encoder, 24 neural frames per action, input gain 8 |
| Delayed cue | additional task interface | transient cue; delays 8, 32 and 128; fixed direct spike readout |

The archived transcription is `test/oracle/authors_falandays.jl` at
[revision d0fc756d4efe23abbad79314574beb0d3500de61](https://github.com/btgaskin/brainless-lab/blob/d0fc756d4efe23abbad79314574beb0d3500de61/test/oracle/authors_falandays.jl).
The current settings come from the retained `analyses/core-presets.toml` and the
captured `FalandaysConfig` and `construct` implementation in every execution record.

Scale 1 denotes each current preset's initial matrix. It therefore has a task-specific
initial distribution. The sweep tests Marc's suggested relationship under these declared
settings. A direct replication of his runs would require his configuration and protocol.
