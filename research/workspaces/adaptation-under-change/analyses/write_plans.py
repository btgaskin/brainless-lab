"""Generate the four versioned v4 plans for the adaptation-under-change study."""

from __future__ import annotations

from pathlib import Path

from brainlesslab.plans import write_plan
from brainlesslab.specs import (
    CompositionSpec,
    EvaluationSpec,
    EvaluationTarget,
    Intervention,
    NodeSpec,
    NumericalPolicy,
    Plan,
    TaskSpec,
)

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "plans"
PARTITION = "adaptation-under-change-v1"
NUMERICS = NumericalPolicy(dtype="float64", fast_math=False, reduction="ordered", rng="philox-host-v1")
QUESTION = (
    "When a task or network changes mid-trial through hidden rule reversals, "
    "timed weight freezing or structural node lesions, when does unsupervised "
    "local homeostasis help and when does three-factor reward modulation make a difference?"
)


def falandays_node(scale: float) -> NodeSpec:
    return NodeSpec(
        kind="falandays",
        parameters={
            "port_wiring": "fixed_degree",
            "link_p": 0.1,
            "input_weight": 1.875,
            "weight_init_mode": "excitatory",
            "recurrent_init_scale": scale,
            "lrate_wmat": 1.0,
            "lrate_targ": 0.01,
            "learn_on": True,
        },
    )


def sorn_node() -> NodeSpec:
    return NodeSpec(
        kind="sorn",
        parameters={
            "inhibitory_fraction": 0.2,
            "p_input": 6.0 / 53.0,
            "p_output": 6.0 / 53.0,
            "ee_row_sum": 1.0,
            "eta_stdp": 0.001,
            "eta_ip": 0.001,
            "learn_on": True,
        },
    )


def lif_node(*, plastic: bool) -> NodeSpec:
    return NodeSpec(
        kind="lif",
        parameters={
            "port_mode": "fixed_degree",
            "port_degree": 6,
            "inhibitory_fraction": 0.2,
            "connectivity": 0.1,
            "w_scale": 0.3,
            "inh_scale": 4.0,
            "input_scale": 1.0,
            "stdp_on": plastic,
            "homeostasis_on": plastic,
            "eta_stdp": 0.005,
            "eta_ip": 0.002,
            "learn_on": plastic,
        },
    )


def rstdp_node() -> NodeSpec:
    return NodeSpec(
        kind="rstdp",
        parameters={
            "port_mode": "fixed_degree",
            "port_degree": 6,
            "inhibitory_fraction": 0.2,
            "connectivity": 0.15,
            "w_scale": 0.35,
            "inh_scale": 4.0,
            "input_scale": 1.0,
            "eta_rstdp": 0.04,
            "plastic_inputs": True,
            "homeostasis_on": True,
            "eta_ip": 0.002,
            "learn_on": True,
        },
    )


def esn_node() -> NodeSpec:
    return NodeSpec(
        kind="esn",
        parameters={
            "port_mode": "fixed_degree",
            "port_degree": 6,
            "spectral_radius": 0.9,
            "leak_rate": 0.3,
            "input_scale": 1.0,
            "connectivity": 0.1,
            "learn_on": False,
        },
    )


def build_reversal_plan(plan_id: str, *, num_reversals: int, reversal_range: tuple[int, int], root_seed: int) -> Plan:
    task = TaskSpec(
        kind="reversal_adaptation",
        options={
            "rounds": 96,
            "cue_ticks": 8,
            "delay_ticks": 0,
            "response_ticks": 8,
            "feedback_ticks": 8,
            "reversal_range": reversal_range,
            "num_reversals": num_reversals,
            "scored_post_rounds": 16,
            "feedback_mode": "visible",
        },
    )
    pairing = f"{plan_id}-worlds"
    specs = (
        ("falandays", "Falandays (adapting, scale 0.3)", falandays_node(0.3)),
        ("sorn", "SORN (adapting, budget 1.0)", sorn_node()),
        ("lif", "LIF (unsupervised STDP + IP)", lif_node(plastic=True)),
        ("rstdp", "R-STDP (three-factor + IP)", rstdp_node()),
        ("esn", "ESN (unplastic control, rho=0.9)", esn_node()),
    )
    targets = tuple(
        EvaluationTarget(
            id=tid,
            label=label,
            composition=CompositionSpec(node=node, task=task, count=64, input_gain=1.0),
            pairing_key=pairing,
            construction_key=f"{plan_id}-{tid}-construction",
            mechanism_key=f"{plan_id}-{tid}-mechanism",
            controller="reservoir",
            interventions=(),
        )
        for tid, label, node in specs
    )
    return Plan(
        id=plan_id,
        targets=targets,
        evaluation=EvaluationSpec(
            blocks=16,
            trials_per_block=4,
            warmup=0,
            construction_scope="block",
            root_seed=root_seed,
            seed_partition=PARTITION,
        ),
        numerics=NUMERICS,
        operation="sweep",
        question=QUESTION,
        version="1",
        evidence="planned",
        diagnostic=False,
    )


def build_tracking_plan() -> Plan:
    task = TaskSpec(kind="tracking", options={})
    pairing = "tracking-interventions-worlds"
    targets: list[EvaluationTarget] = []

    for scale_label, scale in (("s0.3", 0.3), ("s1.0", 1.0)):
        node = falandays_node(scale)
        ckey = f"tracking-falandays-{scale_label}-construction"
        mkey = f"tracking-falandays-{scale_label}-mechanism"
        variants = (
            ("adapting", f"Falandays {scale_label}, always adapting", ()),
            (
                "freeze-t1",
                f"Falandays {scale_label}, weights frozen at tick 1",
                (Intervention(tick=1, verb="freeze_weights"),),
            ),
            (
                "freeze-t500",
                f"Falandays {scale_label}, weights frozen at tick 500",
                (Intervention(tick=500, verb="freeze_weights"),),
            ),
            (
                "lesion-t1000",
                f"Falandays {scale_label}, 25% node lesion at tick 1000",
                (Intervention(tick=1000, verb="lesion_nodes", fraction=0.25),),
            ),
            (
                "freeze-t1-lesion-t1000",
                f"Falandays {scale_label}, weights frozen at tick 1 + 25% lesion at tick 1000",
                (
                    Intervention(tick=1, verb="freeze_weights"),
                    Intervention(tick=1000, verb="lesion_nodes", fraction=0.25),
                ),
            ),
        )
        for suffix, label, interventions in variants:
            targets.append(
                EvaluationTarget(
                    id=f"falandays-{scale_label}-{suffix}",
                    label=label,
                    composition=CompositionSpec(node=node, task=task, count=64, input_gain=1.0),
                    pairing_key=pairing,
                    construction_key=ckey,
                    mechanism_key=mkey,
                    controller="reservoir",
                    interventions=interventions,
                )
            )

    lesion_1000 = (Intervention(tick=1000, verb="lesion_nodes", fraction=0.25),)
    other_models = (
        ("sorn-adapting", "SORN (adapting), intact", sorn_node(), "tracking-sorn", ()),
        ("sorn-lesion-t1000", "SORN (adapting), 25% lesion at tick 1000", sorn_node(), "tracking-sorn", lesion_1000),
        ("lif-plastic-intact", "LIF (plastic), intact", lif_node(plastic=True), "tracking-lif", ()),
        ("lif-plastic-lesion-t1000", "LIF (plastic), 25% lesion at tick 1000", lif_node(plastic=True), "tracking-lif", lesion_1000),
        ("lif-static-intact", "LIF (static), intact", lif_node(plastic=False), "tracking-lif", ()),
        ("lif-static-lesion-t1000", "LIF (static), 25% lesion at tick 1000", lif_node(plastic=False), "tracking-lif", lesion_1000),
        ("rstdp-intact", "R-STDP, intact", rstdp_node(), "tracking-rstdp", ()),
        ("rstdp-lesion-t1000", "R-STDP, 25% lesion at tick 1000", rstdp_node(), "tracking-rstdp", lesion_1000),
        ("esn-intact", "ESN (static control), intact", esn_node(), "tracking-esn", ()),
        ("esn-lesion-t1000", "ESN (static control), 25% lesion at tick 1000", esn_node(), "tracking-esn", lesion_1000),
    )
    for tid, label, node, key_base, interventions in other_models:
        targets.append(
            EvaluationTarget(
                id=tid,
                label=label,
                composition=CompositionSpec(node=node, task=task, count=64, input_gain=1.0),
                pairing_key=pairing,
                construction_key=f"{key_base}-construction",
                mechanism_key=f"{key_base}-mechanism",
                controller="reservoir",
                interventions=interventions,
            )
        )

    return Plan(
        id="tracking-interventions",
        targets=tuple(targets),
        evaluation=EvaluationSpec(
            blocks=16,
            trials_per_block=4,
            warmup=0,
            construction_scope="block",
            root_seed=5203,
            seed_partition=PARTITION,
        ),
        numerics=NUMERICS,
        operation="sweep",
        question=QUESTION,
        version="1",
        evidence="planned",
        diagnostic=False,
    )


def build_pong_plan(blocks: int = 16) -> Plan:
    task = TaskSpec(kind="pong", options={})
    pairing = "pong-interventions-worlds"
    targets: list[EvaluationTarget] = []

    plastic_models = (
        ("falandays", "Falandays (scale 0.3)", falandays_node(0.3)),
        ("sorn", "SORN (budget 1.0)", sorn_node()),
        ("rstdp", "R-STDP", rstdp_node()),
    )
    for prefix, display, node in plastic_models:
        ckey = f"pong-{prefix}-construction"
        mkey = f"pong-{prefix}-mechanism"
        variants = (
            ("intact", f"{display}, intact", ()),
            (
                "freeze-t1",
                f"{display}, weights frozen at tick 1",
                (Intervention(tick=1, verb="freeze_weights"),),
            ),
            (
                "freeze-t1800",
                f"{display}, weights frozen at tick 1800",
                (Intervention(tick=1800, verb="freeze_weights"),),
            ),
            (
                "lesion-t3600",
                f"{display}, 25% node lesion at tick 3600",
                (Intervention(tick=3600, verb="lesion_nodes", fraction=0.25),),
            ),
        )
        for suffix, label, interventions in variants:
            targets.append(
                EvaluationTarget(
                    id=f"{prefix}-{suffix}",
                    label=label,
                    composition=CompositionSpec(node=node, task=task, count=64, input_gain=1.0),
                    pairing_key=pairing,
                    construction_key=ckey,
                    mechanism_key=mkey,
                    controller="reservoir",
                    interventions=interventions,
                )
            )

    for suffix, label, interventions in (
        ("intact", "ESN (static control), intact", ()),
        (
            "lesion-t3600",
            "ESN (static control), 25% node lesion at tick 3600",
            (Intervention(tick=3600, verb="lesion_nodes", fraction=0.25),),
        ),
    ):
        targets.append(
            EvaluationTarget(
                id=f"esn-{suffix}",
                label=label,
                composition=CompositionSpec(node=esn_node(), task=task, count=64, input_gain=1.0),
                pairing_key=pairing,
                construction_key="pong-esn-construction",
                mechanism_key="pong-esn-mechanism",
                controller="reservoir",
                interventions=interventions,
            )
        )

    return Plan(
        id="pong-interventions",
        targets=tuple(targets),
        evaluation=EvaluationSpec(
            blocks=blocks,
            trials_per_block=4,
            warmup=0,
            construction_scope="block",
            root_seed=5204,
            seed_partition=PARTITION,
        ),
        numerics=NUMERICS,
        operation="sweep",
        question=QUESTION,
        version="1",
        evidence="planned",
        diagnostic=False,
    )


def main() -> None:
    plans = (
        build_reversal_plan(
            "reversal-single",
            num_reversals=1,
            reversal_range=(32, 64),
            root_seed=5201,
        ),
        build_reversal_plan(
            "reversal-double",
            num_reversals=2,
            reversal_range=(24, 72),
            root_seed=5202,
        ),
        build_tracking_plan(),
        build_pong_plan(blocks=16),
    )
    for plan in plans:
        dest = write_plan(plan, PLANS / f"{plan.id}.toml")
        print(f"wrote {dest} ({len(plan.targets)} targets, {plan.evaluation.blocks}x{plan.evaluation.trials_per_block} trials)")


if __name__ == "__main__":
    main()
