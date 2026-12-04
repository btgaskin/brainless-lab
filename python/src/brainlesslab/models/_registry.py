"""Explicit internal model descriptor table and lazy loader.

Keeps model dispatch, cohort partitioning, memory admission and intervention
validation in one declarative table without arbitrary string-based imports.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType, ModuleType
from typing import Any

MODEL_KINDS: tuple[str, ...] = ("falandays", "sorn", "esn", "lif", "rstdp")

_SUPPORTED_INTERVENTIONS = frozenset(
    {
        "freeze_weights",
        "freeze_plasticity",
        "blind_input",
        "shuffle_input",
        "lesion_nodes",
        "lesion_weights",
    }
)


@dataclass(frozen=True)
class ModelDescriptor:
    kind: str
    module_name: str
    config_name: str
    _needs_noise: Callable[[Any], bool]
    _supports_modulation: Callable[[Any], bool]
    _cohort_key: Callable[[Any, int], tuple[object, ...]]
    _memory_bytes: Callable[[Any, int, int, int], int]
    _validate_intervention: Callable[[Any, str], None]

    @property
    def module(self) -> ModuleType:
        return importlib.import_module(self.module_name)

    @property
    def config_type(self) -> type[Any]:
        return getattr(self.module, self.config_name)

    def needs_noise(self, config: Any) -> bool:
        return self._needs_noise(config)

    def supports_modulation(self, config: Any) -> bool:
        return self._supports_modulation(config)

    def cohort_key(self, config: Any, count: int) -> tuple[object, ...]:
        return self._cohort_key(config, count)

    def memory_bytes(self, config: Any, count: int, n_inputs: int, n_effectors: int) -> int:
        return self._memory_bytes(config, count, n_inputs, n_effectors)

    def validate_intervention(self, config: Any, verb: str) -> None:
        if verb not in _SUPPORTED_INTERVENTIONS:
            raise ValueError(f"unsupported intervention {verb!r}")
        self._validate_intervention(config, verb)


def _sorn_cohort_key(config: Any, count: int) -> tuple[object, ...]:
    excitatory = max(1, min(count, round(count / (1 + config.inhibitory_fraction))))
    return (excitatory,)


def _default_cohort_key(_config: Any, count: int) -> tuple[object, ...]:
    return (count,)


def _standard_memory_bytes(_config: Any, count: int, n_inputs: int, n_effectors: int) -> int:
    return 64 * (count * count + count * (n_inputs + n_effectors) + 12 * count)


def _lif_memory_bytes(_config: Any, count: int, n_inputs: int, n_effectors: int) -> int:
    return 64 * (count * count + count * (n_inputs + n_effectors) + 16 * count)


def _rstdp_memory_bytes(_config: Any, count: int, n_inputs: int, n_effectors: int) -> int:
    # Account for the extra O(N^2) eligibility trace buffer alongside weights and masks.
    return 80 * count * count + 64 * (count * (n_inputs + n_effectors) + 16 * count)


def _validate_falandays_intervention(config: Any, verb: str) -> None:
    if verb.startswith("freeze_") and not config.learn_on:
        raise ValueError("cannot freeze learning which is already disabled")
    if verb == "freeze_weights" and config.lrate_wmat == 0:
        raise ValueError("freeze_weights would not change the declared mechanism")
    if verb == "freeze_plasticity" and config.lrate_wmat == 0 and config.lrate_targ == 0:
        raise ValueError("freeze_plasticity would not change the declared mechanism")


def _validate_sorn_intervention(config: Any, verb: str) -> None:
    if verb.startswith("freeze_") and not config.learn_on:
        raise ValueError("cannot freeze learning which is already disabled")


def _validate_esn_intervention(_config: Any, verb: str) -> None:
    if verb.startswith("freeze_"):
        raise ValueError("cannot freeze learning which is already disabled")


def _validate_lif_intervention(config: Any, verb: str) -> None:
    if verb.startswith("freeze_") and not config.learn_on:
        raise ValueError("cannot freeze learning which is already disabled")
    has_weights = (config.stdp_on and config.eta_stdp > 0) or (
        config.istdp_on and config.eta_istdp > 0
    )
    has_thresholds = config.homeostasis_on and config.eta_ip > 0
    if verb == "freeze_weights" and not (config.plastic_weights and has_weights):
        raise ValueError("freeze_weights would not change the declared mechanism")
    if verb == "freeze_plasticity" and not (
        (config.plastic_weights and has_weights) or (config.plastic_thresholds and has_thresholds)
    ):
        raise ValueError("freeze_plasticity would not change the declared mechanism")


def _validate_rstdp_intervention(config: Any, verb: str) -> None:
    if verb.startswith("freeze_") and not getattr(config, "learn_on", True):
        raise ValueError("cannot freeze learning which is already disabled")
    has_weights = (
        (getattr(config, "rstdp_on", True) and getattr(config, "eta_rstdp", 1.0) > 0)
        or (getattr(config, "stdp_on", False) and getattr(config, "eta_stdp", 0.0) > 0)
        or (getattr(config, "istdp_on", False) and getattr(config, "eta_istdp", 0.0) > 0)
    )
    has_thresholds = getattr(config, "homeostasis_on", False) and getattr(config, "eta_ip", 0.0) > 0
    if verb == "freeze_weights" and not has_weights:
        raise ValueError("freeze_weights would not change the declared mechanism")
    if verb == "freeze_plasticity" and not (has_weights or has_thresholds):
        raise ValueError("freeze_plasticity would not change the declared mechanism")


MODELS: Mapping[str, ModelDescriptor] = MappingProxyType(
    {
        "falandays": ModelDescriptor(
            kind="falandays",
            module_name="brainlesslab.models.falandays",
            config_name="FalandaysConfig",
            _needs_noise=lambda _config: True,
            _supports_modulation=lambda _config: False,
            _cohort_key=_default_cohort_key,
            _memory_bytes=_standard_memory_bytes,
            _validate_intervention=_validate_falandays_intervention,
        ),
        "sorn": ModelDescriptor(
            kind="sorn",
            module_name="brainlesslab.models.sorn",
            config_name="SORNConfig",
            _needs_noise=lambda _config: False,
            _supports_modulation=lambda _config: False,
            _cohort_key=_sorn_cohort_key,
            _memory_bytes=_standard_memory_bytes,
            _validate_intervention=_validate_sorn_intervention,
        ),
        "esn": ModelDescriptor(
            kind="esn",
            module_name="brainlesslab.models.esn",
            config_name="ESNConfig",
            _needs_noise=lambda config: bool(config.noise_std > 0),
            _supports_modulation=lambda _config: False,
            _cohort_key=_default_cohort_key,
            _memory_bytes=_standard_memory_bytes,
            _validate_intervention=_validate_esn_intervention,
        ),
        "lif": ModelDescriptor(
            kind="lif",
            module_name="brainlesslab.models.lif",
            config_name="LIFConfig",
            _needs_noise=lambda config: bool(config.noise_std > 0),
            _supports_modulation=lambda _config: False,
            _cohort_key=_default_cohort_key,
            _memory_bytes=_lif_memory_bytes,
            _validate_intervention=_validate_lif_intervention,
        ),
        "rstdp": ModelDescriptor(
            kind="rstdp",
            module_name="brainlesslab.models.rstdp",
            config_name="RSTDPConfig",
            _needs_noise=lambda config: bool(getattr(config, "noise_std", 0.0) > 0),
            _supports_modulation=lambda _config: True,
            _cohort_key=_default_cohort_key,
            _memory_bytes=_rstdp_memory_bytes,
            _validate_intervention=_validate_rstdp_intervention,
        ),
    }
)


def get_model(kind: str) -> ModelDescriptor:
    """Return the explicit model descriptor for a supported node kind."""
    if kind not in MODELS:
        raise ValueError(f"unsupported node {kind!r}")
    return MODELS[kind]


def load_model_module(kind: str) -> ModuleType:
    """Lazily import the verified model module for a supported node kind."""
    return get_model(kind).module
