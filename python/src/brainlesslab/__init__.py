"""BrainlessLab's Python/Quadrants successor.

Importing the package does not select a device or initialise a runtime.
"""

__version__ = "0.5.0"

from .analysis import ContinuousDecoderResult, ContinuousTrial, decode, decode_continuous
from .evaluation import calibrate, execute, simulate
from .models.prototype_numpy import PrototypeNode, PrototypeNodeProtocol, simulate_prototype
from .plans import ablate, benchmark, profile, read_plan, resolve, sweep, write_plan
from .results import task_outcome
from .specs import (
    CompositionSpec,
    EvaluationSpec,
    EvaluationTarget,
    ExecutionSpec,
    Intervention,
    NodeSpec,
    NumericalPolicy,
    Plan,
    TaskOutcome,
    TaskSpec,
)

__all__ = [
    "CompositionSpec",
    "ContinuousDecoderResult",
    "ContinuousTrial",
    "EvaluationSpec",
    "EvaluationTarget",
    "ExecutionSpec",
    "Intervention",
    "NodeSpec",
    "NumericalPolicy",
    "Plan",
    "PrototypeNode",
    "PrototypeNodeProtocol",
    "TaskOutcome",
    "TaskSpec",
    "ablate",
    "benchmark",
    "calibrate",
    "decode",
    "decode_continuous",
    "execute",
    "profile",
    "read_plan",
    "resolve",
    "simulate",
    "simulate_prototype",
    "sweep",
    "task_outcome",
    "write_plan",
]
