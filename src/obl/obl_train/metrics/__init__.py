from .metrics import MetricsData, Metrics, MetricsSuite, register_metric

# Import all metric modules so their @register_metric(...) decorators run.
# The imported names are not used directly; the side effects populate METRIC_REGISTRY.
from .belief_metrics import BeliefMetrics  # noqa: F401
from .belief_convention_metrics import BeliefConventionsMetrics  # noqa: F401

__all__ = [
    "MetricsData",
    "Metrics",
    "MetricsSuite",
    "register_metric",
]
