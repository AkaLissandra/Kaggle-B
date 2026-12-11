"""Ablation of occupancy-based comfort release in flow-matched dispatch."""

from research.policies.flow_matched_dispatch import HeatBalanceDispatchPolicy


class NoReleasePolicy(HeatBalanceDispatchPolicy):
    """Keep V1 dispatch but never relax occupied-mode comfort by inferred vacancy."""

    OCC_ENABLED = False
