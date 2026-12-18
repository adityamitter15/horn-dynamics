"""HORN dynamics: oscillator recurrent networks, trained fast and analysed as dynamical systems."""

from .model import HORN, GatedRNN, build_model, count_params, log_uniform_omega, MATCHED_SIZES

__all__ = ["HORN", "GatedRNN", "build_model", "count_params", "log_uniform_omega", "MATCHED_SIZES"]
