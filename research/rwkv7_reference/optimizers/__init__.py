"""Spectral optimizers used by the RTM reference experiments.

Within RTM, ``SSO`` means the local low-overhead ``MuonSphere`` variant unless
the text explicitly says ``ExactSSO`` or “paper Spectral Sphere Optimizer”.
"""

from .muonsphere import MuonSphere, StagedMuonSphere

SSO = MuonSphere

__all__ = ["MuonSphere", "StagedMuonSphere", "SSO"]
