"""Explicit symbolic domain guard; fallback is separately trained raw model."""
from dataclasses import dataclass
import numpy as np
from .synth import Model

@dataclass
class DomainGuardedModel(Model):
    fallback: Model

    def predict(self,X):
        p=super().predict(X);invalid=~np.isfinite(p)
        if np.any(invalid):p[invalid]=self.fallback.predict(np.asarray(X)[invalid])
        return p

    @property
    def expression(self):
        return f'finite({super().expression}) ? primary : ({self.fallback.expression})'
