"""ekf ctrv clamped."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ekf_ctrv import EKFTrackerCTRV  # noqa: E402

#: Nguong toc do quay toi da [rad/frame]. Xem docstring dau file.
OMEGA_CLAMP = 0.05


class EKFTrackerCTRVClamped(EKFTrackerCTRV):
    """EKF + CTRV, chan |omega| <= OMEGA_CLAMP. Moi thu khac giu nguyen ban goc."""

    def _clip_omega(self, mean: np.ndarray) -> np.ndarray:
        mean[self.OMEGA] = float(np.clip(mean[self.OMEGA], -OMEGA_CLAMP, OMEGA_CLAMP))
        return mean

    def predict(self, mean, covariance):
        return super().predict(self._clip_omega(mean.copy()), covariance)

    def update(self, mean, covariance, measurement, confidence=None):
        m, c = super().update(mean, covariance, measurement, confidence)
        return self._clip_omega(m), c

    def multi_predict(self, mean, covariance):
        m = np.asarray(mean, dtype=np.float64).copy()
        m[:, self.OMEGA] = np.clip(m[:, self.OMEGA], -OMEGA_CLAMP, OMEGA_CLAMP)
        return super().multi_predict(m, covariance)

    def initiate_from_motion(self, mean, covariance, measurement, n_frames: float = 1.0):
        m, c = super().initiate_from_motion(mean, covariance, measurement, n_frames)
        return self._clip_omega(m), c