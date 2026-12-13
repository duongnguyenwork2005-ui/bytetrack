"""time units."""
from __future__ import annotations

import math

import numpy as np

#: Chi so cac bien VAN TOC / TURN RATE (nhan fps khi doi sang don vi giay)
RATE_INDICES = {
    "ctrv": [2, 4, 7, 8],   # v, omega, va, vh   trong [cx,cy,v,theta,omega,a,h,va,vh]
    "xyah": [4, 5, 6, 7],   # vx, vy, va, vh     trong [x,y,a,h,vx,vy,va,vh]
}


# ---------------------------------------------------------------------------
# B. Doi don vi
# ---------------------------------------------------------------------------
def unit_scale_vector(layout: str, fps: float, to_seconds: bool = True) -> np.ndarray:
    """Vector he so s_i de doi state/covariance giua don vi buoc va don vi giay.

    to_seconds=True : [.. /buoc] -> [.. /s]  (nhan fps cho bien van toc)
    to_seconds=False: nguoc lai (chia fps).
    """
    if layout not in RATE_INDICES:
        raise ValueError(f"layout phai la {list(RATE_INDICES)}, nhan {layout!r}")
    n = 9 if layout == "ctrv" else 8
    s = np.ones(n)
    f = float(fps) if to_seconds else 1.0 / float(fps)
    s[RATE_INDICES[layout]] = f
    return s


def convert_state_units(mean: np.ndarray, cov: np.ndarray | None, fps: float,
                        layout: str = "ctrv", to_seconds: bool = True):
    """Doi don vi cua (mean, cov) giua "theo buoc" va "theo giay" (muc B).

        mean' = S mean ,   P' = S P S^T ,   S = diag(s)

    Phep tuong hop doi nhat quan moi phan tu, ke ca ngoai duong cheo. Tra ve
    ban sao; cov=None -> chi doi mean.
    """
    s = unit_scale_vector(layout, fps, to_seconds)
    mean_out = np.asarray(mean, dtype=np.float64) * s
    if cov is None:
        return mean_out, None
    cov_out = np.asarray(cov, dtype=np.float64) * np.outer(s, s)
    return mean_out, cov_out


# ---------------------------------------------------------------------------
# C. So buoc da troi qua
# ---------------------------------------------------------------------------
def steps_between(dt_actual: float, dt_nominal: float, tol: float = 0.25) -> tuple[int, bool]:
    """So buoc danh nghia giua hai frame da xu ly.

    Tra ve (k, is_regular). k = max(1, round(dt_actual / dt_nominal)).
    is_regular = False khi ti so lech qua `tol` so voi so nguyen gan nhat (khoang
    thoi gian "le" - runner ghi lai de bao cao, van dung k).
    """
    if dt_nominal <= 0:
        raise ValueError("dt_nominal phai > 0")
    if not math.isfinite(dt_actual) or dt_actual <= 0:
        return 1, False
    ratio = dt_actual / dt_nominal
    k = max(1, int(round(ratio)))
    return k, abs(ratio - round(ratio)) <= tol


class ElapsedStepsMixin:
    """Mixin cho cac lop ke thua BYTETracker: update(..., n_steps=k) (muc C).

    Phai dung TRUOC lop tracker trong MRO:
        class MyTracker(ElapsedStepsMixin, CTRVByteTracker): ...
    Voi n_steps = 1 (mac dinh) hanh vi trung khit lop goc.
    """

    _pending_steps: int = 1

    def update(self, results, img=None, feats=None, n_steps: int = 1, **kwargs):
        k = int(n_steps)
        if k < 1:
            raise ValueError(f"n_steps phai >= 1, nhan {n_steps}")
        self._pending_steps = k
        # update goc se cong them 1 -> frame_id tong cong tang k buoc
        self.frame_id += k - 1
        try:
            return super().update(results, img, feats, **kwargs)
        finally:
            self._pending_steps = 1

    def multi_predict(self, tracks):
        # Goi predict goc k lan: moi lan lan truyen f mot buoc va cong Q mot lan.
        for _ in range(self._pending_steps):
            super().multi_predict(tracks)


def with_elapsed_steps(tracker_cls):
    """Tao lop con `Elapsed<Ten>` = ElapsedStepsMixin + tracker_cls (neu chua co)."""
    if issubclass(tracker_cls, ElapsedStepsMixin):
        return tracker_cls
    return type(f"Elapsed{tracker_cls.__name__}", (ElapsedStepsMixin, tracker_cls), {})


# ---------------------------------------------------------------------------
# D. track_buffer theo giay
# ---------------------------------------------------------------------------
def track_buffer_frames(seconds: float, fps: float) -> int:
    """Doi thoi gian giu track (giay) sang so buoc: round(seconds * fps), toi thieu 1."""
    if seconds <= 0 or fps <= 0:
        raise ValueError("seconds va fps phai > 0")
    return max(1, int(round(seconds * fps)))