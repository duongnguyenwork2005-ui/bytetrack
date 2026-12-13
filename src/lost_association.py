"""lost association."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ul_backend import TrackState, matching  # noqa: E402


def _tlwh_to_xyxy(b: np.ndarray) -> np.ndarray:
    out = np.asarray(b, dtype=np.float64).copy()
    out[..., 2:] += out[..., :2]
    return out


def normalized_diou_cost(tracks_tlwh: np.ndarray, dets_tlwh: np.ndarray) -> np.ndarray:
    """Ma tran chi phi (n_track, n_det) dung DIoU DA CHUAN HOA ve [0, 1].

        DIoU = IoU - d^2 / c^2
        d = khoang cach 2 tam ; c = duong cheo box bao nho nhat chua ca hai
        cost = (1 - DIoU) / 2

    Xem docstring dau file muc "BAY 1" ve ly do bat buoc phai chuan hoa.
    """
    n, m = len(tracks_tlwh), len(dets_tlwh)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)

    a = _tlwh_to_xyxy(tracks_tlwh)[:, None, :]     # (n,1,4)
    b = _tlwh_to_xyxy(dets_tlwh)[None, :, :]       # (1,m,4)

    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)

    acx, acy = (a[..., 0] + a[..., 2]) / 2, (a[..., 1] + a[..., 3]) / 2
    bcx, bcy = (b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2
    d2 = (acx - bcx) ** 2 + (acy - bcy) ** 2

    ex1 = np.minimum(a[..., 0], b[..., 0]); ey1 = np.minimum(a[..., 1], b[..., 1])
    ex2 = np.maximum(a[..., 2], b[..., 2]); ey2 = np.maximum(a[..., 3], b[..., 3])
    c2 = (ex2 - ex1) ** 2 + (ey2 - ey1) ** 2

    diou = iou - np.where(c2 > 0, d2 / np.maximum(c2, 1e-9), 0.0)
    return ((1.0 - diou) / 2.0).astype(np.float32)


def expanded_ioa_cost(tracks_tlwh: np.ndarray, dets_tlwh: np.ndarray,
                      k: np.ndarray) -> np.ndarray:
    """Ma tran chi phi dung gate DA GIAN NO + IoA (chia cho dien tich DETECTION).

        cost = 1 - dien_tich_giao / dien_tich_detection

    `k`: he so gian no cho TUNG track (mang do dai n_track).
    Xem docstring dau file muc "BAY 2" ve ly do phai dung IoA chu khong phai IoU.
    """
    n, m = len(tracks_tlwh), len(dets_tlwh)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)

    t = np.asarray(tracks_tlwh, dtype=np.float64).copy()
    cx, cy = t[:, 0] + t[:, 2] / 2, t[:, 1] + t[:, 3] / 2
    w, h = t[:, 2] * k, t[:, 3] * k
    big = np.c_[cx - w / 2, cy - h / 2, w, h]

    a = _tlwh_to_xyxy(big)[:, None, :]
    b = _tlwh_to_xyxy(dets_tlwh)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_det = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    ioa = np.where(area_det > 0, inter / np.maximum(area_det, 1e-9), 0.0)
    return (1.0 - np.clip(ioa, 0.0, 1.0)).astype(np.float32)


class LostAwareAssociation:
    """Mixin ghi de `get_dists` cua BYTETracker cho RIENG cac track dang LOST.

    Doc 3 tham so tu file cau hinh tracker (.yaml), mac dinh deu TAT:
        lost_cost        : "iou" (goc) | "diou" (DIoU chuan hoa)
        lost_expand_rate : 0.0 = tat. Vd 0.10 -> k = 1 + 0.10 * so_frame_mat
        lost_expand_max  : tran cua k (mac dinh 3.0)

    Neu ca hai deu tat -> hanh vi TRUNG KHIT baseline goc.
    """

    def get_dists(self, tracks, detections):
        dists = matching.iou_distance(tracks, detections)

        cost_mode = str(getattr(self.args, "lost_cost", "iou")).lower()
        rate = float(getattr(self.args, "lost_expand_rate", 0.0))
        kmax = float(getattr(self.args, "lost_expand_max", 3.0))

        if (cost_mode != "iou" or rate > 0.0) and len(tracks) and len(detections):
            lost = [i for i, t in enumerate(tracks) if t.state != TrackState.Tracked]
            if lost:
                t_tlwh = np.array([tracks[i].tlwh for i in lost], dtype=np.float64)
                d_tlwh = np.array([d.tlwh for d in detections], dtype=np.float64)

                n_lost = np.array(
                    [max(0, self.frame_id - tracks[i].end_frame) for i in lost],
                    dtype=np.float64)
                k = np.minimum(1.0 + rate * n_lost, kmax) if rate > 0.0 else None

                alt = None
                if cost_mode == "diou":
                    alt = normalized_diou_cost(t_tlwh, d_tlwh)
                    if k is not None:
                        # Gop kieu "de dai": chap nhan neu THOA MAN it nhat mot tieu chi.
                        # DA DO VA THAY CO HAI (EKF -8 loi rong, IDSW +1532) - giu lai
                        # de tai lap ket qua, KHONG dung nua.
                        alt = np.minimum(alt, expanded_ioa_cost(t_tlwh, d_tlwh, k))

                elif cost_mode == "gatediou":
                    # --- BAN SUA (sau khi do thay 2 cach tren deu lam IDSW no) ---
                    # Tach vai tro cua hai thanh phan, thay vi de ca hai vua loc vua
                    # xep hang:
                    #   gate gian no -> chi LOC UNG VIEN (trong hay ngoai vung tim kiem)
                    #   DIoU chuan hoa -> XEP HANG cac ung vien con lai
                    #
                    # VI SAO: IoA bao hoa o 1.0 nen MOI detection nam gon trong gate deu
                    # cho cost = 0.0, ke ca xe khac. Da kiem chung bang so: xe dung va xe
                    # khac nho trong gate deu cost 0.000 -> Hungarian noi bua -> IDSW
                    # tang 5-6 lan. DIoU khong bao hoa: no giam dan theo khoang cach tam
                    # nen van phan biet duoc ung vien gan voi ung vien xa.
                    alt = normalized_diou_cost(t_tlwh, d_tlwh)
                    if k is not None:
                        outside = expanded_ioa_cost(t_tlwh, d_tlwh, k) >= 1.0
                        # Ngoai gate -> dat cost = 1.0 (> match_thresh 0.8) de bi tu choi.
                        alt = np.where(outside, 1.0, alt)

                elif rate > 0.0:
                    alt = expanded_ioa_cost(t_tlwh, d_tlwh, k)

                if alt is not None:
                    dists[np.array(lost), :] = alt

        if self.args.fuse_score:
            dists = matching.fuse_score(dists, detections)
        return dists