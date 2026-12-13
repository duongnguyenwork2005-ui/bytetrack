"""ekf ctrv."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def normalize_angle(a):
    """Dua goc ve khoang [-pi, pi).

    Can thiet vi theta cong don omega*dt moi frame se tang vo han neu khong
    goi lai, gay mat on dinh so hoc khi tinh sin/cos va khi so sanh goc.
    """
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def set_marginal_variance(cov: np.ndarray, idx: int, new_var: float) -> np.ndarray:
    """Dat phuong sai bien duyen cua bien `idx` thanh `new_var`, GIU tinh ban xac dinh duong.

    VI SAO KHONG GHI DE THANG P[idx, idx].
        Ma tran hiep phuong sai phan ra duoc thanh  P = D C D  voi
        D = diag(sigma_0 ... sigma_n) va C la ma tran TUONG QUAN (ban xac dinh
        duong, duong cheo bang 1). Neu chi doi mot phan tu duong cheo cua P ma
        giu nguyen cac phan tu ngoai duong cheo thi tuong quan ngam
            rho_ij = P_ij / (sigma_i * sigma_j)
        bi keo vuot qua 1, va P khong con ban xac dinh duong. Do dac duoc:
        thu nho P[theta, theta] tu 9.15 xuong 0.09 (100 lan) trong khi giu
        P[v, cx] = 498.76 lam tri rieng nho nhat tu +2.7e-9 xuong -2.2e-1.

    CACH LAM DUNG. Ta muon doi sigma_idx -> sigma_idx' ma GIU NGUYEN moi he so
    tuong quan. Tuong duong voi phep bien doi TUONG HOP (congruence)
            P' = S P S^T ,  S = diag(1, ..., s, ..., 1),  s = sigma'/sigma
    tuc nhan hang idx va cot idx voi cung he so s. Dinh luat QUAN TINH Sylvester
    bao dam phep bien doi tuong hop voi S kha nghich (o day s > 0) BAO TOAN QUAN
    TINH cua ma tran, tuc giu nguyen SO LUONG tri rieng duong, am va bang 0. Do
    do P' ban xac dinh duong khi va chi khi P ban xac dinh duong. Day la su that
    toan hoc, khong phai chinh sua so hoc de che loi.

    TUONG HOP KHAC DONG DANG. Dong dang (similarity) la P' = S P S^-1, bao toan
    TOAN BO pho tri rieng. Tuong hop (congruence) la P' = S P S^T, noi chung
    KHONG bao toan tri rieng ma chi bao toan quan tinh. Dinh luat quan tinh
    Sylvester phat bieu cho TUONG HOP. O day S la ma tran duong cheo duong nen
    S^T = S khac S^-1 (tru khi s = 1), tuc dung la tuong hop.

    PHAM VI CUA DINH LUAT - noi cho dung. Dinh luat CHI bao toan SO LUONG tri
    rieng theo dau. No KHONG bao toan GIA TRI cua tung tri rieng, va cung khong
    thiet lap phep ghep cap nao giua tri rieng truoc va sau phep bien doi. Phep
    bien doi tuong hop noi chung LAM THAY DOI gia tri cac tri rieng.

    Args:
        cov: ma tran hiep phuong sai (bi sua TAI CHO)
        idx: chi so bien can dat lai phuong sai
        new_var: phuong sai moi (phai > 0)

    Returns:
        Chinh `cov` da duoc sua.
    """
    old_var = float(cov[idx, idx])
    if not np.isfinite(old_var) or old_var <= 0.0:
        # P da hong tu truoc (hoac bien nay chua co phuong sai): khong the suy ra
        # he so ti le. Dat bien nay THANH DOC LAP voi cac bien khac - van la mot
        # ma tran hop le, va khong bia ra tuong quan khong co co so.
        cov[idx, :] = 0.0
        cov[:, idx] = 0.0
        cov[idx, idx] = new_var
        return cov
    s = float(np.sqrt(new_var / old_var))
    cov[idx, :] *= s
    cov[:, idx] *= s
    cov[idx, idx] = new_var      # dat lai chinh xac, tranh sai so lam tron cua s*s
    return cov


class EKFTrackerCTRV:
    """Extended Kalman Filter, mo hinh chuyen dong CTRV, thay the KalmanFilterXYAH.

    Interface giong het `ultralytics.trackers.utils.kalman_filter.KalmanFilterXYAH`:
        initiate(measurement)                   -> (mean[9], cov[9,9])
        predict(mean, cov)                      -> (mean[9], cov[9,9])
        multi_predict(mean[N,9], cov[N,9,9])    -> batch
        project(mean, cov, confidence=None)     -> (mean[4], cov[4,4])
        update(mean, cov, measurement, conf)    -> (mean[9], cov[9,9])
        gating_distance(...)                    -> khoang cach Mahalanobis

    Do do co the gan thang vao ByteTrack ma khong sua phan association.
    """

    # Chi so cac bien trong vector trang thai - dat ten de code de doc
    CX, CY, V, THETA, OMEGA, A, H, VA, VH = range(9)
    NDIM = 9

    def __init__(self, dt: float | None = None,
                 std_theta: float | None = None, std_omega: float | None = None,
                 init_std_theta: float | None = None, init_std_omega: float | None = None,
                 heading_std_after_init: float | None = None,
                 min_speed_for_heading: float | None = None):
        """Tao bo loc. Moi tham so None -> lay gia tri mac dinh trong config.py.

        GIAI DOAN 2: tham so co the truyen TUONG MINH (tracker doc tu file .yaml, vd
        `ctrv_std_theta`; nhieu cau hinh chay trong cung tien trinh khong anh huong
        nhau). Khi KHONG truyen, giu DUNG ngu nghia truoc Giai doan 2:
            - std_theta / std_omega: gan tu config luc __init__ (nhu cu; script
              tune_omega_noise.py van co the gan `f._std_omega = ...` sau khi tao).
            - init_std_theta / init_std_omega / heading_std_after_init /
              min_speed_for_heading: truoc day `initiate()` va
              `try_initiate_from_motion()` doc `config.*` LUC GOI. Vi vay o day dung
              LATE-BINDING: khong truyen -> moi lan goi doc lai config.* (script cu
              ghi de config sau khi tao bo loc van co tac dung, vd tune_omega_noise.py
              dong 64-67); truyen tuong minh -> gia tri co dinh tren instance.
        Nho vay duong chay cu cho ket qua TRUNG KHIT, va duong chay moi (.yaml) khong
        phu thuoc bien toan cuc.

        Don vi (che do "buoc", dt = 1 frame -- xem PHASE2_REPORT.md muc thoi gian):
            std_theta            [rad / buoc]    gia so random-walk cua huong
            std_omega            [rad / buoc^2]  gia so random-walk cua turn rate
            init_std_theta       [rad]           do bat dinh huong khi moi sinh track
            init_std_omega       [rad / buoc]    do bat dinh turn rate khi moi sinh
            heading_std_after_init [rad]         do bat dinh huong sau khoi tao 2 frame
            min_speed_for_heading  [px / buoc]   duoi nguong nay coi la dung yen
        """
        self.dt = config.CTRV_DT if dt is None else dt
        self.omega_eps = config.CTRV_OMEGA_EPS

        # He so nhieu LAY Y HET baseline ultralytics de dam bao cong bang
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

        # Nhieu qua trinh cho 2 bien rieng cua CTRV (khong co trong baseline),
        # dat theo so lieu omega thuc do o Giai doan 1 - xem config.py
        self._std_theta = config.CTRV_STD_THETA if std_theta is None else float(std_theta)
        self._std_omega = config.CTRV_STD_OMEGA if std_omega is None else float(std_omega)

        # Tham so khoi tao: None = late-binding (doc config.* luc goi, nhu truoc Giai doan 2)
        self._init_std_theta_arg = None if init_std_theta is None else float(init_std_theta)
        self._init_std_omega_arg = None if init_std_omega is None else float(init_std_omega)
        self._heading_std_after_init_arg = (None if heading_std_after_init is None
                                            else float(heading_std_after_init))
        self._min_speed_for_heading_arg = (None if min_speed_for_heading is None
                                           else float(min_speed_for_heading))

        # Ma tran do H (4x9): chon cx, cy, a, h. Hang so vi mo hinh do tuyen tinh.
        self._update_mat = np.zeros((4, self.NDIM))
        self._update_mat[0, self.CX] = 1.0
        self._update_mat[1, self.CY] = 1.0
        self._update_mat[2, self.A] = 1.0
        self._update_mat[3, self.H] = 1.0

    # ------------------------------------------------------------------
    # Tham so khoi tao: late-binding (xem docstring __init__)
    # ------------------------------------------------------------------
    @property
    def _init_std_theta(self) -> float:
        return config.CTRV_INIT_STD_THETA if self._init_std_theta_arg is None else self._init_std_theta_arg

    @property
    def _init_std_omega(self) -> float:
        return config.CTRV_INIT_STD_OMEGA if self._init_std_omega_arg is None else self._init_std_omega_arg

    @property
    def _heading_std_after_init(self) -> float:
        return (config.CTRV_HEADING_STD_AFTER_INIT if self._heading_std_after_init_arg is None
                else self._heading_std_after_init_arg)

    @property
    def _min_speed_for_heading(self) -> float:
        return (config.CTRV_MIN_SPEED_FOR_HEADING if self._min_speed_for_heading_arg is None
                else self._min_speed_for_heading_arg)

    def explicit_params(self) -> dict:
        """Tham so da truyen tuong minh (khac None) - de ghi metadata / doi chieu cau hinh."""
        return {k: v for k, v in {"dt": self.dt, "std_theta": self._std_theta, "std_omega": self._std_omega,
                                  "init_std_theta": self._init_std_theta_arg,
                                  "init_std_omega": self._init_std_omega_arg,
                                  "heading_std_after_init": self._heading_std_after_init_arg,
                                  "min_speed_for_heading": self._min_speed_for_heading_arg}.items()
                if v is not None}

    # ------------------------------------------------------------------
    # Ham chuyen trang thai f(x) va Jacobian F
    # ------------------------------------------------------------------
    def f(self, x: np.ndarray) -> np.ndarray:
        """Ham chuyen trang thai CTRV. Xem muc 2 trong docstring dau file."""
        dt = self.dt
        cx, cy, v, theta, omega = x[self.CX], x[self.CY], x[self.V], x[self.THETA], x[self.OMEGA]
        a, h, va, vh = x[self.A], x[self.H], x[self.VA], x[self.VH]

        c0, s0 = np.cos(theta), np.sin(theta)

        if abs(omega) > self.omega_eps:
            # --- Quy dao cung tron ---
            theta1 = theta + omega * dt
            c1, s1 = np.cos(theta1), np.sin(theta1)
            cx_new = cx + (v / omega) * (s1 - s0)
            cy_new = cy + (v / omega) * (c0 - c1)
        else:
            # --- Gioi han omega -> 0: di thang deu (tranh chia cho 0) ---
            theta1 = theta + omega * dt
            cx_new = cx + v * c0 * dt
            cy_new = cy + v * s0 * dt

        out = np.empty_like(x)
        out[self.CX] = cx_new
        out[self.CY] = cy_new
        out[self.V] = v
        out[self.THETA] = normalize_angle(theta1)
        out[self.OMEGA] = omega
        # Khoi kich thuoc: Constant Velocity tuyen tinh (giong baseline)
        out[self.A] = a + va * dt
        out[self.H] = h + vh * dt
        out[self.VA] = va
        out[self.VH] = vh
        return out

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """Ma tran Jacobian F = df/dx (9x9). Xem muc 3 trong docstring dau file."""
        dt = self.dt
        v, theta, omega = x[self.V], x[self.THETA], x[self.OMEGA]
        c0, s0 = np.cos(theta), np.sin(theta)

        F = np.eye(self.NDIM)

        if abs(omega) > self.omega_eps:
            theta1 = theta + omega * dt
            c1, s1 = np.cos(theta1), np.sin(theta1)

            F[self.CX, self.V] = (s1 - s0) / omega
            F[self.CX, self.THETA] = (v / omega) * (c1 - c0)
            F[self.CX, self.OMEGA] = -(v / omega**2) * (s1 - s0) + (v / omega) * dt * c1

            F[self.CY, self.V] = (c0 - c1) / omega
            F[self.CY, self.THETA] = (v / omega) * (s1 - s0)
            F[self.CY, self.OMEGA] = -(v / omega**2) * (c0 - c1) + (v / omega) * dt * s1
        else:
            # Gioi han omega -> 0, lay tu khai trien Taylor bac 2 (xem muc 3b).
            F[self.CX, self.V] = c0 * dt
            F[self.CX, self.THETA] = -v * s0 * dt
            F[self.CX, self.OMEGA] = -0.5 * v * dt**2 * s0

            F[self.CY, self.V] = s0 * dt
            F[self.CY, self.THETA] = v * c0 * dt
            F[self.CY, self.OMEGA] = 0.5 * v * dt**2 * c0

        F[self.THETA, self.OMEGA] = dt
        # Khoi kich thuoc tuyen tinh
        F[self.A, self.VA] = dt
        F[self.H, self.VH] = dt
        return F

    # ------------------------------------------------------------------
    # Nhieu qua trinh Q va nhieu do R
    # ------------------------------------------------------------------
    def _process_noise(self, h: float) -> np.ndarray:
        """Ma tran nhieu qua trinh Q (9x9), duong cheo.

        cx, cy, a, h, va, vh dung Y HET cong thuc cua baseline (ti le theo
        chieu cao h). theta va omega dung hang so do duoc o Giai doan 1.
        """
        std = np.empty(self.NDIM)
        std[self.CX] = self._std_weight_position * h
        std[self.CY] = self._std_weight_position * h
        std[self.V] = self._std_weight_velocity * h      # v cung don vi px/frame nhu vx, vy
        std[self.THETA] = self._std_theta
        std[self.OMEGA] = self._std_omega
        std[self.A] = 1e-2                                # giong baseline
        std[self.H] = self._std_weight_position * h
        std[self.VA] = 1e-5                               # giong baseline
        std[self.VH] = self._std_weight_velocity * h
        return np.diag(np.square(std))

    # ------------------------------------------------------------------
    # Interface tuong thich KalmanFilterXYAH
    # ------------------------------------------------------------------
    def initiate(self, measurement: np.ndarray):
        """Tao track moi tu 1 quan sat (cx, cy, a, h).

        v, theta, omega deu chua biet -> dat 0 nhung gan phuong sai LON.
        Buoc `initiate_from_motion()` (goi o lan cap nhat dau tien) moi la
        cho thuc su uoc luong duoc v va theta - xem muc 5 trong docstring.
        """
        measurement = np.asarray(measurement, dtype=np.float64)
        cx, cy, a, h = measurement

        mean = np.zeros(self.NDIM)
        mean[self.CX] = cx
        mean[self.CY] = cy
        mean[self.V] = 0.0
        mean[self.THETA] = 0.0
        mean[self.OMEGA] = 0.0
        mean[self.A] = a
        mean[self.H] = h
        mean[self.VA] = 0.0
        mean[self.VH] = 0.0

        std = np.empty(self.NDIM)
        # cx, cy, h, va, vh: giong het baseline
        std[self.CX] = 2 * self._std_weight_position * h
        std[self.CY] = 2 * self._std_weight_position * h
        std[self.V] = 10 * self._std_weight_velocity * h   # tuong ung vx, vy cua baseline
        std[self.THETA] = self._init_std_theta              # huong hoan toan chua biet
        std[self.OMEGA] = self._init_std_omega
        std[self.A] = 1e-2
        std[self.H] = 2 * self._std_weight_position * h
        std[self.VA] = 1e-5
        std[self.VH] = 10 * self._std_weight_velocity * h

        return mean, np.diag(np.square(std))

    def try_initiate_from_motion(self, mean: np.ndarray, covariance: np.ndarray,
                                 measurement: np.ndarray, n_frames: float = 1.0,
                                 ref_pos: tuple[float, float] | None = None):
        """Nhu `initiate_from_motion` nhung BAO THEM co da khoi tao thanh cong chua.

        Args:
            mean, covariance: trang thai hien tai
            measurement: quan sat moi (cx, cy, a, h)
            n_frames: so frame da troi qua ke tu `ref_pos`. Phai dung so frame
                that, neu khong van toc bi thoi phong dung bang so frame bo qua.
            ref_pos: vi tri QUAN SAT truoc do (cx, cy). Neu None thi lay vi tri
                trong `mean` - nhung do la vi tri DA PREDICT, chi trung voi vi
                tri quan sat khi v = 0. Khi goi lai nhieu lan (vi lan truoc xe
                dung yen nen chua khoi tao duoc) thi PHAI truyen vi tri quan sat
                that, neu khong `dx, dy` se la phan du sau predict chu khong
                phai do dich chuyen.

        Returns:
            (mean, covariance, ok) - `ok = False` nghia la vat the gan nhu dung
            yen nen chua the suy ra huong; trang thai duoc GIU NGUYEN va nguoi
            goi phai THU LAI o quan sat sau.
        """
        mean = mean.copy()
        covariance = covariance.copy()

        if ref_pos is None:
            ref_x, ref_y = float(mean[self.CX]), float(mean[self.CY])
        else:
            ref_x, ref_y = float(ref_pos[0]), float(ref_pos[1])

        dx = float(measurement[0]) - ref_x
        dy = float(measurement[1]) - ref_y
        speed = float(np.hypot(dx, dy)) / (self.dt * max(n_frames, 1.0))

        if speed < self._min_speed_for_heading:
            return mean, covariance, False   # dung yen -> chua the biet huong

        mean[self.V] = speed
        mean[self.THETA] = normalize_angle(np.arctan2(dy, dx))

        # Da co thong tin -> thu hep do bat dinh cua v va theta.
        # Dung set_marginal_variance (phep bien doi tuong hop) thay vi ghi de thang phan tu
        # duong cheo: ghi de thang lam P mat tinh ban xac dinh duong - xem docstring
        # cua set_marginal_variance va src/repro_init_covariance.py.
        set_marginal_variance(covariance, self.THETA,
                              self._heading_std_after_init ** 2)
        set_marginal_variance(covariance, self.V,
                              (2 * self._std_weight_velocity * mean[self.H] * 10) ** 2)
        # Ep doi xung lai de trieu tieu sai so lam tron tich luy
        covariance = 0.5 * (covariance + covariance.T)
        return mean, covariance, True

    def initiate_from_motion(self, mean: np.ndarray, covariance: np.ndarray,
                             measurement: np.ndarray, n_frames: float = 1.0,
                             ref_pos: tuple[float, float] | None = None):
        """Uoc luong v va theta tu 2 quan sat dau tien (xem muc 5 docstring dau file).

        Giu nguyen chu ky cu (tra ve 2 gia tri) cho cac script phan tich da co.
        Ma goi MOI nen dung `try_initiate_from_motion` de biet khoi tao co thanh
        cong khong - neu khong biet, nguoi goi de danh dau nham la "da xong" va
        xe dung yen luc dau se khong bao gio duoc khoi tao huong.
        """
        mean, covariance, _ok = self.try_initiate_from_motion(
            mean, covariance, measurement, n_frames=n_frames, ref_pos=ref_pos)
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray):
        """Buoc du doan cua EKF:  x' = f(x) ,  P' = F P F^T + Q."""
        F = self.jacobian(mean)
        Q = self._process_noise(mean[self.H])

        new_mean = self.f(mean)
        new_cov = F @ covariance @ F.T + Q
        return new_mean, new_cov

    def multi_predict(self, mean: np.ndarray, covariance: np.ndarray):
        """Du doan cho nhieu track cung luc (mean: [N,9], covariance: [N,9,9]).

        Cai dat bang vong lap goi `predict` cho tung track: mo hinh CTRV phi
        tuyen nen khong the dung chung mot ma tran F cho moi track (moi track
        co theta, omega, v rieng). Ma tran chi 9x9 nen chi phi khong dang ke,
        va cach viet nay de doc / de debug hon ban vector hoa.
        """
        mean = np.asarray(mean, dtype=np.float64)
        covariance = np.asarray(covariance, dtype=np.float64)
        out_mean = np.empty_like(mean)
        out_cov = np.empty_like(covariance)
        for i in range(mean.shape[0]):
            out_mean[i], out_cov[i] = self.predict(mean[i], covariance[i])
        return out_mean, out_cov

    def _measurement_noise(self, h: float, confidence: float | None = None) -> np.ndarray:
        """Ma tran nhieu do R (4x4) cho quan sat (cx, cy, a, h).

        Lay Y HET baseline KalmanFilterXYAH.project() de khong tao ra khac biet
        nao ngoai motion model. `confidence` la co che NSA-Kalman cua baseline:
        detection cang chac chan thi nhieu do cang nho.
        """
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        R = np.diag(np.square(std))
        if confidence is not None:
            R *= max(1.0 - float(confidence), 0.05)
        return R

    def project(self, mean: np.ndarray, covariance: np.ndarray, confidence: float | None = None):
        """Chieu trang thai xuong khong gian do (cx, cy, a, h)."""
        innovation_cov = self._measurement_noise(mean[self.H], confidence)
        H = self._update_mat
        proj_mean = H @ mean
        proj_cov = H @ covariance @ H.T
        return proj_mean, proj_cov + innovation_cov

    def update(self, mean: np.ndarray, covariance: np.ndarray,
               measurement: np.ndarray, confidence: float | None = None):
        """Buoc cap nhat cua EKF.

        Vi mo hinh do TUYEN TINH (z = H x), buoc nay trung khit voi KF chuan:
            S = H P H^T + R
            K = P H^T S^-1
            x = x + K (z - H x)
            P = P - K S K^T
        """
        projected_mean, projected_cov = self.project(mean, covariance, confidence)
        H = self._update_mat

        # K = P H^T S^-1, giai bang he phuong trinh cho on dinh so hoc hon nghich dao
        kalman_gain = np.linalg.solve(projected_cov, (covariance @ H.T).T).T
        innovation = np.asarray(measurement, dtype=np.float64) - projected_mean

        new_mean = mean + kalman_gain @ innovation
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T

        new_mean[self.THETA] = normalize_angle(new_mean[self.THETA])
        # Ep doi xung lai de tranh tich luy sai so lam mat tinh doi xung cua P
        new_cov = 0.5 * (new_cov + new_cov.T)
        return new_mean, new_cov

    def gating_distance(self, mean: np.ndarray, covariance: np.ndarray, measurements: np.ndarray,
                        only_position: bool = False, metric: str = "maha") -> np.ndarray:
        """Khoang cach Mahalanobis giua trang thai du doan va cac quan sat.

        ByteTrack mac dinh ghep cap bang IoU nen ham nay khong duoc goi, nhung
        van cai dat day du de giu tuong thich hoan toan voi interface goc.
        """
        mean, covariance = self.project(mean, covariance)
        if only_position:
            mean, covariance = mean[:2], covariance[:2, :2]
            measurements = measurements[:, :2]

        d = np.asarray(measurements, dtype=np.float64) - mean
        if metric == "gaussian":
            return np.sum(d * d, axis=1)
        elif metric == "maha":
            cholesky_factor = np.linalg.cholesky(covariance)
            z = np.linalg.solve(cholesky_factor, d.T)
            return np.sum(z * z, axis=0)
        raise ValueError("Invalid distance metric")