"""
Lõi thuật toán mới: bám một đường đua đã tối ưu sẵn (racing line) với hồ sơ tốc độ tính từ mô hình xe.

Chỉ dùng numpy (môi trường thi không có scipy). Không phụ thuộc CARLA, nên chạy được cả trong mô phỏng
offline (track/bikesim.py) lẫn trong submission.

Quy ước: toạ độ ROAR (x, y), yaw ngược chiều kim đồng hồ là dương; độ lệch ngang e > 0 = xe nằm bên TRÁI
đường chạy; độ cong kappa > 0 = rẽ trái; lệnh steer > 0 = rẽ PHẢI (giống CARLA).
"""
import math
import os

import numpy as np

# --------------------------------------------------------------------------------------------
# Mô hình xe (đo trên CARLA, xem track/analysis và track/data)
# --------------------------------------------------------------------------------------------
THRUST_KMH = np.array([0, 10, 33, 42, 52, 62, 72, 82, 93, 101, 120, 143, 152, 163, 172, 183, 192, 203,
                       212, 223, 232, 242, 248, 251, 253, 256, 258, 262], dtype=float)
THRUST_ACC = np.array([5.2, 4.93, 4.17, 4.06, 3.96, 3.85, 3.76, 3.65, 3.55, 3.45, 3.24, 3.00, 2.90, 2.78,
                       2.65, 2.54, 2.42, 2.31, 2.16, 2.06, 1.92, 1.80, 1.70, 1.30, 0.81, 0.20, 0.0, -1.0])
SCRUB_ALAT = np.array([0, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33], dtype=float)
SCRUB_ACC = np.array([0, 0.04, 0.11, 0.29, 0.50, 0.66, 1.05, 1.50, 2.09, 2.84, 3.61, 5.0, 6.5, 7.98,
                      10.0, 12.5, 16.0])
V_TOP = 257.0 / 3.6
WHEELBASE = 3.0
MAX_STEER_RAD = math.radians(70.0)
STEER_CURVE_KMH = [0.0, 20.0, 60.0, 120.0]
STEER_CURVE_VAL = [1.0, 0.9, 0.8, 0.7]


# hình học xe (đo từ vị trí bánh và trọng tâm trong CARLA)
REF_TO_REAR = 1.39        # từ điểm định vị của xe (vehicle location) tới cầu sau [m]
REF_TO_CG = 0.48          # trọng tâm nằm trước điểm định vị [m]
MU_TIRE = 3.5
G = 9.81
SLIP_PER_K = MU_TIRE / (20.0 * (1.0 - 1.0 / 3 + 1.0 / 27))    # tan(góc trượt) = SLIP_PER_K * K (lốp PhysX, tải tĩnh)
_K_GRID = np.linspace(0.0, 3.0, 3001)
_FBAR_GRID = _K_GRID - _K_GRID ** 2 / 3.0 + _K_GRID ** 3 / 27.0


MASS = 1845.0
L_F = 1.14                # trọng tâm -> cầu trước [m]
L_R = 3.007 - L_F
CG_H = 0.435              # chiều cao trọng tâm [m]
LAT_STIFF = 20.0
N_F0 = MASS * G * L_R / (L_F + L_R)      # tải tĩnh cầu trước / sau [N]
N_R0 = MASS * G * L_F / (L_F + L_R)


def axle_slip(force, load, rest_load):
    """Góc trượt [rad, cùng dấu với force] để một cầu sinh ra lực ngang `force` dưới tải `load` (lốp PhysX),
    kèm tỉ lệ độ cứng tiếp tuyến còn lại (0..1)."""
    load = max(load, 0.05 * rest_load)
    x = min(load / rest_load, 3.0)
    stiff = rest_load * LAT_STIFF * (x - x * x / 3.0 + x * x * x / 27.0)
    k = float(np.interp(min(abs(force) / (MU_TIRE * load), 0.999), _FBAR_GRID, _K_GRID))
    return math.copysign(math.atan(k * MU_TIRE * load / stiff), force), (1.0 - k / 3.0) ** 2


def tire_state(a_lat):
    """(góc trượt lốp [rad], tỉ lệ độ cứng tiếp tuyến còn lại 0..1) khi xe ôm cua ổn định với gia tốc ngang a_lat."""
    k = float(np.interp(min(abs(a_lat) / (MU_TIRE * G), 0.999), _FBAR_GRID, _K_GRID))
    return math.atan(SLIP_PER_K * k), (1.0 - k / 3.0) ** 2


def steer_gain(v):
    """Góc bánh trước [rad] khi steer = 1 ở tốc độ v [m/s]."""
    return MAX_STEER_RAD * np.interp(v * 3.6, STEER_CURVE_KMH, STEER_CURVE_VAL)


def speed_limit_profile(kappa, ds, a_lat_max, brake, scrub_scale=1.0, brake_lat=6.0):
    """Giới hạn tốc độ tại từng điểm của đường kín: vừa không vượt a_lat_max, vừa còn kịp giảm tốc cho mọi cua
    phía trước (lượt ngược của track/lapsim.py).

    Giảm tốc khả dụng = hãm do trượt ngang + phanh. Phanh chỉ được dùng hết khi xe đi thẳng: khi đang ôm cua,
    phanh làm cầu sau mất tải và xe xoay, nên lực phanh cho phép giảm tuyến tính về 0 tại a_lat = brake_lat.
    """
    k = np.abs(np.asarray(kappa, dtype=float))
    n = len(k)
    ds = np.broadcast_to(np.asarray(ds, dtype=float), (n,))
    bl = np.broadcast_to(np.asarray(brake_lat, dtype=float), (n,))   # có thể khác nhau theo vị trí
    v_cap = np.minimum(np.sqrt(a_lat_max / np.maximum(k, 1e-9)), V_TOP)
    start = int(np.argmin(v_cap))                 # tại điểm giới hạn thấp nhất, lượt ngược không đổi gì
    vb = v_cap.copy()
    nxt = v_cap[start]
    for step in range(1, n + 1):
        i = (start - step) % n
        est = nxt
        for _ in range(3):
            a = est * est * k[i]
            dec = brake * max(0.0, 1.0 - a / bl[i]) + scrub_scale * float(np.interp(a, SCRUB_ALAT, SCRUB_ACC))
            est = min(v_cap[i], math.sqrt(nxt * nxt + 2.0 * dec * ds[i]))
        vb[i] = est
        nxt = est
    return vb, v_cap


def zone_profile(s, total, base, spec, ramp=20.0):
    """Giá trị theo vị trí trên đường: `base`, riêng trong mỗi vùng "s0:s1:giá_trị" (s = quãng đường dọc đường đua [m],
    nhiều vùng cách nhau dấu phẩy) là giá_trị, chuyển tiếp dạng cosin `ramp` mét ở hai đầu bên trong vùng."""
    out = np.full(len(s), float(base))
    if not spec:
        return out
    for item in str(spec).split(","):
        s0, s1, val = (float(x) for x in item.split(":"))
        L = (s1 - s0) % total
        x = (np.asarray(s) - s0) % total
        w = np.clip(np.minimum(x, L - x) / ramp, 0.0, 1.0)
        w = np.where(x <= L, 0.5 - 0.5 * np.cos(np.pi * w), 0.0)
        out = out + w * (val - base)
    return out


def smooth_curvature(kappa, ds, sigma):
    """Làm mượt Gauss tuần hoàn độ cong (sigma theo mét), trả về (k, dk/ds, d2k/ds2) cũng đã làm mượt."""
    n = len(kappa)
    h = float(np.mean(ds))
    if sigma <= 0:
        k = np.asarray(kappa, dtype=float)
    else:
        w = int(math.ceil(3 * sigma / h))
        x = np.arange(-w, w + 1) * h
        g = np.exp(-0.5 * (x / sigma) ** 2)
        g /= g.sum()
        ext = np.concatenate([kappa[-w:], kappa, kappa[:w]])
        k = np.convolve(ext, g, mode="same")[w:-w]
    dk = (np.roll(k, -1) - np.roll(k, 1)) / (2 * h)
    d2k = (np.roll(k, -1) - 2 * k + np.roll(k, 1)) / (h * h)
    return k, dk, d2k


def p_slip_scale():
    return DEFAULT_PARAMS["slip_scale"]


def _interp1(x, xs, ys):
    """np.interp cho một số (nhanh hơn khi gọi hàng nghìn lần mỗi tick)."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if xs[m] <= x:
            lo = m
        else:
            hi = m
    return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / (xs[hi] - xs[lo])


_THR_V = [float(k) / 3.6 for k in THRUST_KMH]
_THR_A = [float(a) for a in THRUST_ACC]
_SCR_X = [float(a) for a in SCRUB_ALAT]
_SCR_Y = [float(a) for a in SCRUB_ACC]


class LongModel:
    """Đáp ứng dọc của xe theo lệnh ga/phanh, có trễ (khớp từ phép thử trên CARLA, track/analysis/long_fit.py).
    Phần lớn lực hãm là phanh động cơ khi nhả ga (-15 m/s2), phanh chân chỉ thêm 4-7 m/s2; cả hai lên/xuống chậm
    (hằng số thời gian 0.15-0.25 s), lệnh có hiệu lực sau 1 tick.
        u1 <- u1 + a1*(ga - u1);  e <- e + a_e*(E(u1, v) - e);  b <- b + a_b*(phanh*(B0 + B1*u1) - b)
        gia tốc = e - b - scrub_k*scrub(a_lat)"""
    G_NODES = [0.0, 0.5, 0.8, 1.0]

    def __init__(self, x):
        (self.c0, self.c1, g50, g80, g100, self.B0, self.B1, self.a1, self.ae_dn, self.ae_up,
         self.ab_up, self.ab_dn, self.scrub_k) = [float(v) for v in x]
        tot = g50 + g80 + g100
        self.g = [0.0, g50 / tot, (g50 + g80) / tot, 1.0]
        self.reset(10.0)

    def E(self, u, v):
        C = self.c0 + self.c1 * (v - 60.0)
        return -C + (_interp1(v, _THR_V, _THR_A) + C) * _interp1(u, self.G_NODES, self.g)

    def reset(self, v, thr=1.0, brk=0.0):
        self.u1 = thr
        self.e = self.E(thr, v)
        self.b = brk * (self.B0 + self.B1 * thr)
        self.pend = (thr, brk)

    def state(self):
        return (self.u1, self.e, self.b, self.pend)

    def set_state(self, st):
        self.u1, self.e, self.b, self.pend = st

    def step(self, v, thr, brk, a_lat):
        thr, brk, self.pend = self.pend[0], self.pend[1], (thr, brk)
        self.u1 += self.a1 * (thr - self.u1)
        et = self.E(self.u1, v)
        self.e += (self.ae_dn if et < self.e else self.ae_up) * (et - self.e)
        bt = brk * (self.B0 + self.B1 * self.u1)
        self.b += (self.ab_up if bt > self.b else self.ab_dn) * (bt - self.b)
        return self.e - self.b - self.scrub_k * _interp1(abs(a_lat), _SCR_X, _SCR_Y)


# các lệnh (ga, phanh) thử theo thứ tự từ ít hãm tới hãm nhiều nhất
PRED_CANDS = [(1.0, 0.0), (0.8, 0.0), (1.0, 1.0), (0.8, 1.0), (0.5, 1.0), (0.0, 1.0)]


DEFAULT_PARAMS = {
    # --- lập kế hoạch tốc độ ---
    "a_lat_max": 24.0,        # gia tốc ngang tối đa khi tính giới hạn tốc độ [m/s^2]
    "alat_zones": "",
    "brake_lat_zones": "",
    "thr_min_zones": "",
    "launch_blend": 0.0,      # [m] sau xuất phát/respawn: kéo độ lệch so với đường về 0 dần trong quãng này (0 = tắt)      # corner_throttle_min riêng theo vùng (vd 1.0 = không nhả ga khi ôm cua ở một khúc)    # brake_lat riêng theo vùng, cùng cú pháp (vd cho phép phanh lấn cua ở một khúc)         # a_lat_max riêng theo vùng: "s0:s1:a,..." (s dọc đường đua [m]); rỗng = dùng a_lat_max
    "brake_decel": 15.0,      # giảm tốc giả định khi tính điểm phanh [m/s^2]
    "brake_lat": 6.0,         # trên mức gia tốc ngang này thì không phanh nữa [m/s^2]
    "corner_throttle_min": 0.8,   # ga tối thiểu khi đang ôm cua (ga 0.8 ~ không kéo, không hãm bằng động cơ)
    "scrub_scale": 1.0,
    "speed_scale": 1.0,       # nhân toàn bộ giới hạn tốc độ (dùng khi chạy thử chậm)
    "v_max": 1000.0,          # trần tốc độ [m/s] (dùng khi chạy chậm để khảo sát đường)
    # --- dọc ---
    "brake_lead": 0.30,       # nhìn trước [s] khi quyết định phanh (bù trễ lên lực phanh)
    "brake_on": 0.5,          # bắt đầu phanh khi v vượt giới hạn quá mức này [m/s]
    "brake_gain": 0.5,        # lực phanh = brake_gain * (v - giới hạn) (kẹp 0..1)
    "throttle_gain": 4.0,     # ga = 0.5 + throttle_gain * (giới hạn - v) (kẹp 0..1)
    "use_reverse_brake": False,
    # luật dọc: "lag" = luật cũ (nhìn trước brake_lead); "pred" = dự báo bằng mô hình trễ LongModel: mỗi tick chọn
    # lệnh ít hãm nhất mà nếu gửi bây giờ rồi phanh hết sức từ tick sau thì tốc độ dự báo không vượt v_lim
    "long_mode": "lag",
    "plant": [14.7494, 0.1416, 0.3991, 0.3895, 0.3095, 4.1591, 2.5474, 0.2769, 0.3714, 0.2022, 0.1917, 0.2291, 0.9686],
    "pred_tol": -0.3,         # [m/s] tốc độ dự báo phải <= v_lim + pred_tol
    "pred_dscale": 0.9,       # khi dự báo giả sử lực hãm chỉ bằng chừng này lần mô hình (dự phòng sai số)
    "pred_obs": 0.3,          # hiệu chỉnh trạng thái mô hình theo gia tốc đo
    "pred_horizon": 70,       # [tick]
    # --- ngang ---
    "ff_lead": 0.03,          # nhìn trước độ cong [s] (~nửa tick: lệnh được giữ suốt 0.05 s)
    "ff_gain": 1.0,           # nhân phần feedforward
    "fb_gain": 1.0,           # nhân toàn bộ hồi tiếp LQR
    "slip_scale": 0.93,       # nhân góc trượt dự đoán (đo trên CARLA: 0.87-0.96 lần mô hình)
    "iz": 4000.0,             # mô-men quán tính quay của xe dùng trong feedforward [kg m^2]
    "ff_dyn": 1.0,            # 1 = feedforward có tính động lực quay thân xe (0 = chỉ dùng độ cong tĩnh)
    "ff_iz_gain": 1.0,        # nhân phần mô-men quán tính trong feedforward
    "ff_sigma": 4.0,          # [m] làm mượt Gauss độ cong dùng cho feedforward (đạo hàm bậc 1, 2 rất nhạy với gợn nhỏ)
    "understeer": 0.0,        # [rad/(m/s^2)] bù thiếu lái: delta += understeer * a_lat
    "steer_max": 1.0,
    "lqr_file": "",           # bảng LQR khác (cạnh racing_core.py) khi không truyền lqr_path
    "lqr2_file": "",          # bảng LQR thứ hai, dùng trong các vùng lqr2_zones ("s0:s1:1,...", chuyển tiếp cosin 20 m)
    "lqr2_zones": "",
    # --- sau respawn / mất lái ---
    "rec_speed": 5.5,         # [m/s] tốc độ khi đang hồi phục sau respawn
    "rec_lookahead": 6.0,     # [m] điểm đuổi theo trên đường khi hồi phục (pure pursuit)
    "rec_th_done": 0.15,      # [rad] hết hồi phục khi sai hướng nhỏ hơn mức này ...
    "rec_e_done": 4.5,        # [m] ... và lệch ngang nhỏ hơn mức này (phần lệch còn lại do nhập làn mượt xử lý)
    "rec_max_ticks": 200,     # hồi phục tối đa 10 s
    "lost_th": 0.8,           # [rad] sai hướng thân xe so với đường lớn hơn mức này khi đang chạy = mất lái
    "lost_e": 2.0,            # [m] hoặc lệch khỏi đường mục tiêu lớn hơn mức này
    "lost_v": 8.0,            # [m/s] chỉ xét mất lái khi nhanh hơn mức này
    "e_max_fb": 3.0,          # kẹp sai số ngang đưa vào hồi tiếp [m]
}


class RacingLine:
    """Đường đua kín lấy mẫu ~1 m: toạ độ, hướng, độ cong, quãng đường."""

    def __init__(self, P, kappa=None, dkappa=None):
        P = np.asarray(P, dtype=float)
        self.P = P
        self.n = len(P)
        nxt = np.roll(P, -1, axis=0)
        prv = np.roll(P, 1, axis=0)
        seg = nxt - P
        self.ds = np.hypot(seg[:, 0], seg[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(self.ds)[:-1]])
        self.total = float(self.ds.sum())
        tang = nxt - prv
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        self.tang = tang
        self.normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
        a = P - prv
        la = np.hypot(a[:, 0], a[:, 1])
        lc = np.hypot((nxt - prv)[:, 0], (nxt - prv)[:, 1])
        self.kappa = 2.0 * (a[:, 0] * seg[:, 1] - a[:, 1] * seg[:, 0]) / np.maximum(la * self.ds * lc, 1e-12)
        if kappa is not None:                       # độ cong giải tích từ spline (track/finalize_line.py)
            self.kappa = np.asarray(kappa, dtype=float)
        if dkappa is not None:
            self.dkappa = np.asarray(dkappa, dtype=float)
        else:
            self.dkappa = (np.roll(self.kappa, -1) - np.roll(self.kappa, 1)) / (self.ds + np.roll(self.ds, 1))
        self._idx = None

    def locate(self, x, y):
        """(i, frac, e): xe nằm giữa điểm i và i+1 (frac 0..1), lệch ngang e (trái dương)."""
        p = np.array([x, y])
        if self._idx is None:
            i = int(np.argmin(np.sum((self.P - p) ** 2, axis=1)))
        else:
            cand = (self._idx + np.arange(-8, 60)) % self.n
            d2 = np.sum((self.P[cand] - p) ** 2, axis=1)
            i = int(cand[np.argmin(d2)])
            if d2.min() > 30.0 ** 2:            # lạc xa (ví dụ sau khi bị đưa về vạch xuất phát): tìm lại toàn cục
                i = int(np.argmin(np.sum((self.P - p) ** 2, axis=1)))
        # chiếu lên đoạn i-1 -> i hoặc i -> i+1
        t = float((p - self.P[i]) @ self.tang[i])
        if t < 0:
            i = (i - 1) % self.n
        seg = self.P[(i + 1) % self.n] - self.P[i]
        L = self.ds[i]
        frac = float(np.clip(((p - self.P[i]) @ seg) / (L * L), 0.0, 1.0))
        foot = self.P[i] + frac * seg
        nrm = np.array([-seg[1], seg[0]]) / L
        e = float((p - foot) @ nrm)
        self._idx = i
        return i, frac, e

    def at(self, arr, i, frac, ahead=0.0):
        """Nội suy mảng theo vị trí (i, frac) cộng thêm `ahead` mét về phía trước."""
        pos = self.s[i] + frac * self.ds[i] + ahead
        pos %= self.total
        j = int(np.searchsorted(self.s, pos, side="right") - 1) % self.n
        f = (pos - self.s[j]) / self.ds[j]
        return (1.0 - f) * arr[j] + f * arr[(j + 1) % self.n]


class RacingController:
    def __init__(self, line, params=None, lqr_path=None, kcorr=None):
        """line: mảng (N,2) hoặc dict/npz có P (+ kappa, dkappa giải tích).
        kcorr: hiệu chỉnh độ cong lái đã học theo vị trí (N,) [1/m], cộng vào feedforward (track/learn_steer.py)."""
        self.p = dict(DEFAULT_PARAMS)
        if params:
            self.p.update(params)
        if isinstance(line, np.ndarray):
            self.line = RacingLine(line)
        else:
            keys = getattr(line, "files", None) or list(line.keys())
            self.line = RacingLine(line["P"], line["kappa"] if "kappa" in keys and "dkappa" in keys else None,
                                   line["dkappa"] if "dkappa" in keys else None)
        self.heading = np.unwrap(np.arctan2(self.line.tang[:, 1], self.line.tang[:, 0]))
        self.kcorr = np.zeros(self.line.n) if kcorr is None else np.asarray(kcorr, dtype=float)
        # độ cong làm mượt + đạo hàm của nó, chỉ dùng cho feedforward lái
        self.k_ff, self.dk_ff, self.d2k_ff = smooth_curvature(self.line.kappa, self.line.ds, self.p["ff_sigma"])
        assert len(self.kcorr) == self.line.n, "kcorr phải cùng số điểm với đường đua"
        self.prev_v = None
        self.replan()
        tab = np.load(lqr_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), self.p.get("lqr_file") or "lqr_table.npz"))
        self.lqr_speeds, self.lqr_scales, self.lqr_K = tab["speeds"], tab["scales"], tab["K"]
        self.lqr2_K, self.lqr2_w = None, None
        if self.p.get("lqr2_file") and self.p.get("lqr2_zones"):
            t2 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), self.p["lqr2_file"]))
            assert np.allclose(t2["speeds"], self.lqr_speeds) and np.allclose(t2["scales"], self.lqr_scales)
            self.lqr2_K = t2["K"]
            self.lqr2_w = zone_profile(self.line.s, self.line.total, 0.0, self.p["lqr2_zones"])
        self.prev_delta = 0.0
        self.prev_yaw = None
        self.braking = False
        self.launch = None
        self.recover = False
        self.recover_ticks = 0
        self.rec_stuck = 0
        self.rec_rev = 0
        self.dbg = {}

    def replan(self):
        p = self.p
        a_lat = zone_profile(self.line.s, self.line.total, p["a_lat_max"], p.get("alat_zones", ""))
        self.brake_lat = zone_profile(self.line.s, self.line.total, p["brake_lat"], p.get("brake_lat_zones", ""))
        self.thr_min = zone_profile(self.line.s, self.line.total, p["corner_throttle_min"], p.get("thr_min_zones", ""))
        self.v_lim, self.v_cap = speed_limit_profile(self.line.kappa, self.line.ds, a_lat,
                                                     p["brake_decel"], p["scrub_scale"], self.brake_lat)
        self.v_lim = self.v_lim * p["speed_scale"]
        self.v_cap = self.v_cap * p["speed_scale"]
        self.v_lim = np.minimum(self.v_lim, p["v_max"])
        # cho luật dọc dự báo: v_lim nhỏ nhất trong 400 m phía trước (dừng dự báo sớm khi đã chắc chắn an toàn)
        ln = self.line
        w = int(400.0 / float(np.mean(ln.ds)))
        ext = np.concatenate([self.v_lim, self.v_lim[:w]])
        self.v_min_ahead = np.array([ext[k:k + w].min() for k in range(ln.n)])
        self._pl = (ln.ds.tolist(), self.v_lim.tolist(), ln.kappa.tolist(), self.brake_lat.tolist(), self.thr_min.tolist())
        self.lm = LongModel(p["plant"]) if p.get("long_mode") == "pred" else None
        self.lm_prev = None

    def gains(self, v, scale, i=None):
        """Nội suy bảng LQR theo tốc độ và mức mềm của lốp. Trả về K (5,) cho [e, e_dot, th, th_dot, delta_prev].
        Trong vùng lqr2_zones (điểm i) trộn với bảng thứ hai theo trọng số vùng."""
        sc = self.lqr_scales                       # giảm dần: 1.0 ... 0.25
        scale = float(np.clip(scale, sc[-1], sc[0]))
        a = int(np.clip(np.searchsorted(-sc, -scale, side="right") - 1, 0, len(sc) - 2))
        f = (sc[a] - scale) / (sc[a] - sc[a + 1])

        def table(KT):
            ka = np.array([np.interp(v, self.lqr_speeds, KT[a, :, c]) for c in range(5)])
            kb = np.array([np.interp(v, self.lqr_speeds, KT[a + 1, :, c]) for c in range(5)])
            return (1.0 - f) * ka + f * kb
        K = table(self.lqr_K)
        if self.lqr2_K is not None and i is not None and self.lqr2_w[i] > 0.0:
            w = float(self.lqr2_w[i])
            K = (1.0 - w) * K + w * table(self.lqr2_K)
        return K

    def reset(self, respawn=False):
        self.line._idx = None
        self.launch = None
        self.recover = bool(respawn)
        self.recover_ticks = 0
        self.rec_stuck = 0
        self.rec_rev = 0
        self.prev_yaw = None
        self.prev_delta = 0.0
        self.prev_v = None
        self.braking = False
        self.lm_prev = None

    def _pred_safe(self, i, frac, v, thr, brk):
        """Gửi (thr, brk) ở tick này rồi phanh hết sức (trong giới hạn khi đang ôm cua) từ tick sau: tốc độ dự báo có
        luôn <= v_lim + pred_tol không? Trạng thái mô hình được khôi phục sau khi thử."""
        p = self.p
        ds, vl, kap, bl, tm = self._pl
        n = len(ds)
        lm = self.lm
        st = lm.state()
        tol = p["pred_tol"]
        dsc = p["pred_dscale"]
        j, d_in = i, frac * ds[i]
        ok = True
        for k in range(int(p["pred_horizon"])):
            f = d_in / ds[j]
            j1 = j + 1 if j + 1 < n else 0
            kk = kap[j] + f * (kap[j1] - kap[j])
            a_lat = v * v * kk
            if k > 0:
                cor = min(abs(a_lat) / bl[j], 1.0)
                thr, brk = tm[j] * cor, 1.0 - cor
            a = lm.step(v, thr, brk, a_lat)
            if a < 0.0 and k > 0:
                a *= dsc
            d_in += v * 0.05 + 0.5 * a * 0.0025
            v = max(v + a * 0.05, 0.1)
            while d_in >= ds[j]:
                d_in -= ds[j]
                j = j + 1 if j + 1 < n else 0
            f = d_in / ds[j]
            j1 = j + 1 if j + 1 < n else 0
            if v > vl[j] + f * (vl[j1] - vl[j]) + tol:
                ok = False
                break
            if a < 0.0 and v < self.v_min_ahead[j] - 1.0:
                break
        lm.set_state(st)
        return ok

    def _pred_long(self, i, frac, v, a_lat_line, cornering, thr_floor, dt):
        """Luật dọc dự báo. Trả về (ga, phanh)."""
        lm = self.lm
        if self.lm_prev is None:
            lm.reset(v, 1.0, 0.0)
        else:
            v0, al0, (t0, b0) = self.lm_prev
            a_model = lm.step(v0, t0, b0, al0)                       # mô hình đi theo lệnh thật của tick trước
            lm.e += self.p["pred_obs"] * ((v - v0) / dt - a_model)    # hiệu chỉnh theo gia tốc đo
        choice = None
        for ct, cb in PRED_CANDS:
            thr, brk = max(ct, thr_floor), cb * (1.0 - cornering)
            if self._pred_safe(i, frac, v, thr, brk):
                choice = (thr, brk)
                break
        if choice is None:
            choice = (thr_floor, 1.0 - cornering)
        self.lm_prev = (v, a_lat_line, choice)
        return choice

    def _recovery_step(self, x, y, yaw, v, i, frac, e, th):
        """Sau respawn: xe có thể đang lăn và lệch hướng nhiều (lệnh cuối trước va chạm được giữ suốt 20 tick
        respawn). Chạy chậm, đuổi theo một điểm phía trước trên đường (pure pursuit) tới khi thẳng hướng và gần
        đường, rồi trả về bộ điều khiển chính (nhập làn mượt từ độ lệch còn lại)."""
        p = self.p
        ln = self.line
        self.lm_prev = None
        self.recover_ticks += 1
        if self.recover_ticks > 5 and ((abs(th) < p["rec_th_done"] and abs(e) < p["rec_e_done"])
                                        or self.recover_ticks > p["rec_max_ticks"]):
            self.recover = False
            self.launch = None
            self.prev_delta = 0.0
            return None
        Ld = max(p["rec_lookahead"], 1.2 * v)
        s_t = (ln.s[i] + frac * ln.ds[i] + Ld) % ln.total
        j = int(np.searchsorted(ln.s, s_t)) % ln.n
        alpha = (math.atan2(ln.P[j, 1] - y, ln.P[j, 0] - x) - yaw + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2.0 * (L_F + L_R) * math.sin(alpha), Ld)
        g = float(steer_gain(max(v, 3.0)))
        steer = float(np.clip(-delta / g, -1.0, 1.0))
        # kẹt (thường là mũi xe tì vào tường sau khi lăn trong lúc respawn): lùi ~1.2 s, lái ngược chiều để mũi xe
        # xoay về phía đường, rồi đi tới lại
        self.rec_stuck = self.rec_stuck + 1 if v < 0.5 else 0
        if self.rec_rev == 0 and self.rec_stuck > 10 and self.recover_ticks > 15:
            self.rec_rev = 24
            self.rec_stuck = 0
        if self.rec_rev > 0:
            self.rec_rev -= 1
            self.prev_delta = 0.0
            self.prev_yaw = yaw
            self.dbg = dict(i=i, e=e, e_dot=0.0, th=th, th_ss=0.0, r=0.0, a_lat=0.0, target=0.0, kappa=0.0,
                            delta_ff=0.0, delta=-delta, s=ln.s[i] + frac * ln.ds[i], recover=True, reverse=True)
            return 0.6, 0.0, float(np.clip(delta / g, -1.0, 1.0)), 1
        vt = p["rec_speed"]
        if v > vt + 1.0:
            thr, brk = 0.0, float(min(1.0, 0.3 * (v - vt)))
        else:
            thr, brk = float(np.clip(0.4 + 0.3 * (vt - v), 0.0, 0.7)), 0.0
        self.prev_delta = -steer * g
        self.prev_yaw = yaw
        self.dbg = dict(i=i, e=e, e_dot=0.0, th=th, th_ss=0.0, r=0.0, a_lat=0.0, target=vt, kappa=0.0,
                        delta_ff=0.0, delta=delta, s=ln.s[i] + frac * ln.ds[i], recover=True)
        return thr, brk, steer, 0

    def step(self, x, y, yaw, vx, vy, dt=0.05):
        p = self.p
        ln = self.line
        v = math.hypot(vx, vy)
        i, frac, e = ln.locate(x, y)
        ve = max(v, 3.0)

        # ---------------- ngang: feedforward + hồi tiếp trạng thái LQR ----------------
        nrm = ln.normal[i]
        e_dot = vx * nrm[0] + vy * nrm[1]                       # tốc độ rời xa đường chạy [m/s]
        # nội suy hướng theo góc (đúng cả ở điểm nối vòng, nơi heading nhảy 2*pi)
        j1 = (i + 1) % ln.n
        psi_d = self.heading[i] + frac * ((self.heading[j1] - self.heading[i] + math.pi) % (2 * math.pi) - math.pi)
        th = (yaw - psi_d + math.pi) % (2 * math.pi) - math.pi  # sai số hướng thân xe
        if self.recover:
            out = self._recovery_step(x, y, yaw, v, i, frac, e, th)
            if out is not None:
                return out
        # nhập làn mượt sau xuất phát/respawn: đường mục tiêu lệch e0*w(u) so với đường đua, w bậc 5 từ 1 về 0
        if p["launch_blend"] > 0 and self.launch is not False:  # False = đã nhập làn xong, không bật lại ở vòng sau
            s_now = ln.s[i] + frac * ln.ds[i]
            if self.launch is None:
                self.launch = (s_now, e)
            s0, e0 = self.launch
            d = (s_now - s0 + 0.5 * ln.total) % ln.total - 0.5 * ln.total   # quãng đã đi, có dấu
            u = max(d, 0.0) / p["launch_blend"]
            if u >= 1.0:
                self.launch = False
            else:
                w = 1.0 - u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
                slope = -e0 * 30.0 * u * u * (1.0 - u) ** 2 / p["launch_blend"]     # d(lệch mục tiêu)/ds
                e = e - e0 * w
                e_dot = e_dot - v * slope
                th = th - math.atan(slope)
        if self.prev_yaw is None:
            r = 0.0
        else:
            r = ((yaw - self.prev_yaw + math.pi) % (2 * math.pi) - math.pi) / dt
        self.prev_yaw = yaw
        kappa_now = ln.at(ln.kappa, i, frac)
        self.prev_v = v
        a_lat = ve * ve * kappa_now
        # --- feedforward: nghịch đảo mô hình xe đạp dọc theo đường chạy (coi tốc độ không đổi trong ~0.25 s).
        # Hướng thân xe mong muốn so với tiếp tuyến: th_ref(s) = alpha_r(s) - REF_TO_REAR * kappa(s)
        #   (mũi xe chúi vào trong cua một góc bằng góc trượt cầu sau).
        # Tốc độ quay cần có: r = v*kappa + d(th_ref)/dt  -> khi vào cua xe phải quay nhanh hơn v*kappa để kịp tạo góc trượt.
        # Lực ngang từng cầu: F_f + F_r = m*a_y ;  L_F*F_f - L_R*F_r = Iz * dr/dt  -> góc trượt -> góc lái.
        wheelbase = L_F + L_R
        s_ff = ve * p["ff_lead"]
        dyn = p["ff_dyn"]
        kap = ln.at(self.k_ff, i, frac, ahead=s_ff)
        dkap = ln.at(self.dk_ff, i, frac, ahead=s_ff)
        d2kap = ln.at(self.d2k_ff, i, frac, ahead=s_ff)
        v2 = ve * ve
        a_y = v2 * kap
        da = 1.5
        sl = [p["slip_scale"] * axle_slip(MASS * (a_y + j * da) * L_F / wheelbase, N_R0, N_R0)[0] for j in (-1, 0, 1)]
        dA = (sl[2] - sl[0]) / (2 * da)                       # d(góc trượt cầu sau)/d(a_y)
        d2A = (sl[2] - 2 * sl[1] + sl[0]) / (da * da)
        dth_ds = (dA * v2 - REF_TO_REAR) * dkap                # d(th_ref)/ds
        d2th_ds = d2A * v2 * v2 * dkap * dkap + (dA * v2 - REF_TO_REAR) * d2kap
        r_des = ve * kap + dyn * ve * dth_ds
        r_dot = v2 * dkap + dyn * v2 * d2th_ds
        m_yaw = p["ff_iz_gain"] * p["iz"] * r_dot
        f_f = (MASS * a_y * L_R + m_yaw) / wheelbase
        f_r = (MASS * a_y * L_F - m_yaw) / wheelbase
        alpha_f, stiff_f = axle_slip(f_f, N_F0, N_F0)
        alpha_r, stiff_r = axle_slip(f_r, N_R0, N_R0)
        alpha_f *= p["slip_scale"]
        alpha_r *= p["slip_scale"]
        delta_ff = p["ff_gain"] * (wheelbase * r_des / ve + alpha_f - alpha_r) + p["understeer"] * a_y
        delta_ff += wheelbase * ln.at(self.kcorr, i, frac, ahead=s_ff)      # hiệu chỉnh đã học theo vị trí
        th_ss = alpha_r - REF_TO_REAR * kap
        th_dot = r - r_des
        kappa_ff = kap
        K = self.gains(ve, min(stiff_f, stiff_r), i)
        d = REF_TO_CG
        e_fb = float(np.clip(e, -p["e_max_fb"], p["e_max_fb"]))
        fb = K[0] * e_fb + K[1] * e_dot + (K[2] + d * K[0]) * (th - th_ss) + (K[3] + d * K[1]) * th_dot
        self._prev_delta_in = self.prev_delta
        delta = delta_ff - p["fb_gain"] * (fb + K[4] * (self.prev_delta - delta_ff))
        g = float(steer_gain(ve))
        steer = float(np.clip(-delta / g, -p["steer_max"], p["steer_max"]))
        self.prev_delta = -steer * g
        a_des = a_lat

        # mất lái (xe xoay ngang / văng xa khỏi đường): phanh hết, trả bánh thẳng. Nếu sắp đâm thì lệnh cuối cùng
        # trước va chạm là lệnh này, nên trong 20 tick respawn (lệnh cuối vẫn được giữ) xe đứng yên ở vạch xuất phát.
        if v > p["lost_v"] and (abs(th) > p["lost_th"] or abs(e) > p["lost_e"]):
            self.dbg = dict(i=i, e=e, e_dot=e_dot, th=th, th_ss=th_ss, r=r, a_lat=a_lat, target=0.0, kappa=kappa_now,
                            delta_ff=delta_ff, delta=0.0, s=ln.s[i] + frac * ln.ds[i], lost=True)
            self.prev_delta = 0.0
            self.lm_prev = None if self.lm is None else (v, v * v * kappa_now, (0.0, 1.0))
            return 0.0, 1.0, 0.0, 0
        # ---------------- dọc ----------------
        v_now = ln.at(self.v_lim, i, frac)
        v_ahead = ln.at(self.v_lim, i, frac, ahead=ve * p["brake_lead"])
        target = min(v_now, v_ahead)
        over = v - target
        # mức "đang ôm cua": 0 = đi thẳng (được phanh hết), 1 = đang cua gắt (không phanh, giữ ga >= corner_throttle_min)
        a_meas = abs(r) * v
        cornering = float(np.clip(max(a_meas, abs(a_lat)) / self.brake_lat[i], 0.0, 1.0))
        thr_floor = self.thr_min[i] * cornering
        throttle, brake, reverse = 1.0, 0.0, 0
        if self.lm is not None:
            throttle, brake = self._pred_long(i, frac, v, v * v * kappa_now, cornering, thr_floor, dt)
            target = v_now
        elif over > p["brake_on"] or (self.braking and over > 0.0):
            self.braking = True
            if p["use_reverse_brake"] and cornering < 0.3:
                throttle, brake, reverse = 1.0, 1.0, 1
            else:
                brake = float(np.clip(p["brake_gain"] * over, 0.0, 1.0)) * (1.0 - cornering)
                throttle = thr_floor
        else:
            self.braking = False
            throttle = float(np.clip(p["throttle_gain"] * (-over) + 0.5, thr_floor, 1.0))
        self.dbg = dict(i=i, e=e, e_dot=e_dot, th=th, th_ss=th_ss, r=r, a_lat=a_des, target=target, kappa=kappa_now,
                        delta_ff=delta_ff, delta=delta, s=ln.s[i] + frac * ln.ds[i],
                        fb_e=K[0] * e_fb, fb_ed=K[1] * e_dot, fb_th=(K[2] + d * K[0]) * (th - th_ss),
                        fb_r=(K[3] + d * K[1]) * th_dot, fb_u=K[4] * (self._prev_delta_in - delta_ff), r_des=r_des,
                        kc=wheelbase * ln.at(self.kcorr, i, frac, ahead=s_ff))
        return throttle, brake, steer, reverse
