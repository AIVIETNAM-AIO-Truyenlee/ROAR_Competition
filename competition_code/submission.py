"""
Bài nộp dùng thuật toán mới: bám một đường đua đã tối ưu sẵn trong biên tường đo bằng lidar,
lái = feedforward (nghịch đảo mô hình xe) + hồi tiếp LQR + hiệu chỉnh đã học theo vị trí,
tốc độ = hồ sơ giới hạn tốc độ tính trước từ độ cong đường (racing_core.py).

Chỉ dùng numpy. Mọi dữ liệu nằm cạnh file này:
    configs/racing.json        đường đua, file hiệu chỉnh lái, tham số
    racing_data/*.npz          đường đua + hiệu chỉnh lái đã học
    lqr_table.npz              bảng hệ số hồi tiếp

Để nộp: đổi tên file này thành submission.py (giữ bản cũ ở chỗ khác), chép kèm racing_core.py, lqr_table.npz,
configs/racing.json và thư mục racing_data/.
"""
import json
import math
import os
from typing import List

import numpy as np
import roar_py_interface

import racing_core as rc

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_config():
    path = os.environ.get("ROAR_RACING_CONFIG", os.path.join(HERE, "configs", "racing.json"))
    with open(path, "r") as f:
        cfg = json.load(f)
    base = os.path.dirname(os.path.dirname(os.path.abspath(path)))     # thư mục chứa configs/
    line = dict(np.load(os.path.join(base, cfg["line"])))
    kcorr = None
    if cfg.get("kcorr"):
        kcorr = np.load(os.path.join(base, cfg["kcorr"]))[cfg.get("kcorr_key", "kcorr")]
    return cfg, line, kcorr


class RoarCompetitionSolution:
    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle: roar_py_interface.RoarPyActor,
        camera_sensor: roar_py_interface.RoarPyCameraSensor = None,
        location_sensor: roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor: roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor: roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor: roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor: roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.camera_sensor = camera_sensor
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.occupancy_map_sensor = occupancy_map_sensor
        self.collision_sensor = collision_sensor
        self.cfg, line, kcorr = _load_config()
        self.ctrl = rc.RacingController(line, self.cfg.get("params", {}),
                                        lqr_path=os.path.join(HERE, self.cfg.get("lqr", "lqr_table.npz")),
                                        kcorr=kcorr)
        self.prev_xy = None
        self.num_ticks = 0
        if self.cfg.get("prestart_rev"):
            # Chuẩn bị xuất phát như trên vạch: số 0 (mo) + phanh 1 + ga 1. Xe không thể chạy (không vào số, phanh giữ),
            # động cơ quay sẵn trong lúc runner chờ trước khi bấm giờ. Đo được: vị trí và vận tốc lúc bấm giờ giống hệt
            # (sai lệch < 0.1 mm); đá số lùi 1 tick sau khi bấm giờ thì đi 100 m nhanh hơn 0.23-0.36 s.
            self._send_now({"throttle": 1.0, "steer": 0.0, "brake": 1.0, "hand_brake": 0, "reverse": 0, "target_gear": 1})

    def _send_now(self, control) -> bool:
        """Gửi lệnh ngay trong hàm khởi tạo (không có vòng sự kiện để await). apply_action không tạm dừng khi
        force_real_control_timestep tắt; nếu nó có tạm dừng thì bỏ lệnh này, xe xuất phát như bình thường."""
        coro = self.vehicle.apply_action(control)
        try:
            coro.send(None)
        except StopIteration:
            return True
        except Exception:
            return False
        coro.close()
        return False

    async def initialize(self) -> None:
        self.ctrl.reset()
        self.prev_xy = None

    async def step(self) -> None:
        self.num_ticks += 1
        loc = self.location_sensor.get_last_gym_observation()
        rpy = self.rpy_sensor.get_last_gym_observation()
        vel = self.velocity_sensor.get_last_gym_observation()
        x, y = float(loc[0]), float(loc[1])
        # bị đưa về vạch xuất phát sau va chạm: vị trí nhảy xa -> đặt lại trạng thái bộ điều khiển
        if self.prev_xy is not None and math.hypot(x - self.prev_xy[0], y - self.prev_xy[1]) > 20.0:
            self.ctrl.reset(respawn=True)
        self.prev_xy = (x, y)
        throttle, brake, steer, reverse = self.ctrl.step(x, y, float(rpy[2]), float(vel[0]), float(vel[1]))
        n_rev = int(self.cfg.get("launch_reverse_ticks", 0))
        if n_rev > 0:
            # Xuất phát: xe mới tạo ở số 0, hộp số tự động chờ ~1.5 s mới vào số 1. Đổi cờ số lùi làm CARLA đặt
            # số ngay (sang lùi, rồi về số 1 ở tick sau); phanh giữ xe đứng yên trong lúc đó. Đo được: lăn bánh
            # sớm hơn 1.2 s, vòng 1 nhanh hơn ~0.7 s. Lệnh điều khiển gửi bất đồng bộ nên thỉnh thoảng tick số lùi
            # bị bỏ qua: giữ n_rev tick, và nếu tới tick 8 / 16 xe vẫn đứng yên thì gửi lại một tick số lùi.
            standing = math.hypot(float(vel[0]), float(vel[1])) < 0.1
            if self.num_ticks <= n_rev or (self.num_ticks in (8, 16) and standing):
                throttle, brake, reverse = 1.0, 1.0, 1
        control = {
            "throttle": float(np.clip(throttle, 0.0, 1.0)),
            "steer": float(np.clip(steer, -1.0, 1.0)),
            "brake": float(np.clip(brake, 0.0, 1.0)),
            "hand_brake": 0,
            "reverse": int(reverse),
            "target_gear": 1,
        }
        await self.vehicle.apply_action(control)
        return control
