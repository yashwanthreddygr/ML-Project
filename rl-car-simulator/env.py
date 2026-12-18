"""
2D Self-Driving Car Environment for Reinforcement Learning.
Provides preset circuits (Oval Circuit, Hairpin GP, Figure-8), an interactive
Draw Track Mode builder, car kinematics, 7 raycast distance sensors, sequential
reward gates, and visual feedback state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pygame

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 760

MAX_RAY_DIST = 200.0
SENSOR_ANGLES_DEG = [-75.0, -50.0, -25.0, 0.0, 25.0, 50.0, 75.0]

# Action IDs
ACTION_LEFT = 0
ACTION_RIGHT = 1
ACTION_ACCEL = 2
ACTION_BRAKE = 3
ACTION_NAMES = ["Steer Left", "Steer Right", "Accelerate", "Brake / Coast"]

# Colors
BG_SLATE = (15, 23, 42)
ASPHALT_COLOR = (39, 48, 66)
BORDER_OUTER = (226, 232, 240)
BORDER_INNER = (100, 116, 139)
CENTERLINE_COLOR = (71, 85, 105)


@dataclass
class FloatingText:
    x: float
    y: float
    text: str
    color: Tuple[int, int, int]
    ttl: int = 45
    max_ttl: int = 45


@dataclass
class RewardGate:
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    center: Tuple[float, float]
    pulse_timer: int = 0


def _catmull_rom_spline(points: List[Tuple[float, float]], samples_per_seg: int = 16) -> List[Tuple[float, float]]:
    """Interpolate a closed loop smoothly using Catmull-Rom splines."""
    n = len(points)
    if n < 3:
        return points
    out: List[Tuple[float, float]] = []
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    return out


def _segments_intersect(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> bool:
    """Return True if line segment a1-a2 intersects segment b1-b2."""
    def ccw(p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = ccw(b1, b2, a1)
    d2 = ccw(b1, b2, a2)
    d3 = ccw(a1, a2, b1)
    d4 = ccw(a1, a2, b2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def _preset_control_points(preset_name: str) -> Tuple[List[Tuple[float, float]], int]:
    """Return closed-loop control points and road half-width for each preset track."""
    if preset_name == "Oval Circuit":
        pts = [
            (270, 155),
            (450, 145),
            (630, 155),
            (765, 250),
            (785, 380),
            (765, 510),
            (630, 605),
            (450, 615),
            (270, 605),
            (135, 510),
            (115, 380),
            (135, 250),
        ]
        return pts, 52

    if preset_name == "Hairpin GP":
        pts = [
            (220, 145),
            (460, 130),
            (710, 145),
            (795, 240),
            (750, 355),
            (580, 350),
            (520, 445),
            (690, 520),
            (765, 620),
            (570, 655),
            (360, 595),
            (250, 640),
            (125, 575),
            (135, 420),
            (260, 370),
            (135, 260),
        ]
        return pts, 46

    # Figure-8
    pts = [
        (240, 165),
        (375, 225),
        (450, 380),
        (525, 535),
        (660, 595),
        (785, 495),
        (770, 265),
        (650, 165),
        (525, 235),
        (450, 380),
        (375, 525),
        (240, 595),
        (115, 495),
        (125, 265),
    ]
    return pts, 46


class TrackEnv:
    """2D racing environment with raycast sensors, reward gates, and track builder."""

    def __init__(self, preset: str = "Oval Circuit") -> None:
        self.width = CANVAS_WIDTH
        self.height = CANVAS_HEIGHT
        self.drivable_mask = np.zeros((self.width, self.height), dtype=bool)
        self.track_surface = pygame.Surface((self.width, self.height))
        self.centerline: List[Tuple[float, float]] = []
        self.gates: List[RewardGate] = []
        self.road_half_width = 50
        self.preset_name = preset

        self.spawn_x = 450.0
        self.spawn_y = 145.0
        self.spawn_angle = 0.0

        # Car state
        self.car_x = 0.0
        self.car_y = 0.0
        self.car_angle = 0.0  # radians
        self.car_speed = 2.5
        self.min_speed = 1.2
        self.max_speed = 6.5
        self.turn_rate = math.radians(5.8)
        self.accel_step = 0.35
        self.brake_step = 0.40

        # Episode tracking
        self.next_gate_idx = 0
        self.gates_passed_total = 0
        self.laps_completed = 0
        self.steps_in_episode = 0
        self.steps_since_gate = 0
        self.max_steps_without_gate = 260
        self.episode_reward = 0.0

        # Sensor / visual telemetry
        self.ray_distances: List[float] = [1.0] * len(SENSOR_ANGLES_DEG)
        self.ray_endpoints: List[Tuple[float, float]] = [(0.0, 0.0)] * len(SENSOR_ANGLES_DEG)
        self.current_trail: List[Tuple[float, float]] = []
        self.best_trail: List[Tuple[float, float]] = []
        self.best_score_for_trail = -1e9
        self.floating_texts: List[FloatingText] = []

        # Custom drawing buffer
        self.drawn_points: List[Tuple[float, float]] = []

        # Precompute ray step offsets for fast vectorized raycasting
        self._ray_angles = np.radians(SENSOR_ANGLES_DEG).astype(np.float32)
        self._ray_steps = np.arange(3.0, MAX_RAY_DIST + 1.0, 3.0, dtype=np.float32)

        self.load_preset(preset)

    def load_preset(self, preset_name: str) -> None:
        self.preset_name = preset_name
        ctrl, half_w = _preset_control_points(preset_name)
        spline = _catmull_rom_spline(ctrl, samples_per_seg=18)
        self._build_track_from_centerline(spline, half_w, closed=True)
        self.best_trail = []
        self.best_score_for_trail = -1e9
        self.reset()

    def build_custom_track(self, points: List[Tuple[float, float]], half_width: int = 48) -> bool:
        """Compile a user-drawn polyline into a closed drivable loop with gates."""
        if len(points) < 10:
            return False
        # Subsample points so spacing is ~22 px
        filtered = [points[0]]
        for pt in points[1:]:
            if math.hypot(pt[0] - filtered[-1][0], pt[1] - filtered[-1][1]) >= 20.0:
                filtered.append(pt)
        if len(filtered) < 8:
            return False
        self.preset_name = "Custom Track"
        spline = _catmull_rom_spline(filtered, samples_per_seg=10)
        self._build_track_from_centerline(spline, half_width, closed=True)
        self.best_trail = []
        self.best_score_for_trail = -1e9
        self.reset()
        return True

    def _build_track_from_centerline(
        self,
        centerline: List[Tuple[float, float]],
        half_width: int,
        closed: bool = True,
    ) -> None:
        self.centerline = centerline
        self.road_half_width = half_width

        # 1. Paint road mask onto an offscreen surface then extract exact mask
        mask_surf = pygame.Surface((self.width, self.height))
        mask_surf.fill((0, 0, 0))
        n = len(centerline)
        for i in range(n):
            p = (int(centerline[i][0]), int(centerline[i][1]))
            pygame.draw.circle(mask_surf, (255, 255, 255), p, half_width)
            if i + 1 < n or closed:
                p_next = centerline[(i + 1) % n]
                pygame.draw.line(
                    mask_surf,
                    (255, 255, 255),
                    p,
                    (int(p_next[0]), int(p_next[1])),
                    half_width * 2,
                )

        # Keep track strictly inside a small safety margin from canvas edges
        arr = pygame.surfarray.array3d(mask_surf)[:, :, 0] > 128
        arr[:8, :] = False
        arr[-8:, :] = False
        arr[:, :8] = False
        arr[:, -8:] = False
        self.drivable_mask = arr

        # 2. Compute crisp border mask by dilating drivable_mask by 4 px
        dilated = arr.copy()
        for dx, dy in [(-4, 0), (4, 0), (0, -4), (0, 4), (-3, -3), (3, -3), (-3, 3), (3, 3)]:
            shifted = np.roll(arr, shift=(dx, dy), axis=(0, 1))
            dilated |= shifted
        border_mask = dilated & (~arr)

        # 3. Render dark-slate background, crisp borders, and asphalt onto track_surface
        rgb = np.zeros((self.width, self.height, 3), dtype=np.uint8)
        rgb[:, :] = BG_SLATE
        rgb[border_mask] = BORDER_OUTER
        rgb[arr] = ASPHALT_COLOR
        pygame.surfarray.blit_array(self.track_surface, rgb)

        # Subtle dashed centerline
        for i in range(0, n, 4):
            p1 = centerline[i]
            p2 = centerline[(i + 2) % n]
            pygame.draw.line(
                self.track_surface,
                CENTERLINE_COLOR,
                (int(p1[0]), int(p1[1])),
                (int(p2[0]), int(p2[1])),
                2,
            )

        # 4. Compute spawn pose & sequential reward gates
        p0 = centerline[0]
        p1 = centerline[min(3, n - 1)]
        self.spawn_x, self.spawn_y = float(p0[0]), float(p0[1])
        self.spawn_angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])

        # Draw checkered start/finish line perpendicular to spawn heading
        nx = -math.sin(self.spawn_angle)
        ny = math.cos(self.spawn_angle)
        num_checks = 8
        for k in range(num_checks):
            t0 = -half_width + (2 * half_width) * (k / num_checks)
            t1 = -half_width + (2 * half_width) * ((k + 1) / num_checks)
            c1 = (p0[0] + nx * t0, p0[1] + ny * t0)
            c2 = (p0[0] + nx * t1, p0[1] + ny * t1)
            color = (248, 250, 252) if k % 2 == 0 else (15, 23, 42)
            pygame.draw.line(
                self.track_surface,
                color,
                (int(c1[0]), int(c1[1])),
                (int(c2[0]), int(c2[1])),
                7,
            )

        # Place ~24 evenly spaced sequential gates around the loop (starting slightly ahead of spawn)
        num_gates = min(24, max(10, n // 7))
        step_idx = max(1, n // num_gates)
        self.gates = []
        for g_idx in range(1, num_gates + 1):
            idx = (g_idx * step_idx) % n
            if g_idx == num_gates:
                idx = 0  # final gate closes the lap at start/finish
            pt = centerline[idx]
            nxt = centerline[(idx + 2) % n]
            ang = math.atan2(nxt[1] - pt[1], nxt[0] - pt[0])
            gnx = -math.sin(ang)
            gny = math.cos(ang)
            span = half_width + 6
            gp1 = (pt[0] + gnx * span, pt[1] + gny * span)
            gp2 = (pt[0] - gnx * span, pt[1] - gny * span)
            self.gates.append(RewardGate(p1=gp1, p2=gp2, center=(pt[0], pt[1])))

    def reset(self) -> np.ndarray:
        if self.episode_reward > self.best_score_for_trail and len(self.current_trail) > 5:
            self.best_score_for_trail = self.episode_reward
            self.best_trail = list(self.current_trail)

        self.car_x = self.spawn_x
        self.car_y = self.spawn_y
        self.car_angle = self.spawn_angle
        self.car_speed = 2.6
        self.next_gate_idx = 0
        self.gates_passed_total = 0
        self.laps_completed = 0
        self.steps_in_episode = 0
        self.steps_since_gate = 0
        self.episode_reward = 0.0
        self.current_trail = [(self.car_x, self.car_y)]
        for g in self.gates:
            g.pulse_timer = 0
        self._update_sensors()
        return self.get_state()

    def get_state(self) -> np.ndarray:
        norm_speed = self.car_speed / self.max_speed
        return np.array(self.ray_distances + [norm_speed], dtype=np.float32)

    def get_car_polygon(self) -> List[Tuple[float, float]]:
        half_l = 12.0
        half_w = 6.5
        cos_a = math.cos(self.car_angle)
        sin_a = math.sin(self.car_angle)
        local_pts = [
            (half_l, -half_w * 0.72),   # front-left (tapered nose)
            (half_l, half_w * 0.72),    # front-right
            (-half_l, half_w),          # rear-right
            (-half_l, -half_w),         # rear-left
        ]
        return [
            (self.car_x + lx * cos_a - ly * sin_a, self.car_y + lx * sin_a + ly * cos_a)
            for lx, ly in local_pts
        ]

    def _is_point_drivable(self, x: float, y: float) -> bool:
        ix = int(x)
        iy = int(y)
        if ix < 0 or ix >= self.width or iy < 0 or iy >= self.height:
            return False
        return bool(self.drivable_mask[ix, iy])

    def _check_collision(self) -> bool:
        if not self._is_point_drivable(self.car_x, self.car_y):
            return True
        for px, py in self.get_car_polygon():
            if not self._is_point_drivable(px, py):
                return True
        return False

    def _update_sensors(self) -> None:
        mask = self.drivable_mask
        w, h = self.width, self.height
        angles = self._ray_angles + self.car_angle  # (7,)
        cos_v = np.cos(angles)[:, None]  # (7, 1)
        sin_v = np.sin(angles)[:, None]  # (7, 1)
        steps = self._ray_steps[None, :]  # (1, N)

        rx = self.car_x + cos_v * steps
        ry = self.car_y + sin_v * steps
        ix = rx.astype(np.int32)
        iy = ry.astype(np.int32)

        in_bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix_safe = np.clip(ix, 0, w - 1)
        iy_safe = np.clip(iy, 0, h - 1)
        blocked = (~in_bounds) | (~mask[ix_safe, iy_safe])

        has_hit = blocked.any(axis=1)
        first_hit_idx = blocked.argmax(axis=1)

        dists: List[float] = []
        endpoints: List[Tuple[float, float]] = []
        n_steps = len(self._ray_steps)
        for i in range(len(SENSOR_ANGLES_DEG)):
            if has_hit[i]:
                k = int(first_hit_idx[i])
                d = float(self._ray_steps[k])
                hx = float(rx[i, k])
                hy = float(ry[i, k])
            else:
                d = MAX_RAY_DIST
                k = n_steps - 1
                hx = float(rx[i, k])
                hy = float(ry[i, k])
            dists.append(min(1.0, d / MAX_RAY_DIST))
            endpoints.append((hx, hy))

        self.ray_distances = dists
        self.ray_endpoints = endpoints

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        prev_x, prev_y = self.car_x, self.car_y

        if action == ACTION_LEFT:
            self.car_angle -= self.turn_rate
        elif action == ACTION_RIGHT:
            self.car_angle += self.turn_rate
        elif action == ACTION_ACCEL:
            self.car_speed = min(self.max_speed, self.car_speed + self.accel_step)
        elif action == ACTION_BRAKE:
            self.car_speed = max(self.min_speed, self.car_speed - self.brake_step)

        self.car_x += math.cos(self.car_angle) * self.car_speed
        self.car_y += math.sin(self.car_angle) * self.car_speed

        self.steps_in_episode += 1
        self.steps_since_gate += 1

        if self.steps_in_episode % 2 == 0:
            self.current_trail.append((self.car_x, self.car_y))

        # Tick visual gate pulses & floating feedback
        for g in self.gates:
            if g.pulse_timer > 0:
                g.pulse_timer -= 1
        for ft in self.floating_texts:
            ft.y -= 0.7
            ft.ttl -= 1
        self.floating_texts = [ft for ft in self.floating_texts if ft.ttl > 0]

        reward = 0.1  # +0.1 per step moving forward
        done = False
        crashed = False

        # Check wall collision
        if self._check_collision():
            reward = -100.0
            done = True
            crashed = True
            self.floating_texts.append(
                FloatingText(self.car_x, self.car_y - 10, "-100", (248, 113, 113), ttl=50, max_ttl=50)
            )
        else:
            # Check sequential gate crossing
            if self.gates:
                gate = self.gates[self.next_gate_idx]
                crossed = _segments_intersect((prev_x, prev_y), (self.car_x, self.car_y), gate.p1, gate.p2)
                if not crossed:
                    dist_center = math.hypot(self.car_x - gate.center[0], self.car_y - gate.center[1])
                    if dist_center < self.road_half_width * 0.45 and self.steps_since_gate > 3:
                        crossed = True

                if crossed:
                    reward += 10.0
                    gate.pulse_timer = 18
                    self.gates_passed_total += 1
                    self.steps_since_gate = 0
                    self.floating_texts.append(
                        FloatingText(gate.center[0], gate.center[1] - 10, "+10", (74, 222, 128), ttl=36, max_ttl=36)
                    )
                    self.next_gate_idx = (self.next_gate_idx + 1) % len(self.gates)
                    if self.next_gate_idx == 0:
                        reward += 50.0
                        self.laps_completed += 1
                        self.floating_texts.append(
                            FloatingText(self.car_x, self.car_y - 26, "+50 LAP!", (56, 189, 248), ttl=55, max_ttl=55)
                        )

            if self.steps_since_gate >= self.max_steps_without_gate:
                done = True

        self.episode_reward += reward
        self._update_sensors()

        info = {
            "crashed": crashed,
            "gates_passed": self.gates_passed_total,
            "laps_completed": self.laps_completed,
            "episode_reward": self.episode_reward,
        }
        return self.get_state(), reward, done, info
