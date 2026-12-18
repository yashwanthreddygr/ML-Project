"""
Split-screen Pygame UI (1280x760) for the 2D Self-Driving Car RL Simulator.
- Left panel (900x760): Interactive 2D track canvas, sensors, ghost trail, car, floating feedback.
- Right panel (380x760): Live RL telemetry, Epsilon bar, real-time reward chart, clickable controls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Tuple

import pygame

from env import CANVAS_HEIGHT, CANVAS_WIDTH, TrackEnv

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 760
SIDEBAR_X = CANVAS_WIDTH
SIDEBAR_WIDTH = WINDOW_WIDTH - CANVAS_WIDTH  # 380

# Dark UI palette
UI_BG = (11, 17, 32)
CARD_BG = (20, 30, 52)
CARD_BORDER = (41, 56, 86)
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
ACCENT_GREEN = (34, 197, 94)
ACCENT_CYAN = (56, 189, 248)
ACCENT_AMBER = (251, 191, 36)
ACCENT_RED = (248, 113, 113)
BTN_IDLE = (30, 41, 59)
BTN_HOVER = (46, 62, 88)
BTN_ACTIVE = (21, 128, 61)
BTN_ACTIVE_BLUE = (14, 116, 144)


@dataclass
class UIButton:
    rect: pygame.Rect
    label: str
    action_id: str
    active: bool = False
    accent: str = "green"


class SimulatorUI:
    """Handles all Pygame drawing and clickable sidebar button layout."""

    def __init__(self) -> None:
        self.font_title = pygame.font.SysFont("segoeui", 20, bold=True)
        self.font_sub = pygame.font.SysFont("segoeui", 12)
        self.font_label = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_val = pygame.font.SysFont("consolas", 18, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 12)
        self.font_float = pygame.font.SysFont("consolas", 15, bold=True)
        self.buttons: List[UIButton] = []

    def _lerp_sensor_color(self, dist_norm: float) -> Tuple[int, int, int]:
        # 0.0 -> red (248, 68, 68), 0.5 -> amber (250, 204, 21), 1.0 -> green (74, 222, 128)
        t = max(0.0, min(1.0, dist_norm))
        if t < 0.5:
            u = t * 2.0
            r = int(248 + (250 - 248) * u)
            g = int(68 + (204 - 68) * u)
            b = int(68 + (21 - 68) * u)
        else:
            u = (t - 0.5) * 2.0
            r = int(250 + (74 - 250) * u)
            g = int(204 + (222 - 204) * u)
            b = int(21 + (128 - 21) * u)
        return (r, g, b)

    def draw_canvas(
        self,
        screen: pygame.Surface,
        env: TrackEnv,
        show_sensors: bool,
        show_ghost: bool,
        draw_mode: bool,
    ) -> None:
        screen.blit(env.track_surface, (0, 0))

        # Subtle next-gate highlight + green pulse on recently crossed gates
        for idx, gate in enumerate(env.gates):
            if gate.pulse_timer > 0:
                alpha = int(255 * (gate.pulse_timer / 18.0))
                g_col = (74, 222, 128)
                pygame.draw.line(
                    screen,
                    g_col,
                    (int(gate.p1[0]), int(gate.p1[1])),
                    (int(gate.p2[0]), int(gate.p2[1])),
                    4 if alpha > 120 else 2,
                )
            elif idx == env.next_gate_idx:
                pygame.draw.line(
                    screen,
                    (56, 189, 248),
                    (int(gate.p1[0]), int(gate.p1[1])),
                    (int(gate.p2[0]), int(gate.p2[1])),
                    2,
                )

        # Best episode ghost trail (faint cyan)
        if show_ghost and len(env.best_trail) >= 2:
            pts = [(int(x), int(y)) for x, y in env.best_trail]
            pygame.draw.lines(screen, (34, 211, 238), False, pts, 2)

        # Current episode trajectory trail
        if len(env.current_trail) >= 2:
            pts = [(int(x), int(y)) for x, y in env.current_trail]
            pygame.draw.lines(screen, (250, 204, 21), False, pts, 2)

        # 7 Raycast distance sensors
        if show_sensors:
            cx, cy = int(env.car_x), int(env.car_y)
            for dist_norm, (hx, hy) in zip(env.ray_distances, env.ray_endpoints):
                col = self._lerp_sensor_color(dist_norm)
                pygame.draw.line(screen, col, (cx, cy), (int(hx), int(hy)), 2)
                pygame.draw.circle(screen, col, (int(hx), int(hy)), 4)

        # Top-down Car Polygon
        poly = env.get_car_polygon()
        int_poly = [(int(px), int(py)) for px, py in poly]
        pygame.draw.polygon(screen, (16, 185, 129), int_poly)
        pygame.draw.polygon(screen, (241, 245, 249), int_poly, 2)

        # Windshield & headlights for crisp orientation cue
        cos_a = math.cos(env.car_angle)
        sin_a = math.sin(env.car_angle)
        cabin = [
            (env.car_x + 3 * cos_a - (-3.5) * sin_a, env.car_y + 3 * sin_a + (-3.5) * cos_a),
            (env.car_x + 3 * cos_a - (3.5) * sin_a, env.car_y + 3 * sin_a + (3.5) * cos_a),
            (env.car_x - 3 * cos_a - (3.5) * sin_a, env.car_y - 3 * sin_a + (3.5) * cos_a),
            (env.car_x - 3 * cos_a - (-3.5) * sin_a, env.car_y - 3 * sin_a + (-3.5) * cos_a),
        ]
        pygame.draw.polygon(screen, (15, 23, 42), [(int(x), int(y)) for x, y in cabin])
        nose_x = int(env.car_x + 11 * cos_a)
        nose_y = int(env.car_y + 11 * sin_a)
        pygame.draw.circle(screen, (254, 240, 138), (nose_x, nose_y), 3)

        # Floating feedback (+10 / +50 LAP! / -100)
        for ft in env.floating_texts:
            surf = self.font_float.render(ft.text, True, ft.color)
            screen.blit(surf, (int(ft.x - surf.get_width() / 2), int(ft.y)))

        # Draw Track Mode overlay
        if draw_mode:
            if len(env.drawn_points) >= 2:
                for i in range(len(env.drawn_points) - 1):
                    p1 = (int(env.drawn_points[i][0]), int(env.drawn_points[i][1]))
                    p2 = (int(env.drawn_points[i + 1][0]), int(env.drawn_points[i + 1][1]))
                    pygame.draw.line(screen, (56, 189, 248), p1, p2, 86)
                for pt in env.drawn_points:
                    pygame.draw.circle(screen, (56, 189, 248), (int(pt[0]), int(pt[1])), 43)
                pygame.draw.lines(
                    screen,
                    (248, 250, 252),
                    False,
                    [(int(p[0]), int(p[1])) for p in env.drawn_points],
                    3,
                )

            banner = pygame.Rect(16, 16, 560, 38)
            pygame.draw.rect(screen, (15, 23, 42), banner, border_radius=8)
            pygame.draw.rect(screen, ACCENT_CYAN, banner, 2, border_radius=8)
            msg = self.font_label.render(
                "DRAW TRACK MODE: Hold & drag mouse to paint a loop, release to apply",
                True,
                TEXT_PRIMARY,
            )
            screen.blit(msg, (28, 26))
        else:
            # Small canvas legend badge
            badge = pygame.Rect(14, 14, 305, 28)
            pygame.draw.rect(screen, (15, 23, 42), badge, border_radius=6)
            pygame.draw.rect(screen, CARD_BORDER, badge, 1, border_radius=6)
            lbl = self.font_small.render(
                f"Track: {env.preset_name} | Gates: {len(env.gates)}", True, TEXT_MUTED
            )
            screen.blit(lbl, (24, 21))

    def _draw_card(self, screen: pygame.Surface, rect: pygame.Rect) -> None:
        pygame.draw.rect(screen, CARD_BG, rect, border_radius=10)
        pygame.draw.rect(screen, CARD_BORDER, rect, 1, border_radius=10)

    def _draw_reward_chart(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        rewards: List[float],
    ) -> None:
        self._draw_card(screen, rect)
        title = self.font_label.render("Episode Reward & Moving Avg (last 80)", True, TEXT_PRIMARY)
        screen.blit(title, (rect.x + 12, rect.y + 8))

        plot = pygame.Rect(rect.x + 42, rect.y + 32, rect.width - 54, rect.height - 46)
        pygame.draw.rect(screen, (12, 18, 34), plot, border_radius=6)

        if len(rewards) < 2:
            empty = self.font_small.render("Waiting for episodes...", True, TEXT_MUTED)
            screen.blit(empty, (plot.x + 48, plot.y + plot.height // 2 - 8))
            return

        data = rewards[-80:]
        lo = min(min(data), -100.0)
        hi = max(max(data), 50.0)
        if hi - lo < 1e-3:
            hi = lo + 1.0

        # Zero reference line
        if lo < 0 < hi:
            zero_y = int(plot.bottom - ((0.0 - lo) / (hi - lo)) * plot.height)
            pygame.draw.line(screen, (51, 65, 85), (plot.x, zero_y), (plot.right, zero_y), 1)

        # Y-axis min/max labels
        hi_lbl = self.font_small.render(f"{int(hi)}", True, TEXT_MUTED)
        lo_lbl = self.font_small.render(f"{int(lo)}", True, TEXT_MUTED)
        screen.blit(hi_lbl, (rect.x + 6, plot.y))
        screen.blit(lo_lbl, (rect.x + 6, plot.bottom - 14))

        def to_pt(idx: int, val: float) -> Tuple[int, int]:
            x = int(plot.x + (idx / max(len(data) - 1, 1)) * (plot.width - 4) + 2)
            y = int(plot.bottom - ((val - lo) / (hi - lo)) * (plot.height - 6) - 3)
            return (x, y)

        raw_pts = [to_pt(i, v) for i, v in enumerate(data)]
        pygame.draw.lines(screen, (71, 85, 105), False, raw_pts, 1)

        # 10-episode moving average
        ma_pts: List[Tuple[int, int]] = []
        for i in range(len(data)):
            win = data[max(0, i - 9) : i + 1]
            ma_pts.append(to_pt(i, sum(win) / len(win)))
        pygame.draw.lines(screen, ACCENT_GREEN, False, ma_pts, 2)

    def draw_sidebar(
        self,
        screen: pygame.Surface,
        env: TrackEnv,
        episode: int,
        best_reward: float,
        best_laps: int,
        epsilon: float,
        reward_history: List[float],
        paused: bool,
        sim_speed: str,
        show_sensors: bool,
        show_ghost: bool,
        draw_mode: bool,
        mouse_pos: Tuple[int, int],
    ) -> None:
        # Sidebar background & divider
        pygame.draw.rect(screen, UI_BG, (SIDEBAR_X, 0, SIDEBAR_WIDTH, WINDOW_HEIGHT))
        pygame.draw.line(screen, CARD_BORDER, (SIDEBAR_X, 0), (SIDEBAR_X, WINDOW_HEIGHT), 2)

        x0 = SIDEBAR_X + 16
        w_full = SIDEBAR_WIDTH - 32
        y = 14

        # Header
        screen.blit(self.font_title.render("RL TELEMETRY & CONTROLS", True, TEXT_PRIMARY), (x0, y))
        y += 24
        screen.blit(
            self.font_small.render("PyTorch DQN (8 -> 64 -> 64 -> 4) | Replay 20k", True, ACCENT_CYAN),
            (x0, y),
        )
        y += 24

        # Metrics row 1 (Episode & Best Reward / Laps)
        card_w = (w_full - 10) // 2
        c1 = pygame.Rect(x0, y, card_w, 60)
        c2 = pygame.Rect(x0 + card_w + 10, y, card_w, 60)
        self._draw_card(screen, c1)
        self._draw_card(screen, c2)
        screen.blit(self.font_sub.render("EPISODE", True, TEXT_MUTED), (c1.x + 10, c1.y + 8))
        screen.blit(self.font_val.render(f"#{episode}", True, TEXT_PRIMARY), (c1.x + 10, c1.y + 28))
        screen.blit(self.font_sub.render("BEST REWARD / LAPS", True, TEXT_MUTED), (c2.x + 10, c2.y + 8))
        best_str = f"{best_reward:.0f} ({best_laps}L)" if episode > 1 else "0.0 (0L)"
        screen.blit(self.font_val.render(best_str, True, ACCENT_CYAN), (c2.x + 10, c2.y + 28))
        y += 68

        # Metrics row 2 (Current Episode Reward & Gates/Laps)
        c3 = pygame.Rect(x0, y, card_w, 60)
        c4 = pygame.Rect(x0 + card_w + 10, y, card_w, 60)
        self._draw_card(screen, c3)
        self._draw_card(screen, c4)
        screen.blit(self.font_sub.render("CURRENT REWARD", True, TEXT_MUTED), (c3.x + 10, c3.y + 8))
        rew_col = ACCENT_GREEN if env.episode_reward >= 0 else ACCENT_RED
        screen.blit(self.font_val.render(f"{env.episode_reward:+.1f}", True, rew_col), (c3.x + 10, c3.y + 28))
        screen.blit(self.font_sub.render("GATES / LAPS NOW", True, TEXT_MUTED), (c4.x + 10, c4.y + 8))
        screen.blit(
            self.font_val.render(f"{env.gates_passed_total} / {env.laps_completed}L", True, ACCENT_AMBER),
            (c4.x + 10, c4.y + 28),
        )
        y += 68

        # Epsilon Exploration Bar
        eps_card = pygame.Rect(x0, y, w_full, 68)
        self._draw_card(screen, eps_card)
        if epsilon > 0.50:
            policy_mode = "Exploration (Random)"
            bar_col = ACCENT_AMBER
        elif epsilon > 0.15:
            policy_mode = "Shifting to Policy"
            bar_col = ACCENT_CYAN
        else:
            policy_mode = "Exploitation (Learned)"
            bar_col = ACCENT_GREEN

        screen.blit(
            self.font_label.render(f"Epsilon: {epsilon:.2f}  •  {policy_mode}", True, TEXT_PRIMARY),
            (eps_card.x + 10, eps_card.y + 8),
        )
        bar_bg = pygame.Rect(eps_card.x + 10, eps_card.y + 34, w_full - 20, 14)
        pygame.draw.rect(screen, (15, 23, 42), bar_bg, border_radius=7)
        fill_w = max(8, int((w_full - 20) * max(0.0, min(1.0, epsilon))))
        bar_fill = pygame.Rect(bar_bg.x, bar_bg.y, fill_w, 14)
        pygame.draw.rect(screen, bar_col, bar_fill, border_radius=7)
        screen.blit(self.font_small.render("0.05 (Exploit)", True, TEXT_MUTED), (bar_bg.x, bar_bg.y + 17))
        screen.blit(self.font_small.render("1.00 (Explore)", True, TEXT_MUTED), (bar_bg.right - 98, bar_bg.y + 17))
        y += 78

        # Real-Time Reward Chart
        chart_rect = pygame.Rect(x0, y, w_full, 152)
        self._draw_reward_chart(screen, chart_rect, reward_history)
        y += 162

        # Controls section
        self.buttons = []
        screen.blit(self.font_label.render("SIMULATION CONTROLS", True, TEXT_MUTED), (x0, y))
        y += 22

        # Row A: Play/Pause + Reset Model
        half_w = (w_full - 8) // 2
        self.buttons.append(
            UIButton(
                pygame.Rect(x0, y, half_w, 34),
                "Resume" if paused else "Pause",
                "toggle_pause",
                active=not paused,
            )
        )
        self.buttons.append(
            UIButton(
                pygame.Rect(x0 + half_w + 8, y, half_w, 34),
                "Reset Model",
                "reset_model",
                active=False,
            )
        )
        y += 42

        # Row B: Sim Speed 1x | 5x | Turbo
        third_w = (w_full - 12) // 3
        for idx, (lbl, act) in enumerate(
            [("1x", "speed_1x"), ("5x", "speed_5x"), ("Turbo", "speed_turbo")]
        ):
            self.buttons.append(
                UIButton(
                    pygame.Rect(x0 + idx * (third_w + 6), y, third_w, 32),
                    lbl,
                    act,
                    active=(sim_speed == lbl),
                    accent="blue",
                )
            )
        y += 40

        # Row C: Show/Hide Sensors & Ghost Path
        self.buttons.append(
            UIButton(
                pygame.Rect(x0, y, half_w, 32),
                f"Sensors: {'ON' if show_sensors else 'OFF'}",
                "toggle_sensors",
                active=show_sensors,
            )
        )
        self.buttons.append(
            UIButton(
                pygame.Rect(x0 + half_w + 8, y, half_w, 32),
                f"Ghost Path: {'ON' if show_ghost else 'OFF'}",
                "toggle_ghost",
                active=show_ghost,
                accent="blue",
            )
        )
        y += 42

        # Track Presets & Builder
        screen.blit(self.font_label.render("TRACK PRESETS & BUILDER", True, TEXT_MUTED), (x0, y))
        y += 22

        for idx, (lbl, act) in enumerate(
            [
                ("Oval Circuit", "preset_oval"),
                ("Hairpin GP", "preset_hairpin"),
                ("Figure-8", "preset_fig8"),
            ]
        ):
            self.buttons.append(
                UIButton(
                    pygame.Rect(x0 + idx * (third_w + 6), y, third_w, 32),
                    lbl,
                    act,
                    active=(env.preset_name == lbl and not draw_mode),
                    accent="blue",
                )
            )
        y += 40

        self.buttons.append(
            UIButton(
                pygame.Rect(x0, y, w_full, 36),
                "Exit Draw Track Mode" if draw_mode else "Draw Track Mode (Paint Loop)",
                "toggle_draw",
                active=draw_mode,
                accent="blue",
            )
        )

        # Render all buttons
        for btn in self.buttons:
            hovered = btn.rect.collidepoint(mouse_pos)
            if btn.active:
                fill = BTN_ACTIVE if btn.accent == "green" else BTN_ACTIVE_BLUE
            elif hovered:
                fill = BTN_HOVER
            else:
                fill = BTN_IDLE
            pygame.draw.rect(screen, fill, btn.rect, border_radius=8)
            border_c = ACCENT_CYAN if (btn.active or hovered) else CARD_BORDER
            pygame.draw.rect(screen, border_c, btn.rect, 1, border_radius=8)
            txt_surf = self.font_label.render(btn.label, True, TEXT_PRIMARY)
            screen.blit(
                txt_surf,
                (
                    btn.rect.centerx - txt_surf.get_width() // 2,
                    btn.rect.centery - txt_surf.get_height() // 2,
                ),
            )

    def hit_test_button(self, pos: Tuple[int, int]) -> str | None:
        for btn in self.buttons:
            if btn.rect.collidepoint(pos):
                return btn.action_id
        return None
