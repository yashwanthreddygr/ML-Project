"""
Main entry point for the 2D Self-Driving Car Reinforcement Learning Simulator.
Runs a 1280x760 @ 60 FPS Pygame window combining:
- TrackEnv (900x760 interactive track + car physics + 7 raycast sensors)
- DQNAgent (PyTorch 8->64->64->4 DQN + 20k replay buffer)
- SimulatorUI (380x760 live RL telemetry, epsilon bar, reward chart & controls)
"""

from __future__ import annotations

import time
import pygame

from agent import DQNAgent
from env import CANVAS_WIDTH, TrackEnv
from ui import SimulatorUI, WINDOW_HEIGHT, WINDOW_WIDTH


def run_simulator(headless_frames: int | None = None) -> dict:
    """
    Launch the Pygame simulator loop.
    If `headless_frames` is set, runs that many frames (for automated verification) and returns stats.
    """
    pygame.init()
    flags = pygame.HIDDEN if headless_frames is not None else 0
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), flags)
    pygame.display.set_caption("2D Self-Driving Car RL Simulator — PyTorch DQN + Pygame")
    clock = pygame.time.Clock()

    env = TrackEnv(preset="Oval Circuit")
    agent = DQNAgent()
    ui = SimulatorUI()

    state = env.reset()
    episode = 1
    best_reward = -1e9
    best_laps = 0
    reward_history: list[float] = []

    paused = False
    sim_speed = "1x"  # "1x" | "5x" | "Turbo"
    show_sensors = True
    show_ghost = True
    draw_mode = False
    is_dragging_track = False

    def reset_training_stats(clear_trail: bool = True) -> None:
        nonlocal state, episode, best_reward, best_laps, reward_history
        agent.reset()
        if clear_trail:
            env.best_trail = []
            env.best_score_for_trail = -1e9
        env.episode_reward = 0.0
        state = env.reset()
        episode = 1
        best_reward = -1e9
        best_laps = 0
        reward_history = []

    running = True
    frame_idx = 0

    while running:
        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    reset_training_stats()
                elif event.key == pygame.K_1:
                    sim_speed = "1x"
                elif event.key == pygame.K_2:
                    sim_speed = "5x"
                elif event.key == pygame.K_3:
                    sim_speed = "Turbo"

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if event.pos[0] >= CANVAS_WIDTH:
                    act_id = ui.hit_test_button(event.pos)
                    if act_id == "toggle_pause":
                        paused = not paused
                    elif act_id == "reset_model":
                        reset_training_stats()
                    elif act_id == "speed_1x":
                        sim_speed = "1x"
                    elif act_id == "speed_5x":
                        sim_speed = "5x"
                    elif act_id == "speed_turbo":
                        sim_speed = "Turbo"
                    elif act_id == "toggle_sensors":
                        show_sensors = not show_sensors
                    elif act_id == "toggle_ghost":
                        show_ghost = not show_ghost
                    elif act_id == "preset_oval":
                        draw_mode = False
                        env.load_preset("Oval Circuit")
                        state = env.reset()
                    elif act_id == "preset_hairpin":
                        draw_mode = False
                        env.load_preset("Hairpin GP")
                        state = env.reset()
                    elif act_id == "preset_fig8":
                        draw_mode = False
                        env.load_preset("Figure-8")
                        state = env.reset()
                    elif act_id == "toggle_draw":
                        draw_mode = not draw_mode
                        env.drawn_points = []
                        is_dragging_track = False
                elif draw_mode:
                    is_dragging_track = True
                    env.drawn_points = [(float(event.pos[0]), float(event.pos[1]))]

            elif event.type == pygame.MOUSEMOTION and draw_mode and is_dragging_track:
                if event.pos[0] < CANVAS_WIDTH - 16:
                    env.drawn_points.append((float(event.pos[0]), float(event.pos[1])))

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and draw_mode and is_dragging_track:
                is_dragging_track = False
                if env.build_custom_track(env.drawn_points):
                    draw_mode = False
                    env.drawn_points = []
                    state = env.reset()
                    paused = False
                else:
                    env.drawn_points = []

        # Simulation stepping (decoupled from rendering in 5x and Turbo modes)
        if not paused and not draw_mode:
            if sim_speed == "1x":
                steps_budget = 1
                time_budget_sec = 0.015
            elif sim_speed == "5x":
                steps_budget = 5
                time_budget_sec = 0.015
            else:
                # Turbo (Fast-Train): run up to 40 steps per frame within 12ms budget
                steps_budget = 40
                time_budget_sec = 0.012

            t_start = time.perf_counter()
            for s_i in range(steps_budget):
                action = agent.select_action(state)
                next_state, reward, done, info = env.step(action)
                agent.store_transition(state, action, reward, next_state, done)
                if sim_speed != "Turbo" or (s_i % 2 == 0) or done:
                    agent.train_step()
                state = next_state

                if done:
                    ep_rew = info["episode_reward"]
                    ep_laps = info["laps_completed"]
                    reward_history.append(ep_rew)
                    if ep_rew > best_reward:
                        best_reward = ep_rew
                    if ep_laps > best_laps:
                        best_laps = ep_laps
                    episode += 1
                    state = env.reset()

                if s_i >= 4 and (time.perf_counter() - t_start) >= time_budget_sec:
                    break

        # Render frame (always smooth 60 FPS)
        ui.draw_canvas(
            screen=screen,
            env=env,
            show_sensors=show_sensors,
            show_ghost=show_ghost,
            draw_mode=draw_mode,
        )
        ui.draw_sidebar(
            screen=screen,
            env=env,
            episode=episode,
            best_reward=best_reward,
            best_laps=best_laps,
            epsilon=agent.epsilon,
            reward_history=reward_history,
            paused=paused,
            sim_speed=sim_speed,
            show_sensors=show_sensors,
            show_ghost=show_ghost,
            draw_mode=draw_mode,
            mouse_pos=mouse_pos,
        )
        pygame.display.flip()
        clock.tick(60)

        frame_idx += 1
        if headless_frames is not None and frame_idx >= headless_frames:
            break

    pygame.quit()
    return {
        "frames": frame_idx,
        "episodes_completed": len(reward_history),
        "best_reward": best_reward,
        "best_laps": best_laps,
        "final_epsilon": agent.epsilon,
        "learn_steps": agent.learn_steps,
    }


if __name__ == "__main__":
    run_simulator()
