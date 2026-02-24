"""
Integrated Round-Trip Navigation with Waypoint Modification

Complete workflow:
1. Forward journey through obstacles (save waypoints)
2. Automatically modify waypoints (50% distance reduction)
3. Turn around 180 degrees
4. Return journey using modified waypoints

TIMING ADDITIONS:
- Wall-clock time: time.perf_counter()
- Sim time: accumulated from goToWaypoint() integration horizon actually executed
"""

from splat_render import SplatRenderer
import numpy as np
import cv2
import json
import os
from typing import Optional, Tuple
from frame_to_video import *
from ekf_vel_pos import QuadPosVelEKF
from controlPlot import plot_position_3_separate
from pyquaternion import Quaternion
from inference import SegmentationInference
from window_vs3 import (
    find_biggest_black_rectangle_center,
    update_target_pose_step,
    draw_and_save_centers
)
import raft_segment
from seg import find_largest_gap_from_flow
from collisionChecker import doesItCollide
from quad_dynamics import model_derivative
import tello
from control import QuadrotorController
from scipy.integrate import solve_ivp
import time


################################################
#### Navigation Function ########################
################################################
def goToWaypoint(currentPose, targetPose, velocity=0.1, ekf=None):
    """
    Navigate quadrotor to a target waypoint.

    Returns dict:
      {
        'position': np.ndarray(3,),
        'rpy': np.ndarray(3,),
        'sim_time': float,   # simulated seconds advanced during this call
        'collided': bool
      }
    """
    dt = 0.01
    tolerance = 0.018
    max_time = 30.0

    controller = QuadrotorController(tello)
    param = tello

    # -----------------------------------------------
    # Extract starting pose
    # -----------------------------------------------
    pos = np.array(currentPose['position'], dtype=float)
    rpy = np.array(currentPose['rpy'], dtype=float)

    vel = np.zeros(3)
    pqr = np.zeros(3)

    roll, pitch, yaw = rpy
    quat = (Quaternion(axis=[0, 0, 1], radians=yaw) *
            Quaternion(axis=[0, 1, 0], radians=pitch) *
            Quaternion(axis=[1, 0, 0], radians=roll))

    current_state = np.concatenate([
        pos, vel,
        [quat.w, quat.x, quat.y, quat.z],  # [w, x, y, z]
        pqr
    ])

    target_position = np.array(targetPose, dtype=float)

    # collision check on target
    if doesItCollide(target_position):
        print('Your robot hit the obstacle !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!.')
        return {
            'position': pos,
            'rpy': rpy,
            'sim_time': 0.0,
            'collided': True
        }

    distance = np.linalg.norm(target_position - pos)
    estimated_time = min(distance / max(velocity, 1e-6) * 2.0, max_time)

    if distance < tolerance:
        return {
            'position': pos,
            'rpy': rpy,
            'sim_time': 0.0,
            'collided': False
        }

    num_points = max(2, int(estimated_time / dt))
    time_points = np.linspace(0, estimated_time, num_points)

    direction = target_position - pos
    dist_dir = np.linalg.norm(direction)
    unit_direction = direction / dist_dir if dist_dir > 1e-6 else np.zeros(3)

    accel_time = min(1.0, estimated_time * 0.25)
    decel_time = accel_time
    cruise_time = max(0.0, estimated_time - accel_time - decel_time)
    denom = (0.5 * accel_time + cruise_time + 0.5 * decel_time)

    cruise_vel = min(velocity, distance / max(denom, 1e-6))

    trajectory_points, velocities, accelerations = [], [], []

    for t in time_points:
        if t <= accel_time:
            vel_mag = (cruise_vel / accel_time) * t
            acc_mag = cruise_vel / accel_time
            prog = 0.5 * (cruise_vel / accel_time) * t * t / max(distance, 1e-6)
        elif t <= accel_time + cruise_time:
            vel_mag = cruise_vel
            acc_mag = 0.0
            prog = (0.5 * cruise_vel * accel_time +
                    cruise_vel * (t - accel_time)) / max(distance, 1e-6)
        else:
            t_d = t - accel_time - cruise_time
            vel_mag = cruise_vel - (cruise_vel / max(decel_time, 1e-6)) * t_d
            vel_mag = max(0.0, vel_mag)
            acc_mag = -cruise_vel / max(decel_time, 1e-6)
            prog = (0.5 * cruise_vel * accel_time +
                    cruise_vel * cruise_time +
                    cruise_vel * t_d -
                    0.5 * (cruise_vel / max(decel_time, 1e-6)) * (t_d * t_d)) / max(distance, 1e-6)

        prog = np.clip(prog, 0.0, 1.0)

        trajectory_points.append(pos + prog * direction)
        velocities.append(vel_mag * unit_direction)
        accelerations.append(acc_mag * unit_direction)

    trajectory_points = np.array(trajectory_points)
    velocities = np.array(velocities)
    accelerations = np.array(accelerations)

    controller.set_trajectory(trajectory_points, time_points, velocities, accelerations)

    # Simulate dynamics
    state = current_state.copy()

    state_history = []
    time_history = []
    error_history = []

    sim_elapsed = 0.0
    collided = False
    state_final = state.copy()

    for i, t in enumerate(time_points):

        control_input = controller.compute_control(state, t)
        current_pos = state[0:3]

        # collision check on current state
        if doesItCollide(current_pos):
            print('Your robot collided !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
            collided = True
            sim_elapsed = float(t)
            state_final = state
            break

        err = np.linalg.norm(current_pos - target_position)

        error_history.append(err)
        state_history.append(state.copy())
        time_history.append(t)

        sim_elapsed = float(t)  # state corresponds to time t

        if err < tolerance and t > 1.0:
            print(f"  ✓ Reached at t={t:.2f}s, err={err:.3f} m")
            state_final = state
            break

        if i < len(time_points) - 1:
            sol = solve_ivp(
                lambda tau, X: model_derivative(tau, X, control_input, param),
                [t, t + dt],
                state,
                method='RK45',
                max_step=dt
            )
            state = sol.y[:, -1]
            state_final = state
            sim_elapsed = float(t + dt)  # state advanced to t+dt

            if ekf is not None:
                z_meas = state[0:3]
                ekf.predict()
                ekf.update(z_meas)
    else:
        # completed full horizon
        sim_elapsed = float(time_points[-1])
        state_final = state

        if ekf is not None:
            z_meas = state[0:3]
            ekf.predict()
            ekf.update(z_meas)

    # Plot only if we actually have history
    if len(time_history) >= 2:
        error_history = np.array(error_history, dtype=float)
        plot_position_3_separate(time_history, state_history, error_history)

    final_pos = state_final[0:3]

    qw, qx, qy, qz = state_final[6:10]
    final_quat = Quaternion(w=qw, x=qx, y=qy, z=qz)
    yaw_f, pitch_f, roll_f = final_quat.yaw_pitch_roll
    final_rpy = np.array([roll_f, pitch_f, yaw_f])

    return {
        'position': final_pos,
        'rpy': final_rpy,
        'sim_time': sim_elapsed,
        'collided': collided
    }


def load_waypoints(filepath='./output/waypoints.json'):
    with open(filepath, 'r') as f:
        waypoints = json.load(f)
    for key, value in waypoints.items():
        if value is not None:
            waypoints[key] = np.array(value)
    return waypoints


def save_waypoints(waypoints, filepath='./output/waypoints.json'):
    waypoints_serializable = {}
    for key, value in waypoints.items():
        if value is not None:
            waypoints_serializable[key] = value.tolist() if isinstance(value, np.ndarray) else value
        else:
            waypoints_serializable[key] = None

    with open(filepath, 'w') as f:
        json.dump(waypoints_serializable, f, indent=4)


def modify_waypoints_distance(waypoints, distance_percentage=0.5):
    modified_waypoints = waypoints.copy()

    pairs = [
        ('window_1_aligned', 'window_1_passed'),
        ('window_2_aligned', 'window_2_passed'),
        ('window_3_aligned', 'window_3_passed'),
        ('raft_gap_aligned', 'raft_gap_passed')
    ]

    for aligned_key, passed_key in pairs:
        aligned_pos = waypoints.get(aligned_key)
        passed_pos = waypoints.get(passed_key)

        if aligned_pos is None or passed_pos is None:
            print(f"⚠ Skipping {aligned_key} - missing data")
            continue

        direction = passed_pos - aligned_pos
        new_aligned_pos = passed_pos - (direction * distance_percentage)
        modified_waypoints[aligned_key] = new_aligned_pos

    return modified_waypoints


def create_return_waypoints(forward_waypoints):
    forward_order = [
        'window_1_aligned',
        'window_1_passed',
        'window_2_aligned',
        'window_2_passed',
        'window_3_aligned',
        'window_3_passed',
        'raft_gap_aligned',
        'raft_gap_passed'
    ]

    return_waypoints = []
    for waypoint_name in reversed(forward_order):
        if forward_waypoints.get(waypoint_name) is not None:
            position = forward_waypoints[waypoint_name].copy()
            return_waypoints.append((position, waypoint_name))

    return return_waypoints


def navigate_to_waypoint(current_pos, target_pos, step_size=0.02, tolerance=0.01):
    current = np.array(current_pos, dtype=float)
    target = np.array(target_pos, dtype=float)

    direction = target - current
    distance = np.linalg.norm(direction)

    if distance < tolerance:
        return target.copy(), True

    direction_normalized = direction / distance
    step = min(step_size, distance)

    new_pos = current + direction_normalized * step
    arrived = np.linalg.norm(target - new_pos) < tolerance

    return new_pos, arrived


def pre_start_to_nominal_pose(
    currentPose: dict,
    start_pos=np.array([0.05, 0.0, 0.0], dtype=float),
    start_rpy=np.radians([0.0, 0.0, 0.0]),
    ekf=None,
    goToWaypoint_fn=None,
    velocity=0.1,
    pos_tol=0.02,
    max_steps=2000,
    timing_accumulator: Optional[dict] = None,   # <-- NEW: pass {'sim_total':..., 'sim_prestart':...}
):
    """
    Move to a fixed nominal start pose before main loop.
    If using goToWaypoint_fn, we accumulate sim time from those calls too.
    """
    start_pos = np.asarray(start_pos, dtype=float).copy()
    start_rpy = np.asarray(start_rpy, dtype=float).copy()

    if "position" not in currentPose:
        currentPose["position"] = np.zeros(3, dtype=float)
    if "rpy" not in currentPose:
        currentPose["rpy"] = np.zeros(3, dtype=float)

    sim_added = 0.0

    for _ in range(max_steps):
        cur = np.asarray(currentPose["position"], dtype=float)
        err_vec = start_pos - cur
        err = float(np.linalg.norm(err_vec))

        if err <= pos_tol:
            break

        if goToWaypoint_fn is not None:
            res = goToWaypoint_fn(currentPose, start_pos, velocity=velocity, ekf=ekf)
            sim_added += float(res.get("sim_time", 0.0))
            currentPose = {'position': res['position'], 'rpy': res['rpy']}
        else:
            step = err_vec / (err + 1e-9) * min(velocity * 0.01, err)  # assumes dt=0.01
            currentPose["position"] = (cur + step).astype(float)

    currentPose["position"] = start_pos.copy()
    currentPose["rpy"] = start_rpy.copy()

    if timing_accumulator is not None:
        timing_accumulator['sim_total'] += sim_added
        timing_accumulator['sim_prestart'] += sim_added

    return currentPose


def turn_around(current_rpy):
    new_rpy = current_rpy.copy()
    new_rpy[2] += np.pi
    new_rpy[2] = (new_rpy[2] + np.pi) % (2.0 * np.pi) - np.pi
    return new_rpy


def update_target_pose_raft(
    current_pose: np.ndarray,
    gap_center: Optional[Tuple[float, float]],
    img_shape: Tuple[int, int],
    pixel_to_world_scale: float = 0.0007,
    max_step_side: float = 0.015,
    max_step_vert: float = 0.015,
    pixel_tol: int = 5,
    center_tolerance: int = 30,
    jump_threshold: int = 50,
    anomaly_step_multiplier: float = 0.5,
    last_good_center: Optional[Tuple[float, float]] = None,
    anomaly_counter: int = 0,
    is_aligned: bool = False,
    forward_distance: float = 0.3,
) -> Tuple[np.ndarray, Optional[Tuple[float, float]], int, bool, bool, bool]:

    h, w = img_shape[:2]
    img_cx, img_cy = w // 2, h // 2

    x, y, z = current_pose.astype(float)
    gap_passed = False
    just_aligned = False

    is_anomaly = False
    accepted_center = gap_center

    # NOTE: keeping your original logic, but this will crash if gap_center is None
    # in cases where last_good_center is not None. (Not changing here since you asked timing only.)
    if last_good_center is not None:
        distance = np.sqrt((gap_center[0] - last_good_center[0])**2 + (gap_center[1] - last_good_center[1])**2)

        if distance > jump_threshold:
            is_anomaly = True
            anomaly_counter += 1

            if anomaly_counter >= 2:
                accepted_center = gap_center
                anomaly_counter = 0
                is_anomaly = False
            else:
                accepted_center = last_good_center
        else:
            anomaly_counter = 0

    cx, cy = accepted_center
    err_x = cx - img_cx
    err_y = cy - img_cy

    distance_from_center = np.sqrt(err_x**2 + err_y**2)
    is_centered = distance_from_center < center_tolerance

    if distance_from_center > center_tolerance:
        is_aligned = False

    scale = pixel_to_world_scale
    if is_anomaly:
        scale *= anomaly_step_multiplier

    max_side = max_step_side
    max_vert = max_step_vert
    if is_anomaly:
        max_side *= anomaly_step_multiplier
        max_vert *= anomaly_step_multiplier

    if not is_aligned:
        if abs(err_x) > pixel_tol:
            delta_y = err_x * scale
            delta_y = np.clip(delta_y, -max_side, max_side)
            y += delta_y

        if abs(err_y) > pixel_tol:
            delta_z = err_y * scale
            delta_z = np.clip(delta_z, -max_vert, max_vert)
            z += delta_z

        if is_centered:
            is_aligned = True
            just_aligned = True
    else:
        if not hasattr(update_target_pose_raft, "_advance_step_index"):
            update_target_pose_raft._advance_step_index = 0
        if not hasattr(update_target_pose_raft, "_in_advance_phase"):
            update_target_pose_raft._in_advance_phase = False

        advance_step_index = update_target_pose_raft._advance_step_index
        in_advance_phase = update_target_pose_raft._in_advance_phase

        num_steps = 6
        step_distance = forward_distance / num_steps

        if not in_advance_phase:
            in_advance_phase = True
            advance_step_index = 0

        if advance_step_index < num_steps:
            x += step_distance
            advance_step_index += 1

            update_target_pose_raft._advance_step_index = advance_step_index
            update_target_pose_raft._in_advance_phase = in_advance_phase

            new_pose = np.array([x, y, z], float)
            return new_pose, accepted_center, anomaly_counter, is_aligned, gap_passed, just_aligned

        update_target_pose_raft._advance_step_index = 0
        update_target_pose_raft._in_advance_phase = False

        is_aligned = False
        gap_passed = True

    new_pose = np.array([x, y, z], dtype=float)
    return new_pose, accepted_center, anomaly_counter, is_aligned, gap_passed, just_aligned


################################################
#### Main Round-Trip with Waypoint Modification
################################################
def main(renderer, distance_percentage=0.5):
    # Create directories
    os.makedirs('./log', exist_ok=True)
    os.makedirs('./output', exist_ok=True)
    os.makedirs('./output/rgb', exist_ok=True)
    os.makedirs('./output/mask', exist_ok=True)
    os.makedirs('./output/centroid', exist_ok=True)
    os.makedirs('./output/raft_flow', exist_ok=True)
    os.makedirs('./output/raft_mask', exist_ok=True)
    os.makedirs('./output/return_journey', exist_ok=True)

    # Phases
    PHASE_FORWARD = 0
    PHASE_MODIFY = 1
    PHASE_TURN = 2
    PHASE_RETURN = 3
    PHASE_COMPLETE = 4

    current_phase = PHASE_FORWARD

    # Initialize pose
    currentPose = {
        'position': np.array([0.001, 0.0, 0.0]),
        'rpy': np.radians([0.0, 0.0, 10.0])
    }

    # Waypoints
    waypoints = {
        'window_1_aligned': None,
        'window_1_passed': None,
        'window_2_aligned': None,
        'window_2_passed': None,
        'window_3_aligned': None,
        'window_3_passed': None,
        'raft_gap_aligned': None,
        'raft_gap_passed': None
    }

    current_window_logged_aligned = False
    raft_logged_aligned = False

    inferencer = SegmentationInference(
        checkpoint_path="./Models/best.pth",
        device="cuda",
        img_size=(480, 640),
        threshold=0.5
    )

    raft_model_path = "./RAFT/models/raft-things.pth"

    iteration_count = 0

    last_good_center = None
    anomaly_counter = 0
    is_aligned = False
    windows_passed = 0
    max_windows = 3
    returning_to_center = False
    fw_distance = [0.4, 0.33, 0.38, 0.45]

    prev_rgb_path = None
    raft_last_good_center = None
    raft_anomaly_counter = 0
    raft_is_aligned = False
    raft_mode_active = False
    raft_gap_passed = False

    pixel_to_world_scale = 0.0007

    return_waypoints = []
    current_return_index = 0

    # ---------------------------
    # TIMING (NEW - correct)
    # ---------------------------
    timing = {
        "sim_total": 0.0,
        "sim_prestart": 0.0,
        "sim_forward": 0.0,
        "sim_return": 0.0,
    }
    wall_start = time.perf_counter()
    last_wall_print_bucket = -1  # print every 10 wall seconds

    def fmt_mmss(seconds: float) -> str:
        s = int(seconds)
        return f"{s//60:02d}:{s%60:02d}"

    def accum_sim(which: str, res: dict):
        dt_sim = float(res.get("sim_time", 0.0))
        timing["sim_total"] += dt_sim
        timing[which] += dt_sim

    print("\n" + "=" * 70)
    print("INTEGRATED ROUND-TRIP NAVIGATION WITH WAYPOINT MODIFICATION")
    print("=" * 70)
    print("PHASE 1: Forward through 3 windows + RAFT gap")
    print("PHASE 2: Modify waypoints (align points closer to pass points)")
    print("PHASE 3: Turn around 180 degrees")
    print("PHASE 4: Return through modified waypoints")
    print("=" * 70 + "\n")

    # Pre-start move to nominal pose (also advances sim time, so we accumulate it)
    currentPose = pre_start_to_nominal_pose(
        currentPose=currentPose,
        start_pos=np.array([0.05, 0.0, 0.0]),
        start_rpy=np.radians([0.0, 0.0, 0.0]),
        ekf=None,
        goToWaypoint_fn=goToWaypoint,
        velocity=0.1,
        pos_tol=0.02,
        max_steps=2000,
        timing_accumulator=timing
    )

    # Main loop
    while current_phase != PHASE_COMPLETE:
        dt = 0.01

        # WALL time
        wall_elapsed = time.perf_counter() - wall_start
        wall_bucket = int(wall_elapsed) // 10
        if wall_bucket != last_wall_print_bucket:
            print(f"[TIME] SIM {fmt_mmss(timing['sim_total'])} | WALL {fmt_mmss(wall_elapsed)}")
            last_wall_print_bucket = wall_bucket

        targetPose = np.array([0.05, 0.0, 0.0])
        ekf = QuadPosVelEKF(dt)
        ekf.set_state(currentPose['position'], vel=np.zeros(3))

        # =====================================================================
        # PHASE 1: FORWARD
        # =====================================================================
        if current_phase == PHASE_FORWARD:

            color_image, _, _ = renderer.render(currentPose['position'], currentPose['rpy'])
            rgb_path = f'./output/rgb/frame_{iteration_count:03d}_rgb.png'
            cv2.imwrite(rgb_path, color_image)

            # 3 windows
            if windows_passed < max_windows:

                mask_path = f'./output/mask/frame_{iteration_count:03d}_mask.png'
                infer_start = time.perf_counter()
                mask = inferencer.predict(rgb_path, return_probs=False)
                infer_end = time.perf_counter()
                infer_time_ms = int((infer_end - infer_start) * 1000)
                cv2.imwrite(mask_path, mask * 255)
                print(f"[INFERENCE] Time = {infer_time_ms} ms")

                if not is_aligned:
                    mask_uint8 = (mask * 255).astype("uint8")
                    rect_center = find_biggest_black_rectangle_center(mask_uint8)

                if rect_center is not None:
                    draw_and_save_centers(
                        mask_uint8, rect_center,
                        save_path=f'./output/centroid/frame_{iteration_count:03d}_centroid.png'
                    )

                    current_pos = np.array(currentPose['position'])
                    was_aligned = is_aligned

                    targetPose, last_good_center, anomaly_counter, is_aligned, windows_passed_new, returning_to_center = update_target_pose_step(
                        current_pose=current_pos,
                        rect_center=rect_center,
                        img_shape=mask_uint8.shape,
                        pixel_to_world_scale=pixel_to_world_scale,
                        last_good_center=last_good_center,
                        anomaly_counter=anomaly_counter,
                        is_aligned=is_aligned,
                        windows_passed=windows_passed,
                        max_windows=max_windows,
                        returning_to_center=returning_to_center,
                        center_tolerance=30,
                        jump_threshold=100,
                        anomaly_step_multiplier=0.5,
                        forward_distance=fw_distance[windows_passed]
                    )

                    if is_aligned and not was_aligned and not current_window_logged_aligned:
                        window_num = windows_passed + 1
                        key = f'window_{window_num}_aligned'
                        waypoints[key] = currentPose['position'].copy()
                        current_window_logged_aligned = True

                    if windows_passed_new > windows_passed:
                        window_num = windows_passed_new
                        key = f'window_{window_num}_passed'
                        waypoints[key] = currentPose['position'].copy()
                        current_window_logged_aligned = False

                    windows_passed = windows_passed_new

                else:
                    current_pos = np.array(currentPose['position'])
                    targetPose, last_good_center, anomaly_counter, is_aligned, windows_passed, returning_to_center = update_target_pose_step(
                        current_pose=current_pos,
                        rect_center=None,
                        img_shape=mask_uint8.shape,
                        pixel_to_world_scale=pixel_to_world_scale,
                        last_good_center=last_good_center,
                        anomaly_counter=anomaly_counter,
                        is_aligned=is_aligned,
                        windows_passed=windows_passed,
                        max_windows=max_windows,
                        returning_to_center=returning_to_center,
                        center_tolerance=30,
                        jump_threshold=100,
                        anomaly_step_multiplier=0.5,
                        forward_distance=fw_distance[windows_passed]
                    )

                res = goToWaypoint(currentPose, targetPose, velocity=0.1, ekf=ekf)
                accum_sim("sim_forward", res)
                currentPose = {'position': res['position'], 'rpy': res['rpy']}

                currentPose["position"][0] = targetPose[0]
                currentPose["position"][1] = targetPose[1]
                currentPose["position"][2] = targetPose[2]

            # RAFT gap
            elif not raft_gap_passed:

                if not raft_mode_active:
                    print("\n" + "=" * 60)
                    print("✓ ALL 3 WINDOWS PASSED!")
                    print("→ STARTING RAFT MODE")
                    print("=" * 60 + "\n")
                    raft_mode_active = True
                    prev_rgb_path = rgb_path
                    iteration_count += 1
                    continue

                if prev_rgb_path is None:
                    prev_rgb_path = rgb_path
                    iteration_count += 1
                    continue

                raft_segment.run_raft_on_pair(
                    prev_rgb_path,
                    rgb_path,
                    raft_model_path,
                    iteration_count
                )

                if not raft_is_aligned:
                    flow_vis_path = f"./output/{iteration_count:02d}.png"
                    flow_img = cv2.imread(flow_vis_path, cv2.IMREAD_COLOR)

                if flow_img is None:
                    current_center = None
                else:
                    mask_main, current_center = find_largest_gap_from_flow(flow_img)

                    if mask_main is not None and current_center is not None:
                        mask_vis = cv2.cvtColor(mask_main, cv2.COLOR_GRAY2BGR) if len(mask_main.shape) == 2 else mask_main.copy()
                        cx, cy = int(current_center[0]), int(current_center[1])
                        cv2.drawMarker(mask_vis, (cx, cy), (0, 255, 0),
                                       markerType=cv2.MARKER_CROSS, markerSize=30, thickness=3)
                        cv2.circle(mask_vis, (cx, cy), 15, (0, 255, 0), 2)
                        mask_path = f"./output/centroid/frame_{iteration_count:03d}_centroid.png"
                        cv2.imwrite(mask_path, mask_vis)

                    flow_copy_path = f"./output/raft_flow/flow_{iteration_count:03d}.png"
                    cv2.imwrite(flow_copy_path, flow_img)

                current_pos = np.array(currentPose['position'])
                img_shape = flow_img.shape[:2] if flow_img is not None else (480, 640)

                targetPose, raft_last_good_center, raft_anomaly_counter, raft_is_aligned, gap_passed, just_aligned = update_target_pose_raft(
                    current_pose=current_pos,
                    gap_center=current_center,
                    img_shape=img_shape,
                    pixel_to_world_scale=pixel_to_world_scale,
                    last_good_center=raft_last_good_center,
                    anomaly_counter=raft_anomaly_counter,
                    is_aligned=raft_is_aligned,
                    forward_distance=fw_distance[3],
                    center_tolerance=50,
                    jump_threshold=50,
                    anomaly_step_multiplier=0.5
                )

                if just_aligned and not raft_logged_aligned:
                    waypoints['raft_gap_aligned'] = currentPose['position'].copy()
                    raft_logged_aligned = True

                res = goToWaypoint(currentPose, targetPose, velocity=0.1, ekf=ekf)
                accum_sim("sim_forward", res)
                currentPose = {'position': res['position'], 'rpy': res['rpy']}

                currentPose["position"][0] = targetPose[0]
                currentPose["position"][1] = targetPose[1]
                currentPose["position"][2] = targetPose[2]

                if gap_passed:
                    raft_gap_passed = True
                    waypoints['raft_gap_passed'] = currentPose['position'].copy()
                    print("\n" + "=" * 60)
                    print("✓ RAFT GAP PASSED!")
                    print("=" * 60 + "\n")

                prev_rgb_path = rgb_path

            # Forward complete
            else:
                print("\n" + "=" * 70)
                print("✓ FORWARD JOURNEY COMPLETE!")
                print("=" * 70 + "\n")

                save_waypoints(waypoints, './output/waypoints_original.json')
                current_phase = PHASE_MODIFY
                continue

        # =====================================================================
        # PHASE 2: MODIFY
        # =====================================================================
        elif current_phase == PHASE_MODIFY:
            waypoints = modify_waypoints_distance(waypoints, distance_percentage)
            save_waypoints(waypoints, './output/waypoints.json')
            current_phase = PHASE_TURN
            continue

        # =====================================================================
        # PHASE 3: TURN
        # =====================================================================
        elif current_phase == PHASE_TURN:
            print("\n" + "=" * 70)
            print("PHASE 3: TURNING AROUND 180 DEGREES")
            print("=" * 70 + "\n")

            currentPose['rpy'] = turn_around(currentPose['rpy'])

            return_waypoints = create_return_waypoints(waypoints)
            current_return_index = 0

            current_phase = PHASE_RETURN
            print("\n→ ENTERING PHASE 4: RETURN JOURNEY\n")
            continue

        # =====================================================================
        # PHASE 4: RETURN
        # =====================================================================
        elif current_phase == PHASE_RETURN:

            if current_return_index >= len(return_waypoints):
                print("\n" + "=" * 70)
                print("✓ RETURN JOURNEY COMPLETE!")
                print("=" * 70 + "\n")
                current_phase = PHASE_COMPLETE
                continue

            target_pos, target_name = return_waypoints[current_return_index]

            color_image, _, _ = renderer.render(currentPose['position'], currentPose['rpy'])
            return_rgb_path = f'./output/rgb/frame_{iteration_count:03d}_rgb.png'
            cv2.imwrite(return_rgb_path, color_image)

            new_pos, arrived = navigate_to_waypoint(
                currentPose['position'],
                target_pos,
                step_size=0.02,
                tolerance=0.01
            )

            res = goToWaypoint(currentPose, new_pos, velocity=0.1, ekf=ekf)
            accum_sim("sim_return", res)
            currentPose = {'position': res['position'], 'rpy': res['rpy']}

            currentPose['position'] = new_pos
            currentPose['rpy'][0] = 0
            currentPose['rpy'][1] = 0
            currentPose['rpy'][2] = np.pi

            if arrived:
                current_return_index += 1

        iteration_count += 1
        if iteration_count >= 500:
            print(f"\n[WARNING] Reached iteration limit (500). Stopping.")
            break

    # =====================================================================
    # MISSION COMPLETE + FINAL TIMING REPORT
    # =====================================================================
    wall_total = time.perf_counter() - wall_start

    print("\n" + "=" * 70)
    print("MISSION COMPLETE")
    print("=" * 70)
    print(f"Total iterations: {iteration_count}")

    print(f"Sim time total:   {timing['sim_total']:.3f} s  ({fmt_mmss(timing['sim_total'])})")
    print(f"  - prestart:     {timing['sim_prestart']:.3f} s")
    print(f"  - forward:      {timing['sim_forward']:.3f} s")
    print(f"  - return:       {timing['sim_return']:.3f} s")

    print(f"Wall time total:  {wall_total:.3f} s  ({fmt_mmss(wall_total)})")
    print(f"Real-time factor (sim/wall): {timing['sim_total'] / max(wall_total, 1e-9):.4f}x")
    print("=" * 70 + "\n")

    make_side_by_side_video(
        dir1="./output/rgb",
        dir2="./output/centroid",
        output_path="video.mp4",
        fps=5,
        pattern="*.png",
    )


if __name__ == "__main__":
    config_path = "../data/P5_colmap_splat/P5_colmap/splatfacto/2025-11-17_130359/config.yml"
    json_path = "../data/render_settings/render_settings_custom.json"

    renderer = SplatRenderer(config_path, json_path)
    main(renderer, distance_percentage=0.5)
