#!/usr/bin/env python3
import cv2
import numpy as np
from typing import Tuple, Optional


# ------------------------------------------------------------
# IMAGE GEOMETRY
# ------------------------------------------------------------

def get_image_center(mask: np.ndarray) -> Tuple[int, int]:
    """Return the pixel center of the image."""
    h, w = mask.shape[:2]
    return w // 2, h // 2


def find_biggest_black_rectangle_center(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    Find the center of the largest black opening (window).
    
    Handles two cases:
    1. Complete windows (black holes inside white frames) - using hierarchy
    2. Edge-touching windows (partially visible) - using inverted contours
    
    Assumes:
        - White = 255 (window frames)
        - Black = 0 (openings to fly through)
    Returns:
        (cx, cy) in (x, y) image coordinates, or None
    """
    
    # 1) Ensure single-channel uint8 binary image
    if mask.ndim == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask.copy()

    if mask_gray.dtype != np.uint8:
        m = mask_gray.astype(np.float32)
        if m.max() <= 1.0:
            m = m * 255.0
        mask_gray = m.astype(np.uint8)

    _, bin_mask = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)
    
    h, w = bin_mask.shape
    edge_threshold = 5  # pixels from edge to consider "touching"
    
    # ========================================================================
    # METHOD 1: Try hierarchy-based hole detection (for complete windows)
    # ========================================================================
    contours, hierarchy = cv2.findContours(
        bin_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    
    hole_data = []
    
    if hierarchy is not None:
        hierarchy = hierarchy[0]
        
        for i, cnt in enumerate(contours):
            parent_idx = hierarchy[i][3]
            
            if parent_idx >= 0:  # This is a hole!
                area = cv2.contourArea(cnt)
                
                if area < 1000:  # Skip tiny noise (increased from 100)
                    continue
                
                x, y, w_box, h_box = cv2.boundingRect(cnt)
                cx = x + w_box // 2
                cy = y + h_box // 2
                
                hole_data.append({
                    'contour': cnt,
                    'bbox': (x, y, w_box, h_box),
                    'center': (cx, cy),
                    'area': area,
                    'parent': parent_idx
                })
    
    # Merge vertically stacked holes
    if len(hole_data) > 0:
        merged_holes = []
        used_indices = set()
        
        for i in range(len(hole_data)):
            if i in used_indices:
                continue
            
            current = hole_data[i]
            to_merge = [current]
            
            for j in range(i + 1, len(hole_data)):
                if j in used_indices:
                    continue
                
                other = hole_data[j]
                x_diff = abs(current['center'][0] - other['center'][0])
                
                if x_diff <= 50:
                    to_merge.append(other)
                    used_indices.add(j)
            
            if len(to_merge) == 1:
                merged_holes.append(current)
            else:
                all_x = []
                all_y = []
                total_area = 0
                
                for item in to_merge:
                    x, y, w_box, h_box = item['bbox']
                    all_x.extend([x, x + w_box])
                    all_y.extend([y, y + h_box])
                    total_area += item['area']
                
                merged_x = min(all_x)
                merged_y = min(all_y)
                merged_w = max(all_x) - merged_x
                merged_h = max(all_y) - merged_y
                merged_cx = merged_x + merged_w // 2
                merged_cy = merged_y + merged_h // 2
                
                merged_holes.append({
                    'bbox': (merged_x, merged_y, merged_w, merged_h),
                    'center': (merged_cx, merged_cy),
                    'area': total_area
                })
            
            used_indices.add(i)
        
        # If we found complete holes, return the largest
        if len(merged_holes) > 0:
            largest = max(merged_holes, key=lambda h: h['area'])
            return largest['center']
    
    # ========================================================================
    # METHOD 2: Fallback - Find black regions directly (for edge-touching windows)
    # ========================================================================
    # print("[DEBUG] No complete holes found, trying edge-touching detection...")
    
    bin_mask_inv = cv2.bitwise_not(bin_mask)  # Invert: black becomes white
    
    contours_black, _ = cv2.findContours(
        bin_mask_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    
    if len(contours_black) == 0:
        return None
    
    # Find black regions that are:
    # 1. Large enough (area > 500)
    # 2. Touching image edges (for edge-touching windows)
    # 3. Rectangle-like OR large area
    
    candidates = []
    
    for cnt in contours_black:
        area = cv2.contourArea(cnt)
        
        if area < 500:  # Skip small noise
            continue
        
        x, y, w_box, h_box = cv2.boundingRect(cnt)
        cx = x + w_box // 2
        cy = y + h_box // 2
        
        # Check if contour touches image edges
        touches_edge = False
        for point in cnt:
            px, py = point[0]
            if (px <= edge_threshold or px >= w - edge_threshold or
                py <= edge_threshold or py >= h - edge_threshold):
                touches_edge = True
                break
        
        # Also check for rectangle-like shapes (even if not touching edge)
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        is_rect = len(approx) == 4
        
        # Accept if: touches edge OR is large rectangle
        if touches_edge or (is_rect and area > 2000):
            candidates.append({
                'bbox': (x, y, w_box, h_box),
                'center': (cx, cy),
                'area': area,
                'touches_edge': touches_edge,
                'is_rect': is_rect
            })
    
    if len(candidates) == 0:
        return None
    
    # Prioritize edge-touching rectangles, then by area
    candidates.sort(key=lambda c: (c['touches_edge'], c['is_rect'], c['area']), reverse=True)
    
    best = candidates[0]
    return best['center']


# ------------------------------------------------------------
# VISUAL SERVO STEP CONTROLLER
# ------------------------------------------------------------

def update_target_pose_step(
    current_pose: np.ndarray,
    rect_center: Optional[Tuple[int, int]],  # Can be None now
    img_shape: Tuple[int, int],
    pixel_to_world_scale: float = 0.007,  # Scaling factor
    max_step_side: float = 0.015,  # REDUCED: Maximum horizontal movement per step (was 0.04)
    max_step_vert: float = 0.015,  # REDUCED: Maximum vertical movement per step (was 0.03)
    pixel_tol: int = 5,
    center_tolerance: int = 30,  # INCREASED: More forgiving alignment check (was 20)
    jump_threshold: int = 100,
    anomaly_step_multiplier: float = 0.5,
    last_good_center: Optional[Tuple[int, int]] = None,
    anomaly_counter: int = 0,
    is_aligned: bool = False,
    forward_distance: float = 0.3,
    windows_passed: int = 0,  # Track windows passed
    max_windows: int = 3,  # Maximum windows to navigate
    returning_to_center: bool = False,  # NEW: Track if returning to center
    center_threshold: float = 0.05,  # NEW: Threshold to consider "centered"
) -> Tuple[np.ndarray, Optional[Tuple[int, int]], int, bool, int, bool]:  # NEW: Return returning_to_center
    """
    Proportional alignment with maximum step limits.
    Movement scales with pixel error but is capped at max_step values.
    
    Four modes:
    1. WINDOW DETECTED: Align & Advance through window
    2. RETURNING TO CENTER: After passing window, return to Y=0, Z=0 (ignore detections)
    3. NO WINDOW + windows < max: Stay in place or wait for next window
    4. ALL WINDOWS PASSED: Stay in place
    """
    h, w = img_shape[:2]
    img_cx, img_cy = w // 2, h // 2
    
    x, y, z = current_pose.astype(float)
    
    # ========================================================================
    # MODE 3: All windows passed - STOP MOVING
    # ========================================================================
    if windows_passed >= max_windows:
        print(f"  [COMPLETE] All {max_windows} windows passed. Staying in place.")
        new_pose = np.array([x, y, z], dtype=float)
        return new_pose, rect_center, anomaly_counter, is_aligned, windows_passed, returning_to_center
    
    # ========================================================================
    # MODE 2: RETURNING TO CENTER (after passing a window)
    # ========================================================================
    if returning_to_center:
        # print(f"  [RETURNING] Moving to center: Y→0, Z→0 (ignoring detections)")
        
        # Calculate distance from center
        dist_from_center_yz = np.sqrt(y**2 + z**2)
        
        # Proportional movement toward Y=0 and Z=0
        err_y_center = 0 - y  # Error from Y=0
        err_z_center = 0 - z  # Error from Z=0
        
        # Use proportional control for centering
        center_scale = 0.5  # Use 50% of position error per step
        
        delta_y = err_y_center * center_scale
        delta_z = err_z_center * center_scale
        
        # Clamp to max steps
        delta_y = np.clip(delta_y, -max_step_side, max_step_side)
        delta_z = np.clip(delta_z, -max_step_vert, max_step_vert)
        
        y += delta_y
        z += delta_z
        
        # print(f"    Y: {current_pose[1]:.3f} → {y:.3f} (Δ={delta_y:.4f}m)")
        # print(f"    Z: {current_pose[2]:.3f} → {z:.3f} (Δ={delta_z:.4f}m)")
        # print(f"    Distance from center: {dist_from_center_yz:.3f}m")
        
        new_pose = np.array([x, y, z], dtype=float)
        
        # Check if we've reached center
        if abs(y) < center_threshold and abs(z) < center_threshold:
            returning_to_center = False
            # print(f"  [CENTERED] Reached center! Resuming window detection.")
        
        return new_pose, None, anomaly_counter, is_aligned, windows_passed, returning_to_center
    
    # ========================================================================
    # MODE 3: No window detected - WAIT (don't move)
    # ========================================================================
    if rect_center is None:
        # print(f"  [NO DETECTION] No window detected. Staying in place.")
        new_pose = np.array([x, y, z], dtype=float)
        return new_pose, None, anomaly_counter, is_aligned, windows_passed, returning_to_center
    
    # ========================================================================
    # MODE 1: Window detected - ALIGN & ADVANCE
    # ========================================================================
    
    # Anomaly detection (same as before)
    is_anomaly = False
    accepted_center = rect_center
    
    if last_good_center is not None:
        distance = np.sqrt(
            (rect_center[0] - last_good_center[0])**2 + 
            (rect_center[1] - last_good_center[1])**2
        )
        
        if distance > jump_threshold:
            is_anomaly = True
            anomaly_counter += 1
            
            if anomaly_counter >= 2:
                accepted_center = rect_center
                anomaly_counter = 0
                is_anomaly = False
            else:
                accepted_center = last_good_center
        else:
            anomaly_counter = 0
    
    cx, cy = accepted_center
    err_x = cx - img_cx  # >0 means window is RIGHT of center
    err_y = cy - img_cy  # >0 means window is BELOW center
    
    x, y, z = current_pose.astype(float)
    
    # Check if we're centered
    distance_from_center = np.sqrt(err_x**2 + err_y**2)
    is_centered = distance_from_center < center_tolerance
    
    # Force realignment if error is large (new window detected)
    if distance_from_center > center_tolerance:
        is_aligned = False
    
    # Debug logging
    # print(f"  err_x={err_x:.1f}px, err_y={err_y:.1f}px, dist={distance_from_center:.1f}px, centered={is_centered}, is_aligned={is_aligned}")
    
    # Determine scaling factor (reduce during anomalies)
    scale = pixel_to_world_scale
    if is_anomaly:
        scale *= anomaly_step_multiplier
    
    # Calculate maximum allowed steps (reduce during anomalies)
    max_side = max_step_side
    max_vert = max_step_vert
    if is_anomaly:
        max_side *= anomaly_step_multiplier
        max_vert *= anomaly_step_multiplier
    
    # TWO-PHASE LOGIC
    if not is_aligned:
        # PHASE 1: ALIGNMENT - Proportional movement with limits
        
        # LEFT/RIGHT correction - proportional but capped
        if abs(err_x) > pixel_tol:
            delta_y = err_x * scale  # Calculate proportional movement
            delta_y = np.clip(delta_y, -max_side, max_side)  # Clamp to max
            y += delta_y
            # print(f"  [ALIGN] Horizontal: err_x={err_x:.1f}px → delta_y={delta_y:.4f}m")
        
        # UP/DOWN correction - proportional but capped
        if abs(err_y) > pixel_tol:
            delta_z = err_y * scale  # Calculate proportional movement
            delta_z = np.clip(delta_z, -max_vert, max_vert)  # Clamp to max
            z += delta_z
            # print(f"  [ALIGN] Vertical: err_y={err_y:.1f}px → delta_z={delta_z:.4f}m")
        
        # Check if we're now aligned
        if is_centered:
            is_aligned = True
            # print(f"  [PHASE CHANGE] ALIGNED! Switching to ADVANCE phase next iteration")
    
    else:
          
        if not hasattr(update_target_pose_step, "_advance_step_index"):
            update_target_pose_step._advance_step_index = 0
        if not hasattr(update_target_pose_step, "_in_advance_phase"):
            update_target_pose_step._in_advance_phase = False

        advance_step_index = update_target_pose_step._advance_step_index
        in_advance_phase = update_target_pose_step._in_advance_phase

        num_steps = 9
        step_distance = forward_distance / num_steps

        # Enter ADVANCE phase for the first time
        if not in_advance_phase:
            in_advance_phase = True
            advance_step_index = 0
            # print("  [ADVANCE] Starting incremental forward movement...")

        # Perform ONE forward step per function call
        if advance_step_index < num_steps:
            x += step_distance
            advance_step_index += 1
            # print(f"    [FORWARD STEP] {advance_step_index}/{num_steps}: x = {x:.3f}")

            # Save state back into function
            update_target_pose_step._advance_step_index = advance_step_index
            update_target_pose_step._in_advance_phase = in_advance_phase

            new_pose = np.array([x, y, z], float)
            return new_pose, accepted_center, anomaly_counter, is_aligned, windows_passed, returning_to_center

        # --------------------------------------------------------------
        # Finished all 6 steps → window crossed
        # --------------------------------------------------------------
        # print("  [ADVANCE COMPLETE] Forward motion finished.")

        # Reset internal state
        update_target_pose_step._advance_step_index = 0
        update_target_pose_step._in_advance_phase = False

        # Trigger return to center mode
        is_aligned = False
        windows_passed += 1
        returning_to_center = True
            
    new_pose = np.array([x, y, z], dtype=float)
    return new_pose, accepted_center, anomaly_counter, is_aligned, windows_passed, returning_to_center


# ------------------------------------------------------------
# DRAW & SAVE DEBUG IMAGE
# ------------------------------------------------------------

def draw_and_save_centers(
    mask: np.ndarray,
    rect_center: Optional[Tuple[int, int]],
    save_path: str = "./output/centroid/centers_debug.png"
) -> np.ndarray:

    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    img_center = get_image_center(mask)
    cv2.circle(out, img_center, 6, (0, 0, 255), -1)  # RED = image center

    if rect_center is not None:
        cv2.circle(out, rect_center, 6, (0, 255, 0), -1)  # GREEN = rectangle center

    cv2.imwrite(save_path, out)
    # print(f"[DEBUG] Saved center visualization → {save_path}")

    return out


# ------------------------------------------------------------
# RUN DEMO IF CALLED DIRECTLY
# ------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python window_vs2.py mask.png")
        sys.exit(0)

    mask_path = sys.argv[1]
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print(f"Error: could not read {mask_path}")
        sys.exit(1)

    current_pose = np.array([0.0, 0.0, 0.0])  # x, y, z start

    rect_center = find_biggest_black_rectangle_center(mask)
    if rect_center is None:
        print("No rectangle found in mask.")
        sys.exit(0)

    print("Rectangle center:", rect_center)

    new_pose, _, _, _, _, _ = update_target_pose_step(
        current_pose=current_pose,
        rect_center=rect_center,
        img_shape=mask.shape,
    )

    print("Old pose:", current_pose)
    print("New target pose:", new_pose)

    draw_and_save_centers(mask, rect_center)