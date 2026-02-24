"""
Waypoint Frame Renderer

This script loads saved waypoints and renders frames at each position.
Useful for visualizing the drone's view at key navigation points.
"""

from splat_render import SplatRenderer
import numpy as np
import cv2
import json
import os
from pathlib import Path


def load_waypoints(filepath='./output/waypoints.json'):
    """Load waypoints from JSON file"""
    with open(filepath, 'r') as f:
        waypoints = json.load(f)
    
    # Convert lists back to numpy arrays
    for key, value in waypoints.items():
        if value is not None:
            waypoints[key] = np.array(value)
    
    return waypoints


def render_waypoint_frames(renderer, waypoints, output_dir='./output/waypoint_renders'):
    """
    Render frames at each waypoint position
    
    Args:
        renderer: SplatRenderer instance
        waypoints: Dictionary of waypoint positions
        output_dir: Directory to save rendered frames
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Default orientation (level flight, facing forward)
    default_rpy = np.radians([0.0, 0.0, 0.0])
    
    print("\n" + "="*70)
    print("RENDERING WAYPOINT FRAMES")
    print("="*70 + "\n")
    
    rendered_count = 0
    
    # Define the order we want to process waypoints
    waypoint_order = [
        'window_1_aligned',
        'window_1_passed',
        'window_2_aligned',
        'window_2_passed',
        'window_3_aligned',
        'window_3_passed',
        'raft_gap_aligned',
        'raft_gap_passed'
    ]
    
    for waypoint_name in waypoint_order:
        position = waypoints.get(waypoint_name)
        
        if position is None:
            print(f"⚠ {waypoint_name:25s} - SKIPPED (no data)")
            continue
        
        # Render frame
        try:
            color_image, depth_image, _ = renderer.render(position, default_rpy)
            
            # Save RGB frame
            rgb_path = os.path.join(output_dir, f'{waypoint_name}_rgb.png')
            cv2.imwrite(rgb_path, color_image)
            
            # Save depth frame (optional, visualize as heatmap)
            if depth_image is not None:
                # Normalize depth for visualization
                depth_normalized = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
                depth_colored = cv2.applyColorMap(depth_normalized.astype(np.uint8), cv2.COLORMAP_JET)
                depth_path = os.path.join(output_dir, f'{waypoint_name}_depth.png')
                cv2.imwrite(depth_path, depth_colored)
            
            # Create annotated version with position text
            annotated = color_image.copy()
            
            # Add waypoint name
            cv2.putText(annotated, waypoint_name.upper().replace('_', ' '), 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Add position coordinates
            pos_text = f"Position: [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]"
            cv2.putText(annotated, pos_text, 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Add crosshair at center
            h, w = annotated.shape[:2]
            cx, cy = w // 2, h // 2
            cv2.drawMarker(annotated, (cx, cy), (0, 255, 0), 
                          markerType=cv2.MARKER_CROSS, markerSize=40, thickness=2)
            
            annotated_path = os.path.join(output_dir, f'{waypoint_name}_annotated.png')
            cv2.imwrite(annotated_path, annotated)
            
            print(f"✓ {waypoint_name:25s} - Rendered at {position}")
            rendered_count += 1
            
        except Exception as e:
            print(f"✗ {waypoint_name:25s} - ERROR: {e}")
    
    print(f"\n{'='*70}")
    print(f"Rendered {rendered_count}/{len(waypoint_order)} waypoints")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")


def create_comparison_grid(output_dir='./output/waypoint_renders', 
                           grid_output='./output/waypoint_comparison.png'):
    """
    Create a grid comparison image of all waypoint views
    
    Args:
        output_dir: Directory containing rendered frames
        grid_output: Path to save the comparison grid
    """
    waypoint_order = [
        'window_1_aligned',
        'window_1_passed',
        'window_2_aligned',
        'window_2_passed',
        'window_3_aligned',
        'window_3_passed',
        'raft_gap_aligned',
        'raft_gap_passed'
    ]
    
    images = []
    labels = []
    
    for waypoint_name in waypoint_order:
        img_path = os.path.join(output_dir, f'{waypoint_name}_annotated.png')
        
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
                # Create readable label
                label = waypoint_name.replace('_', ' ').title()
                labels.append(label)
    
    if not images:
        print("No images found to create grid")
        return
    
    # Create 2 rows x 4 columns grid
    rows = 2
    cols = 4
    
    img_h, img_w = images[0].shape[:2]
    
    # Create blank canvas
    grid_h = img_h * rows
    grid_w = img_w * cols
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    
    # Place images in grid
    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        
        y_start = row * img_h
        x_start = col * img_w
        
        grid[y_start:y_start + img_h, x_start:x_start + img_w] = img
    
    # Save grid
    cv2.imwrite(grid_output, grid)
    print(f"\n✓ Comparison grid saved to: {grid_output}")


def render_trajectory_video(renderer, waypoints, 
                            output_path='./output/waypoint_trajectory.mp4',
                            fps=10, steps_between_waypoints=20):
    """
    Create a video showing smooth trajectory through all waypoints
    
    Args:
        renderer: SplatRenderer instance
        waypoints: Dictionary of waypoint positions
        output_path: Path to save video
        fps: Frames per second
        steps_between_waypoints: Number of interpolation steps between waypoints
    """
    waypoint_order = [
        'window_1_aligned',
        'window_1_passed',
        'window_2_aligned',
        'window_2_passed',
        'window_3_aligned',
        'window_3_passed',
        'raft_gap_aligned',
        'raft_gap_passed'
    ]
    
    # Extract valid waypoints in order
    positions = []
    names = []
    for name in waypoint_order:
        pos = waypoints.get(name)
        if pos is not None:
            positions.append(pos)
            names.append(name)
    
    if len(positions) < 2:
        print("Need at least 2 waypoints to create trajectory video")
        return
    
    print(f"\nCreating trajectory video with {len(positions)} waypoints...")
    
    # Create interpolated trajectory
    trajectory = []
    trajectory_labels = []
    
    for i in range(len(positions) - 1):
        start_pos = positions[i]
        end_pos = positions[i + 1]
        
        # Linear interpolation
        for step in range(steps_between_waypoints):
            t = step / steps_between_waypoints
            interp_pos = start_pos * (1 - t) + end_pos * t
            trajectory.append(interp_pos)
            
            if step == 0:
                trajectory_labels.append(names[i])
            else:
                trajectory_labels.append(None)
    
    # Add final position
    trajectory.append(positions[-1])
    trajectory_labels.append(names[-1])
    
    # Render all frames
    default_rpy = np.radians([0.0, 0.0, 0.0])
    frames = []
    
    for idx, (pos, label) in enumerate(zip(trajectory, trajectory_labels)):
        color_image, _, _ = renderer.render(pos, default_rpy)
        
        # Annotate frame
        annotated = color_image.copy()
        
        # Add frame number
        cv2.putText(annotated, f"Frame {idx+1}/{len(trajectory)}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add waypoint label if at waypoint
        if label is not None:
            label_text = label.replace('_', ' ').upper()
            cv2.putText(annotated, label_text, 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Add position
        pos_text = f"[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]"
        cv2.putText(annotated, pos_text, 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        frames.append(annotated)
        
        if (idx + 1) % 20 == 0:
            print(f"  Rendered {idx+1}/{len(trajectory)} frames...")
    
    # Write video
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    for frame in frames:
        out.write(frame)
    
    out.release()
    
    print(f"✓ Trajectory video saved to: {output_path}")
    print(f"  Total frames: {len(frames)}")
    print(f"  Duration: {len(frames)/fps:.1f} seconds")


def main():
    """Main function to render waypoint frames"""
    
    # Configuration
    config_path = "../data/P5_colmap_splat/P5_colmap/splatfacto/2025-11-17_130359/config.yml"
    json_path = "../data/render_settings/render_settings_custom.json"
    waypoints_path = './output/waypoints.json'
    
    # Check if waypoints file exists
    if not os.path.exists(waypoints_path):
        print(f"Error: Waypoints file not found at {waypoints_path}")
        print("Please run the main navigation script first to generate waypoints.")
        return
    
    # Load waypoints
    print(f"Loading waypoints from: {waypoints_path}")
    waypoints = load_waypoints(waypoints_path)
    
    print(f"Loaded {len([v for v in waypoints.values() if v is not None])} waypoints:")
    for name, pos in waypoints.items():
        if pos is not None:
            print(f"  {name:25s}: {pos}")
    
    # Initialize renderer
    print(f"\nInitializing renderer...")
    renderer = SplatRenderer(config_path, json_path)
    
    # Render individual waypoint frames
    render_waypoint_frames(renderer, waypoints)
    
    # Create comparison grid
    create_comparison_grid()
    
    # Optional: Create trajectory video
    create_video = input("\nCreate trajectory video? (y/n): ").lower().strip()
    if create_video == 'y':
        render_trajectory_video(renderer, waypoints)
    
    print("\n✓ All rendering complete!")


if __name__ == "__main__":
    main()