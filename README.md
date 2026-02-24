<div align="center">
  
# The Final Race! (P5)
### Hands-On Aerial Robotics [RBE595]

[![Integration](https://img.shields.io/badge/Integration-Final%20Project-orange.svg)](#)
[![Simulation](https://img.shields.io/badge/Simulation-VizFlyt-blue.svg)](#)
[![Algorithm](https://img.shields.io/badge/Algorithm-Sim2Real%20+Active%20Sensing-green.svg)](#)

*The ultimate culmination of the Hands-On Aerial Robotics course—deploying a unified autonomy stack to navigate an aggressive obstacle course comprising strictly known and dynamically unknown geometric windows.*

</div>

---

## 📖 Overview

This repository holds Project 5 (P5): The Final Race! representing the final integration challenge for the *Hands-On Aerial Robotics* curriculum.

This project merges the high-speed **Sim2Real Domain Randomization** window detection models (developed in P3: Mini Drone Race) with the **Geometry-Agnostic Active Sensing** methodologies (established in P4: Navigating the Unknown). The quadrotor must sequentially navigate through a series of familiar standardized racing gates before instantly transitioning its perception logic to actively segment an overlapping, entirely randomly generated window shape—all while maintaining optimal waypoint velocity.

### Key Integrations
1. **Multi-Model Perception Switching:** The onboard logic seamlessly toggles between rigorous Convolutional object detection tracking for the standard "known" gates, switching directly into dense optical/depth active sensing for the "unknown" topological gaps.
2. **Global to Local Spline Morphing:** The hierarchical RRT* navigation stack intelligently morphs global positional targets with localized perception updates, allowing the quadrotor to arc smoothly through the sequence of standard gates without decelerating.
3. **Round-Trip Sprint Navigation:** Beyond just clearing the course, the drone dynamically pivots and executes a mirrored tracking pass backward through the entire obstacle flow, requiring complete spatial awareness and robust PID altitude hold under significant velocity perturbations.

---

## 🚀 Execution & Methodology

### 1. Robust Simulation Testing (Blender -> VizFlyt)
The quadrotor is not fed *prior* topological knowledge of the unknown window. Training exclusively on synthetically crafted bounding masks from Blender, the system must filter out heavily camouflaged foreground panels against the native VizFlyt skies, locate the true aperture centroid, and thread the needle. 

### 2. High-Speed Agility
Every millisecond spent idling degrades the race time. The cascaded flight controllers balance aggressive pitch/roll angles to hit the spline waypoints while minimizing excessive drift that usually throws the drone completely out of bounds.

---

## 🎥 Simulation Showcase

<div align="center">
  <img src="assets/Video.gif" width="65%" alt="Autonomous Navigation Flight">
</div>

*Visualizations of the quadrotor actively tracking and navigating entirely through the blended obstacle course.*

---

## 🚀 Quick Start & Usage

### Requirements
```bash
pip install numpy scipy matplotlib torch torchvision
```

### Usage
```bash
# Execute the primary navigation and exploration node
cd src/
python main.py
```

---

## 📁 Repository Structure

```text
RBE595-The-Final-Race-P5/
├── src/                   # Final Race autonomy stack (Detectors, Planners, Flight Controls)
├── Report.pdf             # Exhaustive analysis of the unified Sim2Real sprint framework
├── assets/                # Rendered animations of successful gap traversals
└── README.md              # Project overview
```
