# Ainex Phase 1: Walking — Milestone 0

This folder is a self-contained starting point for **Milestone 0 (sim sanity check)**:
- local copy of the Ainex robot USD assets
- a minimal Isaac Lab script that loads Ainex and steps physics
- a dedicated docker-compose file to run it in a clean container

## Quick start

From repo root:

```bash
# Build the Isaac Lab ROS2 image (this builds the base image first)
cd IsaacLab/docker
python3 container.py start ros2
cd -

# Then run Milestone 0:
docker compose -f "ainex phase 1: Walking/docker-compose.phase0.yaml" run --rm ainex-walking-phase0
```

## Notes

- Default is **headless**. To see a GUI, set `ISAAC_SIM_HEADLESS=0` and ensure X11 forwarding works.
- Outputs (logs, future checkpoints) are intended to go under `./outputs/` in this folder.


