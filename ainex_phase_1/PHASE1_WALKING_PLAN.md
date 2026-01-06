# Ainex Phase 1: Walking (Isaac Lab RL)

## Goal

Train a **robust flat-ground walking policy** for the Ainex humanoid in **Isaac Lab** (Isaac Sim physics), using **native batched RL** (GPU-parallel environments). ROS2 is used later for deployment and tooling, not for training throughput.

---

## Why this approach (and not AMP first)

- **AMP (motion imitation)** requires a reference motion and a matching skeleton (DOF count + body/joint names). Ainex has **24 DOF** and custom names, so AMP adds significant up-front work.
- **Classic velocity-tracking locomotion RL** does *not* require a reference gait. It is the fastest path to “make it walk” and creates a strong baseline that can be improved later (including upgrading to AMP after we have stable sim + a recorded gait).

---

## Phase 1 milestones

### Milestone 0 — Sim sanity check (hours)

- Load Ainex from USD in Isaac Lab (`AINEX_CFG`).
- Verify:
  - Robot spawns at correct height, doesn’t explode.
  - Ground contact works (feet collide, friction present).
  - Joint targets move the robot in a stable way (PD/implicit actuators behaving).
- Output: a short script/env that can reset and step Ainex deterministically.

### Milestone 1 — Minimal RL environment (1–2 days)

- **Action space (start simple)**:
  - Joint position targets (or delta targets) for **legs only** first (12 DOF) with a PD layer.
  - Optional: keep arms/head fixed in a neutral pose initially.
- **Observation space (sim2real-friendly)**:
  - Base orientation (e.g., gravity projection / tilt), base angular velocity (IMU-like)
  - Joint positions + joint velocities (legs; optionally full robot later)
  - Previous action
  - Foot contact flags or foot wrenches (if stable and available)
- **Reward (starter set)**:
  - Commanded forward velocity tracking (and later yaw rate)
  - Upright / stay-alive reward
  - Penalties: action magnitude, action rate (smoothness), energy/torque proxy, foot slip, joint limit proximity
- **Termination**:
  - Fall detection (base height below threshold, or excessive tilt)
  - Timeout

Output: training runs that learn to stand → take steps → move forward on a plane.

### Milestone 2 — Curriculum + robustness (days)

- **Curriculum**:
  - Start: stand still
  - Then: small forward velocity
  - Then: randomized velocity commands in a range (forward/backward small, turning small)
  - Add perturbations (pushes) once basic gait exists
- **Domain randomization** (sim2real lever):
  - Ground friction
  - Link masses / inertia scaling
  - COM offsets
  - Actuator strength scaling, latency, and noise
  - Sensor noise (IMU/joints)
  - Small terrain height noise after flat ground is stable

Output: a policy that can walk across randomized conditions without falling quickly.

### Milestone 3 — Deployment path (later)

- Export policy (TorchScript/ONNX depending on trainer).
- Run as a **ROS2 policy node** that publishes joint targets (or desired joint deltas) at the required rate.
- Test policy in Isaac Lab via the ROS2 bridge first, then on hardware with safety limits.

---

## Key design choices (recommended defaults)

- **Control type**: position-target + PD (best match for typical servo-based humanoids).
- **Control rate**: policy at ~50 Hz, physics at 240 Hz (decimation inside the env).
- **Environment parallelism**: thousands of envs headless on GPU for learning speed.

---

## Notes about AMP (optional later)

If we later want more “human-like” gait using AMP:
- Record a reference motion in sim while a scripted gait/controller drives Ainex.
- Export motion to Isaac Lab AMP `.npz` format (dofs + body poses/vels).
- Adjust AMP config to Ainex joint/body naming and DOF count.

---

## Deliverables checklist (Phase 1)

- [ ] Ainex loads and steps stably in Isaac Lab
- [ ] Minimal RL environment with reset/step/reward
- [ ] First policy that walks forward on flat ground
- [ ] Training logs + checkpoints saved to a dedicated output directory
- [ ] Short “how to run training” instructions


