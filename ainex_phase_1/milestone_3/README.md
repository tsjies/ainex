# Milestone 3: Sim-to-Real Deployment

This folder contains code for deploying the trained walking policy to the real Ainex robot running on a Raspberry Pi.

## Quick Start

### 1. Export the trained policy (on training machine)

```bash
# From the project root on your training machine
.venv/bin/python ainex_phase_1/milestone_3/export_policy.py \
    --checkpoint ainex_phase_1/outputs/rsl_rl/ainex_curriculum/2026-01-02_13-43-41/model_12800.pt \
    --output ainex_phase_1/milestone_3/policy.onnx \
    --format onnx
```

### 2. Copy files to Raspberry Pi

```bash
# Copy the milestone_3 folder to the robot
scp -r ainex_phase_1/milestone_3 pi@<robot-ip>:~/ainex/
```

### 3. Install dependencies (on Raspberry Pi)

```bash
cd ~/ainex/milestone_3
pip install -r requirements_rpi.txt

# Install IMU driver
pip install icm20948

# Make sure ainex_sdk is in PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/home/pi/ainex_sdk
```

### 4. Run the policy

```bash
# Test with simulated hardware first
python deploy_policy.py --policy policy.onnx --simulate --duration 10

# Run on real robot (standing only)
python deploy_policy.py --policy policy.onnx --duration 10

# Walk forward slowly
python deploy_policy.py --policy policy.onnx --vx 0.05 --duration 20
```

## Files

| File | Description |
|------|-------------|
| `export_policy.py` | Exports trained PyTorch policy to ONNX |
| `deploy_policy.py` | Main deployment script for running on robot |
| `hardware_interface.py` | Unified interface to IMU and servos |
| `servo_config.py` | Servo ID mapping and pulse/radian conversion |
| `safety_controller.py` | Safety limits and emergency stop |
| `observation_builder.py` | Builds 56-dim observation from sensors |
| `kinematics.py` | Forward kinematics for leg odometry |
| `requirements_rpi.txt` | Python dependencies for Raspberry Pi |

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Raspberry Pi                                                             │
│                                                                          │
│  ┌─────────────────┐     ┌───────────────────┐     ┌─────────────────┐  │
│  │  deploy_policy  │────▶│  ObservationBuilder│────▶│  ONNX Runtime   │  │
│  │  (main loop)    │     │  (56-dim obs)      │     │  (inference)    │  │
│  └────────┬────────┘     └───────────────────┘     └────────┬────────┘  │
│           │                                                  │           │
│           │  ┌───────────────────────────────────────────────┘           │
│           │  │ actions (12-dim)                                          │
│           ▼  ▼                                                           │
│  ┌─────────────────┐     ┌───────────────────┐                          │
│  │ HardwareInterface│────▶│  SafetyController │                          │
│  └────────┬────────┘     └───────────────────┘                          │
│           │                                                              │
│           │ Serial/I2C                                                   │
│           ▼                                                              │
│  ┌─────────────────┐     ┌───────────────────┐                          │
│  │  Bus Servos     │     │  ICM20948 IMU     │                          │
│  │  (20 joints)    │     │  (accel + gyro)   │                          │
│  └─────────────────┘     └───────────────────┘                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Observation Vector (56 dimensions)

| Index | Size | Description | Source |
|-------|------|-------------|--------|
| 0-2 | 3 | Base linear velocity (body frame) | Leg odometry |
| 3-5 | 3 | Base angular velocity (body frame) | IMU gyroscope |
| 6-8 | 3 | Projected gravity vector | IMU accelerometer |
| 9-11 | 3 | Velocity commands [vx, vy, yaw] | User input |
| 12-23 | 12 | Leg joint positions (relative to default) | Servo encoders |
| 24-35 | 12 | Leg joint velocities | Differentiation |
| 36-47 | 12 | Previous actions | Software buffer |
| 48-55 | 8 | Arm joint positions (relative to default) | Servo encoders |

## Joint Ordering

The policy expects joints in this specific order:

### Leg Joints (12)
```python
LEG_JOINT_ORDER = [
    'l_hip_yaw', 'r_hip_yaw',      # 0, 1
    'l_hip_roll', 'r_hip_roll',    # 2, 3
    'l_hip_pitch', 'r_hip_pitch',  # 4, 5
    'l_knee', 'r_knee',            # 6, 7
    'l_ank_pitch', 'r_ank_pitch',  # 8, 9
    'l_ank_roll', 'r_ank_roll'     # 10, 11
]
```

### Arm Joints (8)
```python
ARM_JOINT_ORDER = [
    'l_sho_pitch', 'r_sho_pitch',  # 0, 1
    'l_sho_roll', 'r_sho_roll',    # 2, 3
    'l_el_pitch', 'r_el_pitch',    # 4, 5
    'l_el_yaw', 'r_el_yaw'         # 6, 7
]
```

## Servo Mapping

| Joint | Servo ID | Init Pulse | Notes |
|-------|----------|------------|-------|
| l_ank_roll | 1 | 500 | |
| r_ank_roll | 2 | 500 | |
| l_ank_pitch | 3 | 500 | |
| r_ank_pitch | 4 | 500 | |
| l_knee | 5 | 240 | Bent at init |
| r_knee | 6 | 760 | Bent at init |
| l_hip_pitch | 7 | 500 | |
| r_hip_pitch | 8 | 500 | |
| l_hip_roll | 9 | 500 | |
| r_hip_roll | 10 | 500 | |
| l_hip_yaw | 11 | 500 | |
| r_hip_yaw | 12 | 500 | |
| l_sho_pitch | 13 | 875 | Inverted |
| r_sho_pitch | 14 | 125 | Inverted |
| ... | ... | ... | |

## Safety Features

### Joint Limits
All joints are constrained to safe walking ranges (see `servo_config.py`).

### Emergency Stop
Press Ctrl+C or trigger programmatically to immediately unload all servos.

### Watchdog Timer
If the control loop doesn't execute for 100ms, emergency stop is triggered.

### Fall Detection
If roll or pitch exceeds ~35°, emergency stop is triggered.

## Troubleshooting

### "onnxruntime not found"
```bash
pip install onnxruntime
```

### "icm20948 not found"
```bash
pip install icm20948
```

### "Permission denied on /dev/ttyAMA0"
```bash
sudo usermod -a -G dialout pi
# Log out and back in
```

### "Cannot open serial port"
Make sure no other process is using the serial port:
```bash
sudo fuser -k /dev/ttyAMA0
```

### Robot moves erratically
1. Check servo calibration
2. Verify joint ordering matches training
3. Start with very slow velocities (vx=0.02)
4. Enable verbose mode: `--verbose`

### Robot falls immediately
1. Check IMU orientation matches training
2. Verify gravity vector is correct (should be ~[0, 0, -1] when standing)
3. Start with standing only (no velocity commands)

## Testing Without Robot

Use simulation mode to test the deployment code without hardware:

```bash
# Run with simulated sensors
python deploy_policy.py --policy policy.onnx --simulate --verbose --duration 10
```

## Performance

- **Target frequency**: 50 Hz (20ms per step)
- **ONNX inference**: ~2-5ms on RPi 4
- **Servo communication**: ~5ms for batch write
- **Total loop time**: ~10-12ms (safe margin for 50Hz)

## Next Steps

1. **Fine-tune servo calibration** - Measure and adjust init positions
2. **Add foot contact sensors** - FSR or current sensing
3. **Implement ROS2 node** - For integration with other systems
4. **Remote monitoring** - Web interface for debugging
5. **Velocity estimation tuning** - Improve leg odometry accuracy
