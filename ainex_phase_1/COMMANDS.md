# Ainex Phase 1 Commands

## Setup

```bash
cd /media/yves-de-meersman/Data\ 21/Git/robotics/ainex-sim
source .venv/bin/activate
export ISAACLAB_PATH="$(pwd)/IsaacLab"
```

## Training

### Basic Training (standing/simple walking)
```bash
python ainex_phase_1/scripts/train_ainex.py --num_envs 1024 --max_iterations 500 --headless
```

### Curriculum Training (recommended - can run unattended!)
```bash
# Quick test (~30 min)
python ainex_phase_1/scripts/train_curriculum.py --num_envs 1024 --max_iterations 1500 --headless

# Full training (~2-3 hours)
python ainex_phase_1/scripts/train_curriculum.py --num_envs 2048 --max_iterations 5000 --headless
```

Curriculum stages (auto-progress):
1. Stand still → 2. Creep → 3. Shuffle → 4. Slow walk → 5. Walk → 6. Fast walk → 7. Lateral → 8. Turning

## Visualization

Play trained policy with GUI:
```bash
# Latest model (auto-detected)
python ainex_phase_1/scripts/play_ainex.py --num_envs 4

# Specific checkpoint
python ainex_phase_1/scripts/play_ainex.py --num_envs 4 --checkpoint "ainex_phase_1/outputs/rsl_rl/ainex_curriculum/2025-12-27_12-23-25/model_4999.pt"
```

## Monitoring

View training metrics in TensorBoard:
```bash
tensorboard --logdir ainex_phase_1/outputs/rsl_rl
```

## Checkpoints

Models saved at: `ainex_phase_1/outputs/rsl_rl/ainex_stand/<run_folder>/`

## Configuration

- Arm disturbance: `ainex_env_cfg.py` → `arm_disturbance_enabled`, `arm_disturbance_amplitude`
- Leg actuators: `ainex_cfg.py` → `actuators["legs"]`
- Rewards: `ainex_env_cfg.py` → reward scales

