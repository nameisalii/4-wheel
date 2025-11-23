# 4-Wheel Robot Kinematic Control and RL Navigation

This project implements a 4-wheel independent steering robot with kinematic control and reinforcement learning-based navigation.

## Features

1. **Kinematic Model**: 4-wheel robot with independent steering, ICR on y-axis, steering rate limits, and wheel acceleration limits
2. **Visualization**: MCAP markers for robot body, wheels, and steering links
3. **RL Training**: PPO-based policy training for single and multi-robot navigation with collision avoidance

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
.
├── robot_kinematics.py      # 4-wheel kinematic model
├── robot_env.py            # Gymnasium RL environment
├── train.py                # Training script
├── visualize.py            # MCAP visualization utilities
├── requirements.txt
└── README.md
```

## Usage

### Test Kinematic Model

First, verify the kinematic model works correctly:

```bash
python test_kinematics.py
```

This will run unit tests and generate a visualization (`kinematics_test.png`).

### Single Robot Training

Train a policy for single robot navigation:

```bash
python train.py --mode single --episodes 10000
```

With MCAP recording:

```bash
python train.py --mode single --episodes 10000 --record --mcap_output training.mcap
```

### Multi-Robot Training

Train a policy for 3 robots with collision avoidance:

```bash
python train.py --mode multi --episodes 20000 --num_robots 3 --record --mcap_output training_multi.mcap
```

### Test Trained Model

Test a trained model:

```bash
python train.py --test ./models/single_robot/final_model --mode single --test_episodes 10
```

### Plot Training Metrics

Visualize training metrics from recorded data:

```bash
python plot_metrics.py training.json --plot_type metrics
```

Plot episode trajectory:

```bash
python plot_metrics.py training.json --plot_type trajectory --episode -1
```

## Kinematic Model

The robot uses a bicycle-model analogue with:
- Base control: (curvature κ, velocity v)
- ICR constraint: lies on robot's y-axis
- 4 independent wheels with steering angles δ_fl, δ_fr, δ_rl, δ_rr
- Steering rate limit: ±0.5 rad/s
- Wheel acceleration limit: ±2.0 m/s²

## RL Environment

- **State Space**: [x, y, θ, v, δ_fl, δ_fr, δ_rl, δ_rr, target_x, target_y] (10D)
- **Action Space**: [curvature, velocity] (2D continuous)
- **Reward**: Distance-based + success bonus + collision penalty
- **Success**: Reach target within 0.3m tolerance

## Deliverables

1. Training code: This repository
2. MCAP file: Generated during training with `--record` flag

