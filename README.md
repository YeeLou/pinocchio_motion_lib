# Pinocchio Motion Library

A robot kinematics and dynamics computation library based on Pinocchio, providing rich kinematic analysis tools and computation capabilities for center of mass, Jacobian matrices, and more.

## Overview

This project is a robot kinematics library based on [Pinocchio](https://github.com/stack-of-tasks/pinocchio), primarily designed for humanoid robot kinematics computation, forward/inverse kinematics solving, Jacobian matrix calculation, center of mass computation, and more. It supports loading robot models via URDF files and provides a comprehensive API interface.

### Key Features

- ✅ Forward kinematics computation
- ✅ Jacobian matrix calculation (joint Jacobian, CoM Jacobian)
- ✅ Center of mass position calculation
- ✅ Joint and frame pose queries
- ✅ Rotation matrix and quaternion conversion
- ✅ Coordinate transformation tools

## Installation Guide

### Requirements

- Python >= 3.7
- Linux / macOS / Windows (WSL)

### Dependencies

This project depends on the following Python libraries:

```bash
numpy
scipy
torch
scikit-learn
pinocchio
```

### Installation Steps

1. **Clone the repository**

```bash
git clone <your-repository-url>
cd pinocchio_motion_lib
```

2. **Install Pinocchio**

Recommended: Install Pinocchio using conda:

```bash
conda install pinocchio -c conda-forge
```

Or use pip (requires pre-installed system dependencies):

```bash
pip install pin
```

3. **Install other dependencies**

```bash
pip install numpy scipy torch scikit-learn
```



## Usage

### Basic Examples

#### 1. Load Robot Model

```python
from motionlib import PinocchioModel

# Specify URDF file path
robot_model_file = "/path/to/your/robot.urdf"

# Create robot model
robot = PinocchioModel(robot_model_file)

print(f"Number of DOFs: {robot.nq}")
print(f"Number of joints: {robot.njoints}")
```

#### 2. Forward Kinematics Computation

```python
import numpy as np

# Define joint configuration
q = np.zeros(robot.nq)

# Perform forward kinematics
robot.forward_kinematics(q)

# Update frame positions
robot.update_frame_placement()
```

#### 3. Get Joint Positions

```python
# Define joint name list
joint_names = [
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint"
]

# Get joint positions
positions = robot.get_joint_positions(joint_names, frame_name='universe')
print(f"Joint positions: {positions}")
```

#### 4. Calculate Center of Mass Position

```python
# Calculate CoM position in world frame
com = robot.cal_com_position(q, frame_name='universe')
print(f"CoM position: {com}")
```

#### 5. Calculate Jacobian Matrices

```python
# Calculate joint Jacobian matrix
robot.compute_joint_jacobians(q)
jacobian = robot.get_joint_jacobians(joint_names, q)
print(f"Jacobian shape: {jacobian.shape}")

# Calculate CoM Jacobian matrix
com_jacobian = robot.get_com_jacob(q)
print(f"CoM Jacobian shape: {com_jacobian.shape}")
```

#### 6. Get Frame Pose

```python
frame_name = "pelvis_contour_link"

# Get frame transformation
transform = robot.cal_frame_transform(frame_name, 'universe')
print(f"Frame position: {transform.translation}")
print(f"Frame rotation matrix: {transform.rotation}")
```

### Complete Example

```python
import pinocchio as pin
import numpy as np
from motionlib import PinocchioModel

# URDF file path
urdf_filename = "/path/to/your/robot.urdf"

# Load model
robot = PinocchioModel(urdf_filename)

# Define joint names
fulljoint_name = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    # ... more joints
]

# Initialize joint configuration
q = np.zeros(robot.nq)

# Forward kinematics
robot.forward_kinematics(q)
robot.update_frame_placement()

# Get joint positions
joint_positions = robot.get_joint_positions(fulljoint_name)
print(f"Joint positions: {joint_positions}")

# Get frame position
link_name = "pelvis_contour_link"
frame_tf = robot.cal_frame_transform(link_name, 'universe')
print(f"Frame position: {frame_tf.translation}")
```

## API Documentation

### PinocchioModel Class

Main robot model class providing kinematics computation capabilities.

#### Initialization

```python
robot = PinocchioModel(model_file)
```

**Parameters:**
- `model_file` (str): Path to URDF file

#### Main Methods

##### Kinematics Computation

- `forward_kinematics(q, qdot=None, qddot=None)`: Forward kinematics computation
- `update_frame_placement()`: Update positions of all frames

##### Position and Orientation Queries

- `get_joint_positions(joint_name, frame_name='universe')`: Get joint positions
- `get_joint_poses(joint_name, frame_name='universe')`: Get joint poses (position + orientation)
- `get_joint_orientations(joint_name, frame_name='universe')`: Get joint rotation matrices
- `get_frame_positions(frame_name, target_frame_name='universe')`: Get frame positions
- `get_frame_poses(frame_name, target_frame_name='universe')`: Get frame poses

##### Jacobian Matrices

- `compute_joint_jacobians(q)`: Compute Jacobian matrices for all joints
- `get_joint_jacobians(joint_name_list, q, rf)`: Get Jacobian matrix for specified joints
- `get_com_jacob(q)`: Compute center of mass Jacobian matrix
- `get_com_jacobian_in_frame(q, frame_name)`: Compute CoM Jacobian in specified frame

##### Center of Mass Calculation

- `cal_com_position(q, frame_name)`: Calculate center of mass position

##### Coordinate Transformations

- `cal_joint_transform(joint_name, frame_name)`: Calculate joint transformation
- `cal_frame_transform(frame_name, target_frame_name)`: Calculate frame transformation

##### Center of Pressure and Support

- `cal_cop_position(lf_cop, rf_cop, lf_weight, rf_weight, frame_name)`: Calculate center of pressure
- `cal_bos_position(support)`: Calculate base of support position
- `distance_to_ideal_region(p, support)`: Calculate distance from point to ideal support region

### Utility Functions

- `rotation_matrix(axis, angle)`: Generate rotation matrix
- `rotation_matrix_to_quaternion(R)`: Convert rotation matrix to quaternion
- `extract_z_rotation_matrix(R)`: Extract rotation component around Z-axis
- `compute_pose_err(p_cur, p_tar, R_cur, R_tar)`: Compute pose error
- `compute_mat_err(R_cur, R_tar, use_log=False)`: Compute rotation matrix error
