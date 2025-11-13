import pinocchio
from os.path import dirname, join, abspath
 
# This path refers to Pinocchio source code but you can define your own directory here.
pinocchio_model_dir = join(dirname(dirname(str(abspath(__file__)))), "models")
 
# You should change here to set up your own URDF file or just pass it as an argument of this example.
urdf_filename = "/home/louie/workspace/TWIST/assets/g1/g1_29dof_rev_1_0.urdf"
 
# Load the urdf model
model = pinocchio.buildModelFromUrdf(urdf_filename)
print("model name: " + model.name)
 
# Create data required by the algorithms
data = model.createData()
 
# Sample a random configuration
# q = pinocchio.randomConfiguration(model)
q = pinocchio.neutral(model)
print("q: %s" % q.T)
 
# Perform the forward kinematics over the kinematic tree
pinocchio.forwardKinematics(model, data, q)
 
# Print out the placement of each joint of the kinematic tree
i = 0
for name, oMi in zip(model.names, data.oMi):
    print(("{:2}  {:2}  {:<28} : {: .2f} {: .2f} {: .2f}".format(i, i-1, name, *oMi.translation.T.flat)))
    i += 1
    
"""
model name: g1
q: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 0  -1  universe                     :  0.00  0.00  0.00
 1   0  left_hip_pitch_joint         :  0.00  0.06 -0.10
 2   1  left_hip_roll_joint          :  0.00  0.12 -0.10
 3   2  left_hip_yaw_joint           :  0.06  0.12 -0.21
 4   3  left_knee_joint              :  0.05  0.11 -0.41
 5   4  left_ankle_pitch_joint       :  0.00  0.12 -0.70
 6   5  left_ankle_roll_joint        :  0.00  0.12 -0.72
 7   6  right_hip_pitch_joint        :  0.00 -0.06 -0.10
 8   7  right_hip_roll_joint         :  0.00 -0.12 -0.10
 9   8  right_hip_yaw_joint          :  0.06 -0.12 -0.21
10   9  right_knee_joint             :  0.05 -0.11 -0.41
11  10  right_ankle_pitch_joint      :  0.00 -0.12 -0.70
12  11  right_ankle_roll_joint       :  0.00 -0.12 -0.72
13  12  torso_joint                  :  0.00  0.00  0.00
14  13  left_shoulder_pitch_joint    : -0.00  0.10  0.26
15  14  left_shoulder_roll_joint     : -0.00  0.15  0.27
16  15  left_shoulder_yaw_joint      : -0.01  0.16  0.17
17  16  left_elbow_pitch_joint       : -0.01  0.16  0.08
18  17  left_elbow_roll_joint        :  0.09  0.16  0.08
19  18  left_five_joint              :  0.30  0.17  0.06
20  19  left_six_joint               :  0.35  0.16  0.06
21  20  left_three_joint             :  0.30  0.17  0.11
22  21  left_four_joint              :  0.35  0.16  0.11
23  22  left_zero_joint              :  0.26  0.16  0.08
24  23  left_one_joint               :  0.24  0.14  0.08
25  24  left_two_joint               :  0.24  0.10  0.08
26  25  right_shoulder_pitch_joint   : -0.00 -0.10  0.26
27  26  right_shoulder_roll_joint    : -0.00 -0.15  0.27
28  27  right_shoulder_yaw_joint     : -0.01 -0.16  0.17
29  28  right_elbow_pitch_joint      : -0.01 -0.16  0.08
30  29  right_elbow_roll_joint       :  0.09 -0.16  0.08
31  30  right_five_joint             :  0.30 -0.17  0.06
32  31  right_six_joint              :  0.35 -0.16  0.06
33  32  right_three_joint            :  0.30 -0.17  0.11
34  33  right_four_joint             :  0.35 -0.16  0.11
35  34  right_zero_joint             :  0.26 -0.16  0.08
36  35  right_one_joint              :  0.24 -0.14  0.08
37  36  right_two_joint              :  0.24 -0.10  0.08
"""