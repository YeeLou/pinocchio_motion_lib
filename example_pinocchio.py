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
