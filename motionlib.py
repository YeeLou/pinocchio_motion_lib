import numpy as np
import torch
from scipy.interpolate import CubicSpline
import pinocchio as pin
from scipy.spatial.transform import Rotation as R
from scipy.linalg import logm
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import normalize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF


class contact_type:
    DoubleSupport = 2
    LeftSupport = 1
    RightSupport = 0
    NoneSupport = -1

    
class motion_type:
    NoneToDouble = 10
    NoneToRight = 9
    NoneToLeft = 8
    
    RightToNone = 7
    RightToDouble = 4
    
    LeftToNone = 6
    LeftToDouble = 3
    
    DoubleToNone = 5
    DoubleToRight = 2
    DoubleToLeft = 1
    
    Stay = 0
    

def compute_com_offset(com, ls, rs, support):
    if support == contact_type.LeftSupport:
        rs[2] = ls[2]  # Ensure z-coordinate is the same for left support
        offset = np.dot((com - ls), (rs - ls)) / np.sum((rs - ls)**2)
        offset = np.clip(offset, 0., 1.)
        # offset = 0.
    elif support == contact_type.RightSupport:
        ls[2] = rs[2]  # Ensure z-coordinate is the same for right support
        offset = np.dot((com - ls), (rs - ls)) / np.sum((rs - ls)**2)
        offset = np.clip(offset, 0., 1.)
        # offset = 1.
    elif support == contact_type.DoubleSupport:
        offset = np.dot((com - ls), (rs - ls)) / np.sum((rs - ls)**2)
        offset = np.clip(offset, 0., 1.)
    elif support == contact_type.NoneSupport:
        offset = np.dot((com - ls), (rs - ls)) / np.sum((rs - ls)**2)
        offset = np.clip(offset, 0., 1.)
    else:
        print("Error: Invalid support type")
    return offset


def compute_err_in_support(err, support):
    if support == contact_type.NoneSupport:
        # print("None Support, err:", err)
        return 0.
    else:
        return err


def compute_mat_from_normal(n, Iz):
    """
    :param n: normal vector
    :param Iz: z axis of the target frame
    give n and n = R*Iz
    :return: R
    """
    Iz = Iz / np.linalg.norm(Iz)
    n = n / np.linalg.norm(n)
    axis = np.cross(Iz, n)
    theta = np.arccos(np.clip(np.dot(Iz, n), -1.0, 1.0))
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * np.dot(K, K)
    return R


def rotation_matrix(axis, angle):
    """
    旋转高维张量内所有元素绕指定轴旋转指定角度。

    参数:
    axis (str): 旋转轴，'x', 'y' 或 'z'。
    angle (float): 旋转角度，以弧度为单位。

    返回:
    torch.Tensor: 旋转后的张量，形状与输入张量相同。
    """
    if not isinstance(angle, torch.Tensor):
        angle = torch.tensor(angle, dtype=torch.float32)
        
    # 定义旋转矩阵
    if axis == 'x':
        rotation_matrix = torch.tensor([
            [1, 0, 0],
            [0, torch.cos(angle), -torch.sin(angle)],
            [0, torch.sin(angle), torch.cos(angle)]
        ], dtype=torch.float32)
    elif axis == 'y':
        rotation_matrix = torch.tensor([
            [torch.cos(angle), 0, torch.sin(angle)],
            [0, 1, 0],
            [-torch.sin(angle), 0, torch.cos(angle)]
        ], dtype=torch.float32)
    elif axis == 'z':
        rotation_matrix = torch.tensor([
            [torch.cos(angle), -torch.sin(angle), 0],
            [torch.sin(angle), torch.cos(angle), 0],
            [0, 0, 1]
        ], dtype=torch.float32)
    else:
        raise ValueError("Invalid axis. Axis must be 'x', 'y', or 'z'.")
    
    return rotation_matrix


def get_transformation_matrix(R, t, device='cpu'):
    """
    :param R: rotation matrix, shape (num_frame, 3, 3)
    :param t: translation vector, shape (num_frame, 3)
    :return: transformation matrix, shape (num_frame, 4, 4)
    """
    R = R.reshape(-1, 3, 3)
    t = t.reshape(-1, 3)
    num_frame = R.shape[0]
    T = torch.cat((R, t.unsqueeze(2)), dim=2)
    T = torch.cat((T, torch.tensor([[[0, 0, 0, 1]]]).expand(num_frame, -1, -1).float().to(device)), dim=1)
    return T


def extract_z_rotation_matrix(R):
    """
    从3x3旋转矩阵中提取绕Z轴的旋转分量
    
    参数:
    R : np.ndarray
        输入的旋转矩阵，可以是:
        - 单个矩阵 (3, 3)
        - 批量矩阵 (N, 3, 3)
    
    返回:
    np.ndarray
        绕Z轴的旋转矩阵，形状与输入相同
        
    原理:
    假设旋转矩阵R是按照Z-Y-X欧拉角顺序构成的（yaw-pitch-roll），
    则yaw角（绕Z轴的旋转）可以通过R[1,0]和R[0,0]计算得出。
    """
    
    # 处理单个矩阵的情况
    if R.ndim == 2:
        if R.shape != (3, 3):
            raise ValueError("输入矩阵必须是3x3")
        
        # 提取yaw角 = arctan2(r21, r11)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        
        # 构造绕Z轴旋转的矩阵
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        
        Rz = np.array([
            [cos_yaw, -sin_yaw, 0],
            [sin_yaw,  cos_yaw, 0],
            [      0,        0, 1]
        ])
        
        return Rz
    
    # 处理批量矩阵的情况
    elif R.ndim == 3:
        if R.shape[1:] != (3, 3):
            raise ValueError("输入矩阵必须是(..., 3, 3)形状")
        
        batch_size = R.shape[0]
        
        # 批量提取yaw角
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        
        # 批量构造绕Z轴旋转的矩阵
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        
        # 初始化结果矩阵
        Rz = np.zeros((batch_size, 3, 3))
        
        # 填充旋转矩阵
        Rz[:, 0, 0] = cos_yaw
        Rz[:, 0, 1] = -sin_yaw
        Rz[:, 0, 2] = 0
        Rz[:, 1, 0] = sin_yaw
        Rz[:, 1, 1] = cos_yaw
        Rz[:, 1, 2] = 0
        Rz[:, 2, 0] = 0
        Rz[:, 2, 1] = 0
        Rz[:, 2, 2] = 1
        
        return Rz
    
    else:
        raise ValueError("输入必须是2D或3D数组")


def rotation_matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """
    将形状为 (B, 3, 3) 的旋转矩阵转换为形状为 (B, 4) 的四元数，四元数格式为 [w, x, y, z].
    
    参数:
        R: torch.Tensor，形状 (B, 3, 3) 的旋转矩阵，要求为正交矩阵且行列式为 1。
    
    返回:
        torch.Tensor: 形状 (B, 4) 的四元数，每一行为 [x, y, z, w]。
    """
    batch_size = R.shape[0]
    # 预分配结果四元数tensor
    q = torch.empty((batch_size, 4), dtype=R.dtype, device=R.device)
    
    # 计算迹（trace）
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    
    # 情况1：迹大于0
    mask_trace = trace > 0
    if mask_trace.any():
        t = torch.sqrt(trace[mask_trace] + 1.0) * 2  # t = 4*w
        q[mask_trace, 0] = 0.25 * t
        q[mask_trace, 1] = (R[mask_trace, 2, 1] - R[mask_trace, 1, 2]) / t
        q[mask_trace, 2] = (R[mask_trace, 0, 2] - R[mask_trace, 2, 0]) / t
        q[mask_trace, 3] = (R[mask_trace, 1, 0] - R[mask_trace, 0, 1]) / t
    
    # 情况2：迹不大于0，找出对角线元素最大的情况
    mask_not_trace = ~mask_trace
    if mask_not_trace.any():
        R_not = R[mask_not_trace]
        # 找出每个矩阵中对角线最大的元素索引，用于分支
        # 分别判断 R[0,0], R[1,1], R[2,2] 的大小
        cond_0 = (R_not[:, 0, 0] >= R_not[:, 1, 1]) & (R_not[:, 0, 0] >= R_not[:, 2, 2])
        cond_1 = (R_not[:, 1, 1] >= R_not[:, 0, 0]) & (R_not[:, 1, 1] >= R_not[:, 2, 2])
        cond_2 = (~cond_0) & (~cond_1)  # 此时 R[2,2] 最大
        
        # 对于 cond_0: R[0,0] 为最大值，对应四元数 x 分量较大
        if cond_0.any():
            t = torch.sqrt(1.0 + R_not[cond_0, 0, 0] - R_not[cond_0, 1, 1] - R_not[cond_0, 2, 2]) * 2  # t = 4*x
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_0], 0] = (R_not[cond_0, 2, 1] - R_not[cond_0, 1, 2]) / t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_0], 1] = 0.25 * t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_0], 2] = (R_not[cond_0, 0, 1] + R_not[cond_0, 1, 0]) / t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_0], 3] = (R_not[cond_0, 0, 2] + R_not[cond_0, 2, 0]) / t
        
        # 对于 cond_1: R[1,1] 为最大值，对应四元数 y 分量较大
        if cond_1.any():
            t = torch.sqrt(1.0 + R_not[cond_1, 1, 1] - R_not[cond_1, 0, 0] - R_not[cond_1, 2, 2]) * 2  # t = 4*y
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_1], 0] = (R_not[cond_1, 0, 2] - R_not[cond_1, 2, 0]) / t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_1], 1] = (R_not[cond_1, 0, 1] + R_not[cond_1, 1, 0]) / t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_1], 2] = 0.25 * t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_1], 3] = (R_not[cond_1, 1, 2] + R_not[cond_1, 2, 1]) / t
        
        # 对于 cond_2: R[2,2] 为最大值，对应四元数 z 分量较大
        if cond_2.any():
            t = torch.sqrt(1.0 + R_not[cond_2, 2, 2] - R_not[cond_2, 0, 0] - R_not[cond_2, 1, 1]) * 2  # t = 4*z
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_2], 0] = (R_not[cond_2, 1, 0] - R_not[cond_2, 0, 1]) / t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_2], 1] = (R_not[cond_2, 0, 2] + R_not[cond_2, 2, 0]) / t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_2], 2] = (R_not[cond_2, 1, 2] + R_not[cond_2, 2, 1]) / t
            q[mask_not_trace.nonzero(as_tuple=True)[0][cond_2], 3] = 0.25 * t

    # 可选：归一化四元数以防数值误差
    q = q / q.norm(dim=1, keepdim=True)
    # 转换成四元数格式 [x, y, z, w]
    q = torch.cat((q[:, 1:], q[:, :1]), dim=1)  # 将 w 移到最后
    return q


class PinocchioModel:
    def __init__(self, model_file) -> None:
        model = pin.buildModelFromUrdf(model_file)
        print(f"Pinocchio model loaded from {model_file}")
        data = model.createData()
        self.model = model
        self.data = data
        self.nq = model.nq
        self.nv = model.nv
        self.njoints = model.njoints
        self.nframes = model.nframes
        self.nbodies = model.nbodies
        self.left_foot_name = 'LAnkleRoll'
        self.right_foot_name = 'RAnkleRoll'
        print(f"nq: {self.nq}, nv: {self.nv}, njoints: {self.njoints}, nframes: {self.nframes}, nbodies: {self.nbodies}")
        # robot = RobotWrapper.BuildFromURDF(model_file)
        # self.robot = robot
        
    def forward_kinematics(self, q, qdot=None, qddot=None):
        if qdot is None:
            pin.forwardKinematics(self.model, self.data, q)
        else:
            pin.forwardKinematics(self.model, self.data, q, qdot)
            
    def update_frame_placement(self):
        """
        Update the placement of all frames in the model.
        This function should be called after forwardKinematics to ensure that the frame placements are up-to-date.
        """
        pin.updateFramePlacements(self.model, self.data)

    def compute_joint_jacobians(self, q):
        """
        This function assumes that pinocchio::forwardKinematics has been called before.
        Note: This Jacobian does not correspond to any specific joint frame Jacobian. 
        From this Jacobian, it is then possible to easily extract the Jacobian of a specific joint frame.
        """
        pin.computeJointJacobians(self.model, self.data, q)

    def compute_local_joint_jacobian(self, q, joint_id):
        """
        Computes the Jacobian of a specific joint frame 
        expressed in the local frame of the joint and store the result in the input argument J.
        Note: The result of this function is equivalent to call first computeJointJacobians(model,data,q) and then 
        call getJointJacobian(model,data,jointId,LOCAL,J), but forwardKinematics is not fully computed. 
        It is worth to call jacobian if you only need a single Jacobian for a specific joint. Otherwise, for several Jacobians, 
        it is better to call computeJointJacobians(model,data,q) followed by getJointJacobian(model,data,jointId,LOCAL,J) for each Jacobian.
        """
        return pin.computeJointJacobian(self.model, self.data, q, joint_id)

    def get_joint_jacobian(self, joint_id, rf):
        """
        Computes the Jacobian of a specific joint frame expressed 
        either in the world (rf = WORLD) frame or in the local frame (rf = LOCAL) of the joint.
        For the world frame W, the Jacobian {}^{0} J_{0j} $fromthejointframe j$ to the world frame $0$ is such that {}^0 v_{0j}$ 
        where $v_{0j}$ is the spatial velocity of the joint frame.
        (When serialized to a 6D vector, the three linear coordinates are followed by the three angular coordinates).
        Note: This jacobian is extracted from data.J. You have to run pinocchio::computeJointJacobians before calling it.
        """
        return pin.getJointJacobian(self.model, self.data, joint_id, rf)

    def cal_com_position(self, q, frame_name):
        """
        Note: update self.forwardKinematics() first
        """
        if frame_name == 'universe':
            return pin.centerOfMass(self.model, self.data, q)
        else:
            com = pin.centerOfMass(self.model, self.data, q)
            oMcom = pin.SE3(np.eye(3), com)
            frame_id = self.model.getJointId(frame_name)
            oMframe = self.data.oMi[frame_id]
            frameMcom = oMframe.actInv(oMcom)
            return frameMcom.translation
    
    def cal_joint_transform(self, joint_name, frame_name):
        """
        Note: update self.forwardKinematics() first.
        """
        joint_id = self.model.getJointId(joint_name)

        if frame_name == 'universe':
            return self.data.oMi[joint_id]
        
        else:
            frame_id = self.model.getJointId(frame_name)
            oMframe = self.data.oMi[frame_id]
            frameMi = oMframe.actInv(self.data.oMi[joint_id])

        return frameMi
    
    def cal_frame_transform(self, frame_name, target_frame_name='universe'):
        """
        Note: update self.forwardKinematics() and self.update_frame_placement() first.
        """
        frame_id = self.model.getFrameId(frame_name)

        if target_frame_name == 'universe':
            return self.data.oMf[frame_id]
        
        else:
            target_frame_id = self.model.getFrameId(target_frame_name)
            oMtarget_frame = self.data.oMf[target_frame_id]
            target_frameMframe = oMtarget_frame.actInv(self.data.oMf[frame_id])

        return target_frameMframe
    
    def get_joint_id(self, joint_name):
        joint_id = [self.model.getJointId(name) for name in joint_name]
        return joint_id
    
    def get_frame_id(self, frame_name):
        frame_id = [self.model.getFrameId(name) for name in frame_name]
        return frame_id
    
    def reduced_q_to_full_q(self, reduced_q, reduced_joint_name, full_q=None):
        if full_q is None:
            full_q = np.zeros(self.nq)
        
        joint_id_list = self.get_joint_id(reduced_joint_name)
        q_id_list = (np.array(joint_id_list) - 1).tolist()
        for i, i_ in enumerate(q_id_list):
            full_q[i_] = reduced_q[i]
        return full_q
    
    def full_q_to_reduced_q(self, full_q, reduced_joint_name):
        q_id_list = (np.array(self.get_joint_id(reduced_joint_name)) - 1).tolist()
        reduced_q = full_q[q_id_list]
        return reduced_q
    
    def get_joint_poses(self, joint_name, frame_name='universe'):
        """
        Note: update self.forwardKinematics() first.
        """
        
        tf =  [self.cal_joint_transform(name, frame_name) for name in joint_name]  # [robot.cal_joint_transform(name, 'universe') for name in end_name]
        p = np.array([_.translation for _ in tf])
        rpy = np.array([pin.rpy.matrixToRpy(_.rotation) for _ in tf])
        pose = np.concatenate((p, rpy), axis=1).reshape(-1)  # (n*6,)
            
        return pose
    
    def get_frame_poses(self, frame_name, target_frame_name='universe'):
        """
        Note: update self.forwardKinematics() and self.update_frame_placement() first.
        """
        tf = [self.cal_frame_transform(name, target_frame_name) for name in frame_name]
        p = np.array([_.translation for _ in tf])
        rpy = np.array([pin.rpy.matrixToRpy(_.rotation) for _ in tf])
        pose = np.concatenate((p, rpy), axis=1).reshape(-1)  # (n*6,)
        return pose

    def get_joint_positions(self, joint_name, frame_name='universe'):
        tf =  [self.cal_joint_transform(name, frame_name) for name in joint_name]  # [robot.cal_joint_transform(name, 'universe') for name in end_name]
        p = np.array([_.translation for _ in tf]).reshape(-1)  # (n*3,)
        return p
    
    def get_frame_positions(self, frame_name, target_frame_name='universe'):
        tf = [self.cal_frame_transform(name, target_frame_name) for name in frame_name]
        p = np.array([_.translation for _ in tf]).reshape(-1)
        return p
    
    def get_joint_orientations(self, joint_name, frame_name='universe'):
        tf =  [self.cal_joint_transform(name, frame_name) for name in joint_name]
        matrix = np.array([_.rotation for _ in tf]).reshape(-1, 3, 3)  # (n, 3, 3)
        return matrix

    def get_frame_orientations(self, frame_name, target_frame_name='universe'):
        tf = [self.cal_frame_transform(name, target_frame_name) for name in frame_name]
        matrix = np.array([_.rotation for _ in tf]).reshape(-1, 3, 3)  # (n, 3, 3)
        return matrix
    
    def get_frame_global_states(self, frame_name, orient, trans):
        oMu = pin.SE3(orient, trans)
        tf = [oMu * self.cal_frame_transform(name, 'universe') for name in frame_name]
        matrix = np.array([_.rotation for _ in tf]).reshape(-1, 3, 3)
        translation = np.array([_.translation for _ in tf]).reshape(-1, 3)
        return matrix, translation
        
    def get_joint_jacobians(self, joint_name_list, q, rf=pin.ReferenceFrame.LOCAL_WORLD_ALIGNED):
        """
        Note: You have to run self.compute_joint_jacobians before calling it.
        rf: 
        WORLD  0
        The WORLD frame convention corresponds to the frame concident with 
        the Universe/Inertial frame but moving with the moving part (Joint, Frame, etc.).

        LOCAL 	1
        The LOCAL frame convention corresponds to the frame directly attached to 
        the moving part (Joint, Frame, etc.) where the coordinates basis matches 
        the local coordinates system associated with the moving part. 
        It also called the BODY representation in the litterature.

        LOCAL_WORLD_ALIGNED  2
        The LOCAL_WORLD_ALIGNED frame convention corresponds to 
        the frame centered on the moving part (Joint, Frame, etc.) 
        but with axes aligned with the frame of the Universe. 
        This a MIXED representation betwenn the LOCAL and the WORLD conventions.
        """
        # J = np.zeros((6, self.q_size))
        joint_id_list = self.get_joint_id(joint_name_list)
        Js = [self.get_joint_jacobian(id, rf) for id in joint_id_list]
        # Js = [pin.computeJointJacobian(self.model, self.data, q, id) for id in joint_id_list]
        # print(np.array(Js).shape)
        return np.array(Js).reshape(-1, self.nq)
    
    def get_com_jacob(self, q):
        """
        "Computes both the jacobian and the the center of mass position of a given model 
        according to the current value stored in data. 
        It assumes that forwardKinematics has been called first. 
        The results are accessible through data.Jcom and data.com[0] and are both expressed in the world frame. 
        In addition, the algorithm also computes the Jacobian of all the joints."

        """
        return pin.jacobianCenterOfMass(self.model, self.data, q)
    
    def get_com_jacobian_in_frame(self, q, frame_name):
        """
        计算质心在指定坐标系下的雅可比矩阵
        :param q: 关节角度配置
        :param frame_name: 目标坐标系的名字
        :return: 质心在目标坐标系下的雅可比矩阵
        """
        # Step 1: 计算质心在 root 坐标系下的雅可比矩阵
        com_jacobian_root = self.get_com_jacob(q)  # 质心在 root 下的雅可比矩阵

        # Step 2: 计算目标坐标系的变换矩阵（从 root 到 frame_name）
        # 获取 frame_name 对应的 frame id
        frame_id = self.model.getFrameId(frame_name)

        # 更新运动学信息，计算所有帧的位置
        pin.framesForwardKinematics(self.model, self.data, q)

        # 获取目标帧相对于世界坐标系的变换矩阵（SE3）
        oMf = self.data.oMf[frame_id]  # 目标坐标系的位姿（相对于 root）
        
        # 提取旋转矩阵 R (3x3)
        R = oMf.rotation

        # Step 3: 将雅可比矩阵从 root 坐标系转换到目标坐标系
        # 使用旋转矩阵 R 变换雅可比矩阵
        com_jacobian_frame = R.T @ com_jacobian_root  # 通过旋转矩阵变换雅可比
        
        return com_jacobian_frame
    
    def get_com_jacobian_in_global(self, q, transform):
        # Step 1: 计算质心在 root 坐标系下的雅可比矩阵
        com_jacobian_root = self.get_com_jacob(q)
        
        R = transform.rotation
        com_jacobian_global = R @ com_jacobian_root  # 通过旋转矩阵变换雅可比
        return com_jacobian_global
    
    def cal_cop_position(self, lf_cop, rf_cop, lf_weight, rf_weight, frame_name):
        """
        calculate the center of pressure in the frame of the support foot
        """
        sMl = self.cal_joint_transform(self.left_foot_name, frame_name)
        sMr = self.cal_joint_transform(self.right_foot_name, frame_name)
        lMcop = pin.SE3(np.eye(3), lf_cop)
        rMcop = pin.SE3(np.eye(3), rf_cop)
        sMlcop = sMl*lMcop
        sMrcop = sMr*rMcop
        lf_cop = sMlcop.translation
        rf_cop = sMrcop.translation
        cop = (lf_cop*lf_weight + rf_cop*rf_weight) / (lf_weight + rf_weight)
        return cop
    
    def cal_bos_position(self, support):
        """
        calculate the base of support in the frame of the support foot
        """
        if support == contact_type.DoubleSupport:
            frame_name = self.left_foot_name
            sMl = self.cal_joint_transform(self.left_foot_name, frame_name)
            sMr = self.cal_joint_transform(self.right_foot_name, frame_name)
            bos = (sMl.translation + sMr.translation) / 2
        elif support == contact_type.LeftSupport:
            frame_name = self.left_foot_name
            sMl = self.cal_joint_transform(self.left_foot_name, frame_name)
            sMr = self.cal_joint_transform(self.right_foot_name, frame_name)
            bos = sMl.translation
        else:
            frame_name = self.right_foot_name
            sMl = self.cal_joint_transform(self.left_foot_name, frame_name)
            sMr = self.cal_joint_transform(self.right_foot_name, frame_name)
            bos = sMr.translation
            
        return bos

    def distance_to_ideal_region(self, p, support):
        if support == contact_type.DoubleSupport:
            frame_name = self.left_foot_name
            sMl = self.cal_joint_transform(self.left_foot_name, frame_name)
            sMr = self.cal_joint_transform(self.right_foot_name, frame_name)
            bos = (sMl.translation + sMr.translation) / 2
            distance = distance_point_to_line(p[:2], sMl.translation[:2], sMr.translation[:2])
            
        elif support == contact_type.LeftSupport:
            frame_name = self.left_foot_name
            sMl = self.cal_joint_transform(self.left_foot_name, frame_name)
            sMr = self.cal_joint_transform(self.right_foot_name, frame_name)
            bos = sMl.translation
            distance = np.sqrt(np.sum((p[:2] - bos[:2])**2))
            
        else:
            frame_name = self.right_foot_name
            sMl = self.cal_joint_transform(self.left_foot_name, frame_name)
            sMr = self.cal_joint_transform(self.right_foot_name, frame_name)
            bos = sMr.translation
            distance = np.sqrt(np.sum((p[:2] - bos[:2])**2))
            
        return distance


def distance_point_to_line(A, B, C):
    """
    calculate the distance between point A and line BC
    """
    x1, y1 = A
    x2, y2 = B
    x3, y3 = C

    # calculate the coefficients of the line equation
    A_line = y3 - y2
    B_line = x2 - x3
    C_line = x3 * y2 - x2 * y3

    # calculate the distance
    numerator = abs(A_line * x1 + B_line * y1 + C_line)
    denominator = np.sqrt(A_line**2 + B_line**2)

    return numerator / denominator


def compute_pose_err(p_cur, p_tar, R_cur, R_tar):
    """
    :param p_cur: current position
    :param p_tar: target position
    :param R_cur: current rotation matrix
    :param R_tar: target rotation matrix
    :return: position and orientation error
    """
    p_err = p_tar - p_cur
    R_err = np.dot(R_tar, R_cur.T)
    R_skew = 0.5 * (R_err - R_err.T)
    r_err = np.array([R_skew[2, 1], R_skew[0, 2], R_skew[1, 0]])
    err = np.concatenate((p_err, r_err))
    return err


def compute_mat_err(R_cur, R_tar, use_log=False):
    """
    :param R_cur: current rotation matrix
    :param R_tar: target rotation matrix
    :return: orientation error
    """
    R_err = np.dot(R_cur.T, R_tar)
    if use_log:
        # 使用矩阵对数：更精细，适合大误差
        R_skew = logm(R_err)
    else:
        R_skew = 0.5 * (R_err - R_err.T)
        
    r_err = np.array([R_skew[2, 1], R_skew[0, 2], R_skew[1, 0]])
    return r_err

if __name__ == "__main__":
    robot_model_file = "/home/louie/workspace/TWIST/assets/g1/g1_29dof_rev_1_0.urdf"
    fulljoint_name = [
        "left_hip_pitch_joint","left_hip_roll_joint","left_hip_yaw_joint","left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint",
        "right_hip_pitch_joint","right_hip_roll_joint","right_hip_yaw_joint","right_knee_joint","right_ankle_pitch_joint","right_ankle_roll_joint",
        "waist_yaw_joint","waist_roll_joint","waist_pitch_joint",
        "left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint",
        "right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint"
    ]
    link_name = "pelvis_contour_link"
    robot = PinocchioModel(robot_model_file)
    q = np.zeros(robot.nq)

    robot.forward_kinematics(q)


    joint_position = robot.get_joint_positions(fulljoint_name)  # (13*3,)
    print(joint_position)

    robot.update_frame_placement()
    
    frame_tf = robot.cal_frame_transform(link_name, 'universe')

    # 获取所有的frame name
    for i in range(robot.nframes):
        print(f"[{i}]", robot.model.frames[i].name)

    # 获取所有joint name
    for i, name in enumerate(robot.model.names):
            print(f"[{i}]", name)
    
    print(f"Frame position: {frame_tf.translation}")
    print(f"Frame rotation matrix: {frame_tf.rotation}")

    
