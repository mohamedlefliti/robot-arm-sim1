"""
============================================================
  محاكاة ذراع روبوتية 2-DOF — كود كامل في ملف واحد
  التشغيل: python robot_sim.py
  المتطلبات: numpy, matplotlib
============================================================
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field


# ============================================================
# 1) إعدادات التجربة
# ============================================================
@dataclass
class ExperimentConfig:
    duration: float = 8.0
    dt: float = 0.001
    gravity: float = -9.81
    task: str = "reach_target"
    initial_state: list = field(default_factory=lambda: [0.0, 0.0])
    output_dir: str = "results"
    seed: int = 42


# ============================================================
# 2) نموذج الروبوت
# ============================================================
class RobotModel:
    def __init__(self):
        self.num_joints = 2
        self.link_lengths = np.array([0.4, 0.3])       # متر
        self.joint_limits = np.array([[-np.pi, np.pi],
                                      [-np.pi, np.pi]])
        self.joint_types = ["revolute", "revolute"]

    def forward_kinematics(self, q):
        """من زوايا المفاصل → موقع نهاية الذراع"""
        l1, l2 = self.link_lengths
        x = l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1])
        y = l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1])
        return np.array([x, y])

    def jacobian(self, q):
        l1, l2 = self.link_lengths
        return np.array([
            [-l1*np.sin(q[0]) - l2*np.sin(q[0]+q[1]),
             -l2*np.sin(q[0]+q[1])],
            [ l1*np.cos(q[0]) + l2*np.cos(q[0]+q[1]),
              l2*np.cos(q[0]+q[1])]
        ])


# ============================================================
# 3) المعاملات الفيزيائية
# ============================================================
class PhysicalParameters:
    def __init__(self, robot, gravity_value=-9.81):
        self.masses = np.array([1.0, 0.5])          # kg
        self.inertia = np.array([0.02, 0.01])       # kg·m²
        self.damping = np.array([0.1, 0.05])        # N·m·s/rad
        self.friction = np.array([0.01, 0.01])
        self.gravity = np.array([0.0, gravity_value])

    def mass_matrix(self, robot, q):
        m1, m2 = self.masses
        l1, l2 = robot.link_lengths
        c2 = np.cos(q[1])
        return np.array([
            [m1*l1**2 + m2*(l1**2 + l2**2 + 2*l1*l2*c2),
             m2*(l2**2 + l1*l2*c2)],
            [m2*(l2**2 + l1*l2*c2),
             m2*l2**2]
        ])

    def coriolis_matrix(self, robot, q, qd):
        m2 = self.masses[1]
        l1, l2 = robot.link_lengths
        h = -m2 * l1 * l2 * np.sin(q[1])
        return np.array([
            [h * qd[1],  h * (qd[0] + qd[1])],
            [-h * qd[0], 0.0]
        ])

    def gravity_vector(self, robot, q):
        m1, m2 = self.masses
        l1, l2 = robot.link_lengths
        g = -self.gravity[1]
        return np.array([
            (m1 + m2) * g * l1 * np.cos(q[0])
                + m2 * g * l2 * np.cos(q[0] + q[1]),
            m2 * g * l2 * np.cos(q[0] + q[1])
        ])

    def damping_vector(self, qd):
        return self.damping * qd


# ============================================================
# 4) المتحكم (PD + تعويض الجاذبية)
# ============================================================
class PDController:
    def __init__(self, kp, kd, q_desired, robot, phys=None):
        self.kp = np.array(kp, dtype=float)
        self.kd = np.array(kd, dtype=float)
        self.q_desired = np.array(q_desired, dtype=float)
        self.robot = robot
        self.phys = phys

    def compute(self, q, qd):
        e = self.q_desired - q
        ed = -qd
        tau = self.kp * e + self.kd * ed
        # تعويض الجاذبية (يجعل التتبع أدق بكثير)
        if self.phys is not None:
            tau = tau + self.phys.gravity_vector(self.robot, q)
        return tau


# ============================================================
# 5) الديناميكا
# ============================================================
def solve_eom(robot, phys, q, qd, tau):
    """M q̈ + C q̇ + G + D q̇ = τ  →  q̈ = M⁻¹(τ - Cq̇ - G - Dq̇)"""
    M = phys.mass_matrix(robot, q)
    C = phys.coriolis_matrix(robot, q, qd)
    G = phys.gravity_vector(robot, q)
    D = phys.damping_vector(qd)
    rhs = tau - C @ qd - G - D
    return np.linalg.solve(M, rhs)


# ============================================================
# 6) التكامل العددي (RK4)
# ============================================================
def integrate_rk4(dynamics_fn, q, qd, dt):
    n = len(q)

    def f(state):
        q_, qd_ = state[:n], state[n:]
        qdd = dynamics_fn(q_, qd_)
        return np.concatenate([qd_, qdd])

    state = np.concatenate([q, qd])
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    state_new = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return state_new[:n], state_new[n:]


# ============================================================
# 7) المستشعرات
# ============================================================
class SensorSuite:
    def __init__(self, robot, noise_std=1e-3):
        self.robot = robot
        self.noise_std = noise_std

    def read_encoders(self, q):
        return q + np.random.normal(0, self.noise_std, size=len(q))

    def read_end_effector(self, q):
        pos = self.robot.forward_kinematics(q)
        return pos + np.random.normal(0, self.noise_std, size=2)

    def read_velocity(self, qd):
        return qd + np.random.normal(0, self.noise_std, size=len(qd))


# ============================================================
# 8) تسجيل البيانات
# ============================================================
class DataLogger:
    def __init__(self, output_dir="results"):
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        self.data = {
            "time": [], "q": [], "qd": [], "tau": [],
            "ee_pos": [], "q_measured": []
        }

    def log(self, t, q, qd, tau, ee_pos, q_measured):
        self.data["time"].append(t)
        self.data["q"].append(q.copy())
        self.data["qd"].append(qd.copy())
        self.data["tau"].append(tau.copy())
        self.data["ee_pos"].append(ee_pos.copy())
        self.data["q_measured"].append(q_measured.copy())

    def save(self):
        path = os.path.join(self.output_dir, "simulation_data.npz")
        np.savez(path, **{k: np.array(v) for k, v in self.data.items()})
        print(f"💾 Saved: {path}")
        return path


# ============================================================
# 9) التحليل والتصوير
# ============================================================
def analyze_and_plot(npz_path, robot, target=None):
    data = np.load(npz_path)
    t = data["time"]
    q = data["q"]
    qd = data["qd"]
    tau = data["tau"]
    ee = data["ee_pos"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # (0,0) زوايا المفاصل
    axes[0, 0].plot(t, q[:, 0], label="q1")
    axes[0, 0].plot(t, q[:, 1], label="q2")
    axes[0, 0].set_xlabel("Time [s]"); axes[0, 0].set_ylabel("Angle [rad]")
    axes[0, 0].set_title("Joint Angles")
    axes[0, 0].legend(); axes[0, 0].grid()

    # (0,1) سرعات المفاصل
    axes[0, 1].plot(t, qd[:, 0], label="q̇1")
    axes[0, 1].plot(t, qd[:, 1], label="q̇2")
    axes[0, 1].set_xlabel("Time [s]"); axes[0, 1].set_ylabel("Angular vel [rad/s]")
    axes[0, 1].set_title("Joint Velocities")
    axes[0, 1].legend(); axes[0, 1].grid()

    # (0,2) العزوم
    axes[0, 2].plot(t, tau[:, 0], label="τ1")
    axes[0, 2].plot(t, tau[:, 1], label="τ2")
    axes[0, 2].set_xlabel("Time [s]"); axes[0, 2].set_ylabel("Torque [N·m]")
    axes[0, 2].set_title("Control Torques")
    axes[0, 2].legend(); axes[0, 2].grid()

    # (1,0) مسار نهاية الذراع
    axes[1, 0].plot(ee[:, 0], ee[:, 1], 'b-', label="EE path")
    axes[1, 0].scatter(ee[0, 0], ee[0, 1], c='g', s=80, label="start")
    axes[1, 0].scatter(ee[-1, 0], ee[-1, 1], c='r', s=80, label="end")
    if target is not None:
        axes[1, 0].scatter(target[0], target[1], c='k', marker='*',
                           s=200, label="target")
    axes[1, 0].set_xlabel("x [m]"); axes[1, 0].set_ylabel("y [m]")
    axes[1, 0].set_title("End-Effector Trajectory")
    axes[1, 0].legend(); axes[1, 0].grid(); axes[1, 0].axis("equal")

    # (1,1) خطأ التتبع
    if target is not None:
        err = np.linalg.norm(ee[:, :2] - target[:2], axis=1)
        axes[1, 1].plot(t, err, 'r-')
        axes[1, 1].set_xlabel("Time [s]"); axes[1, 1].set_ylabel("Error [m]")
        axes[1, 1].set_title("Tracking Error")
        axes[1, 1].set_yscale("log"); axes[1, 1].grid()

    # (1,2) سرعة نهاية الذراع
    dt = np.diff(t)
    vel = np.linalg.norm(np.diff(ee, axis=0) / dt[:, None], axis=1)
    axes[1, 2].plot(t[:-1], vel)
    axes[1, 2].set_xlabel("Time [s]"); axes[1, 2].set_ylabel("Speed [m/s]")
    axes[1, 2].set_title("EE Speed"); axes[1, 2].grid()

    plt.tight_layout()
    out = "results/analysis.png"
    plt.savefig(out, dpi=150)
    print(f"🖼️  Plot: {out}")
    plt.show()

    # ملخص
    print("\n📊 Summary")
    print("-" * 40)
    print(f"Final EE position : {ee[-1]}")
    if target is not None:
        print(f"Target position   : {target[:2]}")
        print(f"Final error       : {err[-1]:.6f} m")
    print(f"Max EE speed      : {vel.max():.3f} m/s")
    print(f"Max |torque|      : {np.max(np.abs(tau)):.3f} N·m")


# ============================================================
# 10) المحاكاة الرئيسية
# ============================================================
def main():
    # --- 1) الإعداد ---
    cfg = ExperimentConfig()
    np.random.seed(cfg.seed)
    print(f"⚙️  Simulation: {cfg.duration}s, dt={cfg.dt}s, "
          f"steps={int(cfg.duration/cfg.dt)}")

    # --- 2) تحميل النموذج ---
    robot = RobotModel()

    # --- 3) المعاملات الفيزيائية ---
    phys = PhysicalParameters(robot, gravity_value=cfg.gravity)

    # --- 4) المستشعرات والمتحكم ---
    sensors = SensorSuite(robot)
    q_desired = np.array([np.pi / 4, np.pi / 3])   # الهدف الزاوي
    controller = PDController(
        kp=[60, 40], kd=[8, 5],
        q_desired=q_desired, robot=robot, phys=phys
    )

    # الحالة الأولية
    q = np.array(cfg.initial_state[:robot.num_joints], dtype=float)
    qd = np.zeros(robot.num_joints)

    logger = DataLogger(cfg.output_dir)

    # --- حلقة المحاكاة ---
    n_steps = int(cfg.duration / cfg.dt)
    print("▶️  Running simulation...")
    for step in range(n_steps):
        t = step * cfg.dt

        # (a) حساب التحكم
        tau = controller.compute(q, qd)

        # (b) ديناميكا (تُستدعى 4 مرات داخل RK4)
        def dynamics(q_, qd_):
            return solve_eom(robot, phys, q_, qd_, tau)

        # (c) تحديث الحالة
        q, qd = integrate_rk4(dynamics, q, qd, cfg.dt)

        # (d) المستشعرات
        q_meas = sensors.read_encoders(q)
        ee_pos = sensors.read_end_effector(q)

        # (e) التسجيل
        logger.log(t, q, qd, tau, ee_pos, q_meas)

    # --- 8) الحفظ ---
    path = logger.save()

    # --- 9) التحليل ---
    target_ee = robot.forward_kinematics(q_desired)
    analyze_and_plot(path, robot, target=target_ee)


if __name__ == "__main__":
    main()