# Planar-arm-robot

Nonlinear Model Predictive Control (MPC) of a 2-link planar arm. The
end-effector tracks a circular path inside the workspace.

![MPC tracking a circle](docs/demo.gif)

## Task
- Two links in a vertical x-y plane, gravity along -y
- Circular end-effector reference inside the workspace
- MPC controller in Python, with simulation and animation
- Closed-loop simulation in ROS 2 Jazzy, visualised in RViz

## Model

```math
M(q)\,\ddot q + C(q,\dot q) + G(q) = \tau
```

| Parameter | Value |
|---|---|
| Link lengths L1, L2 | 0.4 m |
| Link widths H1, H2 | 0.05 m |
| Link masses m1, m2 | 2.5 kg |
| Gravity g | 9.81 m/s² |

Assumptions added to the task: uniform links, no friction, torque limit
±40 N m, joint angle limit ±3.14 rad, joint velocity limit ±2 rad/s.

## Controller

State $x = [q_1, q_2, \dot q_1, \dot q_2]$, input $u = [\tau_1, \tau_2]$.
At every step the controller solves

```math
\min_{x,u,s} \sum_{k=0}^{N-1} \left( e_k^T Q e_k + \Delta u_k^T R\,\Delta u_k + 10^4 \lVert s_k \rVert^2 \right) + 10\, e_N^T Q e_N
```

where $e_k = x_k - x_k^{ref}$ and $\Delta u_k = u_k - G(q_k^{ref})$, subject to

- $x_0$ equal to the measured state
- $x_{k+1} = f_{RK4}(x_k, u_k)$
- torque and joint angle limits
- $|\dot q| \le 2 + s_k$ with $s_k \ge 0$ (soft limit)

| Setting | Value |
|---|---|
| Horizon N, time step | 15, 20 ms (0.3 s look-ahead) |
| Q | diag(200, 200, 1, 1) |
| R | diag(0.001, 0.001) |
| Solver | CasADi `Opti` + IPOPT, multiple shooting, warm start |

Only the first torque of each solution is applied. If the solver fails, the
controller falls back to gravity compensation.

## Reference
Circle with centre (0.45, 0.10) m, radius 0.15 m, one revolution in 5 s. Its
distance from the base stays between 0.31 m and 0.61 m (reach: 0.8 m). Joint
references come from inverse kinematics.

## Results

![Tracking results](docs/tracking.png)

| Metric (10 s run, errors after the first second) | Value |
|---|---|
| RMS tracking error | 0.01 mm |
| Maximum tracking error | 0.14 mm |
| Peak torque | 40 N m (at the limit, at the start) |
| Solve time without ROS, median / 95th percentile (my laptop) | 8.9 / 9.5 ms |
| Solve time in the ROS 2 simulation (my laptop) | about 30 ms |
| Solver failures | 0 |

The arm starts 361 mm away from the reference and is within 1 mm of it after
about 0.9 s.

**Limitation:** the simulated arm and the controller use the same equations,
without noise, friction or model error. These errors show that the controller
is implemented correctly, not how it would perform on a real robot.

## ROS 2 simulation

![Simulation in RViz](docs/rviz.png)

| Node | Subscribes | Publishes | Rate |
|---|---|---|---|
| `plant` (simulated arm) | `/effort_commands` | `/joint_states` | up to 50 Hz |
| `controller` (MPC) | `/joint_states` | `/effort_commands` | one per state |
| `visualizer` | `/joint_states` | `/reference_path`, `/ee_path` | 20 Hz |

`robot_state_publisher` turns `/joint_states` and the URDF into the transforms
that RViz displays.

**Lockstep simulation:** the arm advances 20 ms only after the controller has
answered the current state. If solving takes longer than 20 ms, the motion is
slower than real time but the result is the same. A real robot would not wait,
so it would need a faster solver and delay compensation.

## Installation and usage

### With ROS 2 (simulation in RViz)

Requires Ubuntu 24.04 and
[ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation.html) (desktop
install). If you use conda, run `conda deactivate` until no environment is
active, because ROS 2 uses the system Python.

**1. Install the build tools** (once)

```bash
sudo apt install python3-colcon-common-extensions python3-rosdep python3-pip
sudo rosdep init      # skip if already initialised
rosdep update
```

**2. Clone into a workspace**

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Sunpreet29/Planar-arm-robot
```

**3. Install dependencies and build**

```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
pip3 install --user --break-system-packages casadi
colcon build
```

**4. Run**

```bash
source install/setup.bash     # in every new terminal
ros2 launch mpc_controller simulation.launch.py
```

Stop with `Ctrl+C`. To move the joints by hand instead:

```bash
ros2 launch planar_arm_robot_description display_robot.launch.py
```

### Without ROS (tests, plots, animation)

```bash
sudo apt install python3-venv     # once
git clone https://github.com/Sunpreet29/Planar-arm-robot
cd Planar-arm-robot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd mpc_controller
python -m pytest                    # tests
python -m mpc_controller.simulate   # metrics and plots
python -m mpc_controller.animate    # animation
```

## Structure

| Path | Content |
|---|---|
| `mpc_controller/mpc_controller/model.py` | dynamics, RK4, kinematics |
| `mpc_controller/mpc_controller/trajectory.py` | circular reference |
| `mpc_controller/mpc_controller/mpc.py` | MPC controller |
| `mpc_controller/mpc_controller/simulate.py` | closed-loop simulation, plots |
| `mpc_controller/mpc_controller/animate.py` | GIF animation |
| `mpc_controller/test/` | tests |
| `mpc_controller/mpc_controller/*_node.py` | ROS 2 nodes |
| `mpc_controller/launch/`, `rviz/` | launch file, RViz setup |
| `planar_arm_robot_description/` | URDF and manual joint viewer |