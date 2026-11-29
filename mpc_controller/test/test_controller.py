import casadi as ca
import numpy as np

from mpc_controller import model
from mpc_controller.mpc import TAU_MAX, MPCController


def num(v):
    return np.array(ca.DM(v))


def energy(x):
    q, dq = x[:2], x[2:]
    kinetic = 0.5 * dq @ num(model.calculate_mass_matrix(q)) @ dq
    potential = model.g * (
        model.m1*model.L1/2*np.sin(q[0])
        + model.m2*(model.L1*np.sin(q[0]) + model.L2/2*np.sin(q[0] + q[1])))
    return kinetic + potential


def test_mass_matrix_is_symmetric_positive_definite():
    for q in np.random.default_rng(0).uniform(-np.pi, np.pi, (50, 2)):
        M = num(model.calculate_mass_matrix(q))
        assert np.allclose(M, M.T)
        assert np.all(np.linalg.eigvalsh(M) > 0)


def test_energy_is_conserved_without_torque():
    x = np.array([0.3, 0.5, 0.0, 0.0])
    start = energy(x)
    for _ in range(1000):
        x = num(model.rk4_step(ca.DM(x), ca.DM([0, 0]), 0.001)).ravel()
    assert abs(energy(x) - start) < 1e-6


def test_gravity_torque_holds_the_arm_still():
    q = ca.DM([0.4, 0.8])
    ddq = model.dynamics(q, ca.DM([0, 0]), model.gravity_vector(q))
    assert np.allclose(num(ddq), 0)


def test_inverse_kinematics_matches_forward_kinematics():
    q = model.inverse_kinematics(0.5, 0.2)
    assert np.allclose(model.forward_kinematics(q), [0.5, 0.2])


def test_mpc_holds_a_pose_against_gravity():
    """Fails if the cost is never passed to the solver (torque would be 0)."""
    mpc = MPCController()
    state = np.array([0.0, 0.0, 0.0, 0.0])
    u = mpc.solve(state, np.tile(state, (mpc.N + 1, 1)).T)
    assert mpc.failures == 0
    assert np.all(np.abs(u) <= TAU_MAX + 1e-6)
    assert np.allclose(u, num(model.gravity_vector(state[:2])).ravel(), atol=0.1)


def test_dynamics_match_the_appendix_equations():
    """The appendix formulas, typed in again independently of model.py."""
    m1 = m2 = 2.5
    L1 = L2 = 0.4
    H1 = H2 = 0.05
    g = 9.81
    I1 = m1*(L1**2 + H1**2)/12
    I2 = m2*(L2**2 + H2**2)/12

    rng = np.random.default_rng(1)
    for _ in range(50):
        q1, q2, dq1, dq2 = rng.uniform(-3, 3, 4)
        M11 = I1 + I2 + m1*L1**2/4 + m2*L1**2 + m2*L2**2/4 + m2*L1*L2*np.cos(q2)
        M12 = I2 + m2*L2**2/4 + m2*L1*L2/2*np.cos(q2)
        M22 = I2 + m2*L2**2/4
        C1 = -(m2*L1*L2*dq2*np.sin(q2)*(2*dq1 + dq2))/2
        C2 = m2*L1*L2*np.sin(q2)*dq1**2/2
        G1 = (m2*(L2*np.cos(q1 + q2)/2 + L1*np.cos(q1))
              + m1*L1*np.cos(q1)/2)*g
        G2 = m2*g*L2/2*np.cos(q1 + q2)

        q, dq = ca.DM([q1, q2]), ca.DM([dq1, dq2])
        assert np.allclose(num(model.calculate_mass_matrix(q)),
                           [[M11, M12], [M12, M22]])
        assert np.allclose(num(model.coriolis_vector(q, dq)).ravel(), [C1, C2])
        assert np.allclose(num(model.gravity_vector(q)).ravel(), [G1, G2])
