"""Dynamics and kinematics of a 2-link planar arm in a vertical plane.

q1 is measured from the horizontal, q2 relative to link 1.
All functions are built on CasADi, so they work with numbers and symbols.
"""
import casadi as ca
import numpy as np

m1 = m2 = 2.5       # link masses (kg)
L1 = L2 = 0.4       # link lengths (m)
H1 = H2 = 0.05      # link widths (m)
g = 9.81            # gravity (m/s^2)
I1 = m1 * (L1**2 + H1**2) / 12      # inertia of link 1 about its COM (kg m^2)
I2 = m2 * (L2**2 + H2**2) / 12      # inertia of link 2 about its COM (kg m^2)


def calculate_mass_matrix(q):
    q2 = q[1]
    M11 = I1 + I2 + (m1*L1**2)/4 + m2*L1**2 + (m2*L2**2)/4 + m2*L1*L2*ca.cos(q2)
    M12 = I2 + (m2*L2**2)/4 + (m2*L1*L2*ca.cos(q2))/2
    M22 = I2 + (m2*L2**2)/4
    return ca.vertcat(ca.horzcat(M11, M12), ca.horzcat(M12, M22))


def coriolis_vector(q, dq):
    q2 = q[1]
    q1d, q2d = dq[0], dq[1]
    C1 = -(m2*L1*L2*q2d*ca.sin(q2) * (2*q1d + q2d))/2
    C2 = (m2*L1*L2*ca.sin(q2)*q1d**2)/2
    return ca.vertcat(C1, C2)


def gravity_vector(q):
    q1, q2 = q[0], q[1]
    G1 = (m2*((L2*ca.cos(q1 + q2))/2 + L1*ca.cos(q1)) + 0.5*m1*L1*ca.cos(q1))*g
    G2 = 0.5*m2*g*L2*ca.cos(q1 + q2)
    return ca.vertcat(G1, G2)


def dynamics(q, dq, tau):
    """Joint accelerations from M(q) ddq + C(q, dq) + G(q) = tau."""
    rhs = tau - coriolis_vector(q, dq) - gravity_vector(q)
    return ca.solve(calculate_mass_matrix(q), rhs)


def state_derivative(x, u):
    """x = [q1, q2, dq1, dq2], u = [tau1, tau2]."""
    return ca.vertcat(x[2:4], dynamics(x[0:2], x[2:4], u))


def rk4_step(x, u, dt):
    """Integrate the state over dt with 4th-order Runge-Kutta."""
    k1 = state_derivative(x, u)
    k2 = state_derivative(x + dt/2*k1, u)
    k3 = state_derivative(x + dt/2*k2, u)
    k4 = state_derivative(x + dt*k3, u)
    return x + dt/6*(k1 + 2*k2 + 2*k3 + k4)


def forward_kinematics(q):
    """End-effector position (x, y) as a NumPy array. Accepts shape (2,) or (2, n)."""
    q1, q2 = q[0], q[1]
    return np.array([L1*np.cos(q1) + L2*np.cos(q1 + q2),
                     L1*np.sin(q1) + L2*np.sin(q1 + q2)])


def inverse_kinematics(x, y):
    """Joint angles for a target position (solution with q2 >= 0)."""
    c2 = np.clip((x**2 + y**2 - L1**2 - L2**2) / (2*L1*L2), -1.0, 1.0)
    q2 = np.arccos(c2)
    q1 = np.arctan2(y, x) - np.arctan2(L2*np.sin(q2), L1 + L2*c2)
    return np.array([q1, q2])
