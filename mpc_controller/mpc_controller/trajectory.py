"""Circular end-effector reference, converted to joint space."""
import numpy as np

from .model import inverse_kinematics

CENTER = (0.45, 0.10)   # circle centre (m), chosen so the circle never wraps q1
RADIUS = 0.15           # circle radius (m)
PERIOD = 5.0            # time per revolution (s)


def ee_reference(t):
    """Desired end-effector position at times t. Shape (2, len(t))."""
    phase = 2*np.pi*np.asarray(t)/PERIOD
    return np.array([CENTER[0] + RADIUS*np.cos(phase),
                     CENTER[1] + RADIUS*np.sin(phase)])


def state_reference(t, eps=1e-4):
    """Desired [q1, q2, dq1, dq2] at times t. Shape (4, len(t))."""
    t = np.asarray(t)
    q = inverse_kinematics(*ee_reference(t))
    # central difference gives the reference joint velocities
    dq = (inverse_kinematics(*ee_reference(t + eps))
          - inverse_kinematics(*ee_reference(t - eps))) / (2*eps)
    return np.vstack([q, dq])
