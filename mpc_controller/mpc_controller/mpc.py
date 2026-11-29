"""Nonlinear MPC (multiple shooting) solved with CasADi Opti + IPOPT."""
import casadi as ca
import numpy as np

from .model import gravity_vector, rk4_step

TAU_MAX = 40.0      # joint torque limit (N m), same as the URDF
DQ_MAX = 2.0        # joint velocity limit (rad/s), same as the URDF
Q_MAX = 3.14        # joint angle limit (rad), same as the URDF


class MPCController:
    def __init__(self, horizon=15, dt=0.02):
        self.N, self.dt = horizon, dt
        Q = ca.diag([200.0, 200.0, 1.0, 1.0])   # state tracking weights
        R = ca.diag([1e-3, 1e-3])               # torque weights

        opti = ca.Opti()
        X = opti.variable(4, horizon + 1)       # predicted states
        U = opti.variable(2, horizon)           # planned torques
        S = opti.variable(2, horizon)           # slack: velocity limit violation
        x0 = opti.parameter(4)
        x_ref = opti.parameter(4, horizon + 1)

        # compile the integrator once, then reuse it for every step
        x, u = ca.SX.sym("x", 4), ca.SX.sym("u", 2)
        step = ca.Function("step", [x, u], [rk4_step(x, u, dt)])

        cost = 0
        opti.subject_to(X[:, 0] == x0)
        for k in range(horizon):
            e = X[:, k] - x_ref[:, k]
            # penalise torque relative to what gravity compensation already needs
            du = U[:, k] - gravity_vector(x_ref[:2, k])
            cost += e.T @ Q @ e + du.T @ R @ du + 1e4*ca.sumsqr(S[:, k])

            opti.subject_to(X[:, k+1] == step(X[:, k], U[:, k]))
            opti.subject_to(opti.bounded(-TAU_MAX, U[:, k], TAU_MAX))
            opti.subject_to(opti.bounded(-Q_MAX, X[:2, k+1], Q_MAX))
            opti.subject_to(X[2:, k+1] <= DQ_MAX + S[:, k])
            opti.subject_to(X[2:, k+1] >= -DQ_MAX - S[:, k])
            opti.subject_to(S[:, k] >= 0)

        e = X[:, horizon] - x_ref[:, horizon]
        cost += 10 * (e.T @ Q @ e)              # terminal cost
        opti.minimize(cost)

        opti.solver("ipopt", {"expand": True, "print_time": False},
                    {"print_level": 0, "sb": "yes", "max_iter": 100,
                     # start close to the previous solution
                     "warm_start_init_point": "yes", "mu_init": 1e-3,
                     "tol": 1e-6})

        self.opti, self.X, self.U, self.S = opti, X, U, S
        self.x0, self.x_ref = x0, x_ref
        self.failures = 0
        self._guess = None

    def solve(self, state, ref):
        """state: (4,), ref: (4, N+1). Returns the torque to apply now."""
        self.opti.set_value(self.x0, state)
        self.opti.set_value(self.x_ref, ref)

        # warm start from the previous plan, shifted by one step
        if self._guess is None:
            self.opti.set_initial(self.X, np.tile(state, (self.N + 1, 1)).T)
        else:
            for var, val in zip((self.X, self.U, self.S), self._guess):
                self.opti.set_initial(var, np.hstack([val[:, 1:], val[:, -1:]]))

        try:
            sol = self.opti.solve()
        except RuntimeError:
            # safe fallback: only hold the arm against gravity
            self.failures += 1
            self._guess = None
            return np.array(ca.DM(gravity_vector(ca.DM(state[:2])))).ravel()

        self._guess = [sol.value(v) for v in (self.X, self.U, self.S)]
        return self._guess[1][:, 0]
