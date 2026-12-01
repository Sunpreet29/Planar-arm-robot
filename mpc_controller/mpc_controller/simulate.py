"""Closed-loop simulation of the MPC.  Run:  python -m mpc_controller.simulate"""
import argparse
import time
from pathlib import Path

import casadi as ca
import matplotlib
import numpy as np

from .model import forward_kinematics, rk4_step
from .mpc import MPCController
from .trajectory import ee_reference, state_reference

START = np.array([np.pi/6, np.pi/18, 0.0, 0.0])    # 30 deg, 10 deg, at rest


def simulate(duration=10.0, substeps=10):
    mpc = MPCController()
    dt, N = mpc.dt, mpc.N
    steps = int(round(duration/dt))
    t = np.arange(steps + 1)*dt

    # the "real" arm is integrated 10x finer than the MPC prediction
    x_sym, u_sym = ca.SX.sym("x", 4), ca.SX.sym("u", 2)
    plant = ca.Function("plant", [x_sym, u_sym],
                        [rk4_step(x_sym, u_sym, dt/substeps)])

    x = np.zeros((4, steps + 1))
    u = np.zeros((2, steps))
    solve_ms = np.zeros(steps)
    x[:, 0] = START

    for i in range(steps):
        ref = state_reference(t[i] + np.arange(N + 1)*dt)
        tic = time.perf_counter()
        u[:, i] = mpc.solve(x[:, i], ref)
        solve_ms[i] = 1000*(time.perf_counter() - tic)

        xi = x[:, i]
        for _ in range(substeps):
            xi = plant(xi, u[:, i])
        x[:, i+1] = np.array(xi).ravel()

    ee = forward_kinematics(x[:2])
    error = np.linalg.norm(ee - ee_reference(t), axis=0)
    return {"t": t, "x": x, "u": u, "ee": ee, "error": error,
            "solve_ms": solve_ms, "failures": mpc.failures}


def report(res, settle=1.0):
    after = res["t"] >= settle
    print(f"RMS tracking error after {settle:.0f} s : "
          f"{1000*np.sqrt(np.mean(res['error'][after]**2)):.2f} mm")
    print(f"Max tracking error after {settle:.0f} s : "
          f"{1000*res['error'][after].max():.2f} mm")
    print(f"Peak torque                    : {np.abs(res['u']).max():.1f} N m")
    print(f"Solve time median / 95th pct   : "
          f"{np.median(res['solve_ms']):.1f} / "
          f"{np.percentile(res['solve_ms'], 95):.1f} ms")
    print(f"Solver failures                : {res['failures']}")


def plot(res, path):
    import matplotlib.pyplot as plt
    t = res["t"]
    ref = ee_reference(t)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    ax[0, 0].plot(ref[0], ref[1], "r--", label="reference")
    ax[0, 0].plot(res["ee"][0], res["ee"][1], label="actual")
    ax[0, 0].set(title="End-effector path", xlabel="x (m)", ylabel="y (m)")
    ax[0, 0].axis("equal")
    ax[0, 0].legend()

    ax[0, 1].semilogy(t, 1000*res["error"])
    ax[0, 1].set(title="Tracking error", xlabel="time (s)", ylabel="mm")

    ax[1, 0].plot(t[:-1], res["u"].T)
    ax[1, 0].set(title="Joint torques", xlabel="time (s)", ylabel="N m")
    ax[1, 0].legend(["tau1", "tau2"])

    ax[1, 1].plot(t, res["x"][2:].T)
    ax[1, 1].set(title="Joint velocities", xlabel="time (s)", ylabel="rad/s")
    ax[1, 1].legend(["dq1", "dq2"])

    for a in ax.flat:
        a.grid(True)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"Plot saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--out", default="results/tracking.png")
    args = parser.parse_args()

    matplotlib.use("Agg")       # save to file, works without a display
    result = simulate(args.duration)
    report(result)
    plot(result, args.out)
