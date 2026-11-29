"""Animate the closed-loop result.  Run:  python -m mpc_controller.animate"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .model import L1, L2
from .simulate import simulate
from .trajectory import ee_reference


def animate(res, path, skip=4):
    """Save a real-time GIF, drawing every `skip`-th simulation step."""
    import matplotlib.pyplot as plt
    t, q, ee = res["t"], res["x"][:2], res["ee"]
    elbow = np.array([L1*np.cos(q[0]), L1*np.sin(q[0])])
    ref = ee_reference(t)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(plt.Circle((0, 0), L1 + L2, fill=False, ls=":", color="grey",
                            label="workspace limit"))
    ax.plot(ref[0], ref[1], "r--", label="reference")
    trace, = ax.plot([], [], color="tab:blue", label="end-effector")
    arm, = ax.plot([], [], "o-", color="black", lw=5, ms=8)
    clock = ax.text(0.03, 0.95, "", transform=ax.transAxes)
    ax.set(xlim=(-0.9, 0.9), ylim=(-0.9, 0.9), xlabel="x (m)", ylabel="y (m)",
           title="MPC tracking a circular reference", aspect="equal")
    ax.grid(True)
    ax.legend(loc="lower left")

    def update(i):
        arm.set_data([0, elbow[0, i], ee[0, i]], [0, elbow[1, i], ee[1, i]])
        trace.set_data(ee[0, :i+1], ee[1, :i+1])
        clock.set_text(f"t = {t[i]:.2f} s")
        return arm, trace, clock

    interval = skip*(t[1] - t[0])       # seconds between frames
    anim = FuncAnimation(fig, update, frames=range(0, len(t), skip))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=1/interval), dpi=90)
    plt.close(fig)
    print(f"Animation saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--out", default="../docs/demo.gif")
    args = parser.parse_args()

    matplotlib.use("Agg")       # save to file, works without a display
    animate(simulate(args.duration), args.out)
