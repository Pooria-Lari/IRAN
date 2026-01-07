import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def animate_epicycles(c: np.ndarray, M: int, frames: int = 900) -> None:
    N = len(c)
    modes = list(range(-M, M + 1))
    modes.sort(key=lambda n: np.abs(c[n % N]), reverse=True)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal", "box")
    ax.set_title("Fourier Epicycles (Iran) | M=%d" % M)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)

    circles = []
    rays = []
    for _ in modes:
        circ, = ax.plot([], [], linewidth=1)
        ray, = ax.plot([], [], linewidth=2)
        circles.append(circ)
        rays.append(ray)

    trace, = ax.plot([], [], linewidth=2)
    tx, ty = [], []

    mode_exps = np.exp(1j * np.outer(range(-M, M + 1), np.linspace(0.0, 2.0 * np.pi, frames)))

    def chain(t):
        p = 0.0 + 0.0j
        pts = [p]
        for n in modes:
            p = p + c[n % N] * mode_exps[n + M, :]
            pts.append(p)
        return pts

    def init():
        for circ, ray in zip(circles, rays):
            circ.set_data([], [])
            ray.set_data([], [])
        trace.set_data([], [])
        return circles + rays + [trace]

    def update(frame):
        t = 2.0 * np.pi * frame / frames
        pts = chain(t)

        for i in range(len(modes)):
            p0 = pts[i]
            p1 = pts[i + 1]
            r = np.abs(p1 - p0)

            th = np.linspace(0.0, 2.0*np.pi, 60)
            circles[i].set_data(p0.real + r*np.cos(th), p0.imag + r*np.sin(th))
            rays[i].set_data([p0.real, p1.real], [p0.imag, p1.imag])

        end = pts[-1]
        tx.append(end.real)
        ty.append(end.imag)
        trace.set_data(tx, ty)
        return circles + rays + [trace]

    ani = animation.FuncAnimation(fig, update, frames=frames, init_func=init, blit=True, interval=10)
    plt.show()
