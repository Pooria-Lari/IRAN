import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def animate_epicycles(c: np.ndarray, M: int, frames: int = 900) -> None:
    """
    Creates an animation of Fourier epicycles and the traced curve.
    """
    N = len(c)
    modes = list(range(-M, M + 1))
    modes.sort(key=lambda n: np.abs(c[n % N]), reverse=True)

    # Create the figure and axes
    fig, ax = plt.subplots(figsize=(7, 7))

    # Set a solid blue background (without gradient)
    fig.patch.set_facecolor('black')  # Background color of the figure
    ax.set_facecolor('#1a237e')  # Solid dark blue background for the axes

    # Customize axes (grid, ticks, etc.)
    ax.spines['top'].set_color('white')  # Top spine (border) color
    ax.spines['right'].set_color('white')  # Right spine color
    ax.spines['left'].set_color('white')  # Left spine color
    ax.spines['bottom'].set_color('white')  # Bottom spine color
    ax.tick_params(axis='x', colors='white')  # x-axis tick color
    ax.tick_params(axis='y', colors='white')  # y-axis tick color

    # Set the title and labels colors
    ax.set_title(f"Fourier Epicycles (Iran) | M={M}", fontsize=16, color='white')  # Title color
    ax.set_xlabel('X', color='white')  # x-axis label color
    ax.set_ylabel('Y', color='white')  # y-axis label color

    # Set the aspect ratio and limits
    ax.set_aspect("equal", "box")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)

    # Define colors for circles, rays, and trace
    circle_color = 'white'  # Color of the epicycle circles
    ray_color = 'white'  # Color of the rays
    trace_color = 'white'  # Trace color

    circles = []
    rays = []
    for _ in modes:
        circ, = ax.plot([], [], linewidth=1, color=circle_color)  # Set circle color
        ray, = ax.plot([], [], linewidth=2, color=ray_color)  # Set ray color
        circles.append(circ)
        rays.append(ray)

    trace, = ax.plot([], [], linewidth=2, color=trace_color)  # Set trace color
    tx, ty = [], []

    def chain(t):
        p = 0.0 + 0.0j
        pts = [p]
        for n in modes:
            p = p + c[n % N] * np.exp(1j * n * t)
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

            th = np.linspace(0.0, 2.0 * np.pi, 60)
            circles[i].set_data(p0.real + r * np.cos(th), p0.imag + r * np.sin(th))
            rays[i].set_data([p0.real, p1.real], [p0.imag, p1.imag])

        end = pts[-1]
        tx.append(end.real)
        ty.append(end.imag)
        trace.set_data(tx, ty)
        return circles + rays + [trace]

    ani = animation.FuncAnimation(fig, update, frames=frames, init_func=init, blit=True, interval=20)
    plt.show()
