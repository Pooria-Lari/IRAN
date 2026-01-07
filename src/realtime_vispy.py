import numpy as np
from vispy import app


for bk in ("pyglet", "glfw"):
    try:
        app.use_app(bk)
        break
    except Exception:
        pass


from vispy import gloo
from vispy.util.transforms import ortho

VERT = """
uniform mat4 u_mvp;
attribute vec2 a_pos;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 0.0, 1.0);
}
"""

FRAG = """
uniform vec4 u_color;
void main() {
    gl_FragColor = u_color;
}
"""


class RealtimeFourierCanvas(app.Canvas):
    def __init__(
        self,
        c: np.ndarray,
        M: int,
        frames: int = 1200,
        top_k_visual: int = 160,
        bg_color=(0.102, 0.137, 0.494, 1.0),
        line_color=(1.0, 1.0, 1.0, 1.0),
        trace_max: int = 6000,
        size=(900, 900),
    ):
        app.Canvas.__init__(self, title="IRAN Fourier Realtime (GPU)", size=size, keys="interactive")

        self.c = c
        self.M = M
        self.frames = frames
        self.bg_color = bg_color
        self.line_color = line_color
        self.trace_max = trace_max

        N = len(c)
        all_modes = np.arange(-M, M + 1, dtype=int)
        all_coeffs = c[all_modes % N]

        idx_sorted = np.argsort(np.abs(all_coeffs))[::-1]
        k = min(top_k_visual, len(all_modes))
        self.vis_modes = all_modes[idx_sorted[:k]]
        self.vis_coeffs = c[self.vis_modes % N]

        self.all_modes = all_modes
        self.all_coeffs = all_coeffs

        self.t = (2.0 * np.pi) * (np.arange(frames, dtype=np.float64) / frames)
        self.frame = 0

        self.vis_exp = np.exp(1j * np.outer(self.t, self.vis_modes))
        self.all_exp = np.exp(1j * np.outer(self.t, self.all_modes))

        self.vis_vec = self.vis_coeffs[None, :] * self.vis_exp
        self.all_vec = self.all_coeffs[None, :] * self.all_exp

        self.vis_pts = np.cumsum(self.vis_vec, axis=1)
        self.vis_pts = np.hstack([np.zeros((frames, 1), dtype=np.complex128), self.vis_pts])

        self.end_pts = np.sum(self.all_vec, axis=1)

        self.prog = gloo.Program(VERT, FRAG)
        self.prog["u_color"] = self.line_color

        self.rays_buf = gloo.VertexBuffer(np.zeros((2, 2), dtype=np.float32))
        self.trace_buf = gloo.VertexBuffer(np.zeros((2, 2), dtype=np.float32))

        self._trace = np.zeros((self.trace_max, 2), dtype=np.float32)
        self._trace_len = 0

        self._update_view()
        gloo.set_clear_color(self.bg_color)

        self.timer = app.Timer("auto", connect=self.on_timer, start=True)
        self.show()

    def _update_view(self):
        w, h = self.size
        gloo.set_viewport(0, 0, w, h)
        left, right = -1.4, 1.4
        bottom, top = -1.4, 1.4
        mvp = ortho(left, right, bottom, top, -1, 1)
        self.prog["u_mvp"] = mvp.T

    def on_resize(self, event):
        self._update_view()
        self.update()

    def on_timer(self, event):
        self.frame = (self.frame + 1) % self.frames

        pts = self.vis_pts[self.frame]
        segs = np.empty(((len(pts) - 1) * 2, 2), dtype=np.float32)
        p0 = pts[:-1]
        p1 = pts[1:]
        segs[0::2, 0] = p0.real
        segs[0::2, 1] = p0.imag
        segs[1::2, 0] = p1.real
        segs[1::2, 1] = p1.imag
        self.rays_buf.set_data(segs)

        end = self.end_pts[self.frame]
        if self._trace_len < self.trace_max:
            self._trace[self._trace_len, 0] = end.real
            self._trace[self._trace_len, 1] = end.imag
            self._trace_len += 1
        else:
            self._trace[:-1] = self._trace[1:]
            self._trace[-1, 0] = end.real
            self._trace[-1, 1] = end.imag

        self.update()

    def on_draw(self, event):
        gloo.clear()

        gloo.set_state(blend=False, depth_test=False, line_width=2.0)
        self.prog["a_pos"] = self.rays_buf
        self.prog.draw("lines")

        if self._trace_len > 2:
            self.trace_buf.set_data(self._trace[:self._trace_len])
            gloo.set_state(blend=False, depth_test=False, line_width=3.0)
            self.prog["a_pos"] = self.trace_buf
            self.prog.draw("line_strip")


def run_vispy_realtime(c: np.ndarray, M: int, frames: int = 1200, top_k_visual: int = 160):
    _ = RealtimeFourierCanvas(c=c, M=M, frames=frames, top_k_visual=top_k_visual)
    app.run()
