"""Draw triangle meshes with the engine's GPU context, for scenes built on real 3D data (scans).

A Mesh renders into two textures: `A` holds the view-space normal and the distance to the camera,
`B` holds the object-space position and the texture coordinates. A Shader then lights them.
"""

import numpy as np

from .engine import DEFAULT_SIZE, gpu

f4 = np.float32


def cluster(v, f, cell):
    """Simplify a mesh by merging all vertices that share a cube of side `cell`."""
    q = np.floor((v - v.min(0)) / cell).astype(np.int64)
    keys = q[:, 0] + (q[:, 1] << 20) + (q[:, 2] << 40)
    _, index, count = np.unique(keys, return_inverse=True, return_counts=True)
    index = index.ravel()
    points = np.stack([np.bincount(index, v[:, a].astype(float)) / count for a in range(3)], 1).astype(f4)
    f = index[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return points, f.astype("i4")


def normals(v, f):
    """Smooth vertex normals."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    total = np.stack([sum(np.bincount(f[:, k], n[:, a], len(v)) for k in range(3)) for a in range(3)], 1)
    return (total / (np.linalg.norm(total, axis=1, keepdims=True) + 1e-12)).astype(f4)


def look(eye, at, up=(0, 1, 0), fov=40, asp=1.6, near=0.05, far=50):
    """View and projection matrices of a camera at `eye` looking at `at`."""
    eye, at = np.array(eye, float), np.array(at, float)
    z = eye - at
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    view = np.eye(4)
    view[:3, :3] = [x, y, z]
    view[:3, 3] = -view[:3, :3] @ eye
    f = 1 / np.tan(np.radians(fov) / 2)
    projection = np.array(
        [
            [f / asp, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
            [0, 0, -1, 0],
        ]
    )
    return view, projection


def gl(matrix):
    """A matrix as the bytes OpenGL expects."""
    return matrix.T.astype(f4).tobytes()


class T2:
    """An existing GPU texture that can be handed to a Shader."""

    def __init__(self, t):
        self.t, self.mip = t, False


_VERTEX = """#version 330
in vec3 p;in vec3 n;in vec2 t;uniform mat4 V,P;out vec3 N,Q,O;out vec2 U;
void main(){vec4 q=V*vec4(p,1);Q=q.xyz;O=p;N=n;U=t;gl_Position=P*q;}"""
_FRAGMENT = """#version 330
in vec3 N,Q,O;in vec2 U;layout(location=0) out vec4 a;layout(location=1) out vec4 b;
void main(){a=vec4(normalize(N),length(Q));b=vec4(O,U.x+floor(U.y*4096.)*2.);}"""


class Mesh:
    """v: vertices, n: normals, f: triangles, uv: optional texture coordinates."""

    def __init__(self, v, n, f, uv=None, size=DEFAULT_SIZE, aa=True):
        import moderngl

        ctx = gpu()
        self.size = tuple(size)
        uv = np.zeros((len(v), 2), f4) if uv is None else uv
        self.p = ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
        vertices = ctx.buffer(np.hstack([v, n, uv]).astype(f4).tobytes())
        faces = ctx.buffer(np.asarray(f).astype("i4").tobytes())
        self.va = ctx.vertex_array(self.p, [(vertices, "3f 3f 2f", "p", "n", "t")], faces)
        self.a, self.b = (ctx.texture(self.size, 4, dtype="f4") for _ in range(2))
        self.fb = ctx.framebuffer([self.a, self.b], ctx.depth_renderbuffer(self.size))
        for texture in (self.a, self.b):
            texture.repeat_x = texture.repeat_y = False
            texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.A, self.B = T2(self.a), T2(self.b)

    def draw(self, V, P):
        import moderngl

        ctx = gpu()
        self.fb.use()
        self.fb.clear(0, 0, 0, 0)
        ctx.enable(moderngl.DEPTH_TEST)
        self.p["V"].write(gl(V))
        self.p["P"].write(gl(P))
        self.va.render()
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.finish()
