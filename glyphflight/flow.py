"""Make a picture flow along its own strokes.

`field()` reads the direction of brush strokes and engraved lines out of a picture and combines it
with a rough `guide` that says where things should drift. `GLSL` moves the picture along that field
for ever: two copies slide half a cycle apart and cross-fade, so the motion loops exactly.
"""

import cv2
import numpy as np

f4 = np.float32


def field(img, guide, wrap=False, s1=1.2, s2=5, soft=3):
    """Velocity field, HxWx2 float32, in field pixels per unit of time.

    img: HxWx3 uint8 RGB. guide: HxWx2 rough velocity (x right, y down); its length sets the speed.
    wrap: the picture joins up left to right. s1, s2: stroke and neighbourhood scale in pixels.
    soft: final smoothing. Where strokes are clear the field follows them, elsewhere the guide.
    """
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(f4) / 255
    guide = np.asarray(guide, f4)
    pad = 64 if wrap else 0
    if pad:
        grey = np.hstack([grey[:, -pad:], grey, grey[:, :pad]])
        guide = np.concatenate([guide[:, -pad:], guide, guide[:, :pad]], 1)

    # Structure tensor: which way do the strokes run here, and how clearly?
    grey = cv2.GaussianBlur(grey, (0, 0), s1)
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    xx, xy, yy = (cv2.GaussianBlur(a, (0, 0), s2) for a in (gx * gx, gx * gy, gy * gy))
    angle = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    clarity = np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (xx + yy + 1e-6)

    stroke = np.dstack([np.cos(angle), np.sin(angle)]).astype(f4)
    speed = np.linalg.norm(guide, axis=2, keepdims=True)
    heading = guide / (speed + 1e-6)
    agree = (stroke * heading).sum(2, keepdims=True)
    trust = np.clip(clarity[..., None] * 1.6 - 0.15, 0, 1) * np.clip(np.abs(agree) * 3 - 0.5, 0, 1)
    velocity = stroke * np.sign(agree) * trust + heading * (1 - trust)
    velocity = cv2.GaussianBlur(velocity * speed, (0, 0), soft).astype(f4)
    return velocity[:, pad:-pad] if pad else velocity


# In a shader: flowing(uv, offset, distance) is the moving picture's colour.
# Uniforms: img, vel (textures), VS = (field width, field height), ph = phase, whole cycles per loop.
GLSL = """uniform sampler2D img,vel;uniform vec2 VS;uniform float ph;
vec2 trace(vec2 u,float d){for(int i=0;i<14;i++){vec2 v=texture(vel,u).rg/VS;v=texture(vel,u-v*d/28.).rg/VS;u-=v*d/14.;}return u;}
vec3 flowing(vec2 u,float off,float dist){float a=fract(ph+off),b=fract(a+.5);float w=1.-abs(2.*a-1.);w=smoothstep(.0,1.,w);
 vec3 A=texture(img,trace(u,(a-.5)*dist)).rgb,B=texture(img,trace(u,(b-.5)*dist)).rgb;return mix(B,A,w);}
"""
