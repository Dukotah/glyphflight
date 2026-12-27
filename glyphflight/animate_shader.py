"""The moving picture: ground and subject on separate layers, weather in front, one slow camera.

Everything that moves is written as sin(whole number * loop) or slides through a whole number of
repeats, so that frame N equals frame 0. `source(cycles, layers)` fills in those whole numbers.
"""

from .flow import GLSL

HEAD = (
    GLSL
    + """
uniform sampler2D subj,m1,m2,m3,m4,m5;uniform sampler3D n3;
uniform float t,A,SA;uniform vec4 cam;uniform vec2 par;uniform vec3 air,hot;uniform float dist,frontal;
// m1 subject alpha, sway, tip, depth | m2 mist, water, glow, lightning | m3 rain, snow, embers, pulse | m4 flow, highlights, edge, void
float N(vec3 p){return textureLod(n3,p/64.,0.).r;}
float F(vec3 p){return N(p)*.5+N(p*2.03+7.)*.27+N(p*4.1+3.)*.15+N(p*8.3)*.08;}
// noise that drifts for ever: two copies slide and cross-fade, c whole repeats per loop
float FL(vec3 p,vec3 v,float c){float a=fract(t*c),b=fract(a+.5);return mix(F(p-v*b+31.),F(p-v*a),1.-abs(2.*a-1.));}
"""
)

MAIN = """
void main(){
 vec2 p=gl_FragCoord.xy/RES;p.y=1.-p.y;float a=TAU*t;
 vec2 u=cam.xy+(p-.5)*cam.zw;vec2 X=vec2(u.x*A,u.y);                 // X: picture coordinates in picture heights
 vec4 g0=textureLod(m1,u,3.);
 // ---- ground: flows along its own strokes, slides behind the subject
 vec2 g=u+par*vec2(1./A,1.)*(.25-g0.a*.9);
 vec4 w2=texture(m2,g);
#ifdef WATER
 float wd=.35+1.3*p.y;g+=w2.g*WATER*vec2(.0016*sin(X.y*70./wd+a*C(5.))+.0010*sin(X.y*131./wd-a*C(3.4)),.0022*sin(X.x*17.+X.y*40.+a*C(6.)))*vec2(1./A,1.);
#endif
 vec4 w4=texture(m4,g);
 vec3 c=flowing(g,.3*vn(g*vec2(A,1.)*8.),dist);
 // ---- subject: leans, breathes, and its thin parts stir
 vec2 s=u-par*vec2(1./A,1.)*.35;vec2 d=vec2(0);
#ifdef BREATHE
 vec4 k=textureLod(m1,s,4.);
 d=BREATHE*k.g*vec2(.0070*sin(a*C(17.))+.0030*sin(a*C(9.)+X.y*3.),.0038*sin(a*C(7.5)+X.x*1.3));
 d+=BREATHE*k.b*vec2(.0055*sin(a*C(6.3)+X.y*17.+X.x*7.),.0050*sin(a*C(5.1)+X.x*19.));
#endif
 vec2 sv=s-d*vec2(1./A,1.);
 vec4 S=texture(subj,sv);float al=smoothstep(.18,.72,texture(m1,sv).r);
 vec4 w4s=texture(m4,sv);
 vec3 cs=S.rgb;
 float hl=mix(w4.g*(1.-al),w4s.g,al);
 // slow light: bands of brightness wander over everything, highlights answer
 float wave=FL(vec3(X*2.2,3.),vec3(2.2,-.8,0),C(21.));
 cs*=.80+.42*wave;c*=.55+.95*wave;
#ifdef PULSE
 vec4 w3s=texture(m3,sv);float beat=smoothstep(.46,.70,FL(vec3(X*5.,8.),vec3(-3.,2.5,0),C(11.)));
 cs*=1.+PULSE*w3s.a*(.30*beat+.55*beat*w4s.g);c*=1.+PULSE*texture(m3,g).a*.5*beat*w4.g;
#endif
#ifdef GLOW
 float gm=max(w2.b*(1.-al),texture(m2,sv).b*al);float fl=FL(vec3(X*vec2(16.,11.),1.),vec3(0,-9.,0),C(2.1));
 c*=1.+GLOW*w2.b*(fl-.42)*2.0;cs*=1.+GLOW*texture(m2,sv).b*(fl-.42)*2.0;float spill=textureLod(m2,u,5.5).b;
 vec3 gl=hot*GLOW*(gm*pow(fl,2.)*.35+spill*.10*(.8+.2*sin(a*C(3.1)+X.x*9.)));c+=gl;cs+=gl*.6;
#endif
#ifdef MIST
 float cl=FL(vec3(X*vec2(3.2,5.4),5.),vec3(2.6,-.5,0),C(15.));float cl2=FL(vec3(X*vec2(6.5,9.),2.),vec3(-3.5,-.7,0),C(12.));
 float mi=MIST*w2.r*smoothstep(.40,.74,cl*.65+cl2*.35);c+=air*mi*.40*(.35+cl2);c*=1.-.25*mi;
#endif
#ifdef STARS
 {float dk=smoothstep(.16,.03,max(c.r,max(c.g,c.b)))*texture(m5,u).r;for(int k=0;k<2;k++){float fk=float(k);vec2 z=X*(26.+22.*fk)+fk*7.;vec2 id=floor(z);float hh=h1(vec3(id,fk+31.));
  if(hh>.80){vec2 q=fract(z)-.5-(h2(id+fk*9.)-.5)*.6;float tw=.62+.38*sin(a*floor(C(9.)*(.6+.8*h1(id))+1.)+hh*400.);c+=STARS*dk*mix(vec3(1.,.93,.8),air*1.6,step(.93,hh))*smoothstep(.10+.02*fk,.015,length(q))*tw*mix(1.,.6,fk);}}}
#endif
#ifdef LIGHTNING
 float fz=0.,bz=0.;float lm=textureLod(m2,u,2.).a;
 for(int i=0;i<LN;i++){float t0=(float(i)+.25+.5*h1(float(i)*3.+SEED))/float(LN);float q=fract(t-t0+1.)*LOOP;
  float e=smoothstep(0.,.22,q)*exp(-q*1.5)+.45*smoothstep(.75,1.,q)*exp(-(q-.75)*1.4)*step(.75,q);e*=smoothstep(6.,4.,q);fz+=e;
  float x0=u.x*A;float cx=A*(.12+.76*h1(float(i)+20.+SEED));float y=X.y/BOLT;
  float xx=cx+.10*(vn(vec2(y*4.,float(i)+SEED))-.5)*2.+.035*(vn(vec2(y*15.,float(i)+9.+SEED))-.5)*2.+.012*(vn(vec2(y*46.,float(i)+5.))-.5)*2.;
  float in_=smoothstep(1.05,.75,y);bz+=e*in_*(exp(-abs(x0-xx)*260.)*1.6+exp(-abs(x0-xx)*17.)*.22);fz+=0.;}
 float clo=FL(vec3(X*vec2(4.,6.),6.),vec3(4.,-1.5,0),C(12.));
 c+=LIGHTNING*lm*(air*1.5*fz*pow(clo,2.)*.8+mix(air,vec3(1),.6)*bz);c*=1.+LIGHTNING*fz*.5;cs*=1.+LIGHTNING*fz*.28;
#endif
 c*=w4.b;cs*=w4s.b;
 c=mix(c,cs,al*frontal);
#ifdef RAIN
 {float ra=textureLod(m3,u,2.).r*(1.-.5*al);for(int k=0;k<2;k++){float fk=float(k);vec2 z=vec2(p.x*SA+p.y*.20,p.y)*vec2(90.+40.*fk,4.5+2.*fk);float co=floor(z.x);
  float sp=floor(LOOP*(.95+h1(vec2(co,fk))*.6));float yy=z.y-t*sp;float hh=h1(vec3(co,mod(floor(yy),sp),fk));
  c+=RAIN*ra*mix(air,vec3(.7,.85,1.),.4)*step(.90,hh)*smoothstep(.5,.1,abs(fract(z.x)-.5))*smoothstep(0.,.8,fract(yy))*.29;}}
#endif
#ifdef SNOW
 {float ra=textureLod(m3,u,2.).g*(1.-.45*al);for(int k=0;k<4;k++){float fk=float(k);float sc=13.+9.*fk;vec2 z=vec2(p.x*SA,p.y)*sc;z.x+=.45*sin(p.y*5.+a*C(14.)+fk*2.)+fk*3.3;float co=floor(z.x);
  float sp=max(1.,floor(LOOP*(.55+.25*h1(vec2(co,fk+4.)))));float yy=z.y-t*sp;vec3 id=vec3(co,mod(floor(yy),sp),fk);float hh=h1(id);
  if(hh>mix(.93,.70,clamp(SNOW,0.,1.))){vec2 q=vec2(fract(z.x),fract(yy))-.5-(h2(id.xy+fk*7.)-.5)*.62;c+=SNOW*ra*vec3(.85,.93,1.)*smoothstep(mix(.19,.22,fk/3.),.04,length(q))*mix(1.05,.45,fk/3.);}}}
#endif
#ifdef EMBERS
 {float ra=textureLod(m3,u,2.).b*(1.-.4*al);for(int k=0;k<3;k++){float fk=float(k);float sc=11.+8.*fk;vec2 q=vec2(p.x*SA,-p.y)*sc;q.x+=.6*sin(q.y*.6+a*C(23.)+fk*2.);float co=floor(q.x);
  float sp=max(1.,floor(LOOP*(.28+.35*h1(vec3(co,fk,1.)))));float yy=q.y-t*sp;vec3 id=vec3(co,mod(floor(yy),sp),fk+5.);float r=h1(id);
  if(r>.90){vec2 z=vec2(fract(q.x),fract(yy))-.5-(h2(id.xy+fk)-.5)*.6;c+=EMBERS*ra*hot*exp(-dot(z,z)*mix(110.,150.,fk/2.))*(.6+.4*sin(a*C(2.6)+r*90.))*smoothstep(.02,.7,p.y)*1.3;}}}
#endif
 vec2 o1=abs(u-.5);c*=smoothstep(.5,.497,max(o1.x,o1.y));
 o=vec4(c,1);}
"""


def source(loop, layers, bolt=0.6, seed=0.0, flashes=2):
    """GLSL for one scene. layers: {name: strength} for the optional parts; C(seconds) becomes whole cycles."""
    names = ("WATER", "BREATHE", "PULSE", "GLOW", "MIST", "STARS", "LIGHTNING", "RAIN", "SNOW", "EMBERS")
    lines = [f"#define {n} {float(layers[n.lower()]):.4f}" for n in names if layers.get(n.lower(), 0) > 0]
    lines += [f"#define LOOP {float(loop):.4f}", f"#define C(s) max(1.,floor({float(loop):.4f}/(s)+.5))"]
    lines += [f"#define BOLT {bolt:.3f}", f"#define SEED {float(seed):.1f}", f"#define LN {int(flashes)}"]
    return "\n".join(lines) + "\n" + HEAD + MAIN
