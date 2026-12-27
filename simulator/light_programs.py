"""The small programs that run on the graphics card (GLSL 3.3). world3d.py puts them together.

COMMON  what several of them need: light of the room, sun, mirrored surroundings, noise
SOLID   everything with a shape: room, things on the floor, car, flag
GROUND  what lies flat: the floor, the board with its lines, the driven way
the others make shadows, the lines of the board, and the finished picture"""

COMMON = r"""#version 330 core
const float PI = 3.14159265;
uniform vec3 eye, sun, sunLight;                      // the camera; the way to the sun; its light on a white surface that faces it
uniform samplerCube env;                              // the room as it is mirrored, blurred more and more from level to level
uniform float envLevels;
uniform vec3 roomLow, roomHigh;                       // the walls: so mirrored things stand at the right place
uniform sampler2D floorLight, sunPatch;               // light of room and sky on the floor; where the sun comes through the windows (both -600 to 600 cm)
uniform sampler2D carShade;                           // how much of the sky the car hides from the ground around it
uniform vec4 carAt;                                   // x, y, cos, sin of the car
uniform float carBig;                                 // how much larger than in reality it is drawn
uniform sampler2DShadow carMap; uniform sampler2D carDepth; uniform mat4 carSun;       // the car as the sun sees it
uniform vec4 board;                                   // the paper: x and y of its lower and of its upper corner
uniform vec3 paper;
uniform vec3 air, floorA, floorB;                      // the world: colour of the light in the room, the two colours of its floor (see worlds.py)
uniform sampler2D ink;                                // the lines on it: r = how much ink, small copies for far away

float hash(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
float cloud(vec2 p){ float s = 0., a = .5; for(int i=0;i<4;i++){ s += a*noise(p); p = mat2(1.6,1.2,-1.2,1.6)*p; a *= .5; } return s; }
float lum(vec3 c){ return dot(c, vec3(.2126,.7152,.0722)); }

vec3 skyOnGround(vec2 p){ return texture(floorLight, p/1200.+.5).rgb*air; }
float sunOnGround(vec2 p){ return texture(sunPatch, p/1200.+.5).r; }
float sunReaches(vec3 p){ return sunOnGround(p.xy - sun.xy*p.z/sun.z); }        // the same ray of the sun, followed down to the floor

vec2 inCar(vec2 p){ vec2 d = (p-carAt.xy)/carBig; return vec2(carAt.z*d.x+carAt.w*d.y, -carAt.w*d.x+carAt.z*d.y); }
float skyPastCar(vec2 p){                              // 1 = nothing hidden. The texture covers x -10 to 15, y -12.5 to 12.5 cm round the car
  vec2 q = inCar(p); vec2 t = vec2(q.x+10., q.y+12.5)/25.;
  if (t.x<=0.||t.y<=0.||t.x>=1.||t.y>=1.) return 1.;
  float edge = min(min(t.x,1.-t.x),min(t.y,1.-t.y));
  return mix(1., texture(carShade, t).r, smoothstep(0.,.12,edge)); }

const vec2 DISK[16] = vec2[](vec2(-.326,-.406),vec2(-.840,-.074),vec2(-.696,.457),vec2(-.203,.621),vec2(.962,-.195),vec2(.473,-.480),vec2(.519,.767),vec2(.185,-.893),
                             vec2(.507,.064),vec2(.896,.412),vec2(-.322,-.933),vec2(-.792,-.598),vec2(.05,.22),vec2(-.45,.12),vec2(.18,.95),vec2(.70,-.70));
float sunPastCar(vec3 p){                              // soft shadow: the further away the thing that throws it, the softer
  vec4 q = carSun*vec4(p,1.); vec3 s = q.xyz*.5+.5;
  if (s.x<=0.||s.y<=0.||s.x>=1.||s.y>=1.||s.z>=1.) return 1.;
  float a = 6.283*hash(gl_FragCoord.xy), c = cos(a), d = sin(a); mat2 R = mat2(c,-d,d,c);
  float near = 0., n = 0.;
  for (int i=0;i<16;i+=2){ float z = texture(carDepth, s.xy+R*DISK[i]*.016).r; if (z < s.z-.0006){ near += z; n += 1.; } }
  if (n < .5) return 1.;
  float wide = clamp((s.z-near/n)*.34, .0011, .02), lit = 0.;
  for (int i=0;i<16;i++) lit += texture(carMap, vec3(s.xy+R*DISK[i]*wide, s.z-.0007));
  return lit/16.; }

vec3 mirrored(vec3 p, vec3 r, float level){            // what the room shows in this direction, seen from p
  vec3 a = (roomHigh-p)/r, b = (roomLow-p)/r, f = max(a,b); float d = min(min(f.x,f.y),f.z);
  vec3 q = p+r*max(d,1.)-vec3(0,0,40.);
  return textureLod(env, mix(r, q/max(d,1.), .85), level).rgb; }

vec3 paperLight(vec2 p){                               // the board as it is lit at this place, with its lines, for what is mirrored in the car
  vec3 light = skyOnGround(p)*skyPastCar(p) + sunLight*sun.z*sunOnGround(p)*step(.5, skyPastCar(p));
  vec2 t = (p-board.xy)/(board.zw-board.xy); vec3 c = .5*(floorA+floorB);
  if (t.x>0.&&t.y>0.&&t.x<1.&&t.y<1.) c = mix(paper, vec3(.02), textureLod(ink, t, 2.).r);
  return c*light; }

vec3 around(vec3 p, vec3 r, float rough){              // mirrored surroundings: the ground below, the room above
  float level = rough*(envLevels-1.);
  vec3 up = mirrored(p, normalize(vec3(r.xy, max(r.z,.002))), level);
  if (r.z > .12*rough+.02) return up;
  float far = p.z/max(-r.z,.004); vec3 low = paperLight(p.xy+r.xy*min(far,60.));
  return mix(low, up, smoothstep(-.12*rough-.05, .12*rough+.02, r.z)); }

vec2 brdf(float rough, float nv){ vec4 r = rough*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04); float a = min(r.x*r.x, exp2(-9.28*nv))*r.x+r.y; return vec2(-1.04,1.04)*a+r.zw; }
float shine(vec3 n, vec3 v, vec3 l, float rough){      // highlight of the sun (GGX)
  vec3 h = normalize(v+l); float a = max(rough*rough,.0016), nh = max(dot(n,h),0.), d = nh*nh*(a*a-1.)+1., nl = max(dot(n,l),0.), nv = max(dot(n,v),.02);
  float k = a*.5; return min(a*a/(PI*d*d)*.25/((nl*(1.-k)+k)*(nv*(1.-k)+k)), 60.)*nl; }
vec3 fresnel(vec3 f0, float c){ return f0+(1.-f0)*pow(1.-clamp(c,0.,1.),5.); }
uniform sampler2DShadow roomMap; uniform mat4 roomSun;   // the room as the sun sees it; for the ground: the small things round the board
float sunPastThings(vec3 p){
  vec3 s = (roomSun*vec4(p,1.)).xyz*.5+.5; if (s.x<=0.||s.y<=0.||s.x>=1.||s.y>=1.||s.z>=1.) return 1.;
  float a = 6.283*hash(gl_FragCoord.xy+7.), c = cos(a), d = sin(a), lit = 0.; mat2 R = mat2(c,-d,d,c);
  for (int i=0;i<8;i++) lit += texture(roomMap, vec3(s.xy+R*DISK[i]*.0011, s.z-.0004)); return lit/8.; }
layout(location=0) out vec4 outColor;
void give(vec3 c, float a){ c = max(c, 0.); outColor = vec4(c/(1.+max(c.r,max(c.g,c.b))), a); }      // squeezed, so that a bright edge is smoothed well; post.py's first step undoes it
"""

SOLID_VERTEX = r"""#version 330 core
layout(location=0) in vec4 aPos; layout(location=1) in vec4 aNormal; layout(location=2) in vec4 aColor; layout(location=3) in vec4 aStuff; layout(location=4) in vec4 aLight;
uniform mat4 view, model; uniform float unit; uniform float flip;               // flip -1: the world upside down, for what the floor mirrors
out vec3 P, Q, N; out vec4 C, S, L;
void main(){ Q = aPos.xyz*unit; vec4 p = model*vec4(Q,1.); P = p.xyz; N = mat3(model)*aNormal.xyz; C = aColor; S = aStuff; L = vec4(aLight.xyz, aPos.w); L.w = aPos.w;
  gl_Position = view*vec4(p.xy, p.z*flip, 1.); }
"""

SOLID = r"""
in vec3 P, Q, N; in vec4 C, S, L;
uniform int kind;                                     // 0 the room, 1 the car, 2 things on the floor, 3 the flag
uniform float mirrors;                                // 0 = without anything mirrored (while the room itself is photographed for that)
uniform float brakes, lampsOn;
uniform sampler2D picture; uniform vec3 roomMean; uniform float fade;
uniform vec3 wallPaint, wallBand, wallLine, glowTint; uniform float wallHow;     // the paint of the walls, how much it covers; glowTint: for what is seen outside

float sunInRoom(vec3 p, vec3 n){
  vec3 s = (roomSun*vec4(p+n*1.2,1.)).xyz*.5+.5; if (s.x<=0.||s.y<=0.||s.x>=1.||s.y>=1.) return 0.;
  float lit = 0.; for (int i=0;i<16;i++) lit += texture(roomMap, vec3(s.xy+DISK[i]*.0011, s.z-.0006)); return lit/16.; }

void main(){
  vec3 n = normalize(N), v = normalize(eye-P); if (dot(n,v) < 0.) n = -n;
  float rough = S.x, metal = S.y; int pattern = int(S.z*255.+.5), id = int(S.w*255.+.5);
  if (pattern == 255) { give(L.rgb*(kind==1 ? (id==2 ? lampsOn : 1.) : 1.)*(kind==0 ? glowTint : vec3(1.)), 1.); return; }                         // it shines by itself
  vec3 c = C.rgb*C.rgb; float coat = C.a, dark = 1.;
  float far = length(eye-P);
  if (pattern >= 100) c = pow(texture(picture, vec2(L.w, S.w)).rgb, vec3(2.2));
  else if (pattern == 2) { vec2 q = vec2(dot(Q.xy,vec2(.9,.43)), Q.z+Q.x*.2); float g = cloud(vec2(q.x*.07,q.y*.9))+.5*cloud(vec2(q.x*.25,q.y*3.)); c *= .72+.42*g; rough += .1*g-.05; }
  else if (pattern == 3) { float w = noise(P.xy*3.+P.z*3.)*.5+noise((P.xz+P.yy)*2.2)*.5; c *= .8+.4*w; }
  else if (pattern == 4) { float w = cloud((P.xy+P.zz*vec2(.7,1.3))*.12); c *= .955+.09*w; n = normalize(n+.012*(vec3(noise(P.yz*2.),noise(P.xz*2.),noise(P.xy*2.))-.5)); }
  else if (pattern == 6) { float w = cloud(P.xz*.5+P.y*.3); c *= .86+.28*w; }
  else if (pattern == 7) { float w = noise(P.xz*.6+P.y*.4); c *= .7+.6*w; }
  else if (pattern == 8) { c *= .85+.3*noise(Q.xz*30.); }
  if (kind == 0 && wallHow > 0. && pattern < 100 && abs(n.z) < .3) {                 // painted walls with a broad and a thin stripe that lean like the plates of the menus
    vec2 e = min(abs(P.xy-roomLow.xy), abs(P.xy-roomHigh.xy));
    if ((min(e.x,e.y) < 14. || pattern == 4 && min(e.x,e.y) < 45.) && P.z > 9.) { float along = e.x < e.y ? P.y : P.x, h = P.z, fine = max(fwidth(h),.05); vec3 w = wallPaint*(.96+.08*cloud(vec2(along,h)*.05));
      float lean = fract((along+h*.45)/190.);
      float broad = smoothstep(96.-fine,96.+fine,h)*(1.-smoothstep(128.-fine,128.+fine,h)), thin = smoothstep(134.-fine,134.+fine,h)*(1.-smoothstep(140.-fine,140.+fine,h));
      w = mix(w, wallBand, broad*step(.10,lean)); w = mix(w, wallLine, thin); w = mix(w, wallLine, broad*step(lean,.10)*step(.035,lean)); c = mix(c, w, wallHow); } }
  float nv = max(dot(n,v),.001), sunny, open = 1.; vec3 light, r = reflect(-v,n), out_;
  if (kind == 1) {                                                                 // the car: L.r = how open the place is to the sky, worked out before
    open = L.r; sunny = sunReaches(P)*sunPastCar(P+n*.02);
    vec2 g = P.xy; vec3 sky = skyOnGround(g), room_ = textureLod(env, vec3(n.xy, max(n.z,.0)+.05), envLevels-1.5).rgb;
    vec3 above = mix(sky, room_*lum(sky)/max(lum(roomMean*air),.001), .55);
    vec3 below = paper*(sky*.55+sunLight*sun.z*sunOnGround(g)*.45);
    light = mix(below, above, .5+.5*n.z)*open;
    if (id == 1) { c = mix(c, vec3(.9,.03,.02), .3*brakes); }
  } else if (kind == 0) { light = L.rgb*air; sunny = sunInRoom(P,n); open = clamp(lum(L.rgb)/max(lum(roomMean),.001)*1.3, 0., 1.); }
  else { light = L.rgb*skyOnGround(P.xy)/max(roomMean,.001); sunny = sunReaches(P); if (kind == 3) sunny *= .85; }
  vec3 nx = dFdx(N), ny = dFdy(N); float sharp = min(.35*(dot(nx,nx)+dot(ny,ny)), .22); rough = sqrt(rough*rough+sharp);                    // edges finer than a pixel would sparkle
  vec3 f0 = mix(vec3(.04), c, metal), base = c*(1.-metal);
  float nl = dot(n,sun), wrap = kind == 3 ? .5*abs(nl)+.3*max(nl,0.) : max(nl,0.);
  out_ = base*(light + sunLight*sunny*wrap);
  if (mirrors > .5) {
    float shut = mix(open, 1., .25); vec2 ab = brdf(max(rough,.05), nv);
    vec3 surround = kind == 1 ? around(P, r, rough) : mirrored(P, r, rough*(envLevels-1.));
    out_ += surround*(f0*ab.x+ab.y)*shut + sunLight*PI*sunny*shine(n,v,sun,max(rough,.12))*mix(vec3(.04),c,metal);
    if (coat > .02) { float f = coat*fresnel(vec3(.045), nv).x/(1.+9.*sharp); vec3 m = kind == 1 ? around(P, r, .015) : mirrored(P, r, .3);
      out_ = out_*(1.-f) + m*f*mix(open,1.,.4) + coat*sunLight*PI*sunny*shine(n,v,sun,.07)*.05; }
  }
  if (id == 1 && kind == 1) out_ += vec3(5.5,.16,.10)*brakes*(.35+.65*C.r);
  give(out_, kind == 1 || kind == 3 ? 0. : fade);
}
"""

GROUND_VERTEX = r"""#version 330 core
layout(location=0) in vec4 aPos; layout(location=1) in vec4 aMore;
uniform mat4 view; out vec3 P; out vec4 M;
void main(){ P = aPos.xyz; M = aMore; gl_Position = view*vec4(P,1.); }
"""

GROUND = r"""
in vec3 P; in vec4 M;
uniform int kind;                                     // 0 the floor, 1 the board, 2 a line somebody drives (M: across -1..1, half its width, along, how solid)
uniform sampler2D lines, below;                       // how far the next line is (cm); the room upside down
uniform vec2 screen; uniform float hasBelow, perPixel; uniform vec4 lineAt, lineWide; uniform vec3 color; uniform float folds; uniform int floorKind;

vec3 mirrorFloor(vec2 off, float level){               // what a smooth floor mirrors here: stretched a little up and down
  vec2 t = gl_FragCoord.xy/screen; vec3 s = vec3(0);
  for (int i=-2;i<=2;i++){ vec4 q = textureLod(below, clamp(t+off+vec2(0.,float(i)*.0035*(level+.4)),.001,.999), level); s += q.rgb*(i==0?.32:(abs(i)==1?.22:.12)); }
  return s; }

void main(){
  vec3 v = normalize(eye-P), n = vec3(0,0,1); vec2 p = P.xy; float far = length(eye-P), pix = perPixel*far;                   // cm on a surface that faces the camera, for every pixel
  float foot = pix/max(v.z,.03);                                                                                            // and along the floor
  vec3 c; float rough, gloss = 1., alpha = 1.; vec2 off = vec2(0.); float level;
  if (kind == 0) {                                                                                                          // polished stone tiles, 60 cm
    vec2 q = p/60., i = floor(q), f = fract(q); float one = hash(i), two = hash(i+17.);
    float joint = min(min(f.x,1.-f.x),min(f.y,1.-f.y))*60., wide = .14, seam = 1.-smoothstep(wide, wide+max(foot*.7,.05), joint); seam *= clamp(.6/max(foot*.5,.6),0.,1.);
    float vein = cloud(p*.045+one*9.), grain = clamp(1.-foot*1.4,0.,1.)*(noise(p*5.+one*70.)-.5)+clamp(1.-foot*.35,0.,1.)*(noise(p*1.3)-.5)*.6;
    c = vec3(.335,.318,.292)*(.90+.20*vein+.07*(one-.5)+.10*grain); c = mix(c, vec3(.13,.12,.11), seam*.75);
    rough = .16+.10*cloud(p*.03+3.)+.4*seam; gloss = 1.-.8*seam;
    off = (vec2(one,two)-.5)*.010+(vec2(noise(p*.16),noise(p*.16+40.))-.5)*.006; level = 1.2+2.2*rough+1.2*clamp(far/300.,0.,1.);
    n = normalize(vec3((vec2(one,two)-.5)*.008,1.));
    if (floorKind == 1) {                                                                                                    // wooden boards, 7 cm wide, and the painted lines of a sports hall
      float row = floor(p.y/7.), s = p.x/96.+hash(vec2(row,3.)); vec2 id = vec2(floor(s),row), g = vec2(fract(s)*96., fract(p.y/7.)*7.); float k = hash(id), edge = min(min(g.x,96.-g.x),min(g.y,7.-g.y));
      float gap = (1.-smoothstep(.05,.05+max(foot*.7,.05),edge))*clamp(.5/max(foot*.6,.5),0.,1.), grainy = cloud(vec2(p.x*.05+k*31.,p.y*1.1+k*17.));
      c = floorA*(.74+.34*k+.34*(grainy-.45)); c *= 1.-.55*gap; float soft = max(foot*.7,.05);
      float r = abs(length(p)-190.)-2.5, x = abs(abs(p.x)-300.)-2.5; c = mix(c, floorB, .88*(1.-smoothstep(-soft,soft,min(r,x)))); c = mix(c, vec3(.80,.78,.72), .85*(1.-smoothstep(-soft,soft,abs(abs(p.y)-240.)-2.5)));
      rough = .15+.12*grainy+.3*gap; gloss = 1.-.6*gap; off *= .6; n = vec3(0,0,1);
    } else if (floorKind == 2) {                                                                                             // the same tiles in two colours, like the floor of a workshop
      float two_ = mod(i.x+i.y,2.); c = mix(floorA, floorB, two_)*(.90+.16*vein+.08*(one-.5)+.08*grain); c = mix(c, vec3(.02), seam*.7); }
    vec2 e = max(board.xy-p, p-board.zw); float d = length(max(e,0.)); c *= 1.-.42*exp(-d*d/.5)-.14*exp(-d/2.2);                    // the paper lies on it
  } else if (kind == 1) {
    vec2 size = board.zw-board.xy, t = (p-board.xy)/size;
    float d = texture(lines, t).r, soft = max(foot*.75,.012), near = smoothstep(soft,-soft,d), often = texture(ink, t).r;
    float k = mix(near, often, smoothstep(.05,.16,foot));
    vec2 w = p*.11; float a = cloud(w), b = cloud(w+vec2(.35,0.)), e = cloud(w+vec2(0.,.35)); vec2 bump = vec2(a-b,a-e)*.028;             // the paper is not quite flat
    float fold = 0.; for (int i=1;i<4;i++){ float x = (t.x-.25*float(i))*size.x; float s = exp(-x*x*3.); bump.x += folds*.035*x*s; fold += s; x = (t.y-.25*float(i))*size.y; s = exp(-x*x*3.); bump.y += folds*.035*x*s; fold += s; }
    n = normalize(vec3(bump,1.));
    float fibre = clamp(1.-foot*7.,0.,1.)*(noise(p*26.)-.5)*.05+clamp(1.-foot*.8,0.,1.)*(noise(p*vec2(5.,7.))-.5)*.022;
    c = paper*(.972+.045*cloud(p*.035+5.)+fibre-.03*folds*fold*.4);
    float worn = noise(p*2.3)*.6+noise(p*9.)*.4; c = mix(c, vec3(.021,.020,.024)*(1.+.8*worn), k*(.955+.045*worn));
    vec2 z = p-lineAt.xy, l = vec2(dot(z,lineAt.zw), dot(z,vec2(-lineAt.w,lineAt.z)));                                             // start and finish: 3 rows of squares across the road
    if (abs(l.x) < 1.45 && l.y < lineWide.x+.1 && l.y > -lineWide.y-.1) {
      vec2 g = vec2((l.x+1.35)/.9, (l.y+lineWide.y)/((lineWide.x+lineWide.y)/10.)), gw = vec2(foot/.9, foot/((lineWide.x+lineWide.y)/10.))*.7+.01, fg = fract(g*.5);
      vec2 tri = clamp((abs(fg-.5)-.25)/gw*2.+.0,-1.,1.); float sq = .5-.5*tri.x*tri.y;
      float in_ = smoothstep(1.35+foot,1.35-foot*.2-.01,abs(l.x))*smoothstep(lineWide.x+foot*.4+.01,lineWide.x-foot*.4,l.y)*smoothstep(-lineWide.y-foot*.4-.01,-lineWide.y+foot*.4,l.y);
      c = mix(c, mix(vec3(.86), vec3(.018), sq), in_*(1.-.7*k)); }
    vec2 rim = min(t,1.-t)*size; c *= .94+.06*smoothstep(0.,.25,min(rim.x,rim.y));
    rough = mix(.42,.36,k); gloss = mix(.55,.40,k); off = bump*.55; level = 2.6+1.4*rough+clamp(far/260.,0.,1.);
  } else {
    float edge = max(foot*.6/max(M.y,.01), .04); alpha = (1.-smoothstep(1.-edge,1.+edge*.2,abs(M.x)))*M.w; if (alpha < .01) discard;
    c = color; rough = .35; gloss = .5; level = 3.;
  }
  float sky = skyPastCar(p), lit = sunOnGround(p); if (lit > .01) lit *= sunPastCar(vec3(p,P.z))*sunPastThings(vec3(p,P.z));
  vec2 away = -normalize(sun.xy); float side = skyPastCar(p-away*1.6*carBig);                                                       // the windows are on the side of the sun: a second, soft shadow leads away from them
  vec3 light = skyOnGround(p)*sky*mix(1.,side,.45) + sunLight*lit*max(dot(n,sun),0.);
  vec3 out_ = c*light;
  float nv = max(dot(n,v),.001), f = fresnel(vec3(.04), nv).x*mix(1.,.35,rough);
  vec3 m = hasBelow > .5 ? mirrorFloor(off, level) : mirrored(vec3(p,.1), reflect(-v,n), rough*(envLevels-1.));
  out_ += (m*mix(sky,1.,.35)*f + sunLight*PI*lit*shine(n,v,sun,max(rough,.2))*.04)*gloss;
  give(out_, alpha);
}
"""

SHADOW_VERTEX = r"""#version 330 core
layout(location=0) in vec4 aPos; uniform mat4 view, model; uniform float unit;
void main(){ gl_Position = view*model*vec4(aPos.xyz*unit,1.); }
"""
SHADOW = r"""#version 330 core
void main(){}
"""
FALL_VERTEX = r"""#version 330 core
// the shadow of the flag: its corners pushed along the light down to the paper
layout(location=0) in vec4 aPos; uniform mat4 view; uniform float unit; uniform vec3 sun; out vec2 P;
void main(){ vec3 p = aPos.xyz*unit; p.xy -= sun.xy*max(p.z-.08,0.)/sun.z; P = p.xy; gl_Position = view*vec4(p.xy,.08,1.); }
"""
FALL = r"""#version 330 core
in vec2 P; out vec4 outColor; uniform sampler2D sunPatch;
void main(){ outColor = vec4(0,0,0,.50*texture(sunPatch, P/1200.+.5).r); }
"""

PATCH = r"""#version 330 core
// where the sun reaches the floor: the room as the sun sees it, softer the further away the frame of the window is
in vec2 T; out vec4 outColor; uniform sampler2D roomDepth; uniform mat4 roomSun; uniform float deep;
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
void main(){
  vec3 s = (roomSun*vec4((T-.5)*1200.,.3,1.)).xyz*.5+.5; float near = 0., n = 0., g = 2.39996, a0 = 6.283*hash(gl_FragCoord.xy);
  for (int i=0;i<48;i++){ float r = sqrt((float(i)+.5)/48.)*.0036, a = a0+float(i)*g; float z = texture(roomDepth, s.xy+r*vec2(cos(a),sin(a))).r; if (z < s.z-.0008){ near += z; n += 1.; } }
  if (n < .5) { outColor = vec4(1); return; }
  float wide = clamp((s.z-near/n)*deep, .0003, .0036), lit = 0.;
  for (int i=0;i<96;i++){ float r = sqrt((float(i)+.5)/96.)*wide, a = a0+float(i)*g; lit += step(s.z-.0008, texture(roomDepth, s.xy+r*vec2(cos(a),sin(a))).r); }
  outColor = vec4(lit/96.); }
"""

LINE_VERTEX = r"""#version 330 core
layout(location=0) in vec4 aPlace; layout(location=1) in vec4 aEnds; layout(location=2) in float aHalf; uniform vec4 board; out vec2 P; flat out vec4 E; flat out float H;
void main(){ P = aPlace.xy; E = aEnds; H = aHalf; gl_Position = vec4((P-board.xy)/(board.zw-board.xy)*2.-1., 0., 1.); }
"""
LINE = r"""#version 330 core
// how far it is from here to one piece of a line (cm); of all pieces the smallest number stays
in vec2 P; flat in vec4 E; flat in float H; out vec4 outColor;
void main(){ vec2 a = E.zw-E.xy, b = P-E.xy; float t = clamp(dot(a,b)/max(dot(a,a),1e-6),0.,1.), d = length(b-a*t)-H;
  if (H < 0.) { float s = max(length(a),1e-6); vec2 q = abs(vec2(dot(b,a)/s-.5*s, dot(b,vec2(-a.y,a.x))/s))-vec2(.5*s,-H); d = length(max(q,0.))+min(max(q.x,q.y),0.); }          // a dash: straight ends
  outColor = vec4(d, 0, 0, 1); }
"""

SCREEN_VERTEX = r"""#version 330 core
out vec2 T; void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); T = p; gl_Position = vec4(p*2.-1.,0.,1.); }
"""
COPY_INK = r"""#version 330 core
in vec2 T; out vec4 outColor; uniform sampler2D lines; uniform float cell; void main(){ outColor = vec4(clamp(.5-texture(lines,T).r/cell,0.,1.)); }
"""
BLUR_ENV = r"""#version 330 core
// one level of the mirrored room: blurred as a surface of this roughness does it
in vec2 T; out vec4 outColor; uniform samplerCube env; uniform int side; uniform float rough;
void main(){ vec2 t = T*2.-1.; vec3 r = side==0?vec3(1,-t.y,-t.x):side==1?vec3(-1,-t.y,t.x):side==2?vec3(t.x,1,t.y):side==3?vec3(t.x,-1,-t.y):side==4?vec3(t.x,-t.y,1):vec3(-t.x,-t.y,-1);
  r = normalize(r); vec3 u = normalize(cross(abs(r.z)<.9?vec3(0,0,1):vec3(1,0,0),r)), w = cross(r,u), s = vec3(0); float a = rough*rough, sum = 0.;
  for (int i=0;i<64;i++){ float x = (float(i)+.5)/64., f = float(i)*2.39996, c = sqrt((1.-x)/(1.+(a*a-1.)*x)), q = sqrt(1.-c*c); vec3 h = u*cos(f)*q+w*sin(f)*q+r*c, l = 2.*dot(r,h)*h-r; float nl = dot(r,l);
    if (nl > 0.){ vec3 k = min(textureLod(env,l,1.+3.5*rough).rgb,vec3(.96)); s += k/(1.-max(k.r,max(k.g,k.b)))*nl; sum += nl; } }
  outColor = vec4(s/max(sum,.001),1.); }
"""

UNSQUEEZE = r"""#version 330 core
in vec2 T; out vec4 outColor; uniform sampler2D img; void main(){ vec4 q = texture(img,T); vec3 c = min(q.rgb,vec3(.992)); outColor = vec4(c/(1.-max(c.r,max(c.g,c.b))), q.a); }
"""
SMALLER = r"""#version 330 core
in vec2 T; out vec4 outColor; uniform sampler2D img; uniform vec2 cell; uniform float first;
vec3 q(vec2 o){ vec3 c = texture(img, T+o*cell).rgb; return first>.5 ? c/(1.+.25*max(c.r,max(c.g,c.b))) : c; }
void main(){ vec3 c = q(vec2(0))*.5+(q(vec2(-1,-1))+q(vec2(1,-1))+q(vec2(-1,1))+q(vec2(1,1)))*.125; if (first>.5) { float m = max(c.r,max(c.g,c.b)); c *= smoothstep(.55,1.5,m); } outColor = vec4(c,1.); }
"""
LARGER = r"""#version 330 core
in vec2 T; out vec4 outColor; uniform sampler2D img; uniform vec2 cell;
void main(){ vec3 c = texture(img,T).rgb*.25; c += (texture(img,T+vec2(cell.x,0)).rgb+texture(img,T-vec2(cell.x,0)).rgb+texture(img,T+vec2(0,cell.y)).rgb+texture(img,T-vec2(0,cell.y)).rgb)*.125;
  c += (texture(img,T+cell).rgb+texture(img,T-cell).rgb+texture(img,T+vec2(cell.x,-cell.y)).rgb+texture(img,T+vec2(-cell.x,cell.y)).rgb)*.0625; outColor = vec4(c,1.); }
"""
BLUR_FAR = r"""#version 330 core
// what is far away gets soft, like behind a lens that looks at a small car; and while the camera moves, everything but the car is drawn along the way it moves
in vec2 T; out vec4 outColor; uniform sampler2D img, depth; uniform vec2 cell, range; uniform float lens, shutter; uniform mat4 back;                  // back: this picture's places -> the places of the picture before
float ahead(vec2 t){ float z = texture(depth,t).r*2.-1.; return 2.*range.x*range.y/(range.y+range.x-z*(range.y-range.x)); }
void main(){ vec4 c = texture(img,T); float d = ahead(T), r = lens*smoothstep(90.,420.,d)*6.5; vec3 s = c.rgb; float sum = 1.;
  if (shutter > .01 && c.a > .02) { vec4 q = back*vec4(T*2.-1., texture(depth,T).r*2.-1., 1.); vec2 way = (T-(q.xy/q.w*.5+.5))*shutter; float n = length(way/cell); way *= min(1., 26./max(n,.01));
    if (n > .7) for (int i=1;i<9;i++){ vec4 k = texture(img, clamp(T-way*(float(i)/8.-.5),.001,.999)); s += k.rgb*k.a; sum += k.a; } }
  if (r > .6) { for (int i=0;i<22;i++){ float a = float(i)*2.39996, q = sqrt((float(i)+.5)/22.)*r; vec2 t = T+vec2(cos(a),sin(a))*q*cell; float e = ahead(t), w = smoothstep(q-1.,q+1.,lens*smoothstep(90.,420.,e)*6.5+.5)*texture(img,t).a; vec3 k = texture(img,t).rgb; w *= 1.+min(lum_(k),6.)*.6; s += k*w; sum += w; } }
  outColor = vec4(s/sum, c.a); }
""".replace("void main(){ vec4 c", "float lum_(vec3 c){ return dot(c, vec3(.2126,.7152,.0722)); }\nvoid main(){ vec4 c")

FINISH = r"""#version 330 core
// light -> picture: a little glow round bright things, the curve of film (ACES), a warm light and a cool shade, corners a little darker
in vec2 T; out vec4 outColor; uniform sampler2D img, glow; uniform float exposure, bloom, time;
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
vec3 film(vec3 c){ const mat3 A = mat3(.59719,.07600,.02840,.35458,.90834,.13383,.04823,.01566,.83777), B = mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602);
  c = A*c; c = (c*(c+.0245786)-.000090537)/(c*(.983729*c+.4329510)+.238081); return clamp(B*c,0.,1.); }
void main(){ vec2 t = vec2(T.x, 1.-T.y); vec3 c = texture(img,t).rgb; c += texture(glow,t).rgb*bloom; vec2 q = t-.5; c *= 1.-.55*dot(q,q)*dot(q,q)*4.;
  c = film(c*exposure*1.65); float l = dot(c,vec3(.3,.6,.1)); c = mix(vec3(l),c,1.09); c += (vec3(-.006,.0,.014)*(1.-l)+vec3(.012,.003,-.012)*l);
  c = pow(max(c,0.), vec3(1./2.2)); c += (hash(gl_FragCoord.xy+fract(time)*61.)-.5)*.011; outColor = vec4(c,1.); }
"""
