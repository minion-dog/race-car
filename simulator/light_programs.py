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
uniform float outdoor, patchWide, haze, clouds, stars, litShare, beam; uniform vec3 skyUp, skyLow;                 // for the places outside (see worlds.py)
uniform vec3 air, floorA, floorB;                      // the world: colour of the light in the room, the two colours of its floor (see worlds.py)
uniform sampler2D ink;                                // the lines on it: r = how much ink, small copies for far away

float hash(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
float cloud(vec2 p){ float s = 0., a = .5; for(int i=0;i<4;i++){ s += a*noise(p); p = mat2(1.6,1.2,-1.2,1.6)*p; a *= .5; } return s; }
float lum(vec3 c){ return dot(c, vec3(.2126,.7152,.0722)); }

vec3 skyOnGround(vec2 p){ return texture(floorLight, p/1200.+.5).rgb*air; }
float sunOnGround(vec2 p){ float s = texture(sunPatch, p/patchWide+.5).r; vec2 a = abs(p)/patchWide; return outdoor > .5 ? mix(s, 1., smoothstep(.44,.5,max(a.x,a.y))) : s; }
float sunReaches(vec3 p){ return sunOnGround(p.xy - sun.xy*p.z/sun.z); }        // the same ray of the sun, followed down to the floor

vec3 skyColor(vec3 d){                                 // the sky in this direction: blue or black, clouds, stars, the sun
  float h = max(d.z,0.); vec3 c = mix(skyLow, skyUp, pow(h,.42)); float s = max(dot(d,sun),0.); if (stars > .99) c = skyUp;
  c += sunLight*(.10*pow(s,8.)*(1.-stars)+.35*pow(s,180.)+14.*smoothstep(.99945,.9997,s));
  if (clouds > .01 && d.z > .0) { vec2 q = d.xy/(d.z+.16)*1.25; float k = cloud(q+3.), m = smoothstep(.62-.32*clouds,.86-.20*clouds,k)*smoothstep(.0,.14,d.z), n = cloud(q+3.+sun.xy*.16);
    c = mix(c, (skyLow*.75+sunLight*(.20+.75*clamp(.5+2.2*(k-n),0.,1.)))*.62, m*.88); }
  if (stars > .01) { vec3 a = abs(d); vec2 q = a.x>a.y&&a.x>a.z ? d.yz/a.x : a.y>a.z ? d.xz/a.y+7. : d.xy/a.z+13.; 
    for (int i=0;i<2;i++){ vec2 g = q*(i==0?70.:150.), id = floor(g); float one = hash(id+31.*float(i)); vec2 at = .25+.5*vec2(hash(id+5.),hash(id+9.)); float r = length(fract(g)-at);
      if (one > (i==0?.93:.90)) c += mix(vec3(1.,.80,.55),vec3(.6,.8,1.),hash(id+2.))*smoothstep(.16,.0,r)*(i==0?1.6:.6)*stars*(.3+one*hash(id+4.)); }
    if (stars > .99) { float band = exp(-pow(dot(d,normalize(vec3(.35,.5,.75)))*3.6,2.)), k = cloud(q*2.6+1.), m = cloud(q*6.+k*2.); c += band*(vec3(.015,.055,.13)*k*1.8+vec3(.20,.12,.04)*smoothstep(.45,.85,m)*.7); } }
  return c; }
vec3 hazed(vec3 c, vec3 p){ float d = length(p-eye); return outdoor > .5 ? mix(c, skyLow+sunLight*.04, haze*(1.-exp(-pow(d/1700.,1.6)))) : c; }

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
  if (outdoor > .5) return textureLod(env, r, level).rgb;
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

SEA = r"""float seaWave(vec2 p, float s, float t){           // the sea of the beach: how high it stands s cm out from the shore. Waves roll in, grow, and run up the sand
  float bend = 1.6*sin(p.x*.0061+p.y*.0083)+.7*sin(p.x*.017-p.y*.013), a = s*.075+t*1.15+bend, k = .5+.5*sin(a), big = .68+.32*sin(p.x*.009-p.y*.011+t*.13);
  return k*k*k*mix(6.5,10.,smoothstep(150.,800.,s))*smoothstep(-5.,75.,s)*(1.-smoothstep(900.,1800.,s))*big + .75*sin(t*1.15+bend+.6)*(1.-smoothstep(0.,60.,s)); }
"""

SOLID_VERTEX = r"""#version 330 core
layout(location=0) in vec4 aPos; layout(location=1) in vec4 aNormal; layout(location=2) in vec4 aColor; layout(location=3) in vec4 aStuff; layout(location=4) in vec4 aLight;
uniform mat4 view, model; uniform float unit; uniform float flip;               // flip -1: the world upside down, for what the floor mirrors
out vec3 P, Q, N; out vec4 C, S, L; uniform float now;
""" + SEA + r"""void main(){ Q = aPos.xyz*unit; vec4 p = model*vec4(Q,1.); if (int(aStuff.z*255.+.5) == 32) p.z += seaWave(p.xy, aPos.w*4000., now); P = p.xyz; N = mat3(model)*aNormal.xyz; C = aColor; S = aStuff; L = vec4(aLight.xyz, aPos.w); L.w = aPos.w;
  gl_Position = view*vec4(p.xy, p.z*flip, 1.); }
"""

SOLID = r"""
in vec3 P, Q, N; in vec4 C, S, L;
uniform int kind;                                     // 0 the room, 1 the car, 2 things on the floor, 3 the flag
uniform float mirrors;                                // 0 = without anything mirrored (while the room itself is photographed for that)
uniform float brakes, lampsOn;
uniform sampler2D picture; uniform vec3 roomMean, bakedMean; uniform float fade, now;
uniform vec3 wallPaint, wallBand, wallLine, glowTint; uniform float wallHow;     // the paint of the walls, how much it covers; glowTint: for what is seen outside

float rough2(vec2 p){ return (noise(p)*.62+noise(mat2(1.6,1.2,-1.2,1.6)*p)*.32); }      // like cloud(), with half of the work

vec3 roomBehind(vec2 at, vec2 size, vec3 ray, float seed, float glow){      // what stands behind a window: a room with a back wall, sides, floor and ceiling, worked out from the way one looks in (no shapes needed)
  float deep = size.y*1.25; vec3 r = vec3(abs(ray.x)<1e-4?1e-4:ray.x, abs(ray.y)<1e-4?1e-4:ray.y, max(ray.z,1e-3)); vec3 t = vec3((r.x>0.?size.x-at.x:-at.x)/r.x, (r.y>0.?size.y-at.y:-at.y)/r.y, deep/r.z);
  float d = min(t.x,min(t.y,t.z)); vec3 q = vec3(at,0.)+r*d; vec3 wall = mix(vec3(.55,.42,.28), vec3(.30,.42,.45), hash(vec2(seed,3.)))*(.7+.5*hash(vec2(seed,8.)));
  vec3 c = wall*(.75-.35*q.z/deep); if (d == t.y) c = r.y > 0. ? vec3(.8) : vec3(.20,.12,.07); 
  if (d == t.z) { vec2 k = q.xy/size; float shelf = step(.12,k.x)*step(k.x,.88)*step(.08,k.y)*step(k.y,.62); vec2 g = vec2(k.x*7.,k.y*5.); vec3 thing = .15+.6*vec3(hash(floor(g)+seed),hash(floor(g)+seed+5.),hash(floor(g)+seed+9.)); c = mix(c, mix(vec3(.10,.07,.05), thing, step(.16,fract(g.x))*step(.2,fract(g.y))), shelf*step(.35,hash(vec2(seed,1.)))); }
  return c*glow*(.55+.75*exp(-length(q-vec3(size.x*.5,size.y,deep*.45))/size.y)); }

""" + SEA + r"""
// SPACE: the sky and what is painted there
float solid3(vec3 p){ float i = floor(p.z), f = p.z-i; f = f*f*(3.-2.*f); return mix(noise(p.xy+i*vec2(37.,17.)), noise(p.xy+(i+1.)*vec2(37.,17.)), f); }
float smoke(vec3 p, int many){ float s = 0., a = .5; for (int i=0;i<many;i++){ s += a*solid3(p); p = mat3(0.,1.6,1.2,-1.6,.72,-.96,-1.2,-.96,1.28)*p+3.1; a *= .5; } return s/(1.-2.*a+1e-4)*(1.-2.*a+1e-4); }
vec3 toward(float deg, float high){ deg = radians(deg); high = radians(high); return vec3(cos(deg)*cos(high), sin(deg)*cos(high), sin(high)); }
bool world(vec3 d, vec3 at, float R, out vec3 n, out float rim){          // a ball in the sky: at = the way to it, R = sine of half its width. n = its surface here, rim = angle outside its edge
  float b = dot(d,at), k = b*b-1.+R*R; rim = acos(clamp(b,-1.,1.))-asin(R); n = normalize(d*(b-sqrt(max(k,0.)))-at); return b > 0. && k > 0.; }
float ringAt(float r){ if (r < 1.32 || r > 2.35) return 0.; float a = .30+.75*noise(vec2(r*17.,3.))*(.6+.6*noise(vec2(r*52.,8.))); a *= smoothstep(1.32,1.50,r)*(1.-smoothstep(2.27,2.35,r)); return clamp(a*(1.-.92*smoothstep(.030,.018,abs(r-1.98)))*(1.-.6*smoothstep(.014,.006,abs(r-2.20))),0.,1.); }
vec3 hollows(vec3 n, float many, float seed, inout float tone){           // craters: how they bend the surface
  vec3 g = n*many+seed, i = floor(g), f = g-i; float one = hash(i.xy+i.z*vec2(37.,17.)); if (one < .30) return vec3(0.); vec3 q = f-(.36+.28*vec3(hash(i.xy+i.z*7.),hash(i.yz+i.x*5.+3.),hash(i.xz+i.y*3.+9.))); float s = .16+.18*one, r = length(q)/s;
  tone *= 1.-.28*smoothstep(1.,.6,r)+.16*exp(-pow((r-1.08)*5.,2.)); return q/s*(smoothstep(.25,.85,r)*(1.-smoothstep(.85,1.,r))*1.0-exp(-pow((r-1.15)*7.,2.))*.6); }
vec3 bluePlanet(vec3 d, vec3 n, vec3 L, int fine){
  float t = .16*sin(now*.00628319)-.42, nl = dot(n,L), day = smoothstep(-.10,.42,nl); vec3 u = n; u.xy = mat2(cos(t),sin(t),-sin(t),cos(t))*u.xy; vec3 bent = u+.10*vec3(solid3(u*6.),solid3(u*6.+9.),solid3(u*6.+17.)); float l1 = smoke(bent*5.2+2.2,fine+2), land = smoothstep(.482,.492,l1), hi = smoke(u*24.+9.,fine);
  vec3 sea = mix(vec3(.005,.050,.190), vec3(.012,.33,.38), smoothstep(.415,.485,l1)), ground = mix(vec3(.040,.165,.030), vec3(.42,.28,.11), smoothstep(.42,.58,hi+.6*(l1-.56))); ground = mix(ground, vec3(.62,.58,.52), smoothstep(.62,.72,l1+.25*(hi-.3)));
  vec3 cu = u*vec3(5.,5.,11.); float s1 = smoke(cu*.55+20.,2), cl = smoke(cu*1.25+s1*3.6+t*3.,fine+2), thin = smoke(cu*6.+s1*5.+11.,fine), cover = smoothstep(.53,.66,cl*.82+thin*.24), under = smoothstep(.50,.64,smoke((cu+L*.12)*1.25+s1*3.6+t*3.,3)*1.05);
  vec3 g = mix(sea, ground, land)*(1.-.45*under); g = mix(g, vec3(.90,.92,.94)*(.55+.65*thin+.25*cl), cover*.95); vec3 h = normalize(L-d), c = g*(day*1.75+vec3(.006,.012,.026)); c += vec3(1.,.80,.50)*pow(max(dot(n,h),0.),50.)*.9*(1.-land)*(1.-cover)*day;
  c += vec3(1.,.60,.18)*pow(1.-day,3.)*land*smoothstep(.44,.62,hi)*(1.-cover)*1.6*smoothstep(.56,.80,solid3(u*150.));                       // towns on its night side
  float air_ = pow(1.-clamp(dot(n,-d),0.,1.),2.6); return mix(c, vec3(.16,.48,.98)*(day*1.25+.015), clamp(air_*.92,0.,.92)); }
vec3 spaceSky(vec3 d){
  int fine = mirrors > .5 ? 4 : 2; vec3 n; float rim; vec3 atB = toward(206.,-19.), LB = toward(118.,26.); if (world(d, atB, .588, n, rim)) return bluePlanet(d, n, LB, fine); float rimB = max(rim,0.);
  float w = smoke(d*2.3+1.7,3), w2 = smoke(d*5.2+w*2.4+5.,fine); vec3 c = mix(vec3(.010,.034,.075), vec3(.004,.014,.040), clamp(d.z*1.6,0.,1.));
  float side = dot(d, normalize(vec3(.34,.30,.89))), x = side+(w-.47)*.26, band = exp(-x*x*22.), core = exp(-x*x*90.);                                    // the galaxy: a leaning band
  float veil = smoothstep(.40,.72,w)*(.35+1.2*w2), veil2 = smoothstep(.46,.78,smoke(d*2.9+17.,2))*(.3+1.3*w2);
  c += veil*vec3(.006,.090,.115)*1.5 + veil2*vec3(.012,.055,.17)*1.6;
  c += band*vec3(.016,.085,.150)*w2*2.0; c = mix(c, mix(vec3(.29,.140,.012),vec3(.62,.37,.10),smoothstep(.40,.66,w2))*(.25+1.1*w2), core*smoothstep(.28,.62,w2)*.80);
  c *= 1.-.72*smoothstep(.50,.66,smoke(d*7.+w*3.+31.,fine))*exp(-pow((x+.02)*8.,2.));                                                                 // lanes of dust
  float east = exp(-3.2*(1.-dot(d,toward(18.,14.)))*4.); c += east*(vec3(.008,.105,.135)*smoothstep(.30,.66,w2)*1.5+vec3(.012,.045,.13)*smoothstep(.35,.65,w));                                    // a cloud behind the station
  float gold = smoothstep(.40,.64,smoke(d*2.1+40.,2)+.22*(w2-.45)); c = mix(c, vec3(.40,.205,.020)*w2*w2*1.55+vec3(.0,.010,.018), gold*.75);
  vec3 a = abs(d); vec2 q = a.x>a.y&&a.x>a.z ? d.yz/a.x : a.y>a.z ? d.xz/a.y+7. : d.xy/a.z+13.;
  for (int i=0;i<3;i++){ vec2 g = q*(i==0?26.:i==1?74.:160.), id = floor(g); float one = hash(id+31.*float(i)); vec2 at = .28+.44*vec2(hash(id+5.),hash(id+9.)); float r = length(fract(g)-at), lim = (i==0?.90:i==1?.88:.86)-band*.22*float(i>0);
    if (one > lim) c += mix(vec3(1.,.76,.46),vec3(.55,.82,1.),hash(id+2.))*(i==0 ? 2.6*smoothstep(.070,.015,r)+.10*smoothstep(.30,.0,r) : (i==1?1.2:.45)*smoothstep(i==1?.13:.24,.02,r))*(.25+hash(id+4.)); }
  vec3 L = toward(140.,26.), at = toward(118.,16.); if (world(d, at, .046, n, rim)) { float k = smoke(n*2.6+2.,4), tone = .75+.5*smoke(n*7.,2); vec3 bend = hollows(n,5.,3.3,tone); c = mix(vec3(.30,.085,.020), vec3(.80,.47,.19), smoothstep(.36,.60,k))*tone; c = mix(c, vec3(.85,.80,.72), smoothstep(.80,.86,n.z+.25*(k-.5))); c = c*max(dot(normalize(n+bend*.3),toward(20.,32.)),0.)*1.9+.004; }                       // a small dry one
  c += vec3(.5,.22,.08)*.35*exp(-max(rim,0.)*160.);
  at = toward(158.,17.5); if (world(d, at, .034, n, rim)) { float k = smoke(n*vec3(2.,2.,7.)+2.,4); c = mix(vec3(.05,.34,.42), vec3(.55,.80,.80), smoothstep(.35,.62,k))*max(dot(n,toward(60.,30.)),0.)*2.0+.004; }
  at = toward(76.,12.5); if (world(d, at, .112, n, rim)) { float tone = .62+.75*smoke(n*3.2+8.,4); tone *= mix(1., .55, smoothstep(.50,.60,smoke(n*1.7+3.,3)));                                                            // the moon
    vec3 bend = hollows(n,4.,1.3,tone)+hollows(n,8.,4.1,tone)*.8+hollows(n,16.,7.7,tone)*.6+hollows(n,31.,2.2,tone)*.4; vec3 m = normalize(n+bend*.55); c = vec3(.55,.53,.50)*tone*(max(dot(m,normalize(vec3(-.75,-.42,.40))),0.)*2.1+vec3(.010,.018,.030)); }
  at = toward(303.,11.0); float R = .125; vec3 up = normalize(vec3(-.30,.36,.88)), sunG = normalize(vec3(.42,.72,.40)); bool hit = world(d, at, R, n, rim); float td = dot(at,up)/dot(d,up);                                // the giant with its rings
  vec3 pr = (d*td-at)/R; float rr = length(pr), op = td > 0. ? ringAt(rr) : 0.; vec3 rc = mix(vec3(.62,.47,.29), vec3(.80,.72,.58), noise(vec2(rr*23.,1.)))*1.05; float back = dot(pr,sunG); rc *= back < 0. && length(pr-sunG*back) < 1. ? .06 : 1.;
  if (hit) { float lat = dot(n,up), wv = smoke(n*vec3(3.)+.6*sin(now*.00628319),4), wf = smoke(vec3(n.xy*4.+wv*2.2,lat*16.),4), s = lat*11.+(wv-.47)*1.6+(wf-.47)*1.5; float b1 = .5+.5*sin(s*1.7), b2 = .5+.5*sin(s*3.9+1.3);
    vec3 g = mix(vec3(.74,.50,.25), vec3(.88,.76,.55), b1); g = mix(g, vec3(.48,.23,.09), .55*b2*smoothstep(.2,.8,b1)); g = mix(g, vec3(.20,.42,.46), smoothstep(.55,.95,abs(lat))*.7); vec3 east = normalize(cross(up,at)); vec2 e = vec2(dot(n,east)-.30, (lat+.32)*2.); float eye_ = length(e+(wf-.47)*.10); g = mix(g, mix(vec3(.62,.20,.07),vec3(.85,.62,.42),smoothstep(.05,.14,eye_)), smoothstep(.21,.15,eye_));
    float ts = -dot(n,up)/dot(sunG,up), sh = ts > 0. ? ringAt(length(n+sunG*ts)) : 0.; float li = smoothstep(-.12,1.,dot(n,sunG)); c = g*(li*1.9*(1.-.72*sh)+.012); c += vec3(.55,.42,.22)*pow(1.-max(dot(n,-d),0.),3.)*li*.7; }
  else c += vec3(.42,.30,.14)*.22*exp(-max(rim,0.)*42.);
  if (op > 0. && (!hit || td < dot(d,at)-sqrt(max(dot(d,at)*dot(d,at)-1.+R*R,0.)))) c = mix(c, rc, op);
  { L = LB; at = atB; rim = rimB; float day = smoothstep(-.12,.40,dot(normalize(d-at*dot(d,at)),L)*.85+.10); c += (vec3(.30,.72,1.25)*1.15*exp(-rim*85.)+vec3(.06,.26,.62)*.55*exp(-rim*19.))*(day+.03); }
  float s = max(dot(d,sun),0.); return c+sunLight*(.05*pow(s,60.)+.55*pow(s,1500.)+14.*smoothstep(.99945,.9997,s)); }
// SPACE: end
float sunInRoom(vec3 p, vec3 n){
  vec3 s = (roomSun*vec4(p+n*1.2,1.)).xyz*.5+.5; if (s.x<=0.||s.y<=0.||s.x>=1.||s.y>=1.) return 0.;
  float lit = 0.; for (int i=0;i<16;i++) lit += texture(roomMap, vec3(s.xy+DISK[i]*.0011, s.z-.0006)); return lit/16.; }

void main(){
  vec3 n = normalize(N), v = normalize(eye-P); if (dot(n,v) < 0.) n = -n;
  float rough = S.x, metal = S.y; int pattern = int(S.z*255.+.5), id = int(S.w*255.+.5);
  if (pattern == 255) { give(L.rgb*(kind==1 ? (id==2 ? lampsOn : 1.) : 1.)*(kind==0 ? glowTint : vec3(1.)), 1.); return; }                         // it shines by itself
  vec3 c = C.rgb*C.rgb; float coat = C.a, dark = 1.;
  float far = length(eye-P), glassy = 0., leaf = 0.; vec3 shines = vec3(0.);
  if (pattern == 254) { give(skyColor(normalize(P-eye)), fade); return; }
  if (pattern == 20) {                                                             // the front of a house: a shop below, windows above; far away their mean
    if (abs(N.z) < .3) { vec2 q = vec2(dot(P.xy, normalize(vec2(-N.y,N.x))), P.z), cell = vec2(4.+2.5*fract(float(id)*.37), 5.5); if (length(P.xy) > 1000.) cell *= 2.4;
      vec2 g = vec2(q.x/cell.x, (q.y-8.6)/cell.y); vec2 fw = max(fwidth(g),1e-4); bool shop = q.y < 7.6; if (shop) g = vec2(q.x/12., q.y/7.6);
      vec2 i = floor(g), f = fract(g), lo = shop ? vec2(.06,.10) : vec2(.22,.20), hi = shop ? vec2(.94,.70) : vec2(.80,.84), s = min(fw, .5);
      vec2 in_ = smoothstep(lo-s,lo+s,f)*(1.-smoothstep(hi-s,hi+s,f)); float w = mix(in_.x*in_.y, .37, smoothstep(.35,.9,max(fw.x,fw.y)));
      if (!shop && q.y < 9.) w = 0.; float one = hash(i+float(id)), frame = smoothstep(lo-.09-s,lo-.09+s,f).x*smoothstep(lo-.09-s,lo-.09+s,f).y*(1.-smoothstep(hi+.09-s,hi+.09+s,f)).x*(1.-smoothstep(hi+.09-s,hi+.09+s,f)).y;
      c *= .90+.14*cloud(q*.09); if (id%3 == 0 && far < 500.) { vec2 k = vec2(q.x/1.5+.5*mod(floor(q.y/.55),2.), q.y/.55); vec2 e = abs(fract(k)-.5); c *= 1.-.22*step(.42,max(e.x*.93,e.y*.9))*clamp(1.-far/420.,0.,1.)-.10*hash(floor(k)); }
      c = mix(c, vec3(.62,.60,.56), .8*frame*(1.-w)*(shop?0.:1.)); c = mix(c, one > .72 && !shop ? vec3(.30,.27,.22) : vec3(.022,.030,.040), w); rough = mix(rough, .12, w); glassy = w;
      float on = step(1.-litShare, hash(i*1.7+float(id)+3.)); if (shop) on = step(.02, litShare); 
      vec3 lamp_ = mix(vec3(1.35,.86,.40), vec3(1.,.96,.82), hash(i+9.)); float show = w*clamp(1.6-max(fw.x,fw.y)*5.,0.,1.); vec2 size = shop ? vec2(12.,7.6) : cell; vec3 way = -v, T = normalize(vec3(-N.y,N.x,0.));
      vec3 inside_ = roomBehind(f*size, size, vec3(dot(way,T),way.z,-dot(way,N)), dot(i,vec2(3.,17.))+float(id), 1.); if (one > .72 && !shop) inside_ = vec3(.55,.45,.32);                       // a curtain
      float night_ = step(.02,litShare); shines = mix(lamp_*(shop ? 1.3 : .35+.8*one)*on, inside_*mix(vec3(.30), lamp_*(shop ? 3.4 : 1.2+2.2*one)*on+.012, night_), show)*w; } }
  else if (pattern == 21) { float w = noise(P.xy*1.7+P.z*1.3)*.6+noise((P.xz+P.yy)*.6)*.6; c *= .45+.95*w; leaf = .35; n = normalize(n+.55*(vec3(noise(P.yz*1.4),noise(P.xz*1.4),noise(P.xy*1.4))-.5)); }
  else if (pattern == 22) { float s = clamp(far/500.,.25,1.); float w = cloud((P.xy+P.zz*vec2(.8,1.2))*.045/s); c *= .45+1.0*w; vec3 q = P*.11/s; n = normalize(n+.9*(vec3(cloud(q.yz),cloud(q.xz),cloud(q.xy))-.47)); }
  else if (pattern == 23) { vec2 q = vec2(dot(P.xy, normalize(vec2(-N.y,N.x)+1e-4)), P.z)/vec2(1.5,2.1); vec2 i = floor(q), f = fract(q)-.5; float one = hash(i+float(id)); vec3 shirt = .75*clamp(abs(fract(one*3.7+vec3(0.,.67,.33))*6.-3.)-1.,.04,1.);
    shirt = mix(shirt, vec3(.7), step(.75,hash(i+4.))); float k = clamp(1.2-fwidth(q.x)*1.3,0.,1.); vec3 man = length(f-vec2(0.,.22)) < .20 ? vec3(.50,.30,.20) : abs(f.x) < .34 && f.y < .05 ? shirt : vec3(.05,.05,.06); c = mix(vec3(.24,.22,.21), man, k); }
  else if (pattern == 24) { c *= .93+.10*cloud(P.xy*.05+P.z*.03); n = normalize(n+.10*(vec3(noise(P.yz*.7),noise(P.xz*.7),noise(P.xy*.7))-.5)); }
  else if (pattern == 25) {                                                        // a planet: 1 bands of cloud, 2 sea and land, 3 red and dry
    vec3 q = N; float w = cloud(q.xy*3.+q.z*2.+2.);
    if (id == 1) { float k = q.z*7.+w*1.5; c = mix(c, vec3(.75,.58,.36), smoothstep(.2,.8,.5+.5*sin(k*2.))); c *= .8+.4*noise(vec2(k*5.,1.)); }
    else if (id == 2) { float land = smoothstep(.50,.54,cloud(q.xy*2.6+q.z*1.7+9.)); c = mix(vec3(.015,.10,.30), mix(vec3(.05,.18,.05),vec3(.28,.20,.09),w), land); c = mix(c, vec3(.75), smoothstep(.52,.74,cloud(q.xz*3.2+q.y*2.+4.))); c = mix(c, vec3(.8), smoothstep(.86,.93,abs(q.z))); }
    else c *= .45+1.1*w; }
  else if (pattern == 30) {                                                        // black rock with lava. The colour is a message: r how red the rock is, g how far the lava is (.5 = its edge), b how green it is. id 0 near, 1 the volcano, 2 far land
    float s = id == 0 ? 1. : 6., r_, w1 = cloud((P.xy+P.zz*vec2(.8,1.2))*.045/s), w2 = rough2((P.xy-P.zz*vec2(1.1,.6))*.013/s+5.), k = clamp(1.4-far/(s*700.),.25,1.); vec3 q = P*.13/s;
    vec2 o = id == 1 ? P.xy-vec2(-2000.,281.) : -P.xy; r_ = length(o); float d = (C.g-.5)*(id == 0 ? 60. : 260.)+(w1-.47)*(id == 0 ? 13. : 46.);
    float red = clamp(C.r*.85+(w2-.47)*1.0,0.,1.), flat_ = smoothstep(.72,.97,n.z);
    c = mix(vec3(.052,.052,.060), vec3(.185,.066,.036), red); c = mix(c, vec3(.36,.215,.075), smoothstep(.56,.72,w2)*.32*flat_); c *= (.42+1.15*w1)*(id == 1 ? .50 : mix(.62,1.,flat_)); c = mix(c, c*1.7+.02, flat_*.35);
    c = mix(c, vec3(.085,.150,.030)*(.5+w1), C.b*flat_*smoothstep(.36,.5,w1+.1));
    vec3 cut = cross(dFdx(P),dFdy(P)); cut *= sign(dot(cut,n))/max(length(cut),1e-9); n = normalize(mix(n, cut, .62*(1.-flat_))); float rib = abs(noise(vec2(dot(P.xy,normalize(vec2(-N.y,N.x)+1e-4))*.17, P.z*.05)/s)-.5)*2.; c *= mix(1., .70+.45*smoothstep(.0,.6,rib), (1.-flat_)*k);
    if (mirrors > .5) n = normalize(n+.95*k*(vec3(rough2(q.yz),rough2(q.xz),rough2(q.xy))-.47));
    if (d < (id == 0 ? 27. : 60.) && id != 2) {
    vec2 f = vec2(atan(o.y,o.x)*(id == 0 ? 330. : 700.), r_+(id == 0 ? 5.5 : -26.)*now)/s; float bend = rough2(f*vec2(.05,.03)+9.);
    float plate = cloud(f*vec2(.085,.045)+bend*1.6), vein = abs(noise(f*vec2(.16,.085)+bend*3.)-.5)*2., middle = smoothstep(0.,-13.*s,d);
    float hot = clamp(.36+(id == 0 ? .30 : .48)*middle+(plate-.47)*1.9-.55*smoothstep(.10,.50,vein)*(1.-.55*middle),0.,1.), wet = 1.-smoothstep(-1.2*s,1.2*s,d);
    vec3 fire = mix(vec3(.16,.010,.0), vec3(2.5,.36,.022), smoothstep(.08,.46,hot)); fire = mix(fire, vec3(4.8,2.0,.30), smoothstep(.55,.98,hot));
    float split = abs(noise(P.xy*.055/s+w1*2.)-.5), thin = .030+(length(dFdx(P))+length(dFdy(P)))*.07/s; shines = fire*wet + (1.-wet)*(c*vec3(5.,1.25,.18)*exp(-max(d,0.)/(id == 1 ? 16. : 9.))+vec3(2.2,.34,.02)*smoothstep(thin,.0,split)*(.030/thin)*smoothstep(26.*s,2.*s,d))*(1.-smoothstep(20.,26.,d/(id == 0 ? 1. : 2.3)));
    c = mix(c, vec3(.02), wet); rough = mix(rough,.6,wet); } }
  else if (pattern == 31) {                                                        // 0 lava that falls, 2 smoke that is lit by it from below
    if (id == 0) { vec2 f = vec2(dot(P.xy, vec2(.669,.743)), P.z+.35*length(P.xy)+30.*now); float bend = noise(f*vec2(.05,.02)); float w = cloud(f*vec2(.30,.035)+bend*2.), v2 = cloud(f*vec2(.11,.018)+4.); float hot = clamp(.40+(w-.47)*2.3+(v2-.47)*1.6,0.,1.);
      shines = mix(vec3(.45,.03,.0), vec3(2.7,.42,.025), smoothstep(.15,.48,hot)); shines = mix(shines, vec3(5.,2.2,.34), smoothstep(.55,.95,hot)); }
    else { float w = cloud(P.xz*.011+P.y*.007); c *= .45+1.1*w; leaf = .25; n = normalize(n+.5*(vec3(cloud(P.yz*.014),cloud(P.xz*.014),cloud(P.xy*.014))-.47)); shines = vec3(1.2,.22,.02)*smoothstep(.45,-.75,n.z)*exp(-max(P.z-300.,0.)/70.)*(.5+w); } }
  else if (pattern == 32) {                                                        // the sea: L.w = how far from the shore, N = the way out to the sea. It has its own light
    float s = L.w*4000., near_ = clamp(1.-far/1500.,0.,1.); vec2 o = normalize(N.xy+1e-5), p = P.xy, side = vec2(-o.y,o.x); float slope = (seaWave(p,s+2.5,now)-seaWave(p,s-2.5,now))/5.;
    if (mirrors < .5) { vec3 k = reflect(-v,normalize(vec3(-o*slope,1.))); give(hazed(mix(mix(vec3(.030,.50,.47),vec3(.006,.20,.36),smoothstep(60.,900.,s))*(L.rgb*.55+sunLight*.28), mix(skyLow,skyUp,pow(abs(k.z),.42)), .30), P), fade); return; }      // as other things mirror it: simple
    vec2 q = vec2(dot(p,side),dot(p,o)); float t = now*.55, big = .012+.03*near_; vec2 e = vec2(.6,0.);
    vec2 u = q*vec2(.035,.075)+vec2(t*.2,t*.75), m = q*vec2(.13,.24)+vec2(-t*.5,t*1.3); float a0 = cloud(u), b0 = noise(m);
    vec2 rip = (vec2(cloud(u+e.xy)-a0, cloud(u+e.yx)-a0)*.42+(near_ > .02 ? vec2(noise(m+e.xy)-b0, noise(m+e.yx)-b0)*.22*near_ : vec2(0.)))*(.35+.65*smoothstep(0.,60.,s));
    vec3 w = normalize(vec3(-o*slope*1.1-side*rip.x-o*rip.y, 1.)); if (dot(w,v) < .02) w = normalize(w+v*(.02-dot(w,v)));
    float deep = smoothstep(0.,90.,s)*.5+smoothstep(90.,900.,s)*.5, sunny_ = max(abs(P.x),abs(P.y)) > 960. ? 1. : sunInRoom(P,vec3(0,0,4.)), lift = seaWave(p,s,now)/9.;
    vec3 body = deep < .5 ? mix(vec3(.30,.62,.50), vec3(.030,.50,.47), deep*2.) : mix(vec3(.030,.50,.47), vec3(.006,.20,.36), deep*2.-1.); body *= .80+.45*cloud(q*vec2(.004,.012)+3.);
    vec3 bright = L.rgb*.55+sunLight*(.18+.82*sunny_)*.30; vec3 c_ = body*bright*(1.+.9*max(slope,-.3)*1.2) + vec3(.02,.34,.26)*sunLight*.30*smoothstep(.35,1.,lift)*sunny_;
    vec3 r_ = reflect(-v,w); r_.z = abs(r_.z)+.03; r_ = normalize(r_); vec3 sky_ = mirrors > .5 ? textureLod(env, r_, 1.3).rgb : mix(skyLow,skyUp,pow(r_.z,.42)); float fr = .03+.62*pow(1.-max(dot(w,v),0.),4.);
    c_ = mix(c_, sky_, fr); c_ += sunLight*sunny_*min(shine(w,v,sun,.20)*.35, 3.);
    float bend = 1.6*sin(p.x*.0061+p.y*.0083)+.7*sin(p.x*.017-p.y*.013), ph = fract((s*.075+now*1.15+bend-1.35)/6.28318), lace = cloud(q*vec2(.055,.085)+vec2(0.,now*.05))+.35*(noise(q*.55)-.5)*near_;
    float surf = (1.-smoothstep(120.,260.,s))*smoothstep(4.,40.,s), froth = max(surf*(exp(-ph*5.)+.9*smoothstep(.93,1.,ph)), .62*(1.-smoothstep(0.,55.,s))); froth = max(froth, .42*smoothstep(.80,1.,lift)*smoothstep(.45,.7,cloud(q*.013+now*.03)));
    float foam = smoothstep(1.-froth, 1.-froth+.22, lace+.22); foam = max(foam, (1.-smoothstep(.10,.55,P.z))*.95);
    c_ = mix(c_, vec3(.86,.90,.90)*(L.rgb*.9+sunLight*sunny_*.62*(.75+.5*lace)), foam*.92);
    give(hazed(c_, P), fade); return; }
  else if (pattern == 33) {                                                        // of the beach. id 0 land (sandy or green as its colour says), 1 a roof of dry leaves, 2 boards that lie, 3 boards that stand, 4 a trunk of a palm
    float big = cloud(P.xy*.02+P.z*.01), fine_ = clamp(1.-far/450.,0.,1.);
    if (id == 0) { float green = smoothstep(.0,.05,c.g-c.r); float sc = clamp(far/900.,.12,2.2); vec3 q = P*.10/sc; float w = cloud(q.xy+q.z*.7), h_ = noise(q.xy*1.9+q.z*2.3); vec3 bumpy = vec3(noise(q.yz*2.),noise(q.xz*2.),noise(q.xy*2.))-.5;
      float rip = sin(P.y*.55+3.*noise(P.xy*.045)+P.x*.12)*.5+.5; c *= mix(.86+.24*big+.08*rip*fine_+.10*(noise(P.xy*2.2)-.5)*fine_, .10+1.35*w+.45*h_, green); n = normalize(n+mix(.10,1.05,green)*bumpy); leaf = .3*green; rough = .92; }
    else if (id == 1) { vec2 q = vec2(dot(P.xy, normalize(vec2(-N.y,N.x)+1e-4)), P.z); float row = q.y/2.6+.35*noise(vec2(q.x*.8,1.)), k = fract(row), w = noise(vec2(q.x*3.2+floor(row)*7., q.y*.35))*.6+noise(vec2(q.x*1.1,floor(row)*3.))*.4;
      c *= mix(.95, (.50+.85*w)*(.55+.55*smoothstep(.0,.55,k)), .35+.65*fine_); n = normalize(n+.5*fine_*(vec3(noise(P.yz*2.),noise(P.xz*2.),noise(P.xy*2.))-.5)); rough = .95; }
    else if (id == 5) { float sc = clamp(far/420.,.45,1.6), z_ = P.z+9.*cloud(P.xy*.03), a_ = (P.x-P.y)*.7+(P.x+P.y)*.35; vec2 q = vec2(a_*.055, z_*.16)/sc; float w = cloud(q*vec2(1.,2.2)), bands = cloud(vec2(z_*.13/sc, 3.)), crack = abs(noise(vec2(a_*.16/sc+1.7*noise(vec2(z_*.05,1.)), z_*.035/sc))-.5);
      c *= (.42+.85*w+.55*bands)*mix(.74,1.,smoothstep(.0,.16,crack)); vec3 k = P/sc; n = normalize(n+.95*(vec3(cloud(k.yz*vec2(.12,.30)),cloud(k.xz*vec2(.12,.30)),cloud(k.xy*.16))-.47)); rough = .92; }
    else if (id == 4) { float k = fract(P.z/2.2+.3*noise(P.xy*.7)); c *= .62+.5*smoothstep(0.,.75,k)+.25*(noise(P.xy*2.+P.z)-.5); rough = .9; }
    else { vec2 al = normalize(vec2(-N.y,N.x)+1e-4); float x = id == 2 ? L.w*2000. : P.z, y = id == 2 ? dot(P.xy,vec2(.8,.6)) : dot(P.xy,al); float w_ = id == 2 ? 2.6 : 2.3, k = fract(x/w_), one = hash(vec2(floor(x/w_),float(id))), f_ = max(fwidth(x/w_),.001);
      float gap = (1.-smoothstep(.05,.05+f_*1.5+.03,min(k,1.-k)))*clamp(1.4-f_*2.5,0.,1.); c *= (.78+.40*one+.18*(noise(vec2(y*.35,x*2.4))-.5))*(1.-.62*gap); rough = .75; } }
  else if (pattern == 34) {                                                        // snow on hills and mountains, rock where it is steep. coat = ski slope, id = how much sun
    float slope = coat, seen = S.w, s = clamp(far/420.,.35,5.); coat = 0.; vec3 q = P/s;
    float w = cloud(q.xy*.045+q.z*.03), fine = cloud(q.xy*.21+q.z*.17), steep = N.z/length(N), away = smoothstep(900.,1700.,length(P.xy));
    float rock = smoothstep(.765,.720,steep-.035*away+(w-.47)*.42+(fine-.47)*.30)*smoothstep(75.,115.,P.z); rock *= .55+.45*smoothstep(.30,.55,cloud(vec2(q.x+q.y,q.z*3.)*.10));
    vec3 snow = c*(.90+.18*w)*mix(vec3(1.),vec3(.84,.90,.98),away), stone = c; if (rock > .01) stone = mix(vec3(.105,.100,.105), vec3(.25,.225,.205), fine)*(.55+.9*cloud(vec2((q.x-q.y)*.03,q.z*.32)));
    c = mix(snow, stone, rock); n = normalize(n+(rock > .1 ? .62*rock*(vec3(cloud(q.yz*.13),cloud(q.xz*.13+5.),cloud(q.xy*.13+9.))-.47) : mix(.16,.62,away)*(vec3(noise(q.yz*.12),noise(q.xz*.12),w)-.5)));
    if (slope > .01) { float side = atan(P.y,P.x)*length(P.xy)*.9, k = side/2.6, f = clamp(1.3-fwidth(k)*2.2,0.,1.); c *= 1.+slope*(.13*f*sin(k*6.283)-.05); n = normalize(n+slope*f*.16*cos(k*6.283)*normalize(vec3(-P.y,P.x,0.))); }
    if (far < 420.) { float g = hash(floor(P.xy*2.6)+floor(P.z*2.6)); shines += sunLight*.5*step(.9965,g)*smoothstep(420.,120.,far)*(1.-rock); }
    n = normalize(n-sun*max(dot(n,sun),0.)*(1.-seen)); }
  else if (pattern == 35) {                                                        // 0 firs under snow (red = how much of it), 1 walls of round logs, 3 blocks of snow
    if (id == 1) { float k = P.z/2.3, f = clamp(1.3-fwidth(k)*2.,0.,1.); vec2 q = vec2(dot(P.xy, normalize(vec2(-N.y,N.x)+1e-4)), k); float one = hash(vec2(floor(k),floor(q.x/17.+hash(vec2(floor(k),2.)))));
      c *= (.80+.40*one)*(.78+.44*cloud(vec2(q.x*.22,k*3.3)))*(1.-.62*f*smoothstep(.34,.5,abs(fract(k)-.5))); n = normalize(n+vec3(0.,0.,(fract(k)-.5)*1.1*f)); }
    else if (id == 3) { float k = P.z/4.4, m = atan(N.y,N.x)*3.3+.5*mod(floor(k),2.); vec2 e = .5-abs(fract(vec2(m,k))-.5); float f = clamp(1.4-far/500.,0.,1.); c *= .93+.10*hash(floor(vec2(m,k))); c = mix(c, vec3(.24,.40,.58), .75*f*(1.-smoothstep(.02,.085,min(e.x,e.y)))); }
    else { float s = clamp(far/380.,.5,4.), w = noise(P.xy*.62/s+P.z*.5/s)*.6+noise((P.xz+P.yy)*1.5/s)*.4; float white = smoothstep(.55,.67,C.r+(w-.5)*.8);
      c = mix(mix(vec3(.012,.060,.030),vec3(.040,.115,.035),C.g)*(.55+1.0*w), vec3(.55,.64,.77)*(.86+.22*w), white); leaf = .3; n = normalize(n+.5*(vec3(noise(P.yz*.9/s),noise(P.xz*.9/s),noise(P.xy*.9/s))-.5)); } }
  else if (pattern == 36) {                                                        // RACE TRACK: people on a stand. id = the row; colour = that of the seats
    vec2 q = vec2(dot(P.xy, normalize(vec2(-N.y,N.x)+1e-5)), P.z-8.-4.2*float(id)); float col = floor(q.x/2.1), one = hash(vec2(col, float(id)+3.)), two = hash(vec2(col+7., float(id)*1.7)), jump = one > .55 ? .5*abs(sin(now*(2.+3.*two)+one*40.)) : 0.;
    vec2 f = vec2((fract(q.x/2.1)-.5)*2.1+.25*(two-.5), q.y-jump); float e = max(fwidth(q.x), .03), k = clamp(1.35-e*.75, 0., 1.);
    float fan = hash(floor(vec2(q.x/27.+float(id)*.21, float(id)/5.)));                                                                  // friends sit together and wear the same colour
    vec3 shirt = two < .55 ? (fan < .24 ? vec3(.68,.035,.025) : fan < .46 ? vec3(.86,.50,.02) : fan < .70 ? vec3(.025,.13,.52) : fan < .85 ? vec3(.75) : vec3(.82,.24,.02)) : (one < .3 ? vec3(.70) : one < .45 ? vec3(.62,.04,.03) : one < .6 ? vec3(.80,.50,.04) : one < .72 ? vec3(.03,.16,.50) : one < .82 ? vec3(.03,.33,.30) : one < .9 ? vec3(.75,.24,.03) : vec3(.06,.06,.07));
    vec3 skin_ = mix(vec3(.58,.36,.25), vec3(.20,.11,.07), step(.7,hash(vec2(col,9.)))), seat = c*(.45+.35*smoothstep(0.,2.6,q.y)), man = seat;
    float body = (1.-smoothstep(.72-e*.5,.72+e*.5,abs(f.x)))*(1.-smoothstep(2.15,2.15+e,f.y)), head = 1.-smoothstep(.46-e*.5,.46+e*.5,length(f-vec2(0.,2.65))), arms = one > .78 ? (1.-smoothstep(.16,.16+e,abs(abs(f.x)-.80-.12*(f.y-2.))))*step(1.6,f.y)*(1.-smoothstep(3.5,3.5+e,f.y)) : 0.;
    man = mix(man, shirt*(.72+.28*smoothstep(.0,1.9,f.y)), max(body, arms*.9)); man = mix(man, f.y > 2.72+.2*(two-.5) ? (two > .6 ? shirt : vec3(.05,.03,.02)) : skin_, head);
    if (one > .93) man = seat; c = mix(mix(seat, shirt, .60)*.86, man, k); c *= .55+.45*smoothstep(0.,1.1,q.y); rough = .85; }
  else if (pattern == 37) {                                                        // RACE TRACK: things with a painted face. C.rg = the place on it (0 to 1), id = what: 0 the big screen, 1 squares, 10 glass, others arrows in changing colours
    vec2 u = C.rg, q = vec2(dot(P.xy, normalize(vec2(-N.y,N.x)+1e-5)), P.z); float e = max(fwidth(q.x), .02);
    if (id == 0) { float t = now*.9, y = max(.60-u.y, .004), z = .055/y, s = z*2.2+t*2.4, bend = .16*sin(t*.35)*z*z*.55+.03*sin(t*.5), x = (u.x-.5-bend*step(u.y,.60)), w = .62*y+.004;
      float hill = .60+.07*noise(vec2(u.x*5.+t*.12,1.))+.05*noise(vec2(u.x*13.+t*.12,4.)); c = u.y > hill ? mix(vec3(.42,.62,.85), vec3(.08,.28,.70), (u.y-.6)*2.5)+.45*smoothstep(.55,.8,cloud(u*vec2(4.,9.)+t*.03)) : vec3(.04,.14,.03);
      if (u.y < .60) { c = mix(vec3(.08,.24,.03), vec3(.13,.32,.05), step(.5,fract(s*.5))); if (abs(x) < w*1.18) c = fract(s) < .5 ? vec3(.75,.03,.02) : vec3(.85); if (abs(x) < w) c = vec3(.10,.105,.115)*(.9+.2*step(.5,fract(s*.5))); if (abs(x) < w*.03 && fract(s*.5) < .5) c = vec3(.8); }
      for (int i = 0; i < 2; i++) { float d = i == 0 ? .105 : .24, h = d*1.05; vec2 k = (u-vec2(.5+(i == 0 ? -.05+.05*sin(t*.6) : .05*sin(t*.8+2.))*1.4, .60-d-.02+.002*sin(t*17.)))/h*vec2(1.75,1.); vec3 a = i == 0 ? vec3(.03,.14,.62) : vec3(.85,.05,.03), b = vec3(.90,.60,.03);
        if (abs(k.x) < .95 && k.y > -.06 && k.y < .02) c *= .35; if (abs(abs(k.x)-.72) < .21 && k.y > -.02 && k.y < .50) c = vec3(.012); if (abs(k.x) < .50-.35*max(k.y,0.) && k.y > .06 && k.y < .62) c = a; if (abs(k.x) < .12 && k.y > .60 && k.y < .80) c = b;
        if (abs(k.x) < .74 && k.y > .60 && k.y < .72) c = b; if (abs(abs(k.x)-.74) < .05 && k.y > .34 && k.y < .74) c = a; if (abs(k.x) < .08 && k.y > .16 && k.y < .25) c = vec3(1.4,.08,.03); }
      if (u.x > .025 && u.x < .20 && u.y > .52 && u.y < .95) { float n_ = (u.y-.52)/.43*6., row = floor(n_); c *= .22; if (fract(n_) > .18) { if (u.x < .055) c = row == 5. ? vec3(.9,.6,.02) : row == 4. ? vec3(.8) : row == 3. ? vec3(.8,.05,.03) : row == 2. ? vec3(.03,.2,.8) : row == 1. ? vec3(.02,.5,.5) : vec3(.8,.3,.02); else if (u.x > .07 && u.x < .10+.085*hash(vec2(row,3.)) && fract(n_) > .42 && fract(n_) < .80) c = vec3(.75); } }
      vec2 led = abs(fract(q/.8)-.5); c *= 1.-.30*smoothstep(.36,.46,max(led.x,led.y))*clamp(1.-e*2.5,0.,1.); shines = c*1.15; c = vec3(.01); rough = .3; }
    else if (id == 1) { vec2 g = q/3.0, fw = fwidth(g)+.01, tri = clamp((abs(fract(g*.5)-.5)-.25)/fw*2., -1., 1.); c = mix(vec3(.02), vec3(.80), .5+.5*tri.x*tri.y); }
    else if (id == 10) { vec2 g = vec2(q.x/11.33, u.y*1.0); vec2 f = min(fract(g),1.-fract(g))*vec2(11.33,15.5); float bar_ = 1.-smoothstep(.35,.35+e,min(f.x,f.y)), on = hash(floor(g)); c = mix(vec3(.020,.045,.065), vec3(.70), bar_); vec2 w_ = vec2(fract(q.x/2.6)-.5, u.y*15.5-.2*hash(vec2(floor(q.x/2.6),1.))); float who = step(.45,hash(vec2(floor(q.x/2.6),7.)))*(1.-smoothstep(.18,.22,abs(w_.x)))*step(w_.y,4.6); shines = (1.-bar_)*(vec3(.30,.20,.10)*(.35+.9*step(.5,on))*smoothstep(1.05,.35,u.y)*(1.-.8*who)+vec3(1.1,.85,.5)*(smoothstep(.84,.86,u.y)-smoothstep(.90,.92,u.y))*step(.25,fract(q.x/11.33))*step(fract(q.x/11.33),.75)); glassy = 1.-bar_; rough = mix(.06,.5,bar_); }
    else if (id == 20) { float s = smoothstep(-.25,.25,sin(P.x*.045+P.y*.075+1.5*cloud(P.xy*.004))), f1 = clamp(1.4-fwidth(P.x)*.5-far/900.,0.,1.); c *= (.90+.20*s)*(.72+.56*cloud(P.xy*.03))*(1.+.5*f1*(noise(P.xy*.9)-.5)); float fl = noise(P.xy*.55+9.)*noise(P.xy*.05); c = mix(c, mix(vec3(.75,.60,.05),vec3(.75),step(.5,noise(P.xy*.02))), .8*smoothstep(.62,.68,fl)*clamp(1.3-far/1500.,0.,1.)); }
    else { float part = id == 7 ? 22. : id == 4 ? 40. : 46., i = floor(q.x/part), one = hash(vec2(i,float(id))), h = u.y; vec3 pal[6] = vec3[](vec3(.66,.030,.022), vec3(.022,.125,.52), vec3(.86,.52,.02), vec3(.02,.34,.33), vec3(.82,.24,.02), vec3(.78));
      int a = int(one*5.99), b = (a+2+int(hash(vec2(i,5.))*2.99))%6; if (id == 6) { a = 1; b = 2; } vec3 A = pal[a], B = pal[b]; float wide = id == 7 ? 8. : id == 6 ? 23. : 10., s = fract((q.x+abs(h-.5)*(id == 7 ? 0. : wide*.7)+(id == 7 ? P.z*.8 : 0.))/wide)*wide, soft = min(e, 3.);
      float m = smoothstep(0.,soft,s-wide*.52)*(1.-smoothstep(wide-soft,wide,s)); float x = q.x-i*part; bool plain = one > .62 && id != 7 && id != 6; c = mix(A, B, plain ? 0. : m);
      if (plain) { float r = abs(length(vec2(x-part*.5,(h-.5)*8.))-2.4)-.7; c = mix(A, B, max(1.-smoothstep(0.,soft,r), step(.0,abs(x-part*.5)-6.)*step(abs(x-part*.5),part*.38)*(1.-smoothstep(.10,.10+soft*.1,abs(h-.5)))));  }
      c = mix(c, vec3(.78), .9*max(step(h,.08),step(.92,h))); c = mix(c, vec3(.03), id == 4 ? 1.-smoothstep(.2,.2+soft,min(x,part-x)) : 0.); } }
  else if (pattern == 38) {                                                        // water: a stream (id 0 to 100, from bank to bank) or a fall (110 to 210); L.w = way along it
    float s = L.w*2500., u = S.w*255.; bool fall = u > 105.; u = fall ? (u-110.)/100. : u/100.; float side = min(u,1.-u), calm = clamp(1.2-far/700.,.15,1.);
    if (fall) { float x = u*13., v = s*.017; float a = noise(vec2(x*1.1,v*1.3-now*1.5)), b = noise(vec2(x*3.1+7.,v*2.6-now*2.4)), d = noise(vec2(x*7.+3.,v*5.-now*3.9)); float w = a*.45+b*.35+d*.20;
      c = mix(vec3(.10,.24,.25), vec3(.80,.86,.86), smoothstep(.26,.66,w-.06+.16*smoothstep(120.,230.,s))); c *= .80+.30*b; if (side < .16*a+.05*b-.02) discard; n = normalize(n+.30*(vec3(b,a,d)-.5)); rough = .4; leaf = .2; }
    else { float x = (u-.5)*52.; vec2 q = vec2(s*.055-now*1.1, x*.14); float a = noise(q*2.), b = noise(q*4.7+5.), d = noise(vec2(s*.26-now*2.6,x*.85)), steep = smoothstep(.05,.42,1.-n.z);
      vec3 deep = mix(vec3(.018,.105,.090), vec3(.10,.26,.17), smoothstep(.30,.02,side)+.25*a); float foam = steep*smoothstep(.22,.62,a*.4+b*.35+d*.45)*1.1 + smoothstep(.13,.0,side)*smoothstep(.40,.62,b*.6+d*.5) + smoothstep(.60,.76,a*.55+d*.5)*.45 + smoothstep(170.,60.,s)*smoothstep(.35,.62,b*.5+d*.5);
      c = mix(deep, vec3(.78,.84,.82), clamp(foam,0.,1.)); rough = mix(.07,.5,clamp(foam,0.,1.)); glassy = .75*(1.-clamp(foam,0.,1.)); n = normalize(n+calm*vec3((a-.5)*.30+(d-.5)*.16,(b-.5)*.30-(d-.5)*.10,0.)); } }
  else if (pattern == 39) {                                                        // jungle: 1 leaves, 2 old blocks with moss, 3 carved stone with moss, 4 bark, 5 rock of the cliff, 6 a forest far away
    vec3 up = normalize(N); float away = length(P.xy);
    if (id == 1 || id == 6 || id == 7) { if (id == 7 && abs(dot(up,v)) < .75*noise(P.yz*.16+P.x*.13)*noise(P.xy*.30+P.z*.27)+.10) discard; vec3 q = P/(id == 6 ? clamp(away/170.,6.,15.) : clamp(away/300.,1.,3.)); float w = noise(q.xy*1.3+q.z*.9)*.50+noise((q.xz+q.yy)*.65+3.)*.62; if (id == 6) w = .55*w+.65*smoothstep(.30,.72,noise(q.xy*.42+q.z*.33)*.6+noise((q.yz+q.xx)*.31)*.4); c *= .16+1.48*w; leaf = .5; if (id != 6) shines = c*sunLight*vec3(1.05,1.2,.45)*.30*max(-dot(n,sun),0.); if (id != 1 || far < 420.) n = normalize(n+(id == 6 ? .9 : .5)*(vec3(noise(q.yz*1.5),noise(q.xz*1.5),noise(q.xy*1.5))-.5)); if (id == 6) c *= .7+.6*cloud(P.xy*.006); }
    else { float big = cloud(P.xy*.031+P.z*vec2(.023,.041)+2.), fine = noise(P.xy*1.3+P.z*1.1)*.5+noise((P.xz+P.yy)*.62)*.5, near_ = clamp(1.3-far/520.,0.,1.), moss = smoothstep(.36,.60,big*.74+.30*up.z+.14*fine);
      if (id == 2) { vec2 q = abs(up.z) > .6 ? P.xy : vec2(dot(P.xy,normalize(vec2(-up.y,up.x)+1e-5)),P.z); vec2 g = q/vec2(19.,8.5); g.x += .5*mod(floor(g.y),2.)+.35*hash(vec2(floor(g.y),4.)); vec2 e = abs(fract(g)-.5); float one = hash(floor(g)+7.), gap = max((e.x-.5)*19.,(e.y-.5)*8.5), wide = max(fwidth(q.x)+fwidth(q.y),.15);
        gap = smoothstep(-.35-wide,-.10,gap)*clamp(1.5-wide*.45,0.,1.); c *= (.70+.46*one)*(.72+.52*fine)*(.62+.75*big); c = mix(c, c*vec3(.30,.32,.22), .75*gap); moss = max(moss, gap*.55*step(.45,big)); n = normalize(n+near_*.10*(vec3(one,hash(floor(g)+3.),.5)-.5)); }
      else if (id == 3) { float drip = noise(vec2(atan(P.y,P.x)*160., P.z*.045)); c *= (.72+.52*fine)*(.80+.30*big); c *= 1.-.22*smoothstep(.55,.85,drip)*(1.-up.z); moss *= .80; n = normalize(n+near_*.22*(vec3(noise(P.yz*1.9),noise(P.xz*1.9),noise(P.xy*1.9))-.5)); }
      else if (id == 4) { float a = noise(vec2(dot(P.xy,normalize(vec2(-up.y,up.x)+1e-4))*1.1, P.z*.10)), b = noise(vec2(dot(P.xy,vec2(.7,-.7))*.5, P.z*.05)); c *= (.45+.75*a)*(.70+.6*b); moss *= .75*smoothstep(95.,10.,P.z)+.25; n = normalize(n+near_*.5*vec3(a-.5,b-.5,0.)); }
      else { float band = noise(vec2(P.z*.16+big*4., 3.)), w = cloud(P.xy*.05+P.z*vec2(.02,.09)); c *= (.45+.75*w)*(.72+.55*band); vec3 q = P*.13; n = normalize(n+.60*(vec3(noise(q.yz)+.5*noise(q.zy*2.7),noise(q.xz)+.5*noise(q.zx*2.7),noise(q.xy)+.5*noise(q.yx*2.7))-.75)); moss = smoothstep(.36,.60,big*.60+.42*up.z+.12*fine); }
      vec3 green = mix(vec3(.050,.105,.014), vec3(.13,.21,.022), fine)*(.65+.7*big); c = mix(c, green, .88*moss); rough = mix(rough,.95,moss); leaf = .15*moss; } }
  else if (pattern == 40) {                                                        // CITY: fronts of houses. L.w, S.x = column and storey, C.a, S.y = how large a window field is, id = 32 * kind + number: 0 brick loft, 1 stone, 2 glass, 3 tall piers, 4 painted house, 5 bands of glass, 6 far away, 7 shop
    #define AA(v,e,w) clamp(((v)-(e))/(w)+.5,0.,1.)
    #define REC(v,a,b,w) (AA(v,a,w)*AA(b,v,w))
    vec2 cell = vec2(C.a,S.y)*25.5, g = vec2(L.w*255.9921875, S.x*255.), fw = max(fwidth(g),1e-4), i = floor(g), f = fract(g), q = g*cell; int sty = id/32; float sd = float(id%32), one = hash(i+sd*3.7), two = hash(i*1.3+sd+11.), night_ = step(.02,litShare);
    float k = clamp(1.7-max(fw.x,fw.y)*2.2,0.,1.), close_ = clamp(1.4-far/420.,0.,1.), dirt = cloud(q*.045+sd); coat = 0.; metal = 0.; rough = .86; c *= .80+.36*dirt; vec3 wall_ = c, trim = min(c*1.5+.10,vec3(.70)), pane = vec3(.020,.032,.042);
    vec2 lo = vec2(.2), hi = vec2(.8), bars = vec2(1.); float edge = .07;
    if (sty == 0) { lo = vec2(.11,.17); hi = vec2(.89,.86); bars = vec2(4.,3.); vec2 br = vec2(q.x/1.7+.5*mod(floor(q.y/.62),2.), q.y/.62), be = abs(fract(br)-.5); c *= 1.-close_*(.30*step(.41,max(be.x*.94,be.y*.92))-.16*(hash(floor(br))-.4)); trim = vec3(.44,.39,.32); }
    else if (sty == 1) { lo = vec2(.27,.18); hi = vec2(.73,.85); bars = vec2(2.,2.); vec2 b2 = abs(fract(vec2(q.x/5.+.5*mod(floor(q.y/2.6),2.),q.y/2.6))-.5); c *= 1.-.20*close_*step(.46,max(b2.x*1.02,b2.y)); edge = .10; }
    else if (sty == 2) { lo = vec2(.035,.03); hi = vec2(.965,.80); trim = c*1.3; edge = .0; pane = c*.32; c = mix(c*.65, vec3(.60), .25*step(.94,f.y)); }
    else if (sty == 3) { lo = vec2(.24,.26); hi = vec2(.76,.94); edge = 0.; bars = vec2(2.,1.); float pier = REC(f.x,.20,.80,fw.x); vec3 metal_ = mix(vec3(.42,.22,.05), vec3(.03,.22,.22), step(.5,fract(sd*.37))); float zig = step(.5,fract((f.y+abs(f.x-.5)*.55)*7.)); c = mix(c*(.95+.1*step(.5,f.x)), mix(c*.42, metal_, .35+.5*zig*k), pier*(1.-smoothstep(.22,.26,f.y))); c = mix(c, c*.45, pier*step(.26,f.y)); }
    else if (sty == 4) { lo = vec2(.33,.20); hi = vec2(.67,.82); bars = vec2(2.,3.); trim = vec3(.66,.63,.56); float sh_ = (REC(f.x,.15,.285,fw.x)+REC(f.x,.715,.85,fw.x))*REC(f.y,.17,.85,fw.y); vec3 paint_ = fract(sd*.29) < .33 ? vec3(.02,.17,.20) : fract(sd*.29) < .66 ? vec3(.42,.05,.03) : vec3(.06,.18,.07); c = mix(c, paint_*(.75+.35*step(.4,fract(f.y*16.))), sh_*k);
      if (two > .45) { float fl = REC(f.x,.27,.73,fw.x)*REC(f.y,.05,.20,fw.y); vec3 bloom = hash(floor(q*1.6)) > .55 ? (fract(sd*.61+two) > .5 ? vec3(.75,.06,.04) : vec3(.85,.50,.04)) : vec3(.07,.20,.03); c = mix(c, f.y < .10 ? vec3(.22,.10,.04) : bloom, fl*k); } }
    else if (sty == 5) { lo = vec2(-.1,.30); hi = vec2(1.1,.86); bars = vec2(2.,1.); trim = vec3(.62); edge = .05; }
    else if (sty == 6) { float m = fract(sd*.31); lo = m < .33 ? vec2(.28,.20) : m < .66 ? vec2(.0,.30) : vec2(.30,.0); hi = m < .33 ? vec2(.72,.80) : m < .66 ? vec2(1.,.82) : vec2(.80,1.); edge = 0.; pane = c*.22+vec3(.02,.035,.05); }
    else { lo = vec2(.045,.10); hi = vec2(.955,.86); trim = vec3(.05,.05,.055); edge = .02; }
    vec2 area = clamp(hi,0.,1.)-clamp(lo,0.,1.); float w = REC(f.x,lo.x,hi.x,fw.x)*REC(f.y,lo.y,hi.y,fw.y); if (sty == 0) w *= clamp((.52-length(vec2((f.x-.5)*.62, max(f.y-.52,0.)*1.25)))/max(fw.y,.01)+.5,0.,1.);
    float ring_ = edge > 0. ? REC(f.x,lo.x-edge,hi.x+edge,fw.x)*REC(f.y,lo.y-edge,hi.y+edge*(sty==0?1.6:1.),fw.y) : 0.; vec2 m_ = (f-lo)/(hi-lo), mb = abs(fract(m_*bars)-.5), mw = max(fw/(hi-lo)*bars,.001);
    float bar_ = bars.x+bars.y > 2.5 ? max(clamp((mb.x-.5+.05*bars.x*.5)/mw.x+.5,0.,1.), clamp((mb.y-.5+.05*bars.y*.5)/mw.y+.5,0.,1.))*clamp(1.5-max(mw.x,mw.y)*2.,0.,1.) : 0.; w = mix(area.x*area.y, w*(1.-bar_), k);
    c = mix(c, trim*(.85+.25*dirt), ring_*k*.9); if (sty < 2 || sty == 4) c *= 1.-.45*k*REC(f.x,lo.x-edge,hi.x+edge,fw.x)*REC(f.y,lo.y-edge-.07,lo.y-edge,fw.y);                                                  // the sill throws a shadow
    float blind = sty == 7 || sty == 2 ? 0. : (one > .45 ? step(1.-(one-.45)*1.3, m_.y) : 0.)*k; vec3 cloth_ = mix(vec3(.46,.40,.30), vec3(.30,.36,.36), step(.5,two)); float deep_ = 1.-.55*k*max(smoothstep(.80,1.,m_.y), smoothstep(.12,.0,m_.x));
    c = mix(c, mix(pane,cloth_*.7,blind)*deep_, w); rough = mix(rough,.10,w); glassy = w*(1.-.8*blind);
    vec2 gi = floor((i+vec2(sd,3.*hash(vec2(i.y,sd))))/vec2(3.,1.)); float grp = hash(gi+sd*5.1), on = sty == 7 ? 1. : grp > .54 ? step(.14,one) : step(.92,two); vec3 lamp_ = mix(vec3(1.45,.70,.22), vec3(1.25,.88,.50), hash(gi+2.));
    if (sty == 2) { n = normalize(n+.030*(vec3(one,two,hash(i+5.))-.5)); }
    vec3 way = -v, T = normalize(vec3(-N.y,N.x,1e-5)); vec3 in_ = vec3(.4);
    if (k > .02 && far < 900.) in_ = roomBehind(clamp(m_,0.,1.)*cell*(hi-lo), cell*(hi-lo), vec3(dot(way,T),way.z,-dot(way,N)), dot(i,vec2(3.,17.))+sd, 1.);
    float glow_ = sty == 7 ? 1.25 : (.55+.75*two)*(blind > .5 ? .55 : 1.); vec3 lit_ = mix(vec3(.62), in_*1.9, clamp(k*2.,0.,1.)*(1.-blind)); shines = w*(lit_*lamp_*glow_*on*night_ + in_*(sty == 7 ? vec3(.75,.60,.42) : vec3(.10))*(1.-night_)*k*(1.-blind));
    if (sty == 6) shines *= vec3(.74,.64,.52);
    shines += night_*(1.-w)*wall_*vec3(1.,.66,.34)*(.42*exp(-P.z/26.)+.035)*step(length(P.xy),960.);                                                                                                               // the lamps of the street on the walls
    if (sty == 2 && mirrors > .5) { float nv_ = max(dot(n,v),0.); shines += w*textureLod(env, reflect(-v,n), .4).rgb*(.42+.5*pow(1.-nv_,3.))*(night_ > .5 ? .5 : 1.); glassy = 0.; } }
  else if (pattern == 41) {                                                        // CITY: painted things. L.w, S.x = the place on it, C = its colour, id = what: 0 to 3 big pictures, 4 lamps of the theatre, 5 train, 6 stripes, 7 bus, 8 clock, 9 falling water, 10 squares, 11 steel with rivets, 12 roof of glass, 13 quay, from 64 on signs of shops
    vec2 g = vec2(L.w*255.9921875, S.x*255.), fw = max(fwidth(g),1e-4), i = floor(g), f = fract(g); float night_ = step(.02,litShare), k = clamp(1.6-max(fw.x,fw.y)*2.,0.,1.); vec3 own = c; rough = .5; coat = 0.;
    if (id < 4) { vec2 u = vec2((g.x-.5)*1.7, g.y-.5); float e = max(fw.y*1.2,.004);
      #define DOT(p,r) clamp(((r)-length(p))/e+.5,0.,1.)
      if (id == 0) { c = mix(vec3(.90,.42,.06), vec3(.05,.34,.48), smoothstep(-.1,.5,u.y)); c = mix(c, vec3(1.,.82,.35), DOT(u-vec2(.25,.08),.19)); float h1 = .05-.55*abs(u.x+.28)+.03*sin(u.x*40.), h2 = -.10-.35*abs(u.x-.40)+.02*sin(u.x*31.); c = mix(c, vec3(.05,.17,.27), AA(h1,u.y,e)); c = mix(c, vec3(.80), AA(h1,u.y,e)*AA(u.y,-.07+.02*sin(u.x*70.),e)); c = mix(c, vec3(.02,.10,.15), AA(h2,u.y,e)); c = mix(c, vec3(.02,.30,.28)+.10*step(.75,noise(vec2(u.x*9.,u.y*70.+now*.6))), AA(-.27,u.y,e));
        vec2 b = u-vec2(-.12+.08*sin(now*.12),-.27); c = mix(c, vec3(.62,.05,.03), REC(b.x,-.12+b.y*-.4,.12+b.y*.4,e)*REC(b.y,-.03,.02,e)); c = mix(c, vec3(.88), AA(.13-b.y*.62,b.x,e)*AA(b.x,.005,e)*AA(b.y,.03,e)); c = mix(c, vec3(.88,.50,.04), AA(b.x,-.09+b.y*.42,e)*AA(-.005,b.x,e)*AA(b.y,.03,e)); }
      else if (id == 1) { float a = atan(u.y,u.x); c = mix(vec3(.02,.36,.38), vec3(.03,.44,.44), step(0.,sin(a*14.+now*.15))); vec2 b = u-vec2(.02,-.02); float r_ = length(b); c = mix(c, vec3(.88,.32,.02), DOT(b,.36)); c = mix(c, vec3(.92,.80,.55), DOT(b,.325)); float seg = abs(fract(atan(b.y,b.x)/.6283)-.5); c = mix(c, vec3(.92,.42,.03), DOT(b,.295)*AA(r_,.03,e)*AA(.5-.012/max(r_,.03),seg,e*2.)); vec2 l = mat2(.8,.6,-.6,.8)*(b-vec2(.30,.34)); c = mix(c, vec3(.05,.28,.05), DOT(l*vec2(1.,2.3),.17)); c = mix(c, vec3(.90,.88,.80), max(DOT(u-vec2(-.60,.26),.035),DOT(u-vec2(-.66,.12),.02))+DOT(u-vec2(.66,-.28),.03)); }
      else if (id == 2) { c = mix(vec3(.88,.62,.16), vec3(.92,.76,.40), smoothstep(-.3,.4,u.y)); c = mix(c, vec3(.90,.87,.78), max(DOT(u-vec2(-.55,.28),.09),max(DOT(u-vec2(-.44,.30),.12),DOT(u-vec2(-.32,.27),.08)))); vec2 b = u-vec2(.05,.02+.015*sin(now*.8)); float body = DOT(b*vec2(.62,1.)+vec2(0.,.35*b.x*b.x),.24); c = mix(c, vec3(.02,.15,.36), body); c = mix(c, vec3(.75,.77,.75), body*AA(-.06-.5*b.x*b.x,b.y,e)*(.8+.2*step(.35,fract(b.x*18.)))); vec2 t = b-vec2(.44,.10); c = mix(c, vec3(.02,.15,.36), max(DOT(mat2(.7,.7,-.7,.7)*t*vec2(1.,2.6),.15), DOT(mat2(.7,-.7,.7,.7)*(t-vec2(.02,.03))*vec2(1.,2.6),.15))); c = mix(c, vec3(.9), DOT(b-vec2(-.24,.04),.028)); c = mix(c, vec3(.01), DOT(b-vec2(-.245,.04),.014));
        for (int j=0;j<3;j++) c = mix(c, vec3(.02,.42,.50), DOT(b-vec2(-.10+.07*float(j-1)*1.6,.33+.04*float(j==1)),.03)); float sea = -.27+.035*sin(u.x*17.+now*.9); c = mix(c, vec3(.02,.38,.46), AA(sea,u.y,e)); c = mix(c, vec3(.02,.24,.36), AA(-.36+.03*sin(u.x*14.-now*.7+1.),u.y,e)); }
      else { c = mix(vec3(.62,.08,.04), vec3(.80,.20,.04), smoothstep(-.4,.4,u.y+.3*u.x)); vec2 b = mat2(.88,.47,-.47,.88)*(u-vec2(.0,.02)); c = mix(c, vec3(.95,.70,.12), AA(.09+.02*sin(now*9.),abs(b.x)+(-.24-b.y)*.42,e)*AA(-.22,b.y,e)); c = mix(c, vec3(.88,.87,.82), DOT(b*vec2(1.,.42),.13)*AA(b.y,-.24,e)); c = mix(c, vec3(.02,.28,.34), DOT(b*vec2(1.,.42),.13)*AA(b.y,.14,e)); c = mix(c, vec3(.02,.28,.34), AA(.24+min(0.,(b.y+.05))*-.0,abs(b.x),e)*AA(-.10-.9*abs(b.x)+.07,b.y,e)*AA(b.y,-.30+.2*abs(b.x)-.05,e)*AA(abs(b.x),.10,e)); c = mix(c, vec3(.05,.12,.20), DOT(b-vec2(0.,.06),.055)); c = mix(c, vec3(.95,.80,.40), max(DOT(u-vec2(-.6,.25),.02),max(DOT(u-vec2(.62,.05),.025),max(DOT(u-vec2(.45,-.32),.018),DOT(u-vec2(-.45,-.2),.022))))); }
      float rim = REC(g.x,.015,.985,fw.x)*REC(g.y,.025,.975,fw.y); c = mix(vec3(.55), c, rim); shines = c*(night_ > .5 ? .62 : .10); rough = .4; }
    else if (id == 4) { float r = length(f-.5), run = .45+.55*step(.5,fract((i.x+i.y)/4.-now*.9)); float b = clamp((.30-r)/fw.x+.5,0.,1.)*k+.28*(1.-k); shines = vec3(1.7,1.15,.45)*b*run*(night_ > .5 ? 1.35 : .75)+own*exp(-r*3.)*.7*night_; c = mix(own, vec3(.8,.6,.3), b); rough = .35; }
    else if (id == 5 || id == 7) { bool bus = id == 7; float door = step(.5,fract(i.x*.5+.25))*(bus ? 0. : 1.); vec2 lo = door > .5 ? vec2(.22,.36) : vec2(.09,.44), hi = door > .5 ? vec2(.78,.84) : vec2(.91,.82); if (bus) { lo.y = .50; hi.y = .84; } float w = REC(f.x,lo.x,hi.x,fw.x)*REC(g.y,lo.y,hi.y,fw.y); vec3 body = g.y > .90 || (g.y > .22 && g.y < .32) ? vec3(.78,.75,.66) : own; if (bus && g.y > .10 && g.y < .42) body = mix(body, vec3(.86,.55,.05), step(.5,fract(g.x*.5+g.y*1.2))*step(.16,g.y)*step(g.y,.36)); if (g.y < .07) body = vec3(.05); c = body*(.92+.12*noise(g*9.)); if (door > .5) c *= 1.-.6*max(REC(f.x,.08,.12,fw.x)+REC(f.x,.88,.92,fw.x),REC(f.x,.485,.515,fw.x))*step(.10,g.y)*k; c = mix(c, vec3(.02,.03,.04), w); glassy = w; rough = mix(.3,.08,w); coat = .6*(1.-w); float who = step(length((f-vec2(.35+.3*hash(i),.50))*vec2(1.6,1.)),.13)*step(.4,hash(i+4.)); shines = w*vec3(1.5,1.05,.55)*(1.-.8*who)*(night_ > .5 ? .95 : .10); }
    else if (id == 6) { float s = abs(fract(g.x)-.5)-.25; c = mix(own, vec3(.80,.77,.70), mix(.5, clamp(s/fw.x+.5,0.,1.), k)); c *= .82+.22*noise(P.xy*.9+P.z); rough = .85; leaf = .3; shines = c*vec3(1.,.72,.40)*.10*night_; }
    else if (id == 8) { vec2 u = (g-.5)*2.; float r = length(u), e = fw.x*2.; c = vec3(.86,.83,.74); float a = atan(u.x,u.y), t = abs(fract(a/6.28318*12.+.5)-.5)/12.*6.28*r, h_ = now*.0004+5.29, m_ = fract(now/600.+.20)*6.28318; vec2 dm = vec2(sin(m_),cos(m_)), dh = vec2(sin(h_),cos(h_)); float hands = max(AA(.045,abs(dot(u,vec2(dm.y,-dm.x))),e)*REC(dot(u,dm),-.12,.74,e), AA(.065,abs(dot(u,vec2(dh.y,-dh.x))),e)*REC(dot(u,dh),-.10,.50,e));
      c = mix(c, vec3(.03,.05,.08), max(hands, AA(.035,t,e)*REC(r,.70,.88,e))); c = mix(c, vec3(.50,.29,.05), AA(r,.93,e)); if (r > 1.) c = own; shines = c*(night_ > .5 ? .95*step(r,.93) : .06); }
    else if (id == 9) { float a = noise(vec2(g.x*5.,g.y*3.+now*4.)), b = noise(vec2(g.x*13.,g.y*7.+now*7.)); c = mix(vec3(.22,.42,.48), vec3(.86,.90,.90), smoothstep(.30,.65,a*.6+b*.5)); n = normalize(n+.6*(vec3(a,b,a*b)-.35)); rough = .15; leaf = .5; shines = c*(night_ > .5 ? vec3(.42,.31,.17) : vec3(.06)); }
    else if (id == 10) { vec2 t = clamp((abs(fract(g*.5)-.5)-.25)/fw*2.,-1.,1.); c = mix(own, vec3(.80), .5+.5*t.x*t.y*k); rough = .3; }
    else if (id == 11) { float rv = REC(f.x,.42,.58,fw.x)*max(REC(f.y,.08,.18,fw.y),REC(f.y,.82,.92,fw.y))*k; float rust = smoothstep(.52,.75,cloud(P.xy*.07+P.zz*vec2(.13,.06))); c = mix(own*(.85+.3*noise(P.xy*.5+P.z*.4)), vec3(.20,.085,.035), .55*rust); c = c*(1.-.4*k*step(f.x,.05))+.12*rv; rough = .5; }
    else if (id == 12) { float b = max(1.-REC(f.x,.06,.94,fw.x), 1.-REC(f.y,.06,.94,fw.y)); b = mix(.2,b,k); c = mix(vec3(.05,.12,.13), own, b); glassy = 1.-b; rough = mix(.08,.5,b); shines = (1.-b)*vec3(1.30,.68,.23)*(night_ > .5 ? (.35+.5*hash(i))*(.75+.5*noise(P.xy*.13+P.z*.2)) : .07); }
    else if (id == 13) { vec2 z = vec2(g.x+.5*mod(i.y,2.),g.y), e = abs(fract(z)-.5); c *= (.70+.5*hash(floor(z)))*(1.-.45*step(.46,max(e.x,e.y))*k); }
    else if (id == 14) { float t_ = now*.35, a = cloud(P.xy*vec2(.016,.034)+vec2(t_*.5,-t_)), b = cloud(P.yx*vec2(.052,.021)-t_*.7+7.), d = noise(P.xy*vec2(.11,.23)+t_*2.), s = clamp(1.3-far/1600.,.2,1.); n = normalize(vec3((a-.47)*.55*s+(d-.5)*.10*s,(b-.47)*.75*s+(d-.5)*.16*s,1.)); float crest = smoothstep(.60,.72,a*.55+b*.45+.14*(d-.5));
      c = mix(vec3(.006,.085,.125), vec3(.020,.235,.250), smoothstep(.34,.62,a*.6+b*.4)); c = mix(c, vec3(.60,.70,.70), (night_ > .5 ? .0 : .26)*crest); rough = night_ > .5 ? .42 : .16; glassy = night_ > .5 ? .25 : .5; if (night_ > .5) { c *= .45; float col_ = noise(vec2(P.x/P.y*62.,3.)), br_ = smoothstep(.34,.66,noise(vec2(P.x/P.y*24.,log(P.y)*10.-t_))); shines = vec3(1.,.50,.14)*.62*smoothstep(.48,.80,col_)*br_*smoothstep(360.,900.,P.y); } }
    else { int s = id-64; vec2 u = (g-.5)*2.; float e = fw.x*2.+.01; vec3 ink_ = vec3(.88,.85,.76); float a = 0.;                                      // what a shop sells: 0 cup, 1 bread, 2 fish, 3 flower, 4 book, 5 scissors, 6 star, 7 ice, 8 note, 9 key
      #define DT(p,r) clamp(((r)-length(p))/e+.5,0.,1.)
      #define BX(p,s) (AA((s).x,abs((p).x),e)*AA((s).y,abs((p).y),e))
      if (s == 0) { a = BX(u-vec2(-.08,-.08),vec2(.36,.28)); a = max(a, DT(u-vec2(.34,-.05),.24)*(1.-DT(u-vec2(.34,-.05),.13))); a = max(a, BX(u-vec2(-.05,-.50),vec2(.55,.05))); for (int j=0;j<3;j++) a = max(a, AA(.045,abs(u.x+.30-.22*float(j)-.05*sin(u.y*14.)),e)*REC(u.y,.30,.60,e)); }
      else if (s == 1) { a = DT(u*vec2(.72,1.6),.48); for (int j=0;j<3;j++) a *= 1.-AA(.045,abs(u.x-.28*float(j-1)+.3*(u.y)),e)*AA(u.y,-.1,e); }
      else if (s == 2) { a = max(DT((u+vec2(.12,0.))*vec2(.75,1.5),.42), AA(abs(u.x-.36)*1.,abs(u.y)*1.1,e)*REC(u.x,.38,.68,e)); a *= 1.-DT(u+vec2(.42,-.07),.06); }
      else if (s == 3) { for (int j=0;j<6;j++) { float t = float(j)*1.0472; a = max(a, DT(u-vec2(0.,.12)-.30*vec2(cos(t),sin(t)),.20)); } a *= 1.-DT(u-vec2(0.,.12),.13); a = max(a, BX(u-vec2(0.,-.55),vec2(.05,.22))); }
      else if (s == 4) { a = AA(.55,abs(u.x),e)*AA(.40-.12*abs(sin(u.x*5.6)),abs(u.y),e)*(1.-AA(.035,abs(u.x),e)); }
      else if (s == 5) { vec2 z = vec2(abs(u.x),u.y); a = DT(z-vec2(.28,-.42),.22)*(1.-DT(z-vec2(.28,-.42),.11)); a = max(a, AA(.07,abs(z.x*.92-abs(u.y+.12)*.42),e)*REC(u.y,-.26,.66,e)); }
      else if (s == 6) { float t = atan(u.x,u.y), z = abs(fract(t/1.25664+.5)-.5)*1.25664; a = AA(.29/cos(1.0-z)*.95,length(u)*.86,e); }
      else if (s == 7) { a = max(DT(u-vec2(0.,.30),.30), AA(.30*(u.y+.68)/.80,abs(u.x),e)*REC(u.y,-.68,.10,e)*(.55+.45*step(.35,fract((u.x+u.y)*6.)))); }
      else if (s == 8) { a = max(DT((u-vec2(-.20,-.38))*vec2(.85,1.15),.20), max(BX(u-vec2(-.02,.10),vec2(.045,.48)), BX(u-vec2(.16,.48+.12*(.16-u.x)),vec2(.20,.10)))); }
      else { a = max(DT(u-vec2(-.35,0.),.28)*(1.-DT(u-vec2(-.35,0.),.13)), max(BX(u-vec2(.25,0.),vec2(.38,.07)), max(BX(u-vec2(.40,-.14),vec2(.06,.12)),BX(u-vec2(.58,-.12),vec2(.05,.14))))); }
      c = mix(own, ink_, a); c = mix(c, ink_, .9*(1.-REC(g.x,.06,.94,fw.x)*REC(g.y,.06,.94,fw.y))); shines = night_*mix(own*1.5, vec3(1.35,1.05,.62), a)*.95; rough = .35; } }
  else if (pattern == 42) { give(spaceSky(normalize(P-eye)), fade); return; }      // SPACE: the sky with its worlds
  else if (pattern == 43) {                                                        // SPACE: things with a painted face. L.w and C.a = the place on the plate (0 to 1). id 0 plates, 1 windows, 2 solar cells, 3 rock, 4 crystal, 5 stripes, 6 vent, 7 fire, 8 arrows, 9 foil, 10 a lamp that blinks
    vec2 u = vec2(L.w, C.a), fw = max(fwidth(u), vec2(1e-4)); float seed = hash(floor(C.rg*255.+.5)+float(id)*3.); coat = 0.;
    vec3 T = normalize(cross(vec3(.013,.017,1.), n)), B = cross(n,T);
    if (id == 0) { coat = .35; vec2 k = u, fk = fw; if (seed > .62) { k.x = fract(u.x*2.); fk.x *= 2.; } else if (seed > .36) { k.y = fract(u.y*2.); fk.y *= 2.; } else if (seed < .12) { k = fract(u*2.); fk *= 2.; }
      float show = clamp(1.4-max(fk.x,fk.y)*3.,0.,1.); vec2 e = min(k,1.-k); vec2 w_ = max(fk*.8, vec2(.018)); float seam = 1.-smoothstep(0.,1.,min(e.x/w_.x,e.y/w_.y)*.8); 
      vec2 up_ = smoothstep(vec2(.0),vec2(.09),k)-smoothstep(vec2(.91),vec2(1.),k); vec2 slope = vec2(1.-smoothstep(.0,.07,k.x)-1.+smoothstep(.93,1.,k.x)+0., 1.-smoothstep(.0,.07,k.y)-1.+smoothstep(.93,1.,k.y)); slope = vec2(smoothstep(.93,1.,k.x)-1.+smoothstep(0.,.07,k.x), smoothstep(.93,1.,k.y)-1.+smoothstep(0.,.07,k.y)); n = normalize(n+(T*slope.x+B*slope.y)*.22*show);
      vec2 rv = abs(fract(k*vec2(5.))-.5); float bolt = (1.-smoothstep(.10,.10+fk.x*5.,length(rv)))*step(min(e.x,e.y),.2)*step(.0,.2-min(e.x,e.y))*clamp(1.2-max(fk.x,fk.y)*16.,0.,1.);
      float dirt = cloud(vec2(dot(P,T),dot(P,B))*.09+seed*9.), run = noise(vec2(dot(P,T)*1.1,P.z*.10)); c *= (.80+.26*seed)*(.76+.46*dirt)*(.92+.14*run); float worn = smoothstep(.62,.74,dirt+.10*seam); c = mix(c, vec3(.33,.34,.35), worn*.30);
      if (seed > .80 && seed < .88) { vec2 h = abs(k-.5); float slat = step(h.x,.30)*step(h.y,.28); c *= 1.-slat*(.75-.45*smoothstep(.3,.6,fract(k.y*9.)))*show; }                                                          // a small grille
      if (seed > .94) { float on = step(abs(k.y-.5),.10)*step(abs(k.x-.5),.34); shines = mix(vec3(2.2,1.45,.55),vec3(.5,1.7,2.1),step(.97,seed))*on*mix(.35,1.,show); }                                                    // a window with light
      c *= 1.-.72*seam*mix(.45,1.,show); c *= 1.-.35*bolt; rough = clamp(rough+.22*(dirt-.5)+.3*worn,.08,1.); }
    else if (id == 1) { vec2 g = u*vec2(4.,1.), fg = fw*vec2(4.,1.), f = fract(g); vec2 lo = vec2(.16,.20), hi = vec2(.84,.80), s = min(fg*.7+.01,.5); vec2 in_ = smoothstep(lo-s,lo+s,f)*(1.-smoothstep(hi-s,hi+s,f)); float w = mix(in_.x*in_.y,.4,smoothstep(.5,1.2,fg.x)), one = hash(vec2(floor(g.x),seed*91.)); c = mix(vec3(.52,.51,.49), vec3(.02,.03,.04), w); shines = w*mix(vec3(1.9,1.25,.50), vec3(.9,1.5,1.7), step(.75,one))*(.25+1.1*step(.25,one)*one); glassy = w; rough = mix(.45,.1,w); }
    else if (id == 2) { vec2 g = u*vec2(6.,5.), fg = fw*vec2(6.,5.), f = abs(fract(g)-.5); float show = clamp(1.3-max(fg.x,fg.y)*1.3,0.,1.), line_ = max(smoothstep(.45-fg.x,.45+fg.x*.3,f.x),smoothstep(.45-fg.y,.45+fg.y*.3,f.y)); float one = hash(floor(g)+seed*50.); c = mix(vec3(.012,.055,.21)*(.7+.7*one), vec3(.42,.47,.52), line_*mix(.35,1.,show)*.8); vec2 rim_ = min(u,1.-u); c = mix(c, vec3(.60,.42,.13), 1.-smoothstep(.02,.02+max(fw.x,fw.y),min(rim_.x,rim_.y))); coat = .9; rough = .25; n = normalize(n+(T*(one-.5)+B*(hash(floor(g)+7.)-.5))*.05); shines = vec3(.004,.020,.055); }
    else if (id == 3) { float big_ = clamp(far/700.,.4,4.); vec3 q = P*.10/big_; float a = smoke(q,4), b1 = smoke(q+vec3(.16,0.,0.),4), b2 = smoke(q+vec3(0.,.16,0.),4), b3 = smoke(q+vec3(0.,0.,.16),4); n = normalize(n-3.0*(vec3(b1,b2,b3)-a)); float layer = noise(vec2(P.z*.33/big_+a*3.,seed)), crack = smoothstep(.030,.0,abs(solid3(q*.8+a*1.4+5.)-.5)); c *= (.62+.60*a)*(.72+.52*layer)*(1.-.45*crack); c = mix(c, c.bgr*.9, .16*smoothstep(.5,.7,solid3(q*.35+3.))); }
    else if (id == 4) { float edge = min(u.x,1.-u.x), low_ = u.y; vec3 g = c/max(max(c.r,c.g),max(c.b,.01)); float deep_ = cloud(vec2(dot(P,T),P.z)*.22+seed*20.), nv_ = max(dot(n,v),0.); shines = g*(.30+.85*deep_*deep_+.55*pow(1.-nv_,2.)+.30*seed)*1.25+vec3(.55)*smoothstep(.07,.0,edge)*(.35+.4*seed)*clamp(1.2-fw.x*6.,.2,1.); c *= .5; coat = 1.; rough = .10; }
    else if (id == 5) { float x = u.x*1000., m = 5.2, s = fract((x+u.y*4.5)/m)*m, e = min(max(fw.x*1000.,fw.y*4.5)*.8+.02, 1.6), a = smoothstep(0.,e,s)*(1.-smoothstep(m*.5-e*.5,m*.5+e*.5,s)); c = mix(vec3(.030,.032,.036), c, a)*(.75+.45*cloud(P.xy*.12+P.z*.1)); rough = .55; }
    else if (id == 6) { vec2 e = min(u,1.-u); float s = fract(u.y*6.), show = clamp(1.3-fw.y*6.,0.,1.); c *= mix(.72, .35+.65*smoothstep(.10,.55,s), show*step(.08,e.x))*(.8+.35*cloud(vec2(dot(P,T),P.z)*.2)); n = normalize(n+B*(s-.5)*.5*show); c *= 1.-.6*(1.-smoothstep(0.,.03+fw.x,e.x)); rough = .5; }
    else if (id == 7) { float f = noise(vec2(P.x*.4+P.y*.4, now*23.)); shines = mix(c*c*2.0, vec3(1.8,2.6,3.0), pow(max(dot(n,v),0.),1.5)*(1.-u.y*.5))*(1.5+.8*f); c = vec3(0.); }
    else if (id == 8) { float x = u.x*1000., m = 13., h = abs(u.y-.5)*2., s = fract((x-h*4.5)/m-now*.55), e = max(fw.x*1000./m,.02), a = smoothstep(.0,e,s)*(1.-smoothstep(.45-e,.45+e,s))*step(h,.80); c = vec3(.012,.016,.022); vec2 led = abs(fract(vec2(x/.9,u.y*9.))-.5); shines = a*vec3(3.0,1.55,.22)*(1.-.35*step(.38,max(led.x,led.y))*clamp(1.4-fw.x*1000.*1.6,0.,1.)); rough = .25; coat = .6; }
    else if (id == 9) { vec3 q = P*.7; n = normalize(n+.8*(vec3(solid3(q),solid3(q+9.),solid3(q+21.))-.5)); c *= .7+.6*solid3(q*1.7); }
    else if (id == 10) { float t = fract(now*.6+hash(floor(P.xy*.02))); shines = vec3(5.5,.75,.16)*(.12+smoothstep(.0,.05,t)*(1.-smoothstep(.12,.40,t))); c = vec3(.1,.01,.0); } }
  else if (pattern == 60) {                                                        // PALM CITY: L.w, S.x = column and storey, C.a, S.y = how large a field is (like pattern 40), id = 32 * kind + number: 0 hotel with ledges over its windows, 1 tower with balconies, 2 tower of glass with white floors, 3 motel, 4 villa, 5 water of a pool, 6 painted wall, 7 tower far away
    #define AA6(v,e,w) clamp(((v)-(e))/(w)+.5,0.,1.)
    #define RE6(v,a,b,w) (AA6(v,a,w)*AA6(b,v,w))
    vec2 cell = vec2(C.a,S.y)*25.5, g = vec2(L.w*255.9921875, S.x*255.), fw = max(fwidth(g),1e-4), i = floor(g), f = fract(g), q = g*cell; int sty = id/32; float sd = float(id%32), one = hash(i+sd*3.7), two = hash(i*1.3+sd+11.);
    float k = clamp(1.7-max(fw.x,fw.y)*2.2,0.,1.), dirt = cloud(q*.045+sd); coat = 0.; metal = 0.; rough = .82; vec3 wall_ = c*(.88+.22*dirt), white_ = min(c*.35+vec3(.52,.50,.45),vec3(.84)), glass_ = vec3(.020,.060,.075), warm_ = vec3(1.25,.72,.28);
    if (sty == 0) { float wide_ = sd < 16. ? .13 : .24; vec2 lo = vec2(wide_,.20), hi = vec2(1.-wide_,.70); float w = RE6(f.x,lo.x,hi.x,fw.x)*RE6(f.y,lo.y,hi.y,fw.y); vec2 m = (f-lo)/(hi-lo), mw = max(fw/(hi-lo),.001); float bars = sd < 16. ? 3. : 2., mb = abs(fract(m.x*bars)-.5);
      float bar_ = max(AA6(mb,.5-.035*bars,mw.x*bars), RE6(m.y,.60,.66,mw.y))*clamp(1.5-mw.x*bars*1.5,0.,1.); c = wall_; c = mix(c, white_, k*RE6(f.x,lo.x-.05,hi.x+.05,fw.x)*RE6(f.y,.135,.20,fw.y)); c *= 1.-.22*k*step(.5,fract(f.y*9.))*(1.-RE6(f.x,lo.x-.05,hi.x+.05,fw.x))*step(.20,f.y)*step(f.y,.72);
      c = mix(c, white_, k*AA6(f.y,.76,fw.y)*AA6(.85,f.y,fw.y)); vec3 pane = mix(glass_, vec3(.42,.37,.28), .8*k*step(.62,one)*step(m.y,.15+.9*two)); pane = mix(pane, vec3(.45,.40,.31), .75*k*step(one,.62)*step(.40,abs(m.x-.5))); w = mix(.36,w*(1.-bar_*.0),k); c = mix(c, mix(pane,white_,bar_*k), w); c *= 1.-.42*k*RE6(f.y,.60,.76,.10);
      rough = mix(rough,.10,w); glassy = w*(1.-bar_*k)*.9; shines = w*(1.-bar_)*warm_*(step(.80,two)*.42+.035); }
    else if (sty == 1 || sty == 7) { bool far_ = sty == 7; float solid = fract(sd*.37) < .34 ? step(.5,fract(i.x*.3333+.01)*.0+step(mod(i.x,3.),.5)) : fract(sd*.37) < .67 ? 0. : step(mod(i.x,4.),.5); float slab = AA6(.15,f.y,fw.y), rail = AA6(f.y,.15,fw.y)*AA6(.50,f.y,fw.y), fin = 1.-RE6(f.x,.05,.95,fw.x);
      float deep_ = smoothstep(.50,1.,f.y), door = RE6(f.x,.12,.88,fw.x), mull = RE6(fract(f.x*3.),.0,.06,fw.x*3.); vec3 in_ = mix(vec3(.30,.27,.22)*(1.-.55*deep_)*(c*.5+.5), glass_, door*.85); in_ = mix(in_, vec3(.50,.45,.36), door*step(.70,one)*step(f.x,.5)*.6); in_ = mix(in_, white_*.6, mull*door*k); vec3 lit_ = warm_*(step(.86,two)*.55)*door*(1.-rail);
      vec3 r_ = mix(mix(vec3(.16,.33,.36),vec3(.40,.50,.50),smoothstep(.15,.50,f.y)), vec3(.72), AA6(f.y,.455,fw.y)); vec3 open_ = mix(in_, r_, rail*.88); open_ = mix(open_, white_, max(slab,fin*.9)); vec3 plain_ = wall_; float w = RE6(f.x,.22,.78,fw.x)*RE6(f.y,.26,.78,fw.y); plain_ = mix(plain_, glass_, w);
      c = mix(open_, plain_, solid); vec3 mean_ = mix(white_*.56+vec3(.05,.085,.09), wall_*.8+.02, solid); c = mix(mean_, c, k); if (!far_) c = mix(c, c*wall_/max(lum(wall_),.05), .25); float gw_ = mix((1.-max(slab,fin))*(.30+.35*rail), w, solid); glassy = mix(.25,gw_,k)*.9; rough = mix(.7,.14,mix(.3,gw_,k)); shines = lit_*k*(1.-solid)*(1.-max(slab,fin)); }
    else if (sty == 2) { float line_ = AA6(f.y,.84,fw.y), post = 1.-RE6(f.x,.04,.96,fw.x), w = mix(.78,(1.-line_)*(1.-post*.7),k); c = mix(white_, wall_*.35, w); rough = mix(.6,.08,w); n = normalize(n+.022*(vec3(one,two,hash(i+5.))-.5)); float nv_ = max(dot(n,v),0.);
      if (mirrors > .5) shines = w*textureLod(env, reflect(-v,n), .6).rgb*mix(vec3(.75),wall_/max(lum(wall_),.05),.45)*(.46+.5*pow(1.-nv_,3.)); shines += w*warm_*.30*step(.90,two)*k; }
    else if (sty == 3) { float door = RE6(f.x,.10,.36,fw.x)*AA6(.74,f.y,fw.y), win = RE6(f.x,.47,.90,fw.x)*RE6(f.y,.28,.74,fw.y), fr = RE6(f.x,.44,.93,fw.x)*RE6(f.y,.23,.79,fw.y); vec3 leaf_ = fract(sd*.31+i.x*.5) < .5 ? vec3(.03,.33,.36) : vec3(.74,.26,.08); c = mix(wall_, leaf_*(.85+.3*step(.5,fract(f.x*14.))), door*k); c = mix(c, white_, fr*k); vec3 cur = mix(glass_, vec3(.52,.44,.30)*(.8+.3*sin(f.x*120.)), step(.35,one)*step(.18,abs((f.x-.685)/.43)));
      c = mix(c, cur, win*k); c = mix(c, vec3(.75,.62,.30), k*RE6(f.x,.31,.335,fw.x)*RE6(f.y,.34,.40,fw.y)); glassy = win*.6; shines = warm_*(win*.10+win*.5*step(.7,two)+1.1*k*RE6(f.x,.395,.425,fw.x)*RE6(f.y,.62,.70,fw.y)); }
    else if (sty == 4) { float w = RE6(f.x,.08,.92,fw.x)*RE6(f.y,.06,.82,fw.y), b_ = max(1.-RE6(fract(f.x*3.),.05,.95,fw.x*3.),0.); w = mix(.6,w,k); c = mix(wall_, mix(glass_, white_, b_*k), w); c *= 1.-.35*k*RE6(f.y,.70,.82,.12); glassy = w*(1.-b_)*.9; rough = mix(.8,.08,w); shines = w*(1.-b_)*warm_*(.07+.30*step(.6,two)); }
    else if (sty == 5) { vec2 z = P.xy*.16; float t_ = now*.45, a_ = noise(z+vec2(t_,0.)+1.6*noise(z*1.3-t_)), b_ = noise(z*1.9+vec2(-t_,t_*.6)+1.4*noise(z*.9+t_)); float net_ = pow(1.-abs(a_-b_),9.); c = mix(vec3(.010,.34,.44), vec3(.05,.58,.62), .55*a_+.45*b_); c += vec3(.30,.42,.36)*net_*clamp(1.4-far/500.,.15,1.); n = normalize(vec3((a_-.5)*.10,(b_-.5)*.10,1.)); rough = .07; glassy = .55; shines = c*.16; }
    else { vec2 u = vec2((g.x-.5)*2.2, g.y-.5); float e = max(fw.y*1.2,.004);                                       // a big sun behind waves, two palms and a wading bird
      c = mix(vec3(.90,.62,.24), vec3(.04,.38,.42), smoothstep(-.25,.45,u.y)); float r = length(u-vec2(.18,.02)); float cut = step(.0,u.y-.02)+(1.-step(.0,u.y-.02))*step(.42+(u.y-.02)*.9,fract((u.y-.02)*17.)); c = mix(c, vec3(.92,.33,.10), AA6(.31,r,e)*cut); c = mix(c, vec3(.97,.80,.42), AA6(r,.33,e)*AA6(.35,r,e));
      for (int j=0;j<4;j++) { float h_ = -.17-.085*float(j)+.030*sin(u.x*(9.+2.*float(j))+float(j)*2.); c = mix(c, j%2==0 ? vec3(.02,.27,.36) : vec3(.10,.55,.55), AA6(h_,u.y,e)); c = mix(c, vec3(.88,.86,.78), AA6(h_,u.y,e)*AA6(u.y,h_-.012,e)); }
      for (int j=0;j<2;j++) { vec2 o = vec2(j==0 ? -.74 : -.46, j==0 ? .26 : .10); float bend = .10*(u.y-o.y)*(u.y-o.y)*4.; c = mix(c, vec3(.03,.10,.15), AA6(.016-.012*(u.y+.5)*.5,abs(u.x-o.x-bend*.5),e)*AA6(o.y,u.y,e)); vec2 d_ = u-o; float an = atan(d_.y,d_.x), rr = length(d_), lf = abs(sin(an*3.5+.6)); c = mix(c, vec3(.02,.20,.17), AA6(.23*pow(lf,.45)*(d_.y > -.12 ? 1. : .3),rr,e)*AA6(lf,.35+rr*1.5,.12)); }
      vec2 b = u-vec2(.80,-.10); c = mix(c, vec3(.93,.88,.78), max(AA6(.10,length(b*vec2(.62,1.3)),e), max(AA6(.017,abs(b.x+.10+.05*sin(b.y*16.)),e)*RE6(b.y,.02,.30,e), AA6(.036,length(b-vec2(-.085,.30)),e)))); c = mix(c, vec3(.90,.45,.06), max(AA6(.009,abs(b.x-.01),e)*RE6(b.y,-.32,-.06,e), RE6(b.x,-.20,-.11,e)*AA6(.011,abs(b.y-.295+.25*(b.x+.11)),e)));
      c *= .86+.20*dirt; rough = .85; shines = c*.05; } }
  // MORE PATTERNS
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
  } else if (kind == 0) { light = L.rgb*air; sunny = outdoor > .5 && max(abs(P.x),max(abs(P.y),abs(P.z))) > 960. ? 1. : sunInRoom(P,n); open = clamp(lum(L.rgb)/max(lum(roomMean),.001)*1.3, 0., 1.); }
  else { light = L.rgb*skyOnGround(P.xy)/max(bakedMean,.001); sunny = sunReaches(P); if (kind == 3) sunny *= .85; }
  vec3 nx = dFdx(N), ny = dFdy(N); float sharp = min(.35*(dot(nx,nx)+dot(ny,ny)), .22); rough = sqrt(rough*rough+sharp);                    // edges finer than a pixel would sparkle
  vec3 f0 = mix(vec3(.04), c, metal), base = c*(1.-metal);
  float nl = dot(n,sun), wrap = leaf > 0. ? .72*max(nl,0.)+.28*max(.5+.5*nl,0.) : kind == 3 ? .5*abs(nl)+.3*max(nl,0.) : max(nl,0.);
  out_ = base*(light + sunLight*sunny*wrap);
  if (mirrors > .5) {
    float shut = mix(open, 1., .25); vec2 ab = brdf(max(rough,.05), nv);
    vec3 surround = kind == 1 ? around(P, r, rough) : mirrored(P, r, rough*(envLevels-1.));
    out_ += surround*(f0*ab.x+ab.y)*shut + sunLight*PI*sunny*shine(n,v,sun,max(rough,.12))*mix(vec3(.04),c,metal);
    if (coat > .02) { float f = coat*fresnel(vec3(.045), nv).x/(1.+9.*sharp); vec3 m = kind == 1 ? around(P, r, .015) : mirrored(P, r, .3);
      out_ = out_*(1.-f) + m*f*mix(open,1.,.4) + coat*sunLight*PI*sunny*shine(n,v,sun,.07)*.05; }
  }
  if (glassy > .01 && mirrors > .5) out_ += textureLod(env, r, 1.2).rgb*glassy*(.14+.75*pow(1.-nv,3.));
  out_ += shines; if (kind == 0) out_ = hazed(out_, P);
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
uniform vec2 screen; uniform float hasBelow, perPixel; uniform vec4 lineAt, lineWide; uniform vec3 color; uniform float folds, now, wet; uniform int floorKind;

vec3 mirrorFloor(vec2 off, float level){               // what a smooth floor mirrors here: stretched a little up and down
  vec2 t = gl_FragCoord.xy/screen; vec3 s = vec3(0);
  for (int i=-2;i<=2;i++){ vec4 q = textureLod(below, clamp(t+off+vec2(0.,float(i)*.0035*(level+.4)),.001,.999), level); s += q.rgb*(i==0?.32:(abs(i)==1?.22:.12)); }
  return s; }

float shoreAt(vec2 p){                                 // of the beach: how far out to the sea (cm; less than 0 = on the sand). The same line is in place_beach.py
  float a = dot(p,vec2(.5000,.8660)), q = dot(p,vec2(-.8660,.5000)), f = 325.-q*q/1500.+13.*sin(q*.013+.6)+6.*sin(q*.031), d = -q/750.+.169*cos(q*.013+.6)+.186*cos(q*.031); return (a-f)/sqrt(1.+d*d); }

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
    if (floorKind >= 3) {                                                                                                    // the ground outside
      vec2 a = abs(p); float soft = max(foot*.7,.05), near_ = clamp(1.-foot*.5,0.,1.), big = cloud(p*.018), fine = (noise(p*3.1)-.5)*clamp(1.-foot*1.2,0.,1.)+(noise(p*.9)-.5)*near_*.7; rough = .8; gloss = .30; n = vec3(0,0,1); off = vec2(0.); level = 4.5;
      if (floorKind == 3) {                                                                                                  // a town: a paved square with a road round it, streets to three sides, pale stones beside, the river in the north
        if (p.y > 338.) { float t_ = now*.35, s1 = clamp(1.-foot*.06,0.,1.); vec2 w = p*vec2(.035,.055); float x1 = cloud(w+vec2(t_*.5,-t_)), x2 = cloud(w.yx*1.4-t_*.7+7.), x3 = noise(p*.31+t_*3.); n = normalize(vec3((x1-.47)*.34+(x3-.5)*.05*s1,(x2-.47)*.34,1.));
          c = mix(vec3(.010,.105,.135), vec3(.025,.215,.225), smoothstep(.35,.62,x1*.6+big*.4)); float foam = smoothstep(.62,.72,x2+.10*x3)*.35+smoothstep(6.,0.,p.y-338.-3.*x3)*.5; c = mix(c, vec3(.55,.64,.64), foam); if (wet > .0) c *= .5; rough = .10+.4*foam; gloss = 1.25-foam; off = (vec2(x1,x2)-.47)*vec2(.030,.085); level = 1.3; }
        else { float street = max(step(a.x,262.)*step(a.y,252.), max(step(a.x,44.)*step(p.y,0.), step(a.y,44.))), plaza = step(a.x,192.)*step(a.y,150.); vec2 q = p/9., k = fract(q); float slab = min(min(k.x,1.-k.x),min(k.y,1.-k.y))*9., seen = clamp(1.2-foot,0.,1.);
        vec3 stone = floorB*(.80+.30*hash(floor(q))+.14*fine)*(1.-.45*(1.-smoothstep(.10,.10+soft,slab))*seen), tar = floorA*(.72+.60*big+.55*fine); tar *= 1.-.28*smoothstep(.56,.62,cloud(p*.013+21.));                                       // darker patches where the road was mended
        #define BAND3(lo,hi,q) (smoothstep(-soft,soft,(q)-(lo))*(1.-smoothstep(-soft,soft,(q)-(hi))))
        float white = 0.; vec2 b = a.x < 44. && p.y < -252. ? vec2(p.x,a.y) : a.y < 44. && a.x > 262. ? vec2(p.y,a.x-10.) : vec2(1e3,0.);
        if (b.x < 900.) { float s = b.y; white = s > 258. && s < 276. ? step(.5,fract(b.x/7.+.25))*step(abs(b.x),40.) : s > 282. ? (1.-smoothstep(.5,.5+soft,abs(b.x)))*step(fract(s/18.),.5) : 0.; white = max(white, s > 282. ? .8*(1.-smoothstep(.3,.3+soft,abs(abs(b.x)-31.))) : 0.); }
        else if (street > .5 && plaza < .5) { float rx = a.x-227., ry = a.y-201., side = a.x-192. > a.y-150. ? 1. : 0., s = side > .5 ? p.y : p.x, x = side > .5 ? rx : ry; white = BAND3(-.7,.7,x)*step(fract(s/16.),.55)*step(34.,abs(s))*step(abs(s),side > .5 ? 150. : 190.); white = max(white, max(BAND3(-33.,-31.8,rx)*step(a.y,186.),BAND3(-49.,-47.8,ry)*step(a.x,192.)));
          if (abs(s) < 24. && abs(x) < 29.) white = step(.5,fract(s/8.+.25)); if (abs(s) > 28. && abs(s) < 31. && x*s*(side > .5 ? p.x : -p.y) > 0. && abs(x) < 29.) white = 1.; }
        white *= .55+.6*smoothstep(.30,.55,cloud(p*.16)); vec3 road = mix(tar, vec3(.62), .85*clamp(white,0.,1.)*clamp(1.3-foot*.25,0.,1.));
        if (plaza > .5) { float r = length(p), ring_ = floor(r/5.2), an = atan(p.y,p.x), cnt = max(floor(ring_*3.4),6.), u_ = fract(an/6.28318*cnt+.5*mod(ring_,2.))-.5, v_ = fract(r/5.2)-.5; float one_ = hash(vec2(floor(an/6.28318*cnt+.5*mod(ring_,2.)),ring_)), gap = (.5-max(abs(u_),abs(v_)))*5.2; vec3 warm = vec3(.235,.120,.070), cool = vec3(.105,.125,.135), pale = vec3(.33,.28,.21);
          float star = cos(an*8.)*18.+168., kind_ = r > star && r < star+15. ? 1. : 0.; c = mix(mix(cool, warm, step(.5,fract(r/62.+.18))), pale, kind_); c *= (.76+.42*mix(.5,one_,seen))*(.80+.42*big+.45*fine); c *= 1.-.5*(1.-smoothstep(.12,.12+soft,gap))*seen; float rim = min(192.-a.x,150.-a.y); c = mix(c, pale*(.8+.4*big), 1.-smoothstep(4.-soft,4.+soft,rim)); road = c; }
        c = mix(stone, road, street); rough = mix(.8,.62,street); gloss = mix(.25,.45,street); float iron = length(vec2(fract(p.x/131.+.31)-.5,fract(p.y/97.+.12)-.5)*vec2(131.,97.)); if (iron < 3.2 && street > .5 && plaza < .5) { c = vec3(.09,.085,.08)*(.6+.8*step(.5,fract((p.x+p.y)*.8))*seen); rough = .4; }
        if (wet > .0) { float pool = smoothstep(.44,.56,cloud(p*.026+4.))*wet; c *= mix(1.,.55,max(pool,.35*wet)); rough = mix(rough,.05,pool); gloss = mix(mix(gloss,.9,wet),1.5,pool); level = mix(3.6,.35,pool); off = pool*vec2(noise(p*.8)-.5,noise(p*.8+9.)-.5)*.004; } }                  // the street has been washed: puddles are mirrors
      } else if (floorKind == 4) {                                                                                           // the ground of the jungle: moss, earth, fallen leaves, big old stones round the board, spots of sun
        float r = length(p), more = cloud(p*.047+11.), fade_ = clamp(1.-foot*.45,0.,1.), blade = noise(vec2(p.x*2.3+p.y*.4,p.y*.9))*near_; vec3 moss_ = mix(floorA, floorA*vec3(1.9,1.5,1.1), more)*(.55+.80*big)*(.80+.45*blade+.5*fine), earth = vec3(.105,.070,.036)*(.65+.8*more+.5*fine);
        c = mix(moss_, earth, .85*smoothstep(.50,.66,big*.55+more*.5+.05*fine));
        if (foot < 2.2) for (int i=0;i<2;i++) { vec2 g = p/(i==0?4.6:7.4)+float(i)*13., id = floor(g), o = fract(g)-.5-.45*(vec2(hash(id+1.),hash(id+2.))-.5); float one = hash(id+3.), a = one*37.; o = mat2(cos(a),-sin(a),sin(a),cos(a))*o; float leaf_ = 1.-smoothstep(-.02,.02+foot*.12,abs(o.y)-.10*(1.-o.x*o.x*11.)); if (abs(o.x) < .30 && one > .52) c = mix(c, mix(vec3(.24,.115,.03),vec3(.17,.20,.035),step(.76,one))*(.7+.6*hash(id+8.)), leaf_*.85*fade_); }
        vec2 q = p/vec2(27.,21.); q.x += .37*floor(q.y)+.10*(noise(p*.11)-.5); q.y += .10*(noise(p*.10+9.)-.5); vec2 i_ = floor(q), k = (.5-abs(fract(q)-.5))*vec2(27.,21.); float one_ = hash(i_+21.), edge = min(k.x,k.y)-.55-1.1*noise(p*.33)-.5*noise(p*1.4);
        float there = step(.10+.95*smoothstep(205.,330.,r+45.*(more-.5)), one_)*smoothstep(-soft,soft+.12,edge); vec3 slab = floorB*(.72+.42*hash(i_+5.)+.28*(more-.5)+.30*fine)*(1.-.38*(1.-smoothstep(.0,1.3,edge)));
        slab = mix(slab, floorA*vec3(1.15,1.05,1.)*(.8+.6*fine), .75*smoothstep(.50,.68,big+.10*fine)); c = mix(c, slab, there); c *= 1.-.45*(1.-there)*smoothstep(-1.6,.0,edge)*step(.10+.95*smoothstep(205.,330.,r+45.*(more-.5)),one_);
        if (r > 150.) { float spot = smoothstep(.40,.56,cloud(p*.034+vec2(2.,7.))*.8+.2*noise(p*.12)); c *= mix(1., mix(.42,1.55,spot), smoothstep(150.,250.,r)); } rough = .85; gloss = .14;
      } else if (floorKind == 9) {                                                                         // grass, mown in stripes; 9: with the asphalt of a race track where the board lies
        float mown = smoothstep(-.1,.1,sin(p.x*.105+p.y*.035)); c = mix(floorA, floorA*1.45, mown*.5)*(.62+.75*big)*(1.+1.1*fine); gloss = .10;
        if (floorKind == 9) { float r = min(max(a.x-250., max(p.y-338., -p.y-328.)), max(a.x-600., min(a.y-72., abs(p.y+286.)-36.)));             // RACE TRACK: the square with the pit lane, the lane before the stand, the roads to both sides
          vec3 tar = vec3(.070,.074,.082)*(.80+.45*big+.5*fine), paint = tar; float worn = .55+.35*cloud(p*.11+4.)+.35*fine, x = length(max(a-vec2(112.,80.),0.))+20.;
          #define BAND(lo,hi,q) (smoothstep(-soft,soft,q-(lo))*(1.-smoothstep(-soft,soft,q-(hi))))
          float in_ = step(a.x,243.)*step(a.y,236.); paint = mix(paint, vec3(.018,.095,.36), worn*BAND(52.,74.,x)*in_); paint = mix(paint, vec3(.66), worn*(BAND(48.,50.,x)+BAND(76.,78.,x))*in_); paint = mix(paint, vec3(.62,.36,.02), worn*BAND(88.,96.,x)*in_); paint = mix(paint, vec3(.018,.095,.36), worn*BAND(106.,111.,x)*in_);
          paint = mix(paint, vec3(.68), worn*(BAND(-252.,-250.4,p.y)+BAND(-323.,-321.4,p.y)+BAND(252.,253.5,p.y)*step(a.x,250.)+BAND(68.,69.6,a.y)*step(250.,a.x)));
          vec2 g = vec2(mod(p.x+6.,47.)-23.5, abs(p.y+285.)-15.); paint = mix(paint, vec3(.68), worn*step(a.x,250.)*step(-322.,p.y)*step(p.y,-252.)*max(BAND(10.,11.2,g.x)*step(abs(g.y),6.5), BAND(5.5,6.7,abs(g.y))*step(4.,g.x)*step(g.x,11.)));
          float start = BAND(262.,274.,p.x)*step(a.y,68.); vec2 sq = floor(p/4.); paint = mix(paint, vec3(.72)*mod(sq.x+sq.y,2.)+.02, start*.9);
          float l = p.y+286.+7.*sin(p.x*.017), t_ = exp(-pow((abs(l)-3.2)/1.5,2.))*.45; for (int i=0;i<4;i++) { vec2 m = vec2(i<2?-1.:1., i%2==0?-1.:1.)*vec2(196.,128.)+vec2(9.*float(i)-12.,6.*float(i)); float z = length(p-m), an = atan(p.y-m.y,p.x-m.x); t_ = max(t_, .62*smoothstep(-1.,-.2,sin(an+float(i)))*max(exp(-pow((z-17.-float(i)*1.5)/.9,2.)), exp(-pow((z-22.5-float(i)*1.5)/.9,2.)))*(.6+.5*noise(vec2(an*9.,z*.5)))); }
          paint *= 1.-t_; paint = mix(paint, vec3(.70), .85*BAND(-3.2,-1.8,r)*step(250.,a.x)); c = mix(paint, c, smoothstep(-soft,soft,r)); rough = r < 0. ? .62 : .85; gloss = r < 0. ? .45 : .1; }
      } else if (floorKind == 5) {                                                                                           // sand, blown into ripples, with bits of shell; dark and shiny where the sea was
        vec2 w2 = p+9.*vec2(noise(p*.03),noise(p*.03+9.)); float s = shoreAt(p), wave = sin(w2.y*.62+3.*noise(p*.045)+w2.x*.14)*.5+.5, patch_ = smoothstep(.30,.62,cloud(p*.011+4.)), rnd = hash(floor(p*1.6));
        c = floorA*(.78+.34*big+.20*(wave-.5)*near_*patch_+.34*fine); c = mix(c, floorB, .35*smoothstep(.45,.75,cloud(p*.007+11.)));
        c = mix(c, rnd > .9985 ? vec3(.62,.56,.50) : vec3(.10,.07,.05), step(.9965,rnd)*.7*clamp(1.-foot*1.4,0.,1.)*step(length(fract(p*1.6)-.5),.42));
        if (s > -95.) { float edge = s+7.*sin(p.x*.021+p.y*.014)+10.*(noise(p*.05)-.5), wet = smoothstep(-62.,-30.,edge), weed = (1.-smoothstep(1.5,5.,abs(edge+64.)))*step(.52,noise(p*.33));
        c = mix(c, vec3(.09,.075,.035), weed*.65); c *= mix(vec3(1.), vec3(.42,.40,.42), wet); gloss = mix(.12, .95, wet); rough = mix(.85,.16,wet); level = mix(4.5,1.6,wet); off = (vec2(noise(p*.12),noise(p*.12+40.))-.5)*.012*wet; }
      } else if (floorKind == 6) { float r = length(p); if (r > 352.) discard;                                                // SPACE: the deck: plates of a hull, painted lanes, strips of light, vents
#define STRIP6(x,lo,hi) (smoothstep((lo)-soft,(lo)+soft,x)*(1.-smoothstep((hi)-soft,(hi)+soft,x)))
        vec2 q = p/27.; q.x += .5*mod(floor(q.y),2.); vec2 i = floor(q), k = fract(q); float s1 = hash(i); vec2 size_ = vec2(27.); if (s1 > .60) { k.x *= 2.; i.x += .37*floor(k.x); k.x = fract(k.x); size_.x = 13.5; } else if (s1 > .34) { k.y *= 2.; i.y += .37*floor(k.y); k.y = fract(k.y); size_.y = 13.5; }
        vec2 ec = min(k,1.-k)*size_; float edge = min(ec.x,ec.y), one_ = hash(i+3.7), dirt = cloud(p*.045+one_*5.), show = clamp(1.3-foot*.9,0.,1.);
        c = mix(floorA, floorB, smoothstep(.40,.60,one_))*(.86+.28*one_); if (one_ > .975) c = vec3(.34,.37,.38); if (one_ < .018) c = vec3(.62,.26,.025);
        if (one_ > .20 && one_ < .27) { vec2 h = abs(k-.5)*size_; float in_ = (1.-smoothstep(size_.x*.5-4.-soft,size_.x*.5-4.+soft,h.x))*(1.-smoothstep(size_.y*.5-4.-soft,size_.y*.5-4.+soft,h.y)); c *= 1.-in_*mix(.55,.9*smoothstep(.25,.5,abs(fract(p.y/2.4)-.5)*1.3),clamp(1.4-foot*1.1,0.,1.)); }   // vents
        float turn = degrees(atan(p.y,p.x)), way_ = mod(turn-8.+22.5+360.,45.)-22.5, across = abs(r*sin(radians(way_))), laneTo = (1.-smoothstep(23.-soft,23.+soft,across))*smoothstep(140.-soft,140.+soft,r);                 // the ways to the eight gates
        float road = STRIP6(r,262.,322.), wear = .55+.45*smoothstep(.30,.52,cloud(p*.10+20.)); vec3 paintTeal = vec3(.012,.215,.265), paintGold = vec3(.80,.40,.025), paintWhite = vec3(.66,.66,.63);
        c = mix(c, vec3(.040,.046,.058)*(.8+.45*dirt+.35*fine), road*.96); c = mix(c, paintTeal*(.75+.5*dirt), laneTo*(1.-road)*.92*wear);
        float chev = fract((r-across*.75)/17.); c = mix(c, paintGold, laneTo*(1.-road)*(1.-smoothstep(13.-soft,13.+soft,across))*smoothstep(0.,soft/17.+.01,chev)*(1.-smoothstep(.40-soft/17.,.40+soft/17.,chev))*wear);
        float sector = turn/360.*110., dash = smoothstep(.25,.27,abs(fract(sector)-.5)); c = mix(c, paintWhite, STRIP6(r,290.8,293.2)*dash*wear*.95); c = mix(c, paintWhite, max(STRIP6(r,264.,266.4),STRIP6(r,317.6,320.))*wear);
        float blocks = step(.5,fract(sector*1.0)); c = mix(c, mix(paintGold,paintWhite,blocks), STRIP6(r,322.,329.)*.95*wear); c = mix(c, paintWhite, max(STRIP6(across,22.,23.6)*smoothstep(140.,141.,r)*(1.-road),STRIP6(r,188.,190.2))*.9*wear);
        c = mix(c, paintGold, STRIP6(r,182.,185.)*.9*wear); float haz = fract((turn/360.*2.*PI*345.+r*1.)/9.); c = mix(c, mix(vec3(.03),paintGold,smoothstep(0.,.06+soft/9.,haz)*(1.-smoothstep(.5-soft/18.,.5+soft/9.,haz))), smoothstep(339.-soft,339.+soft,r)*.92);
        float line_ = 1.-smoothstep(.22,.22+soft*1.2,edge), bev = STRIP6(edge,.35,.95)*show; c *= 1.+.45*bev*step(k.y,.5)-.25*bev*step(.5,k.y); c = mix(c, vec3(.007,.009,.012), line_*mix(.55,.92,show)*(1.-.45*road));
        vec2 rv = fract(p/3.6)-.5; c *= 1.-.45*(1.-smoothstep(.11,.11+foot*.4,length(rv)))*step(edge,3.4)*step(1.5,edge)*clamp(1.2-foot*3.,0.,1.)*(1.-road);
        float scrape = smoothstep(.70,.80,noise(vec2(dot(p,vec2(.8,.6))*.03,dot(p,vec2(-.6,.8))*1.3)+floor(one_*9.)))*near_; c = mix(c, vec3(.30,.32,.34), scrape*.08); c *= .74+.50*dirt+.14*fine;
        rough = .24+.34*dirt+.2*road; gloss = mix(1.15,.55,road); level = 1.3+2.6*dirt+1.1*road; off = (vec2(one_,hash(i+9.1))-.5)*.006+(vec2(noise(p*.14),noise(p*.14+40.))-.5)*.004;
        float seg = STRIP6(abs(fract(sector*.5)-.5)*2.,-.1,.86); float lamp1 = STRIP6(r,257.,259.2)*seg, lamp2 = STRIP6(r,333.,335.2)*seg, lamp3 = STRIP6(across,25.2,26.6)*smoothstep(150.,151.,r)*(1.-road)*step(r,257.); c += vec3(.02,.09,.10)*exp(-abs(r-258.)/5.)+vec3(.10,.055,.012)*exp(-abs(r-334.)/5.); c = mix(c, vec3(2.0,4.4,5.0), lamp1); c = mix(c, vec3(.30,1.15,1.40), lamp3*.9); c = mix(c, vec3(5.2,3.4,1.3), lamp2);
#undef STRIP6
      // MORE FLOORS
      } else if (floorKind == 7) {                                                                                           // an island of fire: plates of black rock, on the far side the sea
        float r = length(p), a_ = atan(p.y,p.x), shore = 415.+26.*sin(5.*a_)+12.*sin(13.*a_+1.);
        vec2 q = p/23.+vec2(noise(p*.05),noise(p*.05+31.))*.9, i = floor(q), f_ = fract(q); float d1 = 9., d2 = 9.; vec2 one = vec2(0.);                      // the nearest two of scattered points: plates with cracks between them
        if (foot < 7.) for (int y=-1;y<=1;y++) for (int x=-1;x<=1;x++) { vec2 g = vec2(x,y), h = vec2(hash(i+g),hash(i+g+37.)); float d_ = length(g+.12+.76*h-f_); if (d_ < d1) { d2 = d1; d1 = d_; one = i+g; } else if (d_ < d2) d2 = d_; }
        float gap = (1.-smoothstep(.02,.055+soft/23.,d2-d1))*clamp(1.25-foot*.16,0.,1.), tone = foot < 7. ? mix(hash(one+3.),.5,smoothstep(4.,7.,foot)) : .5;
        c = mix(floorA, floorB, smoothstep(.40,.66,big))*(.62+.55*tone+.65*fine); c *= 1.-.72*gap; rough = .72+.12*tone; gloss = .30;
        if (r > shore) { vec2 w = p*.055; float t_ = now*.35, x1 = cloud(w+t_), x2 = cloud(w.yx*1.3-t_*.8+7.); n = normalize(vec3((x1-.47)*.30,(x2-.47)*.30,1.)); float foam = smoothstep(.50,.60,noise(p*.12+t_)+.55*exp(-(r-shore)/9.)-.10)*exp(-(r-shore)/20.);
          c = mix(mix(vec3(.035,.30,.27), vec3(.008,.085,.11), smoothstep(0.,170.,r-shore)), vec3(.75,.70,.62), foam); rough = .16+.5*foam; gloss = 1.-.8*foam; off = (vec2(x1,x2)-.47)*.05; level = 2.2; }
      } else if (floorKind == 8) {                                                                                           // a frozen lake: clear blue ice with cracks and tracks of skates, a little snow blown over it
        vec2 w = p+6.*vec2(noise(p*.07),noise(p*.07+30.)); float deep = cloud(p*.011+4.), thin = max(foot*.55,.05);
        c = mix(floorA, floorB, smoothstep(.28,.72,deep))*(.90+.22*fine);
        vec2 z = w/64., near1 = vec2(0.), near2 = vec2(0.); float d1 = 9., d2 = 9.;                                             // the cracks run where two pieces of ice meet
        for (int i=0;i<9;i++) { vec2 q = floor(z)+vec2(float(i%3)-1.,float(i/3)-1.); q += .15+.7*vec2(hash(q+3.),hash(q+19.)); float d = dot(q-z,q-z); if (d < d1) { d2 = d1; near2 = near1; d1 = d; near1 = q; } else if (d < d2) { d2 = d; near2 = q; } }
        float edge = (d2-d1)/(2.*max(length(near2-near1),.01))*64., one_ = hash(floor((near1+near2)*8.)), wide_ = .10+.75*one_*one_, k3 = abs(noise(w*.085+3.)-.5), g2 = clamp(1.-foot*.4,0.,1.);
        float crack = clamp(1.3-foot*.13,.25,1.)*(.35+.6*one_)*(1.-smoothstep(wide_*.4,wide_+thin,edge))+.10*(1.-smoothstep(0.,5.+7.*one_,edge))+g2*.18*(1.-smoothstep(.003,.009+thin*.05,k3));
        float skates = 0.; for (int i=0;i<4;i++) { vec2 m = 265.*vec2(cos(float(i)*2.1+.6),sin(float(i)*2.1+.6)); float r = length(p-m)/(17.+3.*float(i)); skates += (1.-smoothstep(.006,.014+soft/16.,abs(fract(r)-.5)))*step(.66,noise(vec2(atan(p.y-m.y,p.x-m.x)*3.,floor(r)*7.))); }
        c = mix(c, vec3(.52,.70,.80), clamp(crack+skates*.30*g2,0.,.85));
        float dust = smoothstep(.50,.72,cloud(p*vec2(.020,.034)+11.)+.16*smoothstep(170.,262.,length(p))+.10*fine)*.80; c = mix(c, vec3(.56,.66,.78)*(.94+.14*fine), dust);
        rough = mix(.16,.85,dust); gloss = mix(1.25,.15,dust); off = (vec2(noise(p*.13),noise(p*.13+40.))-.5)*.010; level = .9+1.3*deep;
      } else if (floorKind == 10) {                                                                                          // PALM CITY: pale paving with fans of stone, two dark roads with their streets, boards at the marina, sand towards the beach
        #define BD10(lo,hi,q) (smoothstep(-soft,soft,(q)-(lo))*(1.-smoothstep(-soft,soft,(q)-(hi))))
        float s = p.x-(395.+14.*sin(p.y*.012+.5)+7.*sin(p.y*.029)), wobble = noise(p*.33), seen = clamp(1.25-foot*.8,0.,1.), sandy = smoothstep(-1.5,1.5,p.x-255.-7.*noise(vec2(p.y*.045,2.))-3.*wobble);
        float rW = BD10(-345.,-262.,p.x)*step(p.y,322.), rS = BD10(-345.,-262.,p.y)*step(p.x,252.), s1 = step(p.x,-345.)*BD10(-22.,22.,p.y), s2 = step(p.y,-345.)*BD10(-30.,30.,p.x), road = max(max(rW,rS),max(s1,s2));
        if (sandy > .99) {                                                                                                   // the beach
          vec2 w2 = p+9.*vec2(noise(p*.03),noise(p*.03+9.)); float wave = sin(w2.y*.62+3.*noise(p*.045)+w2.x*.14)*.5+.5, rnd = hash(floor(p*1.6)), edge = s+9.*(noise(p*.05)-.5), damp = smoothstep(-46.,-20.,edge);
          c = vec3(.60,.445,.265)*(.80+.34*big+.16*(wave-.5)*near_+.30*fine); c = mix(c, vec3(.62,.56,.50), step(.9970,rnd)*.7*clamp(1.-foot*1.4,0.,1.)*step(length(fract(p*1.6)-.5),.42)); c *= mix(vec3(1.), vec3(.45,.43,.45), damp);
          gloss = mix(.10,.95,damp); rough = mix(.85,.16,damp); level = mix(4.5,1.6,damp); off = (vec2(noise(p*.12),noise(p*.12+40.))-.5)*.012*damp;
        } else {
          vec2 q = p/12., k = fract(q); float gap = min(min(k.x,1.-k.x),min(k.y,1.-k.y))*12., one = hash(floor(q)); vec3 stone = floorA*(.86+.14*mix(.5,one,seen)+.16*(big-.5)+.16*fine);
          if (a.x < 250. && a.y < 250.) {                                                                                    // fans: every one is a round plate, the row before lies over the next
            vec2 g = p/46.; float row = floor(g.y*2.); vec2 z = vec2(fract(g.x-.5*mod(row,2.))-.5, g.y-row*.5); float r = length(z)*2.; if (r > 1.) { row += 1.; z = vec2(fract(g.x-.5*mod(row,2.))-.5, g.y-row*.5); r = length(z)*2.; }
            float so = soft/23., n1 = smoothstep(.70-so,.70+so,r), n2 = smoothstep(.30-so,.30+so,r), line_ = (1.-smoothstep(.0,.022+so,abs(r-.985)))+(1.-smoothstep(.0,.014+so,abs(r-.70)))*.6+(1.-smoothstep(.0,.014+so,abs(r-.30)))*.6;
            vec3 rose = floorA*vec3(.94,.76,.66), aqua = floorA*vec3(.42,.66,.74), chip = floorA*(.74+.60*hash(floor(p*1.9)+row))*vec3(1.,.97,.93); c = mix(aqua, mix(rose, floorA*1.08, n1), n2); c = mix(c, chip, .30*seen);
            c *= .84+.26*big+.24*fine; c = mix(c, vec3(.36,.27,.15), clamp(line_,0.,1.)*.50*clamp(1.5-foot*.3,0.,1.)); float rim = min(250.-a.x,250.-a.y); c = mix(c, floorA*vec3(.62,.78,.82), BD10(4.,8.,rim)); }
          else { c = stone*(1.-.35*(1.-smoothstep(.10,.10+soft,gap))*seen);
            if (p.y > 262. && p.y < 324. && p.x > -262.) { float x = fract(p.y/4.2), b1 = hash(vec2(floor(p.y/4.2),floor(p.x/44.+hash(vec2(floor(p.y/4.2),3.))))); c = vec3(.40,.275,.165)*(.74+.42*b1+.20*noise(vec2(p.x*.12,p.y*2.1)))*(1.-.6*(1.-smoothstep(.04,.04+soft/4.2,min(x,1.-x)))*clamp(1.4-foot*.5,0.,1.)); }
            if (p.x < -470. || p.y < -470.) c = mix(c, vec3(.150,.215,.055)*(.55+.9*big), smoothstep(.40,.52,cloud(p*.011+8.))); }
          vec3 tar = floorB*(.74+.52*big+.5*fine)*(1.-.22*smoothstep(.56,.62,cloud(p*.013+21.))); float white = 0., gold = 0.;
          if (rW > .5 && a.y < 1e3) { white = (BD10(-324.4,-323.2,p.x)+BD10(-283.4,-282.2,p.x))*step(fract(p.y/18.),.5); gold = BD10(-308.6,-307.4,p.x)+BD10(-299.6,-298.4,p.x); white = max(white, BD10(-343.,-342.,p.x)+BD10(-265.,-264.,p.x)); if (p.y < -262. && p.y > -345.) { white = 0.; gold = 0.; } }
          else if (rS > .5) { white = (BD10(-324.4,-323.2,p.y)+BD10(-283.4,-282.2,p.y))*step(fract(p.x/18.),.5)+BD10(-265.,-264.,p.y); gold = BD10(-305.6,-304.6,p.y)+BD10(-303.4,-302.4,p.y); }
          else gold = s1 > .5 ? BD10(-.5,.5,p.y)*step(fract(p.x/18.),.5) : BD10(-.5,.5,p.x)*step(fract(p.y/18.),.5);
          float cr = max(max(BD10(-257.,-243.,p.y),BD10(28.,42.,p.y))*step(-342.,p.x)*step(p.x,-265.)*step(.5,fract(p.x/7.)), max(BD10(-257.,-243.,p.x),BD10(34.,48.,p.x))*step(-342.,p.y)*step(p.y,-265.)*step(.5,fract(p.y/7.)));
          float zone = max(max(BD10(-257.,-243.,p.y),BD10(28.,42.,p.y))*rW, max(BD10(-257.,-243.,p.x),BD10(34.,48.,p.x))*rS); white = max(white*(1.-zone), cr); gold *= 1.-zone; float worn = (.60+.5*smoothstep(.30,.55,cloud(p*.16)))*clamp(1.3-foot*.25,0.,1.);
          tar = mix(tar, vec3(.66,.63,.57), .88*clamp(white*worn,0.,1.)); tar = mix(tar, vec3(.62,.36,.05), .85*clamp(gold*worn,0.,1.)); c = mix(c, tar, road); rough = mix(.66,.60,road); gloss = mix(.34,.48,road); level = 3.8;
          c = mix(c, vec3(.60,.445,.265)*(.80+.34*big+.30*fine), sandy);
          if (p.y > 324.) { c = vec3(.012,.16,.18); rough = .2; gloss = .8; } }
      } }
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
    if (outdoor > .5) c *= .80;                                                                                              // out there is much more light on the white paper
    vec2 rim = min(t,1.-t)*size; c *= .94+.06*smoothstep(0.,.25,min(rim.x,rim.y));
    rough = mix(.42,.36,k); gloss = mix(.55,.40,k); off = bump*.55; level = 2.6+1.4*rough+clamp(far/260.,0.,1.);
  } else {
    float edge = max(foot*.6/max(M.y,.01), .04); alpha = (1.-smoothstep(1.-edge,1.+edge*.2,abs(M.x)))*M.w; if (alpha < .01) discard;
    c = color; rough = .35; gloss = .5; level = 3.;
  }
  float sky = skyPastCar(p), lit = sunOnGround(p); if (lit > .01) lit *= sunPastCar(vec3(p,P.z))*sunPastThings(vec3(p,P.z));
  vec2 away = -normalize(sun.xy); float side = skyPastCar(p-away*1.6*carBig);                                                       // the windows are on the side of the sun: a second, soft shadow leads away from them
  vec3 light = skyOnGround(p)*sky*mix(1.,side,.45) + sunLight*lit*max(dot(n,sun),0.);
  if (beam > 0.) { vec2 q = inCar(p); light += vec3(1.,.93,.78)*beam*1.5*smoothstep(3.,11.,q.x)*exp(-pow(q.y/(2.4+q.x*.30),2.))*exp(-max(q.x,0.)/42.); }                       // the lamps of the car
  vec3 out_ = c*light;
  if (kind == 0 && floorKind == 7) { float r = length(p), crack = abs(cloud(p*.021+7.)-.47)+abs(noise(p*.09)-.5)*.03, wide_ = .012+.016*smoothstep(170.,250.,r), on = smoothstep(150.,225.,r)*(1.-smoothstep(330.,430.,r))*(1.-smoothstep(.25,.9,max(dot(p/max(r,1.),vec2(.469,.883)),0.)));      // glowing cracks, not on the green side
    float beat = .62+.55*noise(p*.03+vec2(now*.35,0.)); out_ += on*beat*(vec3(4.2,1.15,.10)*smoothstep(wide_,wide_*.25,crack)+vec3(1.1,.13,.008)*smoothstep(wide_*3.4,0.,crack)); }
  float nv = max(dot(n,v),.001), f = fresnel(vec3(.04), nv).x*mix(1.,.35,rough);
  vec3 m = hasBelow > .5 ? mirrorFloor(off, level) : mirrored(vec3(p,.1), reflect(-v,n), rough*(envLevels-1.));
  out_ += (m*mix(sky,1.,.35)*f + sunLight*PI*lit*shine(n,v,sun,max(rough,.2))*(kind == 1 && outdoor > .5 ? .010 : .04))*gloss;
  if (kind == 0) out_ = hazed(out_, P);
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
// the shadow of the flag and of the other cars: their corners pushed along the light down to the paper
layout(location=0) in vec4 aPos; uniform mat4 view, model; uniform float unit; uniform vec3 sun; out vec2 P;
void main(){ vec3 p = (model*vec4(aPos.xyz*unit,1.)).xyz; p.xy -= sun.xy*max(p.z-.08,0.)/sun.z; P = p.xy; gl_Position = view*vec4(p.xy,.08,1.); }
"""
FALL = r"""#version 330 core
in vec2 P; out vec4 outColor; uniform sampler2D sunPatch; uniform float patchWide, least; uniform vec3 paper;               // least: so dark is it where no sun comes, too
// paper: how near the paper is at this place of the picture. Every piece there says exactly the same number, so only the first one makes it darker
void main(){ gl_FragDepth = dot(paper, vec3(gl_FragCoord.xy, 1.)); outColor = vec4(0,0,0,.50*max(texture(sunPatch, P/patchWide+.5).r, least)); }
"""

PATCH = r"""#version 330 core
// where the sun reaches the floor: the room as the sun sees it, softer the further away the frame of the window is
in vec2 T; out vec4 outColor; uniform sampler2D roomDepth; uniform mat4 roomSun; uniform float deep, patchWide;
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
void main(){
  vec3 s = (roomSun*vec4((T-.5)*patchWide,.3,1.)).xyz*.5+.5; float near = 0., n = 0., g = 2.39996, a0 = 6.283*hash(gl_FragCoord.xy);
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
in vec2 T; out vec4 outColor; uniform sampler2D img, glow; uniform float exposure, bloom, time, rich, hard; uniform vec3 shadeTint, lightTint;
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
vec3 film(vec3 c){ const mat3 A = mat3(.59719,.07600,.02840,.35458,.90834,.13383,.04823,.01566,.83777), B = mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602);
  c = A*c; c = (c*(c+.0245786)-.000090537)/(c*(.983729*c+.4329510)+.238081); return clamp(B*c,0.,1.); }
void main(){ vec2 t = vec2(T.x, 1.-T.y); vec3 c = texture(img,t).rgb; c += texture(glow,t).rgb*bloom; vec2 q = t-.5; c *= 1.-.55*dot(q,q)*dot(q,q)*4.;
  c = film(c*exposure*1.65); float l = dot(c,vec3(.3,.6,.1)); c = mix(vec3(l),c,rich); c += (shadeTint*(1.-l)+lightTint*l); c = mix(c, c*c*(3.-2.*clamp(c,0.,1.)), hard);
  c = pow(max(c,0.), vec3(1./2.2)); c += (hash(gl_FragCoord.xy+fract(time)*61.)-.5)*.011; outColor = vec4(c,1.); }
"""

PUFF_VERTEX = r"""#version 330 core
layout(location=0) in vec4 aPos; layout(location=1) in vec4 aMore; uniform mat4 view; out vec4 M;
void main(){ M = aMore; gl_Position = view*vec4(aPos.xyz,1.); }
"""
PUFF = r"""#version 330 core
// a small cloud behind a wheel: smoke, dust or snow (M: place in it -1..1, how solid, a number of its own)
in vec4 M; layout(location=0) out vec4 outColor; uniform vec3 color;
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
void main(){ float r = length(M.xy), n = noise(M.xy*2.3+M.w)*.6+noise(M.xy*5.+M.w)*.4, a = smoothstep(1.,.1,r+.55*(n-.5))*M.z; if (a < .004) discard; vec3 c = color*(.80+.35*M.y*.5+.25*n); outColor = vec4(c/(1.+max(c.r,max(c.g,c.b))), a); }
"""
