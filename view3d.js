// 3-D view: ray-marches cloud, rain and updraft from a small byte volume with WebGL 2. Heights are drawn a quarter taller than true.
const TALL = 1.25;
const VS = `#version 300 es
in vec2 p; out vec2 q; void main(){ q=p; gl_Position=vec4(p,0.,1.); }`;
const FS = `#version 300 es
precision highp float; precision highp sampler3D;
in vec2 q; out vec4 o;
uniform sampler3D A,B; uniform sampler2D RA,RB; uniform float mixer,aspect,zoom; uniform vec2 shift; uniform vec3 eye,box; uniform mat3 cam; uniform float wind;
vec4 vol(vec3 x){ vec3 t=x/box+vec3(.5,.5,0.); if(any(lessThan(t,vec3(0.)))||any(greaterThan(t,vec3(1.)))) return vec4(0.); return mix(texture(A,t),texture(B,t),mixer); }
float dens(vec4 v){ float c=v.r*2.6+v.g*.9; return c*smoothstep(.02,.16,c); }
const vec3 SUN=normalize(vec3(-.72,-.45,.42));
float ahead(vec3 d){ return max(.05,dot(d,normalize(vec3(-cam[2].xy,0.)))); }   // distance along the view, so the horizon stays level
vec3 sky(vec3 d){ float h=clamp(d.z/ahead(d),0.,1.); vec3 c=mix(vec3(.94,.88,.68),vec3(.55,.64,.61),smoothstep(0.,.15,h)); return mix(c,vec3(.09,.16,.175),smoothstep(.05,.42,h)); }
vec3 rainmap(float r){ vec3 g=vec3(.45,.45,.29); return mix(mix(g,vec3(.18,.36,.30),smoothstep(.0,.15,r)),vec3(.10,.24,.42),smoothstep(.15,1.,r)); }
void main(){
  vec3 d=normalize(cam*vec3((q.x-shift.x)*aspect,q.y-shift.y,-zoom)); vec3 col=sky(d); float far=1e9;
  if(d.z<-1e-4){ float t=-eye.z/d.z; vec3 g=eye+d*t; vec2 u=g.xy/box.xy+.5; far=t;
    float r=0.; if(all(greaterThan(u,vec2(0.)))&&all(lessThan(u,vec2(1.)))) r=mix(texture(RA,u).r,texture(RB,u).r,mixer);
    float s=0.; for(int i=1;i<16;i++) s+=dens(vol(g+SUN*float(i)*.07*box.z)); s=exp(-s*.9);
    vec3 e=rainmap(r); vec2 a=abs(fract(g.xy/20.+.5)-.5)*20.; float ln=1.-smoothstep(.0,.0016*t+.08,min(a.x,a.y)); e=mix(e,e*1.25+.03,ln*.6*step(max(abs(u.x-.5),abs(u.y-.5)),.5));
    e*=mix(.38,1.08,s); col=mix(e,sky(vec3(d.xy,0.)),1.-exp(-max(0.,t*ahead(d)-90.)*.006)); }
  vec3 lo=vec3(-box.xy*.5,0.),hi=vec3(box.xy*.5,box.z),a=(lo-eye)/d,b=(hi-eye)/d; vec3 mn=min(a,b),mxx=max(a,b); float t0=max(max(mn.x,mn.y),max(mn.z,0.)),t1=min(min(mxx.x,mxx.y),min(mxx.z,far));
  if(t1>t0){ const int N=110; float dt=(t1-t0)/float(N); dt=max(dt,.35); float j=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453); vec3 acc=vec3(0.); float T=1.; float t=t0+dt*j;
    for(int i=0;i<N;i++){ if(t>t1||T<.02) break; vec3 x=eye+d*t; vec4 v=vol(x); float den=dens(v);
      if(den>.004||v.b>.12){ float sh=0.; for(int s=1;s<6;s++) sh+=dens(vol(x+SUN*float(s)*1.5)); float lit=.72*exp(-sh*.85)+.28*exp(-sh*.18);
        float ex=den*2.1; float al=1.-exp(-ex*dt); vec3 c=mix(vec3(.25,.33,.36),vec3(1.06,1.0,.88),lit)*mix(.62,1.04,clamp(x.z/box.z*1.6,0.,1.)); c=mix(c,c*vec3(.62,.74,.88),clamp(v.g*1.4-v.r,0.,1.));
        float core=smoothstep(.18,.75,v.b)*wind; al=max(al,1.-exp(-core*.55*dt)); c=mix(c,vec3(.86,.20,.10),core*.85);
        acc+=T*al*c; T*=1.-al; }
      t+=dt; }
    col=acc+T*col; }
  o=vec4(pow(col,vec3(.95)),1.);
}`;

export class View3D {
  constructor(canvas, { drag = true } = {}) {
    const gl = this.gl = canvas.getContext("webgl2", { antialias: false, powerPreference: "low-power", preserveDrawingBuffer: true });
    if (!gl) throw new Error("no WebGL 2");
    this.canvas = canvas; this.az = -2.45; this.el = .07; this.dist = 54; this.wind = 0; this.scale = 1; this.shift = [0, 0];
    const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
    const p = this.p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    gl.useProgram(p); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.bindAttribLocation(p, 0, "p"); gl.vertexAttribPointer(gl.getAttribLocation(p, "p"), 2, gl.FLOAT, false, 0, 0);
    this.u = n => gl.getUniformLocation(p, n);
    ["A", "B", "RA", "RB"].forEach((n, i) => gl.uniform1i(this.u(n), i));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.tex = new Map(); this.frames = [];
    new ResizeObserver(() => this.draw()).observe(canvas);
    if (drag) this.#pointer();
  }
  #pointer() {
    const c = this.canvas; let on = null;
    c.style.touchAction = "pan-y";
    c.addEventListener("pointerdown", e => { on = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", e => { if (!on) return; this.turn(-(e.clientX - on[0]) * .006, (e.clientY - on[1]) * .004); on = [e.clientX, e.clientY]; });
    for (const n of ["pointerup", "pointercancel"]) c.addEventListener(n, () => on = null);
    c.addEventListener("keydown", e => { const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .06], ArrowDown: [0, -.06] }[e.key]; if (k) { e.preventDefault(); this.turn(...k); } });
  }
  turn(a, e) { this.az += a; this.el = Math.min(1.45, Math.max(.03, this.el + e)); this.draw(); }
  // frames: [{ volume: {nx,ny,nz,data}, rain: {nx,ny,v}, km: [x, y, z] }]
  set(frames) { if (frames.length < this.frames.length) this.clear(); this.frames = frames; }
  clear() { for (const t of this.tex.values()) t.forEach(x => this.gl.deleteTexture(x)); this.tex.clear(); this.frames = []; }
  #load(i) {
    if (this.tex.has(i)) { const t = this.tex.get(i); this.tex.delete(i); this.tex.set(i, t); return t; }   // most recently used last
    if (this.tex.size > 5) { const k = this.tex.keys().next().value; this.tex.get(k).forEach(x => this.gl.deleteTexture(x)); this.tex.delete(k); }
    const gl = this.gl, f = this.frames[i], par = t => { for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(t, k, v); };
    gl.activeTexture(gl.TEXTURE7);
    const v = gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D, v); par(gl.TEXTURE_3D); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE); gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, f.volume.nx, f.volume.ny, f.volume.nz, 0, gl.RGBA, gl.UNSIGNED_BYTE, f.volume.data);
    const r = gl.createTexture(), b = f.rain.bytes || Uint8Array.from(f.rain.v, x => Math.min(255, x / 60 * 255)); gl.bindTexture(gl.TEXTURE_2D, r); par(gl.TEXTURE_2D); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, f.rain.nx, f.rain.ny, 0, gl.RED, gl.UNSIGNED_BYTE, b);
    const t = [v, r]; this.tex.set(i, t); return t;
  }
  show(pos) { this.pos = pos; this.draw(); }
  draw() {
    const gl = this.gl, n = this.frames.length;
    if (!n || this.pos === undefined || gl.isContextLost()) return;
    const c = this.canvas, s = Math.min(devicePixelRatio || 1, 1.5) * this.scale, w = Math.max(2, Math.round(c.clientWidth * s)), h = Math.max(2, Math.round(c.clientHeight * s));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const p = Math.max(0, Math.min(n - 1, this.pos)), i = Math.floor(p), k = Math.min(n - 1, i + 1), a = this.#load(i), b = this.#load(k), km = this.frames[i].km;
    [[gl.TEXTURE_3D, a[0]], [gl.TEXTURE_3D, b[0]], [gl.TEXTURE_2D, a[1]], [gl.TEXTURE_2D, b[1]]].forEach(([t, x], u) => { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(t, x); });
    const ce = Math.cos(this.el), se = Math.sin(this.el), ca = Math.cos(this.az), sa = Math.sin(this.az), asp = w / h, dist = this.dist * Math.max(1, 1.15 / Math.sqrt(asp)), at = [0, 0, km[2] * TALL * .5], eye = [at[0] + dist * ce * ca, at[1] + dist * ce * sa, Math.max(1.2, at[2] + dist * se)];
    const f = [at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]], fl = Math.hypot(...f), F = f.map(v => v / fl), R = [F[1], -F[0], 0], rl = Math.hypot(...R), r = R.map(v => v / rl), U = [r[1] * F[2] - r[2] * F[1], r[2] * F[0] - r[0] * F[2], r[0] * F[1] - r[1] * F[0]];
    gl.viewport(0, 0, w, h); gl.uniform1f(this.u("mixer"), p - i); gl.uniform1f(this.u("aspect"), asp); gl.uniform1f(this.u("zoom"), 1.75); gl.uniform2f(this.u("shift"), ...this.shift); gl.uniform1f(this.u("wind"), this.wind); gl.uniform3fv(this.u("eye"), eye); gl.uniform3f(this.u("box"), km[0], km[1], km[2] * TALL); gl.uniformMatrix3fv(this.u("cam"), false, [...r, ...U, ...F.map(v => -v)]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
