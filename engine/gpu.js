// WebGPU engine for 3-D storms: the equations of core.c as compute shaders. The dry and moist dynamics, constant-K mixing,
// positive-definite transport and Kessler rain are the same discretisation, so both engines answer to one reference.
//
// All fields live in four storage buffers. G("NAME", i, j, k) in the shader templates below becomes a periodic read.

import { MAPS, layout } from "./cpu.js";
import { M2, physics } from "./gpuphysics.js";
const BASE = ["RP", "U", "V", "W", "TP", "Q0", "Q1", "Q2", "oRP", "oU", "oV", "oW", "oTP", "oQ0", "oQ1", "oQ2",
  "u", "v", "w", "th", "q0", "q1", "q2", "PP", "p0", "p1", "p2", "FU", "FV", "FW", "FT", "RU", "RV", "RW", "RR", "RT",
  "UP", "VP", "WP", "R2", "T2", "PA", "PO", "TA", "TI", "TC", "SU", "SV", "SW", "LOW", "LIM"];
const BUFFERS = 4, names = cfg => [...BASE, ...Array.from({ length: Math.max(0, layout(cfg).count - 3) }, (_, n) => ["Q", "oQ", "q", "p"].map(x => x + (n + 3))).flat()], per = cfg => Math.ceil(names(cfg).length / BUFFERS);
let where = {};                                          // set for one configuration while its shaders are written, then kept by the engine
const places = cfg => Object.fromEntries(names(cfg).map((n, i) => [n, [i % BUFFERS, Math.floor(i / BUFFERS)]]));
const at = (n, idx) => { if (!where[n]) throw new Error("no field " + n); return `b${where[n][0]}[${where[n][1]}u*N+${idx}]`; };
const G = (n, i = "i", j = "j", k = "k") => at(n, `id(${i},${j},${k})`);
// turn  @U(i-1,j,k)  in a template into a buffer read; WGSL's own @attributes pass through
const expand = s => s.replace(/@(\w+)\(([^,()]*),([^,()]*),([^,()]*)\)/g, (m, n, i, j, k) => where[n] ? G(n, i, j, k) : m);

function shader(cfg) {
  const lay = layout(cfg), all = Array.from({ length: lay.count }, (_, n) => n), ZR = cfg.par?.ZRAT ?? 1, turning = cfg.kind === 2 && (cfg.par.F || cfg.source);
  const { nx, ny, nz, lx, ly, lz, dt, K, Ks } = cfg, f = v => { const s = Number(v).toPrecision(9); return /[.e]/.test(s) ? s : s + ".0"; };
  const dx = lx / nx, dy = ly / ny, dz = lz / nz, g = 1.4, kap = 287 / 1004.5 * 1.4;
  const series = p => { const c = []; let v = p; for (let m = 0; m < 10; m++) { c.push(v); v *= (p - 1 - m) / (m + 2); } return c.reduceRight((s, v, m) => m === 9 ? f(v) : `(${s})*x+(${f(v)})`, ""); };
  const head = `
const NX=${nx}; const NY=${ny}; const NZ=${nz}; const N=${nx * ny * (nz + 1)}u;
const rx=${f(1 / dx)}; const ry=${f(1 / dy)}; const rz=${f(1 / dz)}; const DT=${f(dt)}; const DZ=${f(dz)};
const K=${f(K)}; const KS=${f(Ks)}; const g=9.81; const CPLV=${f(2.5e6 / 1004.5)}; const RVD=${f(461.6 / 287)};
const up=0.55; const dn=0.45; const h=0.5; const qr=0.25;
struct Par { h:f32, dts:f32, inv:f32, sp:f32, cz:f32, al:f32, sun:f32, sq:f32 }
${[0, 1, 2, 3].map(b => `@group(0) @binding(${b}) var<storage,read_write> b${b}:array<f32>;`).join("\n")}
@group(0) @binding(4) var<storage,read> base:array<f32>;
@group(0) @binding(5) var<storage,read_write> m2:array<f32>;
@group(0) @binding(6) var<storage,read_write> top:array<atomic<u32>>;
@group(0) @binding(7) var<uniform> P:Par;
@group(0) @binding(8) var<storage,read> tgt:array<f32>;
fn Pb(k:i32)->f32{return base[k];} fn Rb(k:i32)->f32{return base[NZ+k];} fn Tb(k:i32)->f32{return base[2*NZ+k];}
fn Hb(k:i32)->f32{return base[3*NZ+k];} fn Qb(k:i32)->f32{return base[4*NZ+k];} fn Ub(k:i32)->f32{return base[5*NZ+k];} fn Eb(k:i32)->f32{return base[6*NZ+k];}
fn id(i:i32,j:i32,k:i32)->u32{ let a=select(select(i,i-NX,i>=NX),i+NX,i<0); let b=select(select(j,j-NY,j>=NY),j+NY,j<0); return u32((k*NY+b)*NX+a); }
fn pg(x:f32)->f32{return (${series(g)})*x;}
fn pk(x:f32)->f32{return (${series(kap)})*x;}
fn f5(m:f32,g3:f32,d:f32,b:f32,a:f32,c:f32,e:f32)->f32{ return (m*(37.0*(a+b)-8.0*(c+d)+(e+g3))-abs(m)*(10.0*(a-b)-5.0*(c-d)+(e-g3)))/60.0; }
fn f3(m:f32,d:f32,b:f32,a:f32,c:f32)->f32{ return (m*(7.0*(a+b)-(c+d))+abs(m)*((c-d)-3.0*(a-b)))/12.0; }
fn rho(i:i32,j:i32,k:i32)->f32{return Rb(k)+@RP(i,j,k);}
fn ro(i:i32,j:i32,k:i32)->f32{return Rb(k)+@oRP(i,j,k);}
fn qt(i:i32,j:i32,k:i32)->f32{return ${Array.from({ length: lay.water }, (_, n) => `@q${n}(i,j,k)`).join("+")};}
fn Vb(k:i32)->f32{return base[7*NZ+k];}
fn Fc(j:i32)->f32{return base[8*NZ+j];}
fn cq(i:i32,j:i32,k:i32)->f32{return 1.0/(1.0+qt(i,j,k));}
fn thm(i:i32,j:i32,k:i32)->f32{return Tb(k)+@th(i,j,k);}
fn thz(i:i32,j:i32,k:i32)->f32{ if(k<=0||k>=NZ){return 0.0;} return h*(thm(i,j,k)+thm(i,j,k-1)); }
fn c2(i:i32,j:i32,k:i32)->f32{return 1.4*(Pb(k)+@PP(i,j,k))/(Hb(k)+@TP(i,j,k));}`;

  // advective flux functions of one field: value q, mass flux m between element n-1 and n, `len` elements in the vertical
  const adv = (name, q, mx, my, mz, len) => {
    const Q = (i, j, k) => q.replace(/I/g, i).replace(/J/g, j).replace(/L/g, k);
    return `
fn x${name}(i:i32,j:i32,k:i32)->f32{ return f5(${mx},${["i-3", "i-2", "i-1", "i", "i+1", "i+2"].map(i => Q(i, "j", "k"))}); }
fn y${name}(i:i32,j:i32,k:i32)->f32{ return f5(${my},${["j-3", "j-2", "j-1", "j", "j+1", "j+2"].map(j => Q("i", j, "k"))}); }
fn z${name}(i:i32,j:i32,k:i32)->f32{ if(k<=0||k>=${len}){return 0.0;} let m=${mz};
 if(k==1||k==${len}-1){ return m*h*(${Q("i", "j", "k")}+${Q("i", "j", "k-1")}); } return f3(m,${["k-2", "k-1", "k", "k+1"].map(k => Q("i", "j", k))}); }`;
  };
  const div = n => `-(x${n}(i+1,j,k)-x${n}(i,j,k))*rx-(y${n}(i,j+1,k)-y${n}(i,j,k))*ry`;
  const cell = (body, levels = "NZ") => `
@compute @workgroup_size(8,8,1) fn main(@builtin(global_invocation_id) id3:vec3<u32>){ let i=i32(id3.x); let j=i32(id3.y); let k=i32(id3.z); if(i>=NX||j>=NY||k>=${levels}){return;} let c=id(i,j,k); ${body} }`;
  const col = body => `
@compute @workgroup_size(8,8,1) fn main(@builtin(global_invocation_id) id3:vec3<u32>){ let i=i32(id3.x); let j=i32(id3.y); if(i>=NX||j>=NY){return;} ${body} }`;

  const sg = a => `(${a === "x" ? "ro(i,j,k)+ro(i-1,j,k)" : a === "y" ? "ro(i,j,k)+ro(i,j-1,k)" : "ro(i,j,k)+ro(i,j,k-1)"})*h*KS`;
  const species = s => `${adv("q", `@q${s}(I,J,L)`, "@SU(i,j,k)", "@SV(i,j,k)", "@SW(i,j,k)", "NZ")}
fn hx(i:i32,j:i32,k:i32)->f32{return xq(i,j,k)-${sg("x")}*(@p${s}(i,j,k)-@p${s}(i-1,j,k))*rx;}
fn hy(i:i32,j:i32,k:i32)->f32{return yq(i,j,k)-${sg("y")}*(@p${s}(i,j,k)-@p${s}(i,j-1,k))*ry;}
fn hz(i:i32,j:i32,k:i32)->f32{if(k<=0||k>=NZ){return 0.0;} return zq(i,j,k)-${sg("z")}*(@p${s}(i,j,k)-@p${s}(i,j,k-1)${s === 0 ? "-(Qb(k)-Qb(k-1))" : ""})*rz*${f(ZR)};}
fn lx(i:i32,j:i32,k:i32)->f32{let m=@SU(i,j,k); return max(m,0.0)*@p${s}(i-1,j,k)+min(m,0.0)*@p${s}(i,j,k);}
fn ly(i:i32,j:i32,k:i32)->f32{let m=@SV(i,j,k); return max(m,0.0)*@p${s}(i,j-1,k)+min(m,0.0)*@p${s}(i,j,k);}
fn lz(i:i32,j:i32,k:i32)->f32{if(k<=0||k>=NZ){return 0.0;} let m=@SW(i,j,k); return max(m,0.0)*@p${s}(i,j,k-1)+min(m,0.0)*@p${s}(i,j,k);}`;

  const src = {
    begin: cell(["RP", "U", "V", "W", "TP", ...all.map(n => "Q" + n)].map(n => `${at("o" + n, "c")}=${at(n, "c")};`).join(""), "NZ+1"),
    prim: cell(`
 if(k==NZ){${at("w", "c")}=0.0;return;}
 let r=rho(i,j,k); ${at("u", "c")}=@U(i,j,k)/(h*(r+rho(i-1,j,k))); ${at("v", "c")}=@V(i,j,k)/(h*(r+rho(i,j-1,k)));
 if(k>0){${at("w", "c")}=@W(i,j,k)/(h*(r+rho(i,j,k-1)));}
 let t=@TP(i,j,k); ${at("th", "c")}=(t-Tb(k)*@RP(i,j,k))/r; ${at("PP", "c")}=Pb(k)*pg(t/Hb(k));
 ${all.map(s => `${at("q" + s, "c")}=@Q${s}(i,j,k)/r;`).join("")}`, "NZ+1"),
    mix: `
fn uu(i:i32,j:i32,k:i32)->f32{return @u(i,j,k)-Ub(k);}
fn r4x(i:i32,j:i32,k:i32,l:i32)->f32{return qr*(rho(i,j,k)+rho(i-1,j,k)+rho(i,j,l)+rho(i-1,j,l));}
fn r4y(i:i32,j:i32,k:i32,l:i32)->f32{return qr*(rho(i,j,k)+rho(i,j-1,k)+rho(i,j,l)+rho(i,j-1,l));}
fn r4h(i:i32,j:i32,k:i32)->f32{return qr*(rho(i,j,k)+rho(i-1,j,k)+rho(i,j-1,k)+rho(i-1,j-1,k));}
fn uz(i:i32,j:i32,k:i32)->f32{if(k<=0||k>=NZ){return 0.0;} return r4x(i,j,k,k-1)*(uu(i,j,k)-uu(i,j,k-1));}
fn vz(i:i32,j:i32,k:i32)->f32{if(k<=0||k>=NZ){return 0.0;} return r4y(i,j,k,k-1)*(@v(i,j,k)-Vb(k)-@v(i,j,k-1)+Vb(k-1));}
fn tz(i:i32,j:i32,k:i32)->f32{if(k<=0||k>=NZ){return 0.0;} return h*(rho(i,j,k)+rho(i,j,k-1))*(@th(i,j,k)-@th(i,j,k-1));}
fn tx(i:i32,j:i32,k:i32)->f32{return h*(rho(i,j,k)+rho(i-1,j,k))*(@th(i,j,k)-@th(i-1,j,k));}
fn ty(i:i32,j:i32,k:i32)->f32{return h*(rho(i,j,k)+rho(i,j-1,k))*(@th(i,j,k)-@th(i,j-1,k));}
fn uy(i:i32,j:i32,k:i32)->f32{return r4h(i,j,k)*(@u(i,j,k)-@u(i,j-1,k));}
fn vx(i:i32,j:i32,k:i32)->f32{return r4h(i,j,k)*(@v(i,j,k)-@v(i-1,j,k));}
fn wx(i:i32,j:i32,k:i32)->f32{return r4x(i,j,k,k-1)*(@w(i,j,k)-@w(i-1,j,k));}
fn wy(i:i32,j:i32,k:i32)->f32{return r4y(i,j,k,k-1)*(@w(i,j,k)-@w(i,j-1,k));}` + cell(`
 ${all.map(s => `${at("p" + s, "c")}=@q${s}(i,j,k);`).join("")}
 ${at("FU", "c")}=K*((rho(i,j,k)*(@u(i+1,j,k)-@u(i,j,k))-rho(i-1,j,k)*(@u(i,j,k)-@u(i-1,j,k)))*rx*rx+(uy(i,j+1,k)-uy(i,j,k))*ry*ry+(uz(i,j,k+1)-uz(i,j,k))*rz*rz*${f(ZR)});
 ${at("FV", "c")}=K*((vx(i+1,j,k)-vx(i,j,k))*rx*rx+(rho(i,j,k)*(@v(i,j+1,k)-@v(i,j,k))-rho(i,j-1,k)*(@v(i,j,k)-@v(i,j-1,k)))*ry*ry+(vz(i,j,k+1)-vz(i,j,k))*rz*rz*${f(ZR)});
 ${at("FT", "c")}=KS*((tx(i+1,j,k)-tx(i,j,k))*rx*rx+(ty(i,j+1,k)-ty(i,j,k))*ry*ry+(tz(i,j,k+1)-tz(i,j,k))*rz*rz*${f(ZR)});
 if(k>0){${at("FW", "c")}=K*((wx(i+1,j,k)-wx(i,j,k))*rx*rx+(wy(i,j+1,k)-wy(i,j,k))*ry*ry+(rho(i,j,k)*(@w(i,j,k+1)-@w(i,j,k))-rho(i,j,k-1)*(@w(i,j,k)-@w(i,j,k-1)))*rz*rz*${f(ZR)});}`),
    tendU: adv("a", "@u(I,J,L)", "h*(@U(i,j,k)+@U(i-1,j,k))", "h*(@V(i,j,k)+@V(i-1,j,k))", "h*(@W(i,j,k)+@W(i-1,j,k))", "NZ") + cell(`
 ${at("RU", "c")}=${div("a")}-(za(i,j,k+1)-za(i,j,k))*rz+@FU(i,j,k)-h*(cq(i,j,k)+cq(i-1,j,k))*(@PP(i,j,k)-@PP(i-1,j,k))*rx${turning ? "+Fc(j)*(0.25*(@V(i,j,k)+@V(i-1,j,k)+@V(i,j+1,k)+@V(i-1,j+1,k))-Vb(k)*h*(rho(i,j,k)+rho(i-1,j,k)))" : ""};`),
    tendV: adv("a", "@v(I,J,L)", "h*(@U(i,j,k)+@U(i,j-1,k))", "h*(@V(i,j,k)+@V(i,j-1,k))", "h*(@W(i,j,k)+@W(i,j-1,k))", "NZ") + cell(`
 ${at("RV", "c")}=${div("a")}-(za(i,j,k+1)-za(i,j,k))*rz+@FV(i,j,k)-h*(cq(i,j,k)+cq(i,j-1,k))*(@PP(i,j,k)-@PP(i,j-1,k))*ry${turning ? "-h*(Fc(j)+Fc(max(j-1,0)))*(0.25*(@U(i,j,k)+@U(i+1,j,k)+@U(i,j-1,k)+@U(i+1,j-1,k))-Ub(k)*h*(rho(i,j,k)+rho(i,j-1,k)))" : ""};`),
    tendW: adv("a", "@w(I,J,L)", "h*(@U(i,j,k)+@U(i,j,k-1))", "h*(@V(i,j,k)+@V(i,j,k-1))", "h*(@W(i,j,k)+@W(i,j,k-1))", "(NZ+1)") + `
fn by(i:i32,j:i32,k:i32)->f32{let q=qt(i,j,k); return @RP(i,j,k)*(1.0+q)+Rb(k)*(q-Qb(k));}` + cell(`
 if(k==0){return;}
 ${at("RW", "c")}=${div("a")}-(za(i,j,k+1)-za(i,j,k))*rz+@FW(i,j,k)-h*(cq(i,j,k)+cq(i,j,k-1))*((@PP(i,j,k)-@PP(i,j,k-1))*rz+g*h*(by(i,j,k)+by(i,j,k-1)));`),
    tendT: adv("a", "(@th(I,J,L)+Tb(L)-300.0)", "@U(i,j,k)", "@V(i,j,k)", "@W(i,j,k)", "NZ") + cell(`
 let r=-((@U(i+1,j,k)-@U(i,j,k))*rx+(@V(i,j+1,k)-@V(i,j,k))*ry+(@W(i,j,k+1)-@W(i,j,k))*rz); ${at("RR", "c")}=r;
 ${at("RT", "c")}=${div("a")}-(za(i,j,k+1)-za(i,j,k))*rz+@FT(i,j,k)+300.0*r;`),
    ainit: cell(`
 ${at("WP", "c")}=@oW(i,j,k)-@W(i,j,k); ${at("SW", "c")}=0.0; if(k==NZ){return;}
 ${[["UP", "U"], ["VP", "V"], ["R2", "RP"], ["T2", "TP"]].map(([a, b]) => `${at(a, "c")}=@o${b}(i,j,k)-@${b}(i,j,k);`).join("")} ${at("SU", "c")}=0.0; ${at("SV", "c")}=0.0;
 let p=c2(i,j,k)*(@oTP(i,j,k)-@TP(i,j,k)); ${at("PA", "c")}=p; ${at("PO", "c")}=p;`, "NZ+1"),
    factor: col(`
 let k2=(P.dts*up)*(P.dts*up); var tc=0.0;
 for(var k=1;k<NZ;k++){ let c=id(i,j,k); let q=h*(cq(i,j,k)+cq(i,j,k-1)); let cl=c2(i,j,k-1); let cu=c2(i,j,k);
  let a=-k2*(q*cl*thz(i,j,k-1)*rz*rz-g*h*rz); let e=-k2*(q*cu*thz(i,j,k+1)*rz*rz+g*h*rz); let d=1.0+k2*q*thz(i,j,k)*rz*rz*(cu+cl);
  let n=1.0/(d-a*tc); tc=e*n; ${at("TA", "c")}=select(a,0.0,k==1); ${at("TI", "c")}=n; ${at("TC", "c")}=tc; }`),
    auv: `fn pd(i:i32,j:i32,k:i32)->f32{let a=@PA(i,j,k); return a+0.1*(a-@PO(i,j,k));}` + cell(`
 let p=pd(i,j,k); let q=cq(i,j,k);
 let a=@UP(i,j,k)+P.dts*(@RU(i,j,k)-h*(q+cq(i-1,j,k))*(p-pd(i-1,j,k))*rx); ${at("UP", "c")}=a; ${at("SU", "c")}+=a;
 let b=@VP(i,j,k)+P.dts*(@RV(i,j,k)-h*(q+cq(i,j-1,k))*(p-pd(i,j-1,k))*ry); ${at("VP", "c")}=b; ${at("SV", "c")}+=b;`),
    acol: col(`
 var rh:array<f32,${nz}>; var tt:array<f32,${nz}>; var y:array<f32,${nz + 1}>; var tf:array<f32,${nz + 1}>; let s=P.dts;
 for(var k=0;k<=NZ;k++){tf[k]=thz(i,j,k);}
 for(var k=0;k<NZ;k++){ let t=thm(i,j,k); let ul=@UP(i,j,k); let ur=@UP(i+1,j,k); let vl=@VP(i,j,k); let vr=@VP(i,j+1,k); let lo=@WP(i,j,k); let hi=@WP(i,j,k+1);
  rh[k]=@R2(i,j,k)+s*(@RR(i,j,k)-(ur-ul)*rx-(vr-vl)*ry-dn*(hi-lo)*rz);
  tt[k]=@T2(i,j,k)+s*(@RT(i,j,k)-h*(ur*(t+thm(i+1,j,k))-ul*(t+thm(i-1,j,k)))*rx-h*(vr*(t+thm(i,j+1,k))-vl*(t+thm(i,j-1,k)))*ry-dn*(hi*tf[k+1]-lo*tf[k])*rz); }
 y[0]=0.0; y[NZ]=0.0;
 for(var k=1;k<NZ;k++){ let c=id(i,j,k);
  let p1=c2(i,j,k)*(up*tt[k]+dn*@T2(i,j,k)); let p0=c2(i,j,k-1)*(up*tt[k-1]+dn*@T2(i,j,k-1)); let rm=h*(up*rh[k]+dn*@R2(i,j,k)+up*rh[k-1]+dn*@R2(i,j,k-1));
  y[k]=(@WP(i,j,k)+s*(@RW(i,j,k)-h*(cq(i,j,k)+cq(i,j,k-1))*(p1-p0)*rz-g*rm)-${at("TA", "c")}*y[k-1])*${at("TI", "c")}; }
 for(var k=NZ-2;k>=1;k--){ y[k]-=@TC(i,j,k)*y[k+1]; }
 for(var k=0;k<NZ;k++){ let c=id(i,j,k); ${at("R2", "c")}=rh[k]-s*up*(y[k+1]-y[k])*rz; let t=tt[k]-s*up*(y[k+1]*tf[k+1]-y[k]*tf[k])*rz; ${at("T2", "c")}=t;
  ${at("SW", "c")}+=up*y[k]+dn*${at("WP", "c")}; ${at("WP", "c")}=y[k]; ${at("PO", "c")}=${at("PA", "c")}; ${at("PA", "c")}=c2(i,j,k)*t; }`),
    afin: cell(`${[["SU", "U", "UP"], ["SV", "V", "VP"], ["SW", "W", "WP"]].map(([s, u, p]) => `${at(s, "c")}=${at(u, "c")}+${at(s, "c")}*P.inv; ${at(u, "c")}+=${at(p, "c")};`).join("")} ${at("RP", "c")}+=${at("R2", "c")}; ${at("TP", "c")}+=${at("T2", "c")};`),
    fall: `fn vt(q:f32,r:f32,s:f32)->f32{return 36.34*pow(0.001*q+1e-20,0.1346)*sqrt(s/r);}` + col(`
 var m=0.0; let s=rho(i,j,0); for(var k=0;k<NZ;k++){ let q=@Q2(i,j,k); if(q>1e-12){m=max(m,vt(q,rho(i,j,k),s));} } atomicMax(&top[0],bitcast<u32>(m));`),
    rain: `fn vt(q:f32,r:f32,s:f32)->f32{return 36.34*pow(0.001*q+1e-20,0.1346)*sqrt(s/r);}` + col(`
 let n=i32(bitcast<f32>(atomicLoad(&top[0]))*DT*rz/0.8)+1; let hs=DT/f32(n); let s0=rho(i,j,0); var rq:array<f32,${nz}>; var wet=0;
 for(var k=0;k<NZ;k++){ rq[k]=max(@Q2(i,j,k),0.0); if(rq[k]>1e-12){wet=k+1;} }
 if(wet>0){ for(var s=0;s<n;s++){ var f=rq[0]*vt(rq[0],s0,s0); m2[j*NX+i]+=hs*f;
  for(var k=0;k<wet;k++){ var fu=0.0; if(k+1<NZ){fu=rq[k+1]*vt(rq[k+1],rho(i,j,k+1),s0);} rq[k]+=hs*(fu-f)*rz; f=fu; } } }
 for(var k=0;k<NZ;k++){ let c=id(i,j,k); let r=rho(i,j,k); let x=@TP(i,j,k)/Hb(k); let p=Pb(k)*(1.0+pg(x)); let pi=Eb(k)*(1.0+pk(x));
  var qv=@Q0(i,j,k)/r; var qc=@Q1(i,j,k)/r; var qn=rq[k]/r; var th=(Hb(k)+@TP(i,j,k))/r/(1.0+RVD*qv);
  let c0=max(qc,0.0); var a=max(qn,0.0); var mv=0.0;
  if(c0>0.0){ var cr=0.0; if(a>0.0){cr=pow(a,0.875);} mv=c0-(c0-DT*max(0.001*(c0-0.001),0.0))/(1.0+DT*2.2*cr); mv=min(max(mv,0.0),c0); }
  qc-=mv; qn+=mv;
  let T=th*pi; let qs=380.0/p*exp(17.27*(T-273.0)/(T-36.0)); let adj=(qv-qs)/(1.0+qs*4093.0*CPLV/((T-36.0)*(T-36.0))); let cl=max(qc,0.0); let cd=max(adj,-cl); var ev=0.0; a=max(qn,0.0);
  if(a>0.0&&qs>qv){ let m=0.001*r; let q=m*a; ev=min(min(DT*(1.6+124.9*pow(q,0.2046))*pow(q,0.525)/(2.55e6/(0.01*p*qs)+5.4e5)*(qs-qv)/(m*qs),max(-adj-cl,0.0)),a); }
  th+=CPLV/pi*(cd-ev); qv+=ev-cd; qc+=cd; qn-=ev;
  ${at("TP", "c")}=r*th*(1.0+RVD*qv)-Hb(k); ${at("Q0", "c")}=qv*r; ${at("Q1", "c")}=qc*r; ${at("Q2", "c")}=qn*r; }`),
  };
  for (const s of all) {
    src["move" + s] = species(s) + cell(`${at("Q" + s, "c")}=@oQ${s}(i,j,k)-P.h*((hx(i+1,j,k)-hx(i,j,k))*rx+(hy(i,j+1,k)-hy(i,j,k))*ry+(hz(i,j,k+1)-hz(i,j,k))*rz);`);
    src["low" + s] = species(s) + cell(`
 let ax=vec2<f32>(lx(i,j,k),lx(i+1,j,k)); let ay=vec2<f32>(ly(i,j,k),ly(i,j+1,k)); let az=vec2<f32>(lz(i,j,k),lz(i,j,k+1));
 let l=@oQ${s}(i,j,k)-P.h*((ax.y-ax.x)*rx+(ay.y-ay.x)*ry+(az.y-az.x)*rz);
 let o=(max(hx(i+1,j,k)-ax.y,0.0)-min(hx(i,j,k)-ax.x,0.0))*rx+(max(hy(i,j+1,k)-ay.y,0.0)-min(hy(i,j,k)-ay.x,0.0))*ry+(max(hz(i,j,k+1)-az.y,0.0)-min(hz(i,j,k)-az.x,0.0))*rz;
 ${at("LOW", "c")}=l; ${at("LIM", "c")}=min(max(l,0.0)/(P.h*o+1e-30),1.0);`);
    src["high" + s] = species(s) + `
fn cx(i:i32,j:i32,k:i32)->f32{let a=hx(i,j,k)-lx(i,j,k); return a*select(@LIM(i,j,k),@LIM(i-1,j,k),a>0.0);}
fn cy(i:i32,j:i32,k:i32)->f32{let a=hy(i,j,k)-ly(i,j,k); return a*select(@LIM(i,j,k),@LIM(i,j-1,k),a>0.0);}
fn cz(i:i32,j:i32,k:i32)->f32{if(k<=0||k>=NZ){return 0.0;} let a=hz(i,j,k)-lz(i,j,k); return a*select(@LIM(i,j,k),@LIM(i,j,k-1),a>0.0);}` + cell(`
 ${at("Q" + s, "c")}=@LOW(i,j,k)-P.h*((cx(i+1,j,k)-cx(i,j,k))*rx+(cy(i,j+1,k)-cy(i,j,k))*ry+(cz(i,j,k+1)-cz(i,j,k))*rz);`);
  }
  if (cfg.kind === 2) { delete src.fall; delete src.rain; const ph = physics(cfg, { at, cell, col, f }); Object.assign(src, ph.src); src.order = ph.order; }
  const order = src.order; delete src.order;
  const out = Object.fromEntries(Object.entries(src).map(([k, v]) => [k, expand(head + v)]));
  out.order = order; return out;
}

export async function openGpu() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return null;
  const l = adapter.limits;
  if (l.maxStorageBuffersPerShaderStage < 8) return null;
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize } });
  const i = adapter.info || {};
  return { device, limit: Math.min(l.maxStorageBufferBindingSize, l.maxBufferSize), software: !!i.isFallbackAdapter || /swiftshader|llvmpipe/i.test(i.architecture + i.description),
    label: [i.description || [i.vendor, i.architecture].filter(Boolean).join(" ")].filter(Boolean)[0] || "graphics card" };
}

export class GpuEngine {
  static bufferBytes(cfg) { const { nx, ny, nz } = cfg; return Math.max(nx * ny * (nz + 1) * 4 * per(cfg), cfg.source ? nx * ny * nz * 40 : 0); }   // largest single buffer
  static can(cfg) { return cfg.kind === 1 || cfg.kind === 2 && !layout(cfg).elec; }
  static bytes(cfg) { return GpuEngine.bufferBytes(cfg) * (BUFFERS + (cfg.source ? 1 : 0)); }

  // `seed` is a CpuEngine with the same levels: on a tiny grid it supplies the balanced base state; for full physics it is the whole start
  static async create(gpu, cfg, seed) {
    const e = new GpuEngine(), d = gpu.device, { nx, ny, nz } = cfg;
    Object.assign(e, { cfg, device: d, name: "gpu", base: seed.base, lost: null, n: nx * ny * (nz + 1), garbage: [] });
    d.lost.then(i => e.lost = i.message || "the graphics card was reset");
    d.pushErrorScope("out-of-memory"); d.pushErrorScope("validation");
    const make = (size, usage) => { const b = d.createBuffer({ size, usage }); e.garbage.push(b); return b; }, S = GPUBufferUsage;
    e.buf = Array.from({ length: BUFFERS }, () => make(GpuEngine.bufferBytes(cfg), S.STORAGE | S.COPY_SRC | S.COPY_DST));
    where = e.where = places(cfg); e.all = Array.from({ length: layout(cfg).count }, (_, n) => n); const full = cfg.kind === 2;
    const base = make((8 * nz + ny) * 4, S.STORAGE | S.COPY_DST);
    e.rain = make(nx * ny * 4 * (full ? M2.length : 1), S.STORAGE | S.COPY_SRC | S.COPY_DST); e.tgt = make(cfg.source ? nx * ny * nz * 40 : 16, S.STORAGE | S.COPY_DST); e.top = make(16, S.STORAGE | S.COPY_DST);
    const [p, r, t, q, u, vb] = seed.base, row = cfg.frow || Array(ny).fill(cfg.par?.F || 0);
    d.queue.writeBuffer(base, 0, Float32Array.from([...p, ...r, ...t, ...r.map((v, k) => v * t[k]), ...q, ...u, ...p.map(v => (v / 1e5) ** (287 / 1004.5)), ...vb, ...row]));

    const groups = d.createBindGroupLayout({ entries: [...[0, 1, 2, 3].map(b => [b, "storage"]), [4, "read-only-storage"], [5, "storage"], [6, "storage"], [7, "uniform"], [8, "read-only-storage"]]
      .map(([binding, type]) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset: type === "uniform" } })) });
    const pl = d.createPipelineLayout({ bindGroupLayouts: [groups] }), code = shader(cfg); e.order = code.order; delete code.order;
    e.pipe = Object.fromEntries(await Promise.all(Object.entries(code).map(async ([k, c]) => {
      const m = d.createShaderModule({ code: c, label: k });
      return [k, await d.createComputePipelineAsync({ layout: pl, compute: { module: m, entryPoint: "main" }, label: k })];
    })));
    const dt = cfg.dt, ms = [1, 3, 6], hs = [dt / 3, dt / 2, dt], par = make(256 * 3, S.UNIFORM | S.COPY_DST);
    for (const s of [0, 1, 2]) d.queue.writeBuffer(par, 256 * s, new Float32Array([hs[s], hs[s] / ms[s], 1 / ms[s], 0, 0, 0, 0, 0])); e.par = par; e.steps = 0; e.engine = seed;
    e.group = d.createBindGroup({ layout: groups, entries: [...e.buf, base, e.rain, e.top].map((buffer, binding) => ({ binding, resource: { buffer } })).concat({ binding: 7, resource: { buffer: par, size: 32 } }, { binding: 8, resource: { buffer: e.tgt } }) });
    if (full) await e.upload(seed); else e.start();
    const bad = await d.popErrorScope(), memory = await d.popErrorScope();
    if (memory) { e.free(); throw new Error("out of memory"); }
    if (bad) { e.free(); throw new Error(bad.message); }
    return e;
  }

  // the whole start, taken from the processor's engine
  async upload(seed) {
    const n = ["rho", "U", "V", "W", "T", ...this.all.map(i => `q${i}`)], fields = await seed.read(n), map = { rho: "RP", U: "U", V: "V", W: "W", T: "TP" }, L = this.cfg.nx * this.cfg.ny;
    for (const k of n) { const w = this.where[map[k] || "Q" + k.slice(1)]; this.device.queue.writeBuffer(this.buf[w[0]], w[1] * this.n * 4, fields[k]); }
    const m = await seed.read(MAPS.filter(n => M2.includes(n)).map(n => "m:" + n)), put = (k, v) => this.device.queue.writeBuffer(this.rain, M2.indexOf(k) * L * 4, v); for (const k in m) put(k, m[k]); put("ts0", seed.sea()); put("land", seed.land() || new Float32Array(L).fill(this.cfg.par.SFC === 2 ? 1 : 0));
    if (this.cfg.source) this.targets(seed);
  }
  // the air at the edges, at two times
  targets(seed) { const { nx, ny, nz } = this.cfg, S = nx * ny * nz; for (const t of [0, 1]) for (let m = 0; m < 5; m++) { const v = seed.target(t, m) || seed.target(0, m); this.device.queue.writeBuffer(this.tgt, (t * 5 + m) * S * 4, v); } this.device.queue.writeBuffer(this.rain, M2.indexOf("ts0") * nx * ny * 4, seed.sea()); }
  start() {
    const { nx, ny, nz, lx, ly, lz, a } = this.cfg, [, rb, tb, qb, ub] = this.base, L = nx * ny, RP = new Float32Array(this.n), U = new Float32Array(this.n), Q = new Float32Array(this.n);
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
      const z = (k + .5) * lz / nz, y = (j + .5) * ly / ny - ly / 2;
      for (let i = 0; i < nx; i++) {
        const x = (i + .5) * lx / nx - lx / 2, d = Math.min(1, Math.sqrt((x * x + y * y) / 1e8 + (z - 1500) ** 2 / 2.25e6)), t = a * Math.cos(Math.PI / 2 * d) ** 2 * (1 + 461.6 / 287 * qb[k]);
        RP[k * L + j * nx + i] = -rb[k] * t / (tb[k] + t);
      }
    }
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = k * L + j * nx + i, l = k * L + j * nx + (i + nx - 1) % nx;
      U[c] = ub[k] * (rb[k] + .5 * (RP[c] + RP[l])); Q[c] = qb[k] * (rb[k] + RP[c]);
    }
    for (const [n, v] of [["RP", RP], ["U", U], ["Q0", Q]]) this.device.queue.writeBuffer(this.buf[this.where[n][0]], this.where[n][1] * this.n * 4, v);
  }

  encode(count) {
    const { nx, ny, nz } = this.cfg, X = Math.ceil(nx / 8), Y = Math.ceil(ny / 8), full = this.cfg.kind === 2, enc = this.device.createCommandEncoder();
    if (full) { const c = this.engine.sky((this.steps + count / 2) * this.cfg.dt); for (const s of [0, 1, 2]) this.device.queue.writeBuffer(this.par, 256 * s + 16, new Float32Array([c.cz, c.al, c.sun, 0])); this.steps += count; }
    for (let q = 0; q < count; q++) {
      enc.clearBuffer(this.top);
      const p = enc.beginComputePass();
      let off = 0;
      const run = (k, z = nz + 1) => { p.setPipeline(this.pipe[k]); p.setBindGroup(0, this.group, [off]); p.dispatchWorkgroups(X, Y, z); };
      run("begin");
      [1, 3, 6].forEach((m, s) => {
        off = 256 * s;
        run("prim"); if (!s) run("mix");
        for (const k of ["tendU", "tendV", "tendW", "tendT", "ainit"]) run(k);
        run("factor", 1);
        for (let i = 0; i < m; i++) { run("auv"); run("acol", 1); }
        run("afin");
        for (const w of this.all) if (s < 2) run("move" + w); else { run("low" + w); run("high" + w); }
      });
      if (full) for (const k of this.order) run(k, k === "edge" ? nz : k === "prim" ? nz + 1 : 1); else { run("fall", 1); run("rain", 1); }
      p.end();
    }
    this.device.queue.submit([enc.finish()]);
  }
  // submit in short pieces: a long one freezes the desktop and some drivers then reset the card
  async step(count) {
    this.chunk ||= 1;
    while (count > 0) {
      const n = Math.min(count, this.chunk), t = performance.now();
      this.encode(n);
      await this.device.queue.onSubmittedWorkDone();
      if (this.lost) throw new Error(this.lost);
      const ms = performance.now() - t;
      count -= n;
      if (n === this.chunk) this.chunk = Math.max(1, Math.min(64, Math.round(n * Math.min(2, 60 / Math.max(ms, 1)))));
    }
  }
  async read(names) {
    const where = this.where, map = { rho: "RP", U: "U", V: "V", W: "W", T: "TP", qv: "Q0", qc: "Q1", qr: "Q2", qi: "Q3", qs: "Q4", qg: "Q5", ...Object.fromEntries(this.all.map(n => [`q${n}`, `Q${n}`])) }, { nx, ny, nz } = this.cfg, L = nx * ny, out = {};
    const plan = names.map(n => n === "rain" ? [n, this.rain, 0, L] : n.startsWith("m:") ? M2.includes(n.slice(2)) ? [n.slice(2), this.rain, M2.indexOf(n.slice(2)) * L * 4, L] : [n.slice(2), this.rain, 0, L, 1] : [n, this.buf[where[map[n]][0]], where[map[n]][1] * this.n * 4, L * (nz + (n === "W"))]);
    const stage = this.device.createBuffer({ size: plan.reduce((s, p) => s + p[3] * 4, 0), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), enc = this.device.createCommandEncoder();
    let o = 0;
    for (const p of plan) { enc.copyBufferToBuffer(p[1], p[2], stage, o, p[3] * 4); o += p[3] * 4; }
    this.device.queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(stage.getMappedRange().slice(0));
    o = 0;
    for (const p of plan) { out[p[0]] = p[4] ? new Float32Array(p[3]) : all.subarray(o, o + p[3]); o += p[3]; }
    stage.destroy();
    return out;
  }
  async heat() { const n = [0, 1, 2, 3, 4, 5, 6, 7, 8], h = await this.read(n.map(i => `m:h${i}`)), a = this.cfg.lx / this.cfg.nx * this.cfg.ly / this.cfg.ny; return [...n.map(i => h[`h${i}`].reduce((s, v) => s + v, 0) * a), 0, 0]; }
  flashes() { return { count: 0, list: [], field: 0 }; }
  free() { this.garbage.forEach(b => b.destroy()); }
}
