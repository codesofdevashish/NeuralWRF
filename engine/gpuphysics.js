// The physics of physics.c as compute shaders: open edges, sea and ground, boundary layer, cooling, six kinds of water, chemistry.
// Lightning is not here: its electric field needs the whole area at once, so runs with lightning use the processor.
import { layout } from "./cpu.js";
export const M2 = ["rain", "tsfc", "ps", "sun", "hu", "hv", "oml", "oq", "wst", "pblh", "cdv", "icefall", "dep", "land", "ts0", "h0", "h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "x0", "x1", "x2", "x3", "ustar"];
const gamma = z => { const c = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]; z -= 1; let x = .99999999999980993; c.forEach((v, i) => x += v / (z + i + 1)); const t = z + 7.5; return Math.sqrt(2 * Math.PI) * t ** (z + .5) * Math.exp(-t) * x; };

export function physics(cfg, { at, cell, col, f }) {
  const { nz, lz, nx, ny, lx, ly, dt, par: p } = cfg, { water, chem, count } = layout(cfg), ice = water === 6, dz = lz / nz, dx = lx / nx, top = Math.min(nz, 48, Math.floor(4000 / dz) + 2), za = .5 * dz, k = .4, D = { ALB: .2, WET: .3, Z0: .1, OML: 50, OLAPSE: .14, ...p };
  const corr = z0 => D.LOG10 ? Math.log(10 / z0) / Math.log(za / z0) : 1, cs = corr(2e-4), cl = corr(D.Z0), cland = (k / Math.log(10 / D.Z0)) ** 2, m2 = (n, i = "i", j = "j") => `m2[${M2.indexOf(n)}u*u32(NX*NY)+u32((${j})*NX+(${i}))]`, q = s => at("Q" + s, "c"), S = {};
  const head = `
fn ex(x:f32)->f32{let n=round(x*1.44269504); let r=(x-n*0.693359375)+n*2.12194440e-4; return ldexp(1.0+r*(1.0+r*(0.5+r*(0.166666667+r*(0.0416666667+r*(0.00833333333+r*0.00138888889))))),i32(n));}   // the built-in exp may be off by many roundings
fn qsw(p:f32,T:f32)->f32{return 380.0/p*ex(17.27*(T-273.0)/(T-36.0));}
fn qsi(p:f32,T:f32)->f32{return 380.0/p*ex(21.875*(T-273.16)/(T-7.66));}
fn root(k:i32)->f32{return sqrt(Rb(0)/Rb(k));}
fn lamb(d:f32,n:f32,r:f32)->f32{return sqrt(sqrt(3.14159265*d*n/r));}
fn fallv(s:i32,rq:f32,ro:f32)->f32{ if(rq<1e-9){return 0.0;} if(s==2){return 36.34*pow(0.001*rq,0.1346)*ro;} if(s==3){return min(3.29*pow(rq,0.16),2.0);}
 if(s==4){return 11.72*${f(gamma(4.41) / 6)}*pow(lamb(100.0,2e7,rq),-0.41)*ro;} return 330.0*${f(gamma(4.8) / 6)}*pow(lamb(500.0,4e6,rq),-0.8)*ro; }
const VOL=${f(dx * ly / ny * dz)}; const LV=2.5e6; const LF=3.34e5; const CP=1004.5;`;

  /* ---------- open edges, soft lid ---------- */
  const rim = Math.trunc(p.RIM || 0), lid = Math.trunc((lz - 4000) / dz), tq = n => `(tgt[${n}u*u32(NX*NY*NZ)+c]+P.al*(tgt[${n + 5}u*u32(NX*NY*NZ)+c]-tgt[${n}u*u32(NX*NY*NZ)+c]))`, o3 = f((p.O3 || 0) * 1e-9 / .02897), pull = (n, t) => `${at(n, "c")}+=w*(${t}-${at(n, "c")});`;
  S.edge = head + cell(`
 let d=min(min(i,NX-1-i),min(j,NY-1-j));
 if(d<${rim}){ let a=1.0-f32(d)/${f(rim || 1)}; let w=0.1*a*a; ${at("W", "c")}*=1.0-w;
  ${cfg.source ? pull("RP", tq(0)) + pull("U", tq(1)) + pull("V", tq(2)) + pull("TP", tq(3)) + pull("Q0", tq(4)) : `${at("TP", "c")}*=1.0-w; ${at("RP", "c")}*=1.0-w; ${pull("U", "Ub(k)*Rb(k)")} ${pull("V", "Vb(k)*Rb(k)")} ${pull("Q0", "Qb(k)*Rb(k)")}`}
  ${Array.from({ length: count - 1 }, (_, n) => pull("Q" + (n + 1), chem && n + 1 === chem + 3 ? `${o3}*Rb(k)` : "0.0")).join("")} }
 if(k>=${lid}){ let s=sin(1.57079633*(f32(k)*DZ-${f(lz - 4000)})/4000.0); if(s>0.0){ ${at("W", "c")}/=1.0+s*s*DT/60.0; } }`);

  /* ---------- sun, ground, sea, boundary layer ---------- */
  const tri = `
fn diffuse(q:ptr<function,array<f32,${top}>>,r:ptr<function,array<f32,${top}>>,rk:ptr<function,array<f32,${top + 1}>>,n:i32){ var c:array<f32,${top}>; var d:array<f32,${top}>; let s=DT/(DZ*DZ);
 for(var k=0;k<n;k++){ var lo=0.0; var hi=0.0; if(k>0){lo=s*(*rk)[k]/(*r)[k];} if(k+1<n){hi=s*(*rk)[k+1]/(*r)[k];} var m=1.0+lo+hi; if(k>0){m+=lo*c[k-1];} m=1.0/m; c[k]=-hi*m; var b=(*q)[k]; if(k>0){b+=lo*d[k-1];} d[k]=b*m; }
 for(var k=n-1;k>=0;k--){ var b=d[k]; if(k+1<n){b-=c[k]*(*q)[k+1];} (*q)[k]=b; } }`;
  const mixed = Array.from({ length: count }, (_, m) => m).filter(m => m && m !== 2 && !(ice && (m === 4 || m === 5)));
  S.sfc = head + tri + `
fn depth(M2:f32,h0:f32)->f32{ let a=${f(9.81 * 2.9e-4 * D.OLAPSE)}; var h=h0; for(var n=0;n<40;n++){ let e=h-${f(D.OML)}; let dr=e-e*e/(2.0*h); if(a*dr*h*h*h>=0.65*M2||h>400.0){break;} h+=0.5; } return h; }` + col(`
 let u=h*(@u(i,j,0)+@u(i+1,j,0))+${f(p.GU || 0)}; let v=h*(@v(i,j,0)+@v(i,j+1,0))+${f(p.GV || 0)}; var lwp=0.0;
 for(var k=0;k<NZ;k++){ lwp+=(@Q1(i,j,k)${ice ? "+0.3*(@Q3(i,j,k)+@Q4(i,j,k)+@Q5(i,j,k))" : ""})*DZ; }
 var r:array<f32,${top}>; var th:array<f32,${top}>; var qv:array<f32,${top}>; var t0:array<f32,${top}>; var q0_:array<f32,${top}>; var rk:array<f32,${top + 1}>; var base_=0.0;
 for(var k=0;k<${top};k++){ r[k]=rho(i,j,k); qv[k]=@q0(i,j,k); q0_[k]=qv[k]; t0[k]=thm(i,j,k)/(1.0+RVD*qv[k]); if(k==0){base_=t0[0];} th[k]=t0[k]-base_; }
 let sw=P.sun/(1.0+0.1125*max(lwp,0.0)*150.0); let ps=Pb(0)+@PP(i,j,0)+0.5*DZ*g*r[0]*(1.0+qv[0]); let pis=pow(ps/1e5,${f(287 / 1004.5)}); ${m2("sun")}=sw; ${m2("ps")}=ps;
 ${p.SFC ? `
 let land=${m2("land")}>0.5; let V=sqrt(u*u+v*v); let wq=1.2*${m2("wst")}; let Vh=sqrt(V*V+wq*wq+0.01); let co=select(${f(cs)},${f(cl)},land); let V10=V*co;
 var cd=2e-3; if(V10<20.0){cd=7e-4+6.5e-5*V10;} if(land){cd=${f(cland)};} cd*=co*co; let ce=select(${f(1.1e-3 * cs * cs)},${f(.7 * cland * cl)},land);
 ${cfg.source ? `if(!select(${!!p.OCEAN},${!!p.SUN},land)){${m2("tsfc")}=${m2("ts0")};}` : ""} let Ts=${m2("tsfc")}; let a=ce*Vh*DT/DZ; let wet=select(1.0,${f(D.WET)},land); let dth=(Ts/pis-base_)*a/(1.0+a); let dq=wet*a/(1.0+a)*(qsw(ps,Ts)-qv[0]);
 let hs=r[0]*CP*pis*dth*DZ/DT; let le=r[0]*LV*dq*DZ/DT; ${m2("h6")}+=hs*DT; ${m2("h7")}+=le*DT; th[0]+=dth; qv[0]+=dq;
 if(land){ ${p.SUN ? `let e=max(qv[0],1e-6)*ps/(0.622+qv[0])/100.0; let Ta=(base_+th[0])*pis; let ea=min(1.24*pow(e/Ta,0.142857143)*(1.0+0.22*(1.0-1.0/(1.0+20.0*max(lwp,0.0)))),1.0); ${m2("tsfc")}+=DT/2e5*(${f(1 - D.ALB)}*sw+0.97*5.67e-8*(ea*Ta*Ta*Ta*Ta-Ts*Ts*Ts*Ts)-hs-le);` : ""} }
 ${p.OCEAN ? `else { let tau=r[0]*cd*V/1025.0; let fc=Fc(j); let nu=${m2("hu")}+DT*tau*u; let nv=${m2("hv")}+DT*tau*v; let cf=cos(fc*DT); let sf=sin(fc*DT); let hu=nu*cf+nv*sf; let hv=nv*cf-nu*sf; let hn=depth(hu*hu+hv*hv,${m2("oml")}); let ee=hn-${f(D.OML)};
  ${m2("hu")}=hu; ${m2("hv")}=hv; ${m2("oml")}=hn; ${m2("oq")}+=DT*(hs+le)/${f(1025 * 3990)}; ${m2("tsfc")}=${m2("ts0")}-${f(D.OLAPSE)}*ee*ee/(2.0*hn)-${m2("oq")}/hn; }` : ""}
 let t1=base_+th[0]; let wb=max(g/t1*(hs/(r[0]*CP)+0.61*t1*le/(r[0]*LV)),0.0); let us=sqrt(cd)*V; let tv=th[0]+base_*0.61*qv[0]+th[0]*0.61*qv[0];
 var hp=${f(p.PBLH || 0)}; if(hp<=0.0){ hp=0.0; for(var k=1;k<${top - 1};k++){ let x=th[k]+(base_+th[k])*0.61*qv[k]; if(x>tv+0.5){ let w=th[k-1]+(base_+th[k-1])*0.61*qv[k-1]; hp=(f32(k)-0.5+clamp((tv+0.5-w)/max(x-w,1e-3),0.0,1.0))*DZ; break; } }
  hp=max(hp,select(min(700.0*us,1500.0),min(0.3*us/max(abs(Fc(j)),2e-5),1500.0),wb>0.0)); hp=clamp(hp,200.0,3500.0); }
 let wst=pow(wb*hp+1e-30,0.333333333); let ws=pow(us*us*us+0.6*wst*wst*wst+1e-30,0.333333333); let es3=pow(sqrt(ce)*V,3.0); let es=select(pow(es3+0.6*wst*wst*wst+1e-30,0.333333333),ws,land);
 ${m2("wst")}=wst; ${m2("pblh")}=hp; ${m2("cdv")}=cd*Vh; var n=1; rk[0]=0.0;
 for(var k=1;k<${top};k++){ let z=f32(k)*DZ; var s=0.0; if(z<hp){ let y=1.0-z/hp; s=0.4*z*y*y; n=k+1; } ${at("LIM", "id(i,j,k)")}=ws*s; rk[k]=0.5*(r[k]+r[k-1])*es*s; }
 if(n>1){ diffuse(&th,&r,&rk,n); diffuse(&qv,&r,&rk,n); ${mixed.map(m => `{ var x:array<f32,${top}>; for(var k=0;k<n;k++){x[k]=@Q${m}(i,j,k)/r[k];} diffuse(&x,&r,&rk,n); for(var k=0;k<n;k++){let c=id(i,j,k); ${at("Q" + m, "c")}=x[k]*r[k];} }`).join("")} }
 for(var k=0;k<${top};k++){ let c=id(i,j,k); let dt_=th[k]-(t0[k]-base_); let dq_=qv[k]-q0_[k]; ${at("Q0", "c")}+=r[k]*dq_; ${at("TP", "c")}+=r[k]*(dt_*(1.0+RVD*qv[k])+t0[k]*RVD*dq_); }` : ""}`);
  for (const [n, W, a, b, gm] of [["sfcu", "U", "i-1", "j", p.GU || 0], ["sfcv", "V", "i", "j-1", p.GV || 0]]) S[n] = head + tri + `
fn wr(i:i32)->i32{return select(i,i+NX,i<0);} fn wj(j:i32)->i32{return select(j,j+NY,j<0);}` + col(`
 var r:array<f32,${top}>; var x:array<f32,${top}>; var x0:array<f32,${top}>; var rk:array<f32,${top + 1}>; var n=1; let a=${a}; let b=${b};
 for(var k=0;k<${top};k++){ r[k]=h*(rho(i,j,k)+rho(a,b,k)); x[k]=@${W}(i,j,k)/r[k]+${f(gm)}; x0[k]=x[k]; rk[k]=0.0; if(k>0){ rk[k]=0.5*(r[k]+r[k-1])*0.5*(@LIM(i,j,k)+@LIM(a,b,k)); if(rk[k]>0.0){n=k+1;} } }
 x[0]/=1.0+0.5*(${m2("cdv")}+${m2("cdv", "wr(a)", "wj(b)")})*DT/DZ; if(n>1){diffuse(&x,&r,&rk,n);}
 for(var k=0;k<n;k++){ ${at(W, "id(i,j,k)")}+=(x[k]-x0[k])*r[k]; }`);
  if (p.OCEAN && (p.GU || p.GV) && !cfg.source) {
    const L = ["oml", "hu", "hv", "oq"], F = [D.OML, 0, 0, 0], cx = (p.GU || 0) * dt / dx, cy = (p.GV || 0) * dt / (ly / ny), iu = cx > 0 ? "i+1" : "i-1", ju = cy > 0 ? "j+1" : "j-1";
    S.sea1 = col(L.map((n, m) => `{ let c=${m2(n)}; var a=${f(F[m])}; var b=${f(F[m])}; if(${iu}>=0&&${iu}<NX){a=${m2(n, iu)};} if(${ju}>=0&&${ju}<NY){b=${m2(n, "i", ju)};} ${m2("x" + m)}=c+${f(Math.abs(cx))}*(a-c)+${f(Math.abs(cy))}*(b-c); }`).join("\n"));
    S.sea2 = col(L.map((n, m) => `${m2(n)}=${m2("x" + m)};`).join(""));
  }
  if (p.COOL) S.cool = col(`
 var s=0.0; for(var k=0;k<NZ;k++){ let c=id(i,j,k); let r=rho(i,j,k); let m=1.0+RVD*@Q0(i,j,k)/r; let t0=Tb(k)/(1.0+RVD*Qb(k)); let d=(Hb(k)+@TP(i,j,k))/(r*m)-t0; var x=${cfg.source ? "-0.75*CAP*clamp((Pb(k)-1e4)/1e4,0.0,1.0)" : "-d*DT/43200.0"}; x=clamp(x,-CAP,CAP); ${at("TP", "c")}+=x*r*m; s+=x*r*Eb(k); } ${m2("h8")}+=s*1004.5*DZ;`).replace(/CAP/g, f(2 / 86400 * dt));

  /* ---------- falling water, one kind at a time ---------- */
  const falls = ice ? [2, 5, 4, 3] : [2];
  falls.forEach(s => {
    S["sed" + s] = head + col(`
 var vm=0.0; var q:array<f32,${nz + 1}>; var wet=0; for(var k=0;k<NZ;k++){ q[k]=@Q${s}(i,j,k); if(q[k]>1e-10){wet=k+1; vm=max(vm,fallv(${s},q[k],root(k)));} } if(wet==0){return;}
 let n=i32(vm*DT*rz/0.8)+1; let hs=DT/f32(n);
 for(var m=0;m<n;m++){ var f=q[0]*fallv(${s},q[0],1.0); ${m2("rain")}+=hs*f; ${s > 2 ? `${m2("icefall")}+=hs*f;` : ""} for(var k=0;k<wet;k++){ var fu=0.0; if(k+1<NZ){fu=q[k+1]*fallv(${s},q[k+1],root(k+1));} q[k]+=hs*(fu-f)*rz; f=fu; } }
 for(var k=0;k<wet;k++){ ${at("Q" + s, "id(i,j,k)")}=q[k]; }`);
  });

  /* ---------- changes between kinds of water: columns, so that the heat of each kind of change can be summed ---------- */
  const g3 = f(gamma(3.41)), gg3 = f(gamma(3.8)), gsv = f(gamma(2.705)), ggv = f(gamma(2.9));
  S.water = head + `
var<private> q:array<f32,6>; var<private> dT:f32; var<private> H:array<f32,6>; var<private> m_:f32;
fn mv(a:i32,b:i32,d0:f32){ if(!(d0>0.0)){return;} let d=min(d0,max(q[a],0.0)); if(d<=0.0){return;} let pa=select(select(2,1,a<3),0,a==0); let pb=select(select(2,1,b<3),0,b==0); q[a]-=d; q[b]+=d; if(pa==pb){return;}
 var L=array<f32,3>(0.0,2.5e6,2.834e6); let l=L[pb]-L[pa]; dT+=l*d/CP; var h=3; if(pa==0){h=select(4,0,pb==1);}else if(pb==0){h=select(5,1,pa==1);}else if(pb==2){h=2;} H[h]+=l*d*m_; }
fn part(r:f32)->f32{ let x=r*DT; if(x<1e-3){return x-0.5*x*x;} return 1.0-exp(-x); }` + col(`
 for(var n=0;n<6;n++){H[n]=0.0;}
 for(var k=0;k<NZ;k++){ let c=id(i,j,k); let r=rho(i,j,k); m_=r*DZ; q[0]=@Q0(i,j,k)/r; q[1]=@Q1(i,j,k)/r; q[2]=@Q2(i,j,k)/r; ${ice ? "q[3]=@Q3(i,j,k)/r; q[4]=@Q4(i,j,k)/r; q[5]=@Q5(i,j,k)/r;" : "q[3]=0.0;q[4]=0.0;q[5]=0.0;"}
  let x=@TP(i,j,k)/Hb(k); let p=Pb(k)*(1.0+pg(x)); let pi=Eb(k)*(1.0+pk(x)); let qv0=q[0]; let T0=(Hb(k)+@TP(i,j,k))/r/(1.0+RVD*qv0)*pi; dT=0.0;
  let load=q[1]+q[2]+q[3]+q[4]+q[5]; if(load<1e-9&&q[0]<0.98*${ice ? "select(qsw(p,T0),qsi(p,T0),T0<273.16)" : "qsw(p,T0)"}){continue;}
  let ro_=sqrt(Rb(0)/r); let tc=T0-273.16;
  if(q[1]>0.0){ var cr=0.0; if(q[2]>0.0){cr=pow(q[2],0.875);} mv(1,2,q[1]-(q[1]-DT*0.001*max(q[1]-0.001,0.0))/(1.0+DT*2.2*cr)); }
  ${ice ? `if(q[3]>1e-12||q[4]>1e-12||q[5]>1e-12||(tc<0.0&&q[2]>1e-9)){
   let ls=lamb(100.0,2e7,max(r*q[4],1e-9)); let lg=lamb(500.0,4e6,max(r*q[5],1e-9)); let lr=lamb(1000.0,8e6,max(r*q[2],1e-9)); let vs=fallv(4,max(r*q[4],1e-9),ro_); let vg=fallv(5,max(r*q[5],1e-9),ro_); let vr=fallv(2,max(r*q[2],1e-9),ro_);
   let ss=0.785398*2e7*11.72*${g3}*pow(ls,-3.41)*ro_; let sg=0.785398*4e6*330.0*${gg3}*pow(lg,-3.8)*ro_;
   if(q[4]>1e-9){ var to=4; if(tc>=0.0){to=2;}else if(q[1]>5e-4&&q[4]>1e-4){to=5;} mv(1,to,q[1]*part(ss)); if(tc<0.0){mv(3,4,q[3]*part(ss*exp(0.025*tc)));} }
   if(q[5]>1e-9){ mv(1,select(2,5,tc<0.0),q[1]*part(sg)); if(tc<0.0){ mv(3,5,q[3]*part(0.1*sg));
     let ig=1.0/lg; if(q[4]>1e-9){ let is=1.0/ls; mv(4,5,DT*9.8696*0.5*exp(0.09*tc)*abs(vg-vs)*100.0/r*0.2*((2e7*is*is*is*is)*(4e6*ig)*(5.0*is*is+2.0*is*ig+0.5*ig*ig))); }
     if(q[2]>1e-9){ let il=1.0/lr; mv(2,5,DT*9.8696*abs(vg-vr)*1000.0/r*((8e6*il*il*il*il)*(4e6*ig)*(5.0*il*il+2.0*il*ig+0.5*ig*ig))); } } }
   if(tc<0.0){ if(q[2]>1e-9){ if(q[3]>1e-9){ let w=q[3]*part(0.785398*8e6*842.0*17.84/4.8*pow(lr,-3.8)*ro_); let y=min(q[2],4.0*w); mv(3,5,w); mv(2,5,y); } mv(2,5,DT*20.0*9.8696*100.0*8e6*1000.0/r*(exp(min(0.66*-tc,30.0))-1.0)*pow(lr,-7.0)); }
    if(q[3]>0.0){mv(3,4,DT*0.001*exp(0.025*tc)*max(q[3]-5e-4,0.0));} if(tc<-40.0){mv(1,3,q[1]);mv(2,5,q[2]);} }
   let T1=T0+dT; let mu=1.718e-5*pow(T1/273.0,1.5)*393.0/(T1+120.0); let Ka=1414.0*mu; let Dv=2.26e-5*pow(T1/273.0,1.81)*1e5/p; let sc=pow(mu/(r*Dv),0.333333333);
   let ven=vec2<f32>(2e7*(0.65/(ls*ls)+0.44*sc*sqrt(11.72*r*ro_/mu)*${gsv}*pow(ls,-2.705)),4e6*(0.78/(lg*lg)+0.31*sc*sqrt(330.0*r*ro_/mu)*${ggv}*pow(lg,-2.9)));
   if(T1>273.16){ mv(3,1,q[3]); for(var m=0;m<2;m++){ let t=(T0-273.16)+dT; if(q[4+m]>1e-12){mv(4+m,2,min(DT*6.28319*Ka*t/(r*LF)*ven[m],max(t,0.0)*CP/LF));} } }
   else { for(var m=0;m<2;m++){ if(q[4+m]>1e-9){ let T2=T0+dT; let qi=qsi(p,T2); let ab=2.834e6/(Ka*461.6*T2)*(2.834e6/T2)+1.0/(r*qi*Dv); let room=(q[0]-qi)/(1.0+qi*2.834e6/(CP*461.6)/T2*(2.834e6/T2)); let d=DT*6.28319*(q[0]/qi-1.0)/(r*ab)*ven[m]; if(d>0.0){mv(0,4+m,min(d,max(room,0.0)));}else{mv(4+m,0,min(-d,max(-room,0.0)));} } } } }` : ""}
  for(var it=0;it<2;it++){ let T=T0+dT; var a=1.0; ${ice ? "a=clamp(1.0-(273.16-T)/40.0,0.0,1.0);" : ""} let w=qsw(p,T); var n=0.0; if(a<1.0){n=qsi(p,T);} let qs=a*w+(1.0-a)*n; let l=a*2.5e6+(1.0-a)*2.834e6; let gm=a*w*4093.0/((T-36.0)*(T-36.0))+(1.0-a)*n*5807.8/((T-7.66)*(T-7.66)); let d=(q[0]-qs)/(1.0+l/CP*gm);
   if(d>0.0){ mv(0,1,a*d); if(a<1.0){mv(0,3,(1.0-a)*d);} } else { let y=min(-d,max(q[1],0.0)); mv(1,0,y); mv(3,0,min(-d-y,max(q[3],0.0))); } }
  if(q[2]>1e-10){ let T=T0+dT; let qs=qsw(p,T); if(q[0]<qs){ let m=0.001*r; let y=m*q[2]; let ra=(1.6+124.9*pow(y,0.2046))*pow(y,0.525)/(2.55e6/(0.01*p*qs)+5.4e5)*(qs-q[0])/(m*qs); mv(2,0,min(DT*ra,(qs-q[0])/(1.0+LV/CP*qs*4093.0/((T-36.0)*(T-36.0))))); } }
  let dq=q[0]-qv0; ${at("TP", "c")}+=r*(dT/pi*(1.0+RVD*q[0])+T0/pi*RVD*dq); ${Array.from({ length: water }, (_, n) => `${q(n)}=q[${n}]*r;`).join("")} }
 ${[0, 1, 2, 3, 4, 5].map(n => `${m2("h" + n)}+=H[${n}];`).join("")}`);

  /* ---------- smoke, NO, NO2, ozone, nitric acid ---------- */
  if (chem) {
    const R = Math.max(p.SRC || 0, dx); let norm = 0; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) norm += Math.exp(-(((i + .5) * dx - lx / 2) ** 2 + ((j + .5) * ly / ny - ly / 2) ** 2) / (R * R)); const w = f(dt / (dx * ly / ny * dz) / norm), Q = n => at("Q" + (chem + n), "c");
    S.chem = head + col(`
 { let c=id(i,j,0); let x=(f32(i)+0.5)*${f(dx)}-${f(lx / 2)}; let y=(f32(j)+0.5)*${f(ly / ny)}-${f(ly / 2)}; let s=exp(-(x*x+y*y)/${f(R * R)})*${w}; ${Q(0)}+=${f(p.SMOKE || 0)}*s; ${Q(1)}+=${f(.9 * (p.NOX || 0))}*s; ${Q(2)}+=${f(.1 * (p.NOX || 0))}*s; ${Q(3)}*=${f(1 - .004 * dt / dz)}; ${Q(2)}*=${f(1 - .002 * dt / dz)}; }
 var dep=0.0;
 for(var k=0;k<NZ;k++){ let c=id(i,j,k); let r=rho(i,j,k); let rq=@Q2(i,j,k); if(rq>1e-7){ let mm=3600.0*rq*fallv(2,rq,sqrt(Rb(0)/r)); let o=part_(8.4e-5*pow(mm,0.79)*DT); dep+=${Q(0)}*o*DZ; ${Q(0)}*=1.0-o; ${Q(4)}*=1.0-o; }
  var a=max(${Q(1)},0.0)*1e6; var b=max(${Q(3)},0.0)*1e6; var n=max(${Q(2)},0.0)*1e6; if(a+n<1e-8){continue;} let T=Pb(k)/(287.0*Rb(k)*(1.0+RVD*Qb(k))); let kr=1.80660*exp(-1500.0/T); var J=0.0; if(P.cz>0.02){J=1.67e-2*exp(-0.575/P.cz);}
  let A=DT*kr; let B=-(1.0+DT*J+DT*kr*(a+b)); let C=DT*(kr*a*b-J*n); let x=2.0*C/(-B+sqrt(max(B*B-4.0*A*C,0.0))); a-=x; b-=x; n+=x; if(P.cz>0.02){ let o=n*part_(5.5e-5*P.cz*DT); n-=o; ${Q(4)}+=o*1e-6; } ${Q(1)}=a*1e-6; ${Q(3)}=b*1e-6; ${Q(2)}=n*1e-6; } ${m2("dep")}+=dep;`).replace("@compute", "fn part_(x:f32)->f32{ if(x<1e-3){return x-0.5*x*x;} return 1.0-exp(-x); }\n@compute");
  }
  const order = ["edge", "prim", "sfc", ...(p.SFC ? ["sfcu", "sfcv"] : []), ...(S.sea1 ? ["sea1", "sea2"] : []), ...(p.COOL ? ["cool"] : []), ...falls.map(s => "sed" + s), "water", ...(chem ? ["chem"] : [])];
  return { src: S, order };
}
