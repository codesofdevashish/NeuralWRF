"use strict";
const $ = (s, r = document) => r.querySelector(s), main = $("#main");
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
let state = null, page = "", timer = 0, catalogue = null, epoch = 0;

async function api(path, body) {
  let r;
  try {
    r = await fetch("/api/" + path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch { throw new Error("NeuralWRF has closed. Open it again from its icon."); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || "That did not work.");
  return j;
}
function toast(t) { const e = $("#toast"); e.textContent = t; e.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => e.classList.remove("show"), 6000); }
const act = f => async ev => { const b = ev.currentTarget; b.disabled = true; try { await f(ev); } catch (e) { toast(e.message); } finally { b.disabled = false; } };

const spacing = m => m >= 1000 ? `${m / 1000} km` : `${m} m`;
const size = b => b >= .95 * 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : `${Math.round(b / 2 ** 20)} MB`;
function span(s, about = true) {
  const t = s < 50 ? `${Math.max(5, 5 * Math.round(s / 5))} s` : s < 5400 ? `${Math.max(1, Math.round(s / 60))} min` : s < 172800 ? `${+(s / 3600).toFixed(1)} h` : `${Math.round(s / 86400)} days`;
  return about ? "about " + t : t;
}
const exact = s => s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min`;
const when = t => new Date(t * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const deviceName = d => ({ cpu: "processor", cuda: "graphics card", mps: "Apple graphics", xpu: "Intel graphics" })[d] || d;
const WORD = { completed: ["on", "Finished"], running: ["limited", "Running"], starting: ["limited", "Starting"], stopping: ["limited", "Stopping"], stopped: ["off", "Stopped"], interrupted: ["off", "Interrupted"], failed: ["bad", "Failed"] };
const badge = s => `<span class="state ${WORD[s]?.[0] || "off"}">${WORD[s]?.[1] || esc(s)}</span>`;

/* ---------- reach chart ---------- */
const T0 = 3, T1 = 86400 * 3, pos = s => 100 * Math.log(Math.min(T1, Math.max(T0, s)) / T0) / Math.log(T1 / T0);
function reach(plan, chosen, pick) {
  const zones = [["Quick", T0, 180], ["Balanced", 180, 1200], ["Detailed", 1200, 10800], ["Overnight and longer", 10800, T1]];
  const ticks = [[10, "10 s"], [180, "3 min"], [1200, "20 min"], [10800, "3 h"], [86400, "1 day"]];
  const el = document.createElement("div");
  el.className = "reach";
  const tag = pick ? "button" : "div";
  el.innerHTML = `<div class="zones" aria-hidden="true">${zones.map(([n, a, b]) => `<div class="zone" style="left:${pos(a)}%;width:${pos(b) - pos(a)}%">${n}</div>`).join("")}
    ${ticks.map(([s, n]) => `<span class="tick" style="left:${pos(s)}%">${n}</span>`).join("")}</div>
    <div class="rungs" ${pick ? 'role="radiogroup" aria-label="Grid spacing"' : ""}>${plan.grids.map(g => {
      const say = g.ok ? `${span(g.seconds)}<br><span class="soft">${size(g.memory)}, ${deviceName(g.device)}</span>` : esc(g.reason);
      return `<${tag} class="rung ${g.ok ? "" : "no"}" data-dx="${g.spacing}" ${pick ? `type="button" role="radio" aria-checked="${g.spacing === chosen}" ${g.ok ? "" : 'aria-disabled="true"'}` : ""}>
        <span class="dx">${spacing(g.spacing)}</span><span class="track"><i class="${g.ok && g.device !== "cpu" ? "gpu" : ""}" style="${g.ok ? `width:${pos(g.seconds)}%` : ""}"></i></span><span class="say">${say}</span></${tag}>`;
    }).join("")}</div>`;
  if (pick) {
    const rungs = [...el.querySelectorAll(".rung")], open = rungs.filter(r => !r.classList.contains("no"));
    const roam = () => rungs.forEach(r => r.tabIndex = r.getAttribute("aria-checked") === "true" ? 0 : -1);
    const set = r => { rungs.forEach(x => x.setAttribute("aria-checked", x === r)); roam(); r.focus(); pick(+r.dataset.dx); };
    open.forEach(r => {
      r.onclick = () => set(r);
      r.onkeydown = e => { const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); set(open[(open.indexOf(r) + d + open.length) % open.length]); } };
    });
    roam();
  }
  return el;
}
const legend = plan => { if (plan.grids.every(x => x.ok && x.device === plan.grids[0].device)) return ""; const g = plan.grids.some(x => x.ok && x.device !== "cpu"), c = plan.grids.some(x => x.ok && x.device === "cpu");
  return `<p class="small soft">${c ? '<i class="key" style="background:var(--isobar)"></i>processor' : ""}${g ? '<i class="key" style="background:var(--occluded)"></i>graphics card' : ""}${plan.grids.some(x => !x.ok) ? '<i class="key" style="background:repeating-linear-gradient(135deg,transparent 0 4px,var(--line) 4px 6px)"></i>not possible now' : ""}</p>`; };

/* ---------- pages ---------- */
const pages = {
  async machine(my) {
    if (state.test.running || !state.tested && !state.test.error) {
      if (!state.test.running) { await api("test", {}); state.test = { running: true, stage: "Starting" }; }
      main.innerHTML = `<h1>Testing this computer</h1><p>NeuralWRF checks that each processor and graphics card gives the right answer, then times it. This decides which features and grids it offers. It takes about a minute.</p>
        <div class="sheet"><p id="stage">${esc(state.test.stage)}</p><div class="bar"><i id="stagebar" style="width:4%"></i></div></div><p class="soft small" style="margin-top:14px">Leave other heavy programs closed until it finishes, so that the timings are fair.</p>`;
      let n = 0, last = "";
      return tick(700, async () => {
        const t = state.test;
        if (!t.running) return go();
        if (t.stage !== last) { last = t.stage; n++; }
        $("#stage").textContent = t.stage; $("#stagebar").style.width = Math.min(95, 8 + n * (state.tested ? 9 : 11)) + "%";
      });
    }
    if (state.test.error && !state.tested) {
      main.innerHTML = `<h1>The test could not finish</h1><div class="note bad"><p>${esc(state.test.error)}</p><p>Run the NeuralWRF installer again. If it still fails, send this message to the developer.</p></div><div class="actions"><button class="go" id="again">Test again</button></div>`;
      $("#again").onclick = act(async () => { await api("test", {}); await poll(); go(); });
      return;
    }
    const [m, plan] = await Promise.all([api("machine"), api("plan?experiment=supercell").catch(() => null)]);
    if (my !== epoch) return;
    const hw = m.profile.hardware, best = plan?.grids.filter(g => g.ok && g.seconds <= 10800).pop(), any = plan?.grids.filter(g => g.ok)[0];
    const gpus = Object.values(m.profile.devices).filter(d => d.device !== "cpu");
    main.innerHTML = `<h1>${best ? `This computer can grow a 3-D storm on a ${spacing(best.spacing)} grid in ${span(best.seconds)}` : any ? `3-D storms run here, but slowly: ${span(any.seconds)} on the coarsest grid` : "This computer is limited to 2-D experiments right now"}</h1>
      <p class="soft">${esc(hw.cpu)}, ${hw.cores} cores, ${size(hw.ram_total)} of memory (${size(state.live.ram_available)} free). ${gpus.length ? esc(gpus.map(g => g.name + (g.memory_total ? `, ${size(g.memory_total)}` : "")).join("; ")) + "." : "No usable graphics card."}</p>
      ${state.stale ? '<div class="note"><p>The hardware, driver or PyTorch has changed since the last test, so these figures may be wrong.</p><p><button id="retest">Test again</button></p></div>' : ""}
      ${m.profile.busy && !state.stale ? '<div class="note"><p>Other programs were busy during the test, so runs may be faster than shown. Test again when the computer is idle.</p></div>' : ""}
      ${state.live.on_battery ? '<div class="note"><p>Running on battery. Most laptops slow down, so runs may take longer than shown.</p></div>' : ""}
      <h2>Time to finish a 2-hour storm, by grid spacing</h2><div class="sheet" id="reach"></div>
      <h2>What is available</h2><div class="sheet"><table><thead><tr><th>Feature</th><th>Status</th><th>Why</th></tr></thead><tbody>${m.features.map(f =>
        `<tr><td><b>${esc(f.title)}</b></td><td><span class="state ${f.state}">${{ on: "Available", limited: "Limited", off: "Not available" }[f.state]}</span></td><td>${esc(f.why)}${f.fix ? `<br><span class="soft">${esc(f.fix)}</span>` : ""}</td></tr>`).join("")}</tbody></table></div>
      <h2>Test results</h2><div class="sheet"><table><thead><tr><th>Device</th><th>Result</th><th class="num">Difference from reference</th><th class="num">Allowed</th><th class="num">Storm speed, million cell steps per second</th></tr></thead><tbody>${Object.values(m.profile.devices).map(d =>
        `<tr><td>${esc(d.device === "cpu" ? hw.cpu : d.name)}</td><td><span class="state ${d.ok ? "on" : "bad"}">${d.ok ? "Passed" : "Switched off"}</span>${d.reason ? `<br><span class="small">${esc(d.reason)}</span>` : ""}</td>
        <td class="num">${d.checks ? pct(d.checks.error) : ""}</td><td class="num">${d.checks ? pct(d.checks.error_limit) : ""}</td><td class="num">${d.speed ? (Math.max(...d.speed.storm.map(x => x[1])) / 1e6).toFixed(1) : ""}</td></tr>`).join("")}</tbody></table>
        <p class="small soft" style="margin:12px 0 0">Tested ${when(m.profile.tested)} in ${Math.round(m.profile.took)} s with PyTorch ${esc(m.profile.torch)}. The reference is the same storm in double precision on the processor.</p></div>
      <div class="actions"><a class="button" href="#new">Set up a run</a><button id="again">Test again</button></div>`;
    if (plan) { $("#reach").append(reach(plan)); $("#reach").insertAdjacentHTML("beforeend", legend(plan)); } else $("#reach").textContent = "No estimate is possible until the processor passes the test.";
    for (const b of ["#again", "#retest"]) if ($(b)) $(b).onclick = act(async () => { await api("test", {}); await poll(); go(); });
  },

  async new(my) {
    if (!state.tested) { location.hash = "machine"; return; }
    catalogue ||= await api("experiments");
    const pre = pages.new.keep ||= { experiment: "supercell", neural: false, params: {}, spacing: null };
    main.innerHTML = `<h1>Set up a run</h1><p class="soft">Times come from the test of this computer and from the runs you have finished.</p><div id="warn"></div>
      <div class="pick" role="radiogroup" aria-label="Experiment">${catalogue.experiments.map(e => `<label><input type="radio" name="exp" value="${e.id}" ${e.id === pre.experiment ? "checked" : ""}><b>${esc(e.title)}</b><span>${esc(e.about)}</span></label>`).join("")}</div>
      <div id="opts"></div><h2>Grid spacing</h2><p class="soft small">Finer grids show smaller features and take longer.</p><div class="sheet" id="grid"></div>
      <div class="actions"><button class="go" id="start">Start run</button><span id="sum" class="soft"></span></div>`;
    let plan;
    const draw = async () => {
      const token = draw.n = (draw.n || 0) + 1, p = await api(`plan?experiment=${pre.experiment}&neural=${pre.neural ? 1 : 0}`);
      if (my !== epoch || token !== draw.n) return;
      plan = p;
      if (!plan.grids.some(g => g.ok && g.spacing === pre.spacing)) pre.spacing = plan.default;
      const box = $("#grid"); box.replaceChildren(reach(plan, pre.spacing, dx => { pre.spacing = dx; sum(); })); box.insertAdjacentHTML("beforeend", legend(plan)); sum();
    };
    const sum = () => {
      const g = plan.grids.find(g => g.spacing === pre.spacing), busy = !!state.job || state.test.running;
      $("#start").disabled = !g || busy;
      $("#sum").textContent = busy ? "Another calculation is running. Stop it or wait for it." : g ? `${spacing(g.spacing)} grid, ${g.cells.toLocaleString()} cells, ${g.steps.toLocaleString()} steps, ${span(g.seconds)} on the ${deviceName(g.device)}. Saves ${size(g.disk)}.` : "No grid fits in the free memory. Close other programs and come back.";
      $("#warn").innerHTML = state.live.on_battery && g?.seconds > 600 ? '<div class="note"><p>This computer is on battery. Plug it in for a run this long.</p></div>' : "";
    };
    const options = () => {
      const e = catalogue.experiments.find(x => x.id === pre.experiment), ps = Object.entries(e.params);
      $("#opts").innerHTML = ps.length || e.neural ? `<h2>Settings</h2><div class="sheet">${ps.map(([k, p]) => { const v = pre.params[k] ?? p.default; return `<div class="param"><label for="p_${k}"><b>${esc(p.label)}</b></label><input type="range" id="p_${k}" data-k="${k}" min="${p.min}" max="${p.max}" step="${p.step}" value="${v}"><span><output>${v}</output> ${esc(p.units)}<br><span class="soft small">${esc(p.help)}</span></span></div>`; }).join("")}
        ${e.neural ? `<label class="check"><input type="checkbox" id="neural" ${pre.neural ? "checked" : ""}><span><b>Use the learned turbulence scheme</b><br><span class="soft small">A small neural network that cut the error score by 29% on unseen outflows. Offered on the 400 m and 200 m grids, where it was tested.</span></span></label>` : ""}</div>` : "";
      $("#opts").querySelectorAll("input[type=range]").forEach(i => i.oninput = () => { pre.params[i.dataset.k] = +i.value; i.nextElementSibling.querySelector("output").textContent = i.value; });
      if ($("#neural")) $("#neural").onchange = ev => { pre.neural = ev.target.checked; pre.spacing = null; draw().catch(e => toast(e.message)); };
    };
    main.querySelectorAll("input[name=exp]").forEach(r => r.onchange = () => { Object.assign(pre, { experiment: r.value, neural: false, params: {}, spacing: null }); options(); draw().catch(e => toast(e.message)); });
    $("#start").onclick = act(async () => { const r = await api("start", pre); await poll(); location.hash = "run/" + r.id; });
    options(); await draw();
    let busy = !!state.job;
    tick(1500, () => { if (busy !== !!state.job) { busy = !!state.job; draw(); } });
  },

  async runs(my) {
    const { runs } = await api("runs");
    if (my !== epoch) return;
    main.innerHTML = runs.length ? `<h1>Runs</h1><div class="sheet"><table><thead><tr><th>Run</th><th>Settings</th><th>Status</th><th>Started</th><th class="num">Took</th></tr></thead><tbody>${runs.map(r => `<tr><td><a href="#run/${esc(r.id)}">${esc(r.title)}</a></td><td>${r.kind === "train" ? `seed ${r.seed}` : `${spacing(r.spacing)} grid${r.neural ? ", learned turbulence" : ""}`}</td><td>${badge(r.status)}${r.progress ? ` ${Math.round(100 * r.progress.fraction)}%` : ""}</td><td>${when(r.created)}</td><td class="num">${r.wall_seconds && !r.progress ? exact(r.wall_seconds) : ""}</td></tr>`).join("")}</tbody></table></div>`
      : `<h1>No runs yet</h1><p>Finished and stopped runs appear here with their maps, charts and data files.</p><div class="actions"><a class="button" href="#new">Set up a run</a></div>`;
    if (runs.some(r => r.progress)) tick(4000, () => go());
  },

  async run(my, id) {
    let r = await api("runs/" + id);
    if (my !== epoch) return;
    if (r.kind === "train") return trainingRun(my, id, r);
    const settings = [`${spacing(r.spacing)} grid`, ...Object.entries(r.params || {}).map(([k, v]) => { const p = catalogue?.experiments.find(e => e.id === r.experiment)?.params[k]; return p ? `${p.label.toLowerCase()} ${v} ${p.units}` : null; }).filter(Boolean), r.neural ? "learned turbulence" : null, `on the ${deviceName(r.device)}`].filter(Boolean).join(", ");
    catalogue ||= await api("experiments");
    main.innerHTML = `<h1>${esc(r.title)}</h1><p class="soft">${esc(settings)}</p><div id="status"></div><div class="actions" id="acts"></div><div class="sheet wide" id="maps" hidden><div class="player"><button id="play">Play</button><input type="range" id="time" min="0" max="0" value="0" aria-label="Storm time"><output id="clock"></output></div><div class="panels ${r.experiment === "supercell" ? "" : "stack"}" id="panels"></div></div>
      <div id="charts"></div><div id="checks"></div>`;
    const cache = new Map(); let fr = null, at = -1, follow = true, playing = 0;
    const show = async i => {
      if (!fr?.frames.length) return;
      at = Math.max(0, Math.min(i, fr.frames.length - 1));
      const f = fr.frames[at]; $("#time").value = at; $("#clock").textContent = `${Math.round(f.time / 60)} min`;
      if (!cache.has(f.step)) { if (cache.size > 80) cache.delete(cache.keys().next().value); cache.set(f.step, await api(`runs/${id}/frame/${f.step}`)); }
      if (my === epoch && fr.frames[at].step === f.step) drawPanels(fr, cache.get(f.step));
    };
    const refresh = async () => {
      r = await api("runs/" + id); fr = await api(`runs/${id}/frames`);
      if (my !== epoch) return;
      status(r, id);
      if (fr.frames.length) { $("#maps").hidden = false; $("#time").max = fr.frames.length - 1; if (follow) await show(fr.frames.length - 1); }
      const s = await api(`runs/${id}/series`);
      if (my === epoch) { charts(s); checks(s, r); }
    };
    $("#time").oninput = e => { follow = +e.target.value === fr.frames.length - 1; stop(); show(+e.target.value).catch(() => {}); };
    const stop = () => { clearInterval(playing); playing = 0; $("#play").textContent = "Play"; };
    $("#play").onclick = () => { if (playing) return stop(); follow = false; if (at >= fr.frames.length - 1) at = -1; $("#play").textContent = "Pause"; let wait = false;
      playing = setInterval(async () => { if (my !== epoch) return clearInterval(playing); if (wait) return; if (at >= fr.frames.length - 1) return stop(); wait = true; try { await show(at + 1); } finally { wait = false; } }, 260); };
    await refresh();
    if (r.progress || r.status === "starting") tick(1500, async () => { await refresh(); if (!r.progress && r.status !== "starting") go(); });
  },

  async train(my) {
    if (!state.tested) { location.hash = "machine"; return; }
    const { training: t } = await api("machine"), { runs } = await api("runs"), mine = runs.filter(r => r.kind === "train");
    if (my !== epoch) return;
    main.innerHTML = `<h1>Train a turbulence scheme</h1><p>NeuralWRF makes 22 fine-grid outflows, trains a small network inside the model to match them on a grid four times coarser, then scores it on 8 outflows it has never seen.</p>
      <div class="sheet"><p>${esc(t.why)} ${t.mode === "low" ? esc(t.fix) : ""}</p>${t.mode ? `<div class="param"><label for="seed"><b>Seed</b></label><input type="number" id="seed" min="0" max="9999" value="${mine.length}" class="num-in"><span class="soft small">Another seed gives other events and another network. Agreement between seeds shows how solid a result is.</span></div><div class="actions"><button class="go" id="start" ${state.job ? "disabled" : ""}>Start training</button><span class="soft">${state.job ? "Another calculation is running." : "You can use the computer meanwhile, but it will be slower."}</span></div>` : `<p class="soft">${esc(t.fix)}</p>`}</div>
      ${mine.length ? `<h2>Earlier trainings</h2><div class="sheet"><table><thead><tr><th>Seed</th><th>Status</th><th>Error score against no scheme</th><th>Started</th></tr></thead><tbody>${mine.map(r => `<tr><td><a href="#run/${esc(r.id)}">${r.seed}</a></td><td>${badge(r.status)}</td><td>${r.result?.change_pct !== undefined ? `${signed(r.result.change_pct)}%` : ""}</td><td>${when(r.created)}</td></tr>`).join("")}</tbody></table></div>` : ""}`;
    if ($("#start")) $("#start").onclick = act(async () => { const r = await api("train", { seed: +$("#seed").value }); await poll(); location.hash = "run/" + r.id; });
  },
};
const pct = v => v < 1e-6 ? "0%" : `${(100 * v).toPrecision(2)}%`, signed = v => (v > 0 ? "+" : "\u2212") + Math.abs(v).toFixed(1);

function status(r, id) {
  const p = r.progress, box = $("#status");
  box.innerHTML = p ? `<div class="sheet wide"><p>${r.status === "stopping" ? "Stopping and saving" : p.stage === "starting" || r.status === "starting" ? "Starting" : r.kind === "train" ? esc(p.stage[0].toUpperCase() + p.stage.slice(1)) : `${Math.round(p.time / 60)} of ${Math.round(r.duration / 60)} min simulated`}, ${Math.round(100 * p.fraction)}%${p.left && r.status !== "stopping" ? `, ${span(p.left)} left` : ""}</p><div class="bar"><i style="width:${100 * p.fraction}%"></i></div></div>`
    : r.status === "failed" || r.status === "interrupted" && r.failure ? `<div class="note bad"><p><b>${r.status === "failed" ? "This run failed." : "This run was cut off."}</b> ${esc(r.failure)}</p>${r.failure_kind === "unstable" ? "<p>Try a finer grid or less extreme settings.</p>" : ""}</div>`
    : r.status === "stopped" ? `<div class="note"><p>Stopped. ${r.can_resume ? "Everything up to this point is saved, and it can continue from here." : ""}</p></div>` : `<p>${badge(r.status)} <span class="soft">in ${exact(r.wall_seconds || 0)}${r.predicted && r.kind === "run" && !r.resumed ? `, ${span(r.predicted)} was expected` : ""}</span></p>`;
  const b = $("#acts"), key = r.status + r.can_resume;
  if (b.dataset.key === key) return;
  b.dataset.key = key;
  b.innerHTML = `${p && r.status !== "stopping" ? `<button class="danger" id="stop">${r.kind === "train" ? "Stop training" : "Stop run"}</button>` : ""}${r.can_resume ? '<button class="go" id="resume">Continue run</button>' : ""}<button id="open">Open folder</button>${p ? "" : '<button class="danger" id="del">Delete</button>'}`;
  const on = (s, f) => { if ($(s)) $(s).onclick = act(f); };
  on("#stop", async () => { await api(`runs/${id}/stop`, {}); toast("Stopping. The model saves its state first."); });
  on("#resume", async () => { await api(`runs/${id}/resume`, {}); await poll(); go(); });
  on("#open", () => api(`runs/${id}/open`, {}));
  on("#del", async ev => { const d = $("#del"); if (!d.dataset.sure) { d.dataset.sure = 1; d.textContent = "Delete run and its data"; return; } await api(`runs/${id}/delete`, {}); toast("Deleted"); location.hash = "runs"; });
}

async function trainingRun(my, id, r) {
  main.innerHTML = `<h1>${esc(r.title)}, seed ${r.seed}</h1><div id="status"></div><div class="actions" id="acts"></div><div id="result"></div>`;
  const draw = () => {
    status(r, id);
    const x = r.result || {}, h = x.history || [];
    $("#result").innerHTML = `${x.change_pct !== undefined ? `<div class="sheet"><p><b>${x.change_pct < 0 ? "It works" : "It did not help"}: the error score is ${signed(x.change_pct)}% against no scheme</b> on ${x.events} unseen outflows, better on ${x.events_improved} of them. The scheme that comes with NeuralWRF scores ${signed(x.shipped_change_pct)}% on the same outflows.</p>${x.stopped_early ? "<p>Training was stopped early, so the result may improve with a full run.</p>" : ""}<p class="soft">Saved as closure.pt in the run folder. docs/CLOSURE_CARD.md explains how to use it in a configuration file.</p></div>` : ""}
      ${h.length > 1 ? `<h2>Error on validation events during training</h2><div class="sheet">${line([{ x: h.map(p => p.iteration), y: h.map(p => p.val), c: "var(--isobar)", n: "error score" }], "iteration", "error score", 0)}</div>` : ""}`;
  };
  draw();
  if (r.progress || r.status === "starting") tick(2000, async () => { r = await api("runs/" + id); if (my !== epoch) return; draw(); if (!r.progress && r.status !== "starting") go(); });
}

/* ---------- maps ---------- */
const lerp = (stops, t) => { t = Math.max(0, Math.min(1, t)); let i = 1; while (i < stops.length - 1 && t > stops[i][0]) i++; const [a, p] = stops[i - 1], [b, q] = stops[i], f = (t - a) / (b - a); return p.map((v, k) => v + f * (q[k] - v)); };
const MAPS = { diverging: [[0, [14, 52, 130]], [.25, [74, 134, 214]], [.47, [226, 235, 245]], [.5, [250, 250, 250]], [.53, [249, 230, 224]], [.75, [221, 100, 77]], [1, [122, 12, 24]]],
  rain: [[0, [250, 250, 250]], [.04, [214, 236, 214]], [.25, [104, 184, 120]], [.5, [38, 128, 160]], [.75, [30, 72, 150]], [1, [66, 20, 104]]] };
const lut = {}; for (const k in MAPS) { lut[k] = new Uint8ClampedArray(1024); for (let i = 0; i < 256; i++) lut[k].set([...lerp(MAPS[k], i / 255), 255], 4 * i); }
function limits(p, range) { if (p.cmap === "diverging") { const m = Math.max(Math.abs(range[0]), Math.abs(range[1]), 1e-6); return [-m, m]; } return [0, Math.max(range[1], 1e-6)]; }
const short = v => Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v === 0 ? "0" : v.toPrecision(2);
function drawPanels(fr, data) {
  const box = $("#panels");
  if (!box) return;
  if (!box.children.length) box.innerHTML = fr.panels.map(p => `<figure data-n="${p.name}"><figcaption>${esc(p.title)}<span class="read"></span></figcaption><div class="plot"><canvas role="img" aria-label="${esc(p.title)}"></canvas></div><div class="scale"><span class="lo"></span><canvas width="256" height="1"></canvas><span class="hi"></span></div></figure>`).join("");
  for (const p of fr.panels) {
    const f = data[p.name], fig = box.querySelector(`[data-n="${p.name}"]`), cv = $(".plot canvas", fig), raw = atob(f.data), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const v = new Float32Array(bytes.buffer), [lo, hi] = limits(p, fr.ranges[p.name]), L = lut[p.cmap];
    const small = document.createElement("canvas"); small.width = f.nx; small.height = f.ny;
    const c = small.getContext("2d"), img = c.createImageData(f.nx, f.ny);
    for (let j = 0; j < f.ny; j++) for (let i = 0; i < f.nx; i++) { const q = 4 * Math.max(0, Math.min(255, Math.round(255 * (v[j * f.nx + i] - lo) / (hi - lo)))), o = 4 * ((f.ny - 1 - j) * f.nx + i); img.data[o] = L[q]; img.data[o + 1] = L[q + 1]; img.data[o + 2] = L[q + 2]; img.data[o + 3] = 255; }
    c.putImageData(img, 0, 0);
    const xs = fr.x_km, ys = p.plane === "xy" ? fr.y_km : fr.z_km, ratio = p.plane === "xy" ? (ys[1] - ys[0]) / (xs[1] - xs[0]) : fr.panels.length > 2 ? .5 : .24;
    cv.width = 1200; cv.height = Math.round(1200 * ratio);
    const g = cv.getContext("2d"); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high"; g.drawImage(small, 0, 0, cv.width, cv.height);
    const plot = cv.parentElement;
    if (!plot.dataset.ax) { plot.dataset.ax = 1; axes(plot, xs, ys, p.plane === "xy" ? "y (km)" : "height (km)"); }
    const [a, b] = fig.querySelectorAll(".scale span"), sc = $(".scale canvas", fig).getContext("2d"), si = sc.createImageData(256, 1); si.data.set(L); sc.putImageData(si, 0, 0);
    a.textContent = short(lo); b.textContent = `${short(hi)} ${p.units}`;
    cv.onmousemove = e => { const r = cv.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, w = 1 - (e.clientY - r.top) / r.height, i = Math.min(f.nx - 1, Math.floor(u * f.nx)), j = Math.min(f.ny - 1, Math.max(0, Math.floor(w * f.ny))); $(".read", fig).textContent = `${short(v[j * f.nx + i])} ${p.units} at x ${(xs[0] + u * (xs[1] - xs[0])).toFixed(1)}, ${p.plane === "xy" ? "y" : "height"} ${(ys[0] + w * (ys[1] - ys[0])).toFixed(1)} km`; };
    cv.onmouseleave = () => $(".read", fig).textContent = "";
  }
}
function nice(a, b, n) { const raw = (b - a) / n, m = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].map(k => k * m).find(k => k >= raw), out = []; for (let v = Math.ceil(a / s - 1e-9) * s; v <= b + 1e-9 * s; v += s) out.push(+v.toPrecision(10)); return out; }
function axes(plot, xs, ys, yname) {
  const add = (t, css) => { const s = document.createElement("span"); s.className = "ax"; s.textContent = t; s.style.cssText = css; plot.append(s); };
  for (const x of nice(...xs, 5)) add(x, `left:calc(46px + (100% - 46px) * ${(x - xs[0]) / (xs[1] - xs[0])});bottom:18px;transform:translateX(-50%)`);
  for (const y of nice(...ys, 4)) add(y, `right:calc(100% - 40px);bottom:calc(38px + (100% - 38px) * ${(y - ys[0]) / (ys[1] - ys[0])});transform:translateY(50%)`);
  add("x (km)", "left:calc(46px + (100% - 46px) / 2);bottom:0;transform:translateX(-50%)"); add(yname, `left:0;top:calc((100% - 38px) / 2);transform:translate(-50%,-50%) rotate(-90deg) translateY(8px)`);
}

/* ---------- charts and checks ---------- */
function line(series, xname, yname, floor) {
  const W = 900, H = 250, l = 56, r = 12, t = 12, b = 42, xs = series.flatMap(s => s.x), ys = series.flatMap(s => s.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1e-9), y0 = Math.min(floor ?? Infinity, ...ys), y1 = Math.max(...ys, y0 + 1e-9) + .06 * (Math.max(...ys) - y0 || 1);
  const X = v => l + (W - l - r) * (v - x0) / (x1 - x0), Y = v => H - b - (H - b - t) * (v - y0) / (y1 - y0);
  return `<svg class="line" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(yname)} against ${esc(xname)}">${nice(y0, y1, 4).map(v => `<path d="M${l} ${Y(v)}H${W - r}" stroke="#dbe2e9"/><text x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("")}${nice(x0, x1, 8).map(v => `<text x="${X(v)}" y="${H - b + 18}" text-anchor="middle">${v}</text>`).join("")}
    <text x="${(W + l) / 2}" y="${H - 4}" text-anchor="middle">${esc(xname)}</text><text transform="translate(14 ${(H - b) / 2}) rotate(-90)" text-anchor="middle">${esc(yname)}</text>
    ${series.map(s => `<path d="${s.x.map((v, i) => `${i ? "L" : "M"}${X(v).toFixed(1)} ${Y(s.y[i]).toFixed(1)}`).join("")}" fill="none" stroke="${s.c}" stroke-width="2.5" stroke-linejoin="round"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/>`).join("")}</svg>${series.length > 1 ? `<p class="small soft">${series.map(s => `<svg width="30" height="8" aria-hidden="true"><path d="M0 4H26" stroke="${s.c}" stroke-width="3"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/></svg> ${esc(s.n)}`).join("&emsp;")}</p>` : ""}`;
}
function charts(s) {
  if (s.time.length < 2) return;
  const x = s.time.map(t => t / 60);
  $("#charts").innerHTML = `<h2>Strongest rising and sinking air</h2><div class="sheet wide">${line([{ x, y: s.w_max, c: "var(--front)", n: "rising" }, { x, y: s.w_min, c: "var(--isobar)", n: "sinking", dash: "7 5" }], "minutes", "m/s")}</div>`;
}
function checks(s, r) {
  if (!s.time.length) return;
  const last = a => a[a.length - 1], worst = a => a.reduce((m, v) => Math.abs(v) > Math.abs(m) ? v : m, 0), sci = v => Math.abs(v) < 1e-15 ? "0" : v.toExponential(1).replace("e", " \u00d7 10^"), tidy = v => sci(v).replace(/\^([+-]?\d+)/, (_, n) => `<sup>${+n}</sup>`).replace(/-/g, "\u2212");
  const dm = worst(s.mass), dw = worst(s.water), cr = Math.max(...s.courant), ok = b => `<span class="state ${b ? "on" : "bad"}">${b ? "Good" : "Look into this"}</span>`;
  $("#checks").innerHTML = `<h2>Numerical checks</h2><p class="soft small">These catch errors in the calculation. They do not say how realistic the weather is.</p><div class="sheet wide"><table><thead><tr><th>Check</th><th>Value</th><th>Verdict</th></tr></thead><tbody>
    <tr><td>Air is neither created nor lost</td><td>changed by ${tidy(dm)} of the total</td><td>${ok(Math.abs(dm) < 1e-6)}</td></tr>
    ${r.experiment === "supercell" ? `<tr><td>Water is neither created nor lost, rain included</td><td>changed by ${tidy(dw)} of the total</td><td>${ok(Math.abs(dw) < 1e-5)}</td></tr>` : ""}
    <tr><td>Time step is short enough (Courant number below 1.6)</td><td>at most ${cr.toFixed(2)}</td><td>${ok(cr < 1.6)}</td></tr></tbody></table></div>`;
}

/* ---------- navigation ---------- */
function tick(ms, f) { clearInterval(timer); let busy = false; const my = epoch; timer = setInterval(async () => { if (busy || my !== epoch) return; busy = true; try { await f(); } catch (e) { if (my === epoch) { clearInterval(timer); toast(e.message); } } finally { busy = false; } }, ms); }
async function go() {
  const [name, id] = (location.hash.slice(1) || "machine").split("/"), my = ++epoch, same = page === location.hash;
  clearInterval(timer); page = location.hash;
  document.querySelectorAll("nav a").forEach(a => a.getAttribute("href") === "#" + (name === "run" ? "runs" : name) ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  try { await (pages[name] || pages.machine)(my, id); if (!same) { main.scrollTop = 0; main.focus({ preventScroll: true }); } }
  catch (e) { if (my === epoch) main.innerHTML = `<h1>This page could not load</h1><p>${esc(e.message)}</p><div class="actions"><a class="button" href="#machine">This computer</a></div>`; }
}
async function poll() {
  state = await api("state");
  const j = state.job;
  $("#now").innerHTML = j ? `<a href="#run/${esc(j.id)}">${esc(j.title)}, ${Math.round(100 * (j.progress?.fraction || 0))}%<div class="bar"><i style="width:${100 * (j.progress?.fraction || 0)}%"></i></div></a>` : "";
  document.title = j ? `${Math.round(100 * (j.progress?.fraction || 0))}% NeuralWRF` : "NeuralWRF";
}
$("#site").onclick = act(async e => { e.preventDefault(); const w = window.open("about:blank"), r = await api("website", {}); if (w) w.location = r.url; else location = r.url; });   // opened first, so that the browser does not block it
$("#quit").onclick = act(async () => {
  if (state.job && !$("#quit").dataset.sure) { $("#quit").dataset.sure = 1; $("#quit").textContent = "Quit, run continues"; toast("The run keeps going without the window. Open NeuralWRF again to see it."); return; }
  await api("quit", {}); clearInterval(beat); clearInterval(timer); epoch++; document.body.innerHTML = '<main><h1>NeuralWRF has closed</h1><p>You can close this window.</p></main>'; window.close();
});
window.onhashchange = go;
let beat = setInterval(() => poll().catch(e => { clearInterval(beat); clearInterval(timer); epoch++; main.innerHTML = `<h1>NeuralWRF has closed</h1><p>${esc(e.message)}</p>`; }), 1500);
poll().then(go).catch(e => main.innerHTML = `<h1>NeuralWRF could not start</h1><p>${esc(e.message)}</p>`);
