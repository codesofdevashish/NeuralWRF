// The science and download pages: the list of systems, and the download itself.
const $ = id => document.getElementById(id), local = !!document.querySelector("meta[name=local]");
if ($("t-win")) {
  const names = ["win", "mac", "linux"], a = navigator.userAgent, pick = (n, focus) => { for (const k of names) { const on = k === n, t = $("t-" + k); t.setAttribute("aria-selected", on); t.tabIndex = on ? 0 : -1; $("o-" + k).hidden = !on; if (on && focus) t.focus(); } };
  names.forEach((k, i) => { $("t-" + k).onclick = () => pick(k); $("t-" + k).onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) pick(names[(i + d + 3) % 3], true); }; });
  pick(/Mac/.test(a) ? "mac" : /Linux|X11/.test(a) && !/Android/.test(a) ? "linux" : "win");
  const go = $("getIt"), say = t => $("getSay").textContent = t;
  $("agree").onchange = () => { const on = $("agree").checked; go.setAttribute("aria-disabled", !on); on ? go.href = "NeuralWRF.zip" : go.removeAttribute("href"); say(""); };
  go.onclick = async e => {
    e.preventDefault(); if (!$("agree").checked) { say("Tick the box first."); return; }
    if (local) { say("NeuralWRF is already installed on this computer."); return; }
    try { const r = await fetch("NeuralWRF.zip", { method: "HEAD" }); if (!r.ok) throw 0; const l = document.createElement("a"); l.href = "NeuralWRF.zip"; l.download = "NeuralWRF.zip"; l.click(); say("Downloading. The steps are below."); } catch { say("The download is not available right now. Try again later."); }
  };
}
