"""Particle silhouette hero and background section for the risk page.

Plain HTML, CSS and JavaScript in one Streamlit custom component (v2):
no Tailwind, no JSX, no build step. Needs a Streamlit release that has
st.components.v2 (tested on 1.68).
"""

import streamlit as st

HERO_HTML = """
<div class="page">
  <section class="hero">
    <canvas aria-hidden="true"></canvas>
    <nav aria-label="Sections">
      <div class="links">
        <a href="#about">About</a><a href="#estimate">Estimate</a><a href="#reliability">Reliability</a>
      </div>
    </nav>
    <div class="intro">
      <p class="warn">Student project on public SEER data &middot; Not a medical tool</p>
      <h1>Breast cancer risk, estimated.</h1>
      <p class="body">A classifier trained on public cancer registry records. It estimates the
        chance of death during follow-up from a patient's tumour and personal details.</p>
      <div class="actions">
        <a class="cta" href="#estimate">Estimate risk</a>
        <a class="ghost" href="#about">What is breast cancer? &darr;</a>
      </div>
    </div>
  </section>
  <section class="about" id="about">
    <div class="stats">
      <div class="split">
        <div class="col"><p class="kicker">02 &middot; Background</p>
          <h2>What is breast cancer?</h2></div>
        <div class="col text">
          <p class="body">Breast cancer starts when cells in the breast grow out of control, most
            often in the milk ducts or in the lobules that make milk. It can spread to nearby
            lymph nodes and, later, to other organs.</p>
          <p class="body">That is why this model asks about tumour size, stage and lymph nodes:
            together they describe how far the disease had grown and spread when it was found.</p>
        </div>
      </div>
      <div class="figures">
        <div><p class="big">2.4<span>M</span></p><p class="note">women were diagnosed with breast cancer worldwide in 2024</p></div>
        <div><p class="big">694<span>K</span></p><p class="note">deaths from breast cancer worldwide in 2024</p></div>
        <div><p class="big">1<span> in </span>12</p><p class="note">women in very high HDI countries are diagnosed in their lifetime</p></div>
      </div>
      <p class="source">Source: WHO breast cancer fact sheet, July 2026. Most common cancer in
        women in 164 of 186 countries in 2024.</p>
    </div>
  </section>
</div>
"""

HERO_CSS = """
.page { font-family: Inter, system-ui, sans-serif; font-feature-settings: "ss01" on; color: #fff; }
p, h1, h2 { margin: 0; }
.hero { position: relative; height: 760px; }
.hero canvas { position: fixed; inset: 0; width: 100vw; height: 100vh; display: block;
  z-index: -1; pointer-events: none; }
nav { position: relative; display: flex; justify-content: flex-end; align-items: center;
  gap: 24px; flex-wrap: wrap; padding: 0; z-index: 1; }
.links { display: flex; gap: 30px; flex-wrap: wrap; }
.links a { display: inline-flex; align-items: center; min-height: 36px; font-size: 14px; font-weight: 600;
  letter-spacing: .35px; text-transform: uppercase; color: #9a9a9a; text-decoration: none; }
.links a:hover, .ghost:hover { color: #FFB829; }
.intro { position: relative; z-index: 1; padding-top: 48px; display: flex; flex-direction: column; gap: 30px; }
.warn { font-size: 15px; line-height: 1.5; color: #FFB829; }
h1 { font-size: clamp(56px, 8.8vw, 113px); line-height: 1; font-weight: 400; letter-spacing: -0.04em; max-width: 760px; }
h2 { font-size: clamp(44px, 6vw, 78px); line-height: 1.1; font-weight: 400; letter-spacing: -0.04em; }
.body { font-size: 18px; line-height: 1.5; font-weight: 200; max-width: 460px; }
.text .body { max-width: none; }
.actions { display: flex; gap: 30px; align-items: center; flex-wrap: wrap; margin-top: 6px; }
.cta { display: inline-flex; align-items: center; height: 52px; padding: 0 32px; border-radius: 24px;
  background: #8052FF; color: #fff; font-size: 16px; font-weight: 600; text-decoration: none; }
.ghost { display: inline-flex; align-items: center; min-height: 44px; font-size: 16px; color: #9a9a9a; text-decoration: none; }
.about { padding: 72px 0; }
.stats { display: flex; flex-direction: column; gap: 96px; opacity: 0; }
.split, .figures { display: flex; flex-wrap: wrap; gap: 60px; }
.col { flex: 1 1 420px; min-width: 0; display: flex; flex-direction: column; gap: 18px; }
.col.text { gap: 24px; padding-top: 36px; }
.kicker { font-size: 14px; font-weight: 600; letter-spacing: .35px; text-transform: uppercase; color: #9a9a9a; }
.figures > div { flex: 1 1 260px; min-width: 0; display: flex; flex-direction: column; gap: 12px; }
.big { font-size: clamp(56px, 6vw, 78px); line-height: 1; font-weight: 400; letter-spacing: -0.04em; }
.big span { color: #FFB829; }
.note { font-size: 18px; line-height: 1.5; font-weight: 200; color: #bdbdbd; }
.source { margin-top: -60px; font-size: 12px; line-height: 1.5; color: #9a9a9a; }
@media (max-width: 640px) { .intro { padding-top: 48px; } .about { padding: 72px 0; } .col.text { padding-top: 0; } }
"""

HERO_JS = r"""
function startParticleHero(els, reduced) {
  var hero = els.hero, canvas = els.canvas, intro = els.intro, stats = els.stats;
  var PATH = "M 214 34 C 262 30 300 62 306 108 C 308 122 309 132 313 142 L 334 178 C 337 184 333 189 326 190 L 320 192 C 323 198 324 204 320 208 C 322 212 323 218 319 222 C 316 228 312 234 306 236 C 307 248 302 258 290 262 C 276 266 264 266 258 276 C 256 298 260 318 268 336 C 300 352 336 372 356 410 C 366 440 372 480 376 520 L 30 520 C 34 470 48 430 76 404 C 62 360 66 300 82 252 C 92 200 104 150 126 104 C 146 62 176 38 214 34 Z";
  var SW = 400, SH = 520, STEP = 6;
  var COLORS = ["#8052FF", "#FFFFFF", "#FFB829", "#15846E"];
  var SHARE = [0.42, 0.25, 0.2, 0.13];
  var ctx = canvas.getContext("2d");
  var off = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(SW, SH) : document.createElement("canvas");
  off.width = SW; off.height = SH;
  var oc = off.getContext("2d");
  oc.fill(new Path2D(PATH));
  var px = oc.getImageData(0, 0, SW, SH).data;
  var seed = 11;
  function rnd() { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; }
  var groups = [[], [], [], []];
  for (var y = 0; y < SH; y += STEP) {
    for (var x = 0; x < SW; x += STEP) {
      if (px[(y * SW + x) * 4 + 3] < 128) continue;
      var a = rnd() * Math.PI * 2, sp = 0.3 + rnd();
      var pick = rnd(), g = 0, acc = SHARE[0];
      while (pick > acc && g < 3) { g++; acc += SHARE[g]; }
      groups[g].push({
        x: x + rnd() * 5, y: y + rnd() * 5,
        vx: Math.cos(a) * sp + ((x - 200) / 200) * 0.7,
        vy: Math.sin(a) * sp - 0.8 - rnd() * 0.9,
        ax: rnd(), ay: rnd(), dr: 0.4 + rnd() * 0.8, r: 1.6 + rnd() * 2.4, rot: rnd() * 6.283, spin: (rnd() - 0.5) * 8, ph: rnd() * 6.283
      });
    }
  }
  var OUT = ["#8052FF", "#FFB829", "#15846E", "#A58BFF", "#5B3FD0", "#3B6CFF", "#6FA0FF"];
  var outs = [];
  for (var oi = 0; oi < 90; oi++) {
    outs.push({ x: rnd(), y: rnd(), r: 5 + rnd() * 9, rot: rnd() * 6.283, spin: (rnd() - 0.5) * 0.0004,
      c: OUT[Math.floor(rnd() * OUT.length)], a: 0.12 + rnd() * 0.16, dx: (rnd() - 0.5) * 0.00001, ph: rnd() * 6.283 });
  }
  var W = 0, H = 0, dpr = 1, raf = 0, t0 = performance.now();
  function resize() {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    W = window.innerWidth; H = window.innerHeight;
    canvas.width = Math.max(1, Math.round(W * dpr));
    canvas.height = Math.max(1, Math.round(H * dpr));
  }
  resize();
    window.addEventListener("resize", resize);
  function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
  function frame(now) {
    raf = requestAnimationFrame(frame);
    var vh = window.innerHeight || H;
    var r = hero.getBoundingClientRect();
    var p = clamp(-r.top / (r.height * 0.65));
    if (intro) intro.style.opacity = String(clamp(1 - p * 1.6));
    if (stats) {
      var sr = stats.getBoundingClientRect();
      var q = clamp((vh - sr.top) / (vh * 0.5));
      stats.style.opacity = String(q);
      stats.style.transform = "translateY(" + ((1 - q) * 32).toFixed(1) + "px)";
    }
    if (!W) return;
    var gather = reduced ? 1 : clamp((now - t0) / 2000);
    gather = 1 - Math.pow(1 - gather, 3);
    var e = Math.max(p * p * (3 - 2 * p), 1 - gather);
    var hh = r.height;
    var s = (hh * 0.84) / SH;
    var cx = W > 900 ? W * 0.74 : W * 0.5;
    var ox = cx - (SW * s) / 2;
    var oy = r.top + hh - SH * s;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    var lead = 1 - e, calm = W > 900 ? 1 : 0.4;
    var fade = lead * calm + e * 0.3;
    var dist = 380 * e, tw = reduced ? 0 : now * 0.0018, dr = reduced ? 0 : now * 0.00002;
    ctx.globalAlpha = fade;
    for (var gi = 0; gi < 4; gi++) {
      var list = groups[gi];
      ctx.fillStyle = COLORS[gi];
      ctx.beginPath();
      for (var i = 0; i < list.length; i++) {
        var t = list[i];
        var hx = ox + t.x * s + t.vx * dist + Math.sin(t.ph + e * 5) * 18 * e;
        var hy = oy + t.y * s + t.vy * dist;
        var wx = ((t.ax + dr * t.dr * 6) % 1) * W;
        var wy = ((t.ay + dr * t.dr * 3) % 1) * H;
        var k = e * e * (3 - 2 * e);
        var gx = hx + (wx - hx) * k;
        var gy = hy + (wy - hy) * k;
        var rr = t.r * (1 + e * 0.3) * (reduced ? 1 : 0.8 + 0.2 * Math.sin(tw + t.ph));
        var ang = t.rot + t.spin * e;
        ctx.moveTo(gx + Math.cos(ang) * rr, gy + Math.sin(ang) * rr);
        ctx.lineTo(gx + Math.cos(ang + 2.094) * rr, gy + Math.sin(ang + 2.094) * rr);
        ctx.lineTo(gx + Math.cos(ang + 4.189) * rr, gy + Math.sin(ang + 4.189) * rr);
        ctx.closePath();
      }
      ctx.fill();
    }
    ctx.lineWidth = 1;
    for (var oj = 0; oj < outs.length; oj++) {
      var o = outs[oj];
      var ox2 = ((o.x + (reduced ? 0 : now * o.dx)) % 1 + 1) % 1 * W;
      var oy2 = o.y * H;
      if (W > 900 && ox2 > W * 0.74 - H * 0.3 && ox2 < W * 0.74 + H * 0.3 && lead > 0.5) continue;
      var oa = o.a * (reduced ? 1 : 0.7 + 0.3 * Math.sin(tw + o.ph));
      var ar = o.rot + (reduced ? 0 : now * o.spin);
      ctx.globalAlpha = oa;
      ctx.strokeStyle = o.c;
      ctx.beginPath();
      ctx.moveTo(ox2 + Math.cos(ar) * o.r, oy2 + Math.sin(ar) * o.r);
      ctx.lineTo(ox2 + Math.cos(ar + 2.094) * o.r, oy2 + Math.sin(ar + 2.094) * o.r);
      ctx.lineTo(ox2 + Math.cos(ar + 4.189) * o.r, oy2 + Math.sin(ar + 4.189) * o.r);
      ctx.closePath();
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  raf = requestAnimationFrame(frame);
  return function stop() { cancelAnimationFrame(raf); window.removeEventListener("resize", resize); };
}

export default function (component) {
  const root = component.parentElement;
  if (root.__stopHero) root.__stopHero();
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const stop = startParticleHero({
    hero: root.querySelector(".hero"),
    canvas: root.querySelector("canvas"),
    intro: root.querySelector(".intro"),
    stats: root.querySelector(".stats"),
  }, reduced);
  // Section links: targets may sit inside this component or elsewhere on the page.
  const onClick = (ev) => {
    const a = ev.target.closest && ev.target.closest('a[href^="#"]');
    if (!a) return;
    const id = a.getAttribute("href").slice(1);
    const target = root.querySelector("#" + id) || document.getElementById(id);
    if (!target) return;
    ev.preventDefault();
    // Streamlit scrolls inside its own container, so scroll that one directly.
    let sc = target.parentElement || target.getRootNode().host;
    while (sc && sc !== document.body) {
      const oy = getComputedStyle(sc).overflowY;
      if ((oy === "auto" || oy === "scroll") && sc.scrollHeight > sc.clientHeight) break;
      sc = sc.parentElement || (sc.getRootNode && sc.getRootNode().host);
    }
    if (!sc || sc === document.body) sc = document.scrollingElement;
    const base = sc === document.scrollingElement ? 0 : sc.getBoundingClientRect().top;
    const top = target.getBoundingClientRect().top - base + sc.scrollTop - 96;
    sc.scrollTo({ top: top, behavior: reduced ? "auto" : "smooth" });
  };
  root.addEventListener("click", onClick);
  root.__stopHero = () => { stop(); root.removeEventListener("click", onClick); };
  return () => { root.__stopHero(); root.__stopHero = null; };
}
"""

_hero = st.components.v2.component(
    "particle_hero", html=HERO_HTML, css=HERO_CSS, js=HERO_JS
)


def particle_hero():
    """Draw the hero and the background section. Call it once, at the top of the page."""
    _hero(key="particle_hero")
