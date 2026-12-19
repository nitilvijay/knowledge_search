const $ = selector => document.querySelector(selector);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const narrow = matchMedia("(max-width: 800px)");
const palette = ["#ac91ff", "#39dac7", "#ffc462", "#70a6ff", "#fa83a5", "#95da68",
                 "#ff885e", "#5ad6ff", "#eb88f4", "#e1da62", "#acbbef"];
const color = i => palette[i] || `hsl(${i * 137.5} 80% 72%)`;
const dateFormat = new Intl.DateTimeFormat("en", {day: "numeric", month: "short", year: "numeric"});
const date = n => n.date ? dateFormat.format(new Date(n.date.slice(0, 10) + "T12:00:00")) : "";
const clamp = (x, min, max) => Math.max(min, Math.min(x, max));
let nodes, links, topics, groups;
let topic = -1, results = null, selected = null, hovered = null, searchRequest;
let width, height, scale = 1, panX = 0, panY = 0, drag = null;
let paused = matchMedia("(prefers-reduced-motion: reduce)").matches;
let time = 0, lastFrame = 0, focusStart = 0, frame;

function filtersOpen(open) {
  $("#filters").hidden = !open;
  $("#toggle").setAttribute("aria-expanded", open);
  resize();
}

function showTopics() {
  $("#toggle span").textContent = "Topics";
  $("#filters").replaceChildren();
  ["All clippings", ...topics].forEach((label, index) => {
    const i = index - 1;
    const button = document.createElement("button");
    button.innerHTML = i < 0 ? '<svg><use href="#grid"/></svg>' : '<i class="dot"></i>';
    button.style.setProperty("--color", color(i));
    const count = document.createElement("em");
    count.textContent = i < 0 ? nodes.length : groups[i].length;
    button.append(label, count);
    button.setAttribute("aria-pressed", topic === i);
    button.onclick = () => focusTopic(i);
    $("#filters").append(button);
    if (i < 0) $("#filters").append(document.createElement("hr"));
  });
}

function describe(container, n) {
  container.style.setProperty("--color", color(n.topic));
  container.querySelector("small").textContent = topics[n.topic];
  container.querySelector("time").textContent = date(n);
  container.querySelector("img").src = `/image/${n.id}`;
}

function story(n) {
  const el = document.createElement("button");
  el.className = "story";
  el.innerHTML = '<img loading="lazy" alt=""><div><small></small><strong></strong><time></time></div>';
  describe(el, n);
  el.querySelector("strong").textContent = n.title;
  el.onclick = () => openReader(n);
  return el;
}

function updateView() {
  const list = !$("#list").hidden;
  const active = results ?? (topic < 0 ? nodes : groups[topic]);
  const included = new Set(active);
  for (const n of nodes) n.active = included.has(n);
  if (list) {
    const ordered = results ?? [...active].sort((a, b) => (b.date || "").localeCompare(a.date || ""));
    $("#list").replaceChildren(...ordered.map(story));
    $("#list").scrollTop = 0;
  }
  if (results !== null) {
    $("#toggle span").textContent = `Matches (${results.length})`;
    $("#filters").replaceChildren(...results.map(story));
  } else {
    showTopics();
  }
  $("#status").textContent = results !== null ? `${active.length} search matches` :
    topic < 0 ? `${nodes.length} clippings  ·  ${links.length.toLocaleString()} connections` :
    `${topics[topic]}  ·  ${active.length} clippings`;
  $("#status").hidden = list && !narrow.matches && active.length > 0;
  filtersOpen(!narrow.matches && (!list || results === null));
}

function focusTopic(index) {
  searchRequest?.abort();
  results = null;
  $("#query").value = "";
  $("#query").dispatchEvent(new Event("input"));
  topic = index;
  closeReader();
  updateView();
}

function setList(list) {
  closeReader();
  $("#mapView").setAttribute("aria-pressed", !list);
  $("#listView").setAttribute("aria-pressed", list);
  $("#list").hidden = !list;
  $("#graph").hidden = list;
  updateView();
}

async function runSearch(event) {
  event.preventDefault();
  const q = $("#query").value.trim();
  if (!q) return focusTopic(-1);
  searchRequest?.abort();
  searchRequest = new AbortController();
  const {signal} = searchRequest;
  $("#query").blur();
  $("#status").hidden = false;
  $("#status").textContent = "Searching keywords and meaning…";
  try {
    const response = await fetch(`/api/search?q=${encodeURIComponent(q)}`, {signal});
    if (!response.ok) throw Error();
    results = (await response.json()).map(i => nodes[i]);
    topic = -1;
    closeReader();
    updateView();
  } catch (error) {
    if (!signal.aborted) $("#status").textContent = "Search failed. Check Elasticsearch and the embedding model.";
  }
}

function openReader(n) {
  selected = n;
  focusStart = time;
  hover(null);
  const reader = $("#reader");
  describe(reader, n);
  $("#reader h1").textContent = n.title;
  $("#original").href = `/image/${n.id}`;
  $("#related").replaceChildren(...n.related.slice(0, 5).map(story));
  $("details").open = false;
  $("details p").textContent = "Loading…";
  fetch(`/text/${n.id}`).then(r => r.ok ? r.text() : Promise.reject())
    .then(text => { if (selected === n) $("details p").textContent = text; })
    .catch(() => { if (selected === n) $("details p").textContent = "Text unavailable."; });
  reader.hidden = false;
  $("article").scrollTop = 0;
  $("#close").focus();
  if (!narrow.matches && !$("#graph").hidden) {
    panX = (leftEdge() + width - reader.offsetWidth) / 2 - n.px * scale;
    panY = height / 2 - n.py * scale;
  }
  requestDraw();
}

function closeReader() {
  selected = null;
  $("#reader").hidden = true;
  hover(null);
  requestDraw();
}

function leftEdge() {
  return narrow.matches || $("#filters").hidden ? 0 : $("#topics").offsetWidth + 24;
}

function resize() {
  if ($("#graph").hidden) return;
  const ratio = devicePixelRatio || 1;
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  fit();
}

function fit() {
  hover(null);
  const left = leftEdge();
  const margin = narrow.matches ? 32 : Math.min(90, width * .06);
  const top = narrow.matches ? 112 : 76;
  const areaW = Math.max(1, width - left - margin * 2);
  const areaH = Math.max(1, height - top - 92);
  const group = topic < 0 ? nodes : groups[topic];
  const xs = group.map(n => n.x), ys = group.map(n => n.y);
  const midX = (Math.min(...xs) + Math.max(...xs)) / 2;
  const midY = (Math.min(...ys) + Math.max(...ys)) / 2;
  const spanX = Math.max(.06, Math.max(...xs) - Math.min(...xs));
  const spanY = Math.max(.06, Math.max(...ys) - Math.min(...ys));
  for (const n of nodes) {
    n.px = left + margin + (.5 + (n.x - midX) / spanX) * areaW;
    n.py = top + (.5 + (n.y - midY) / spanY) * areaH;
  }
  // Resolve dense areas in screen space, including duplicate scans.
  const spacing = clamp(Math.sqrt(areaW * areaH / group.length) * .68, 8, 26);
  for (let pass = 0; pass < 12; pass++) {
    for (let i = 0; i < group.length; i++) {
      const a = group[i];
      for (let j = 0; j < i; j++) {
        const b = group[j], dx = a.px - b.px || .01, dy = a.py - b.py;
        if (Math.abs(dx) >= spacing || Math.abs(dy) >= spacing) continue;
        const dist = Math.hypot(dx, dy);
        if (dist >= spacing) continue;
        const push = (spacing - dist) / (2 * dist);
        a.px += dx * push; a.py += dy * push;
        b.px -= dx * push; b.py -= dy * push;
      }
    }
  }
  scale = 1;
  panX = panY = 0;
  placeLabels();
  requestDraw();
}

function placeLabels() {
  const placed = [];
  groups.forEach((group, i) => {
    const el = $("#labels").children[i];
    el.hidden = results !== null || topic >= 0;
    if (el.hidden) return;
    const xs = group.map(n => n.px).sort((a, b) => a - b);
    const x = xs[Math.floor(xs.length / 2)];
    const ys = group.filter(n => Math.abs(n.px - x) < 90).map(n => n.py).sort((a, b) => a - b);
    const w = el.offsetWidth / 2;
    let best;
    for (const offset of [0, -w, w]) {
      const center = clamp(x + offset, leftEdge() + w + 10, width - w - 10);
      for (const y of [ys[0] - 27, ys.at(-1) + 27]) {
        if (y < (narrow.matches ? 74 : 17) || y > height - 68) continue;
        if (placed.some(p => Math.abs(p.x - center) < p.w + w + 6 && Math.abs(p.y - y) < 32)) continue;
        const hits = nodes.filter(n => Math.abs(n.px - center) < w + 6 && Math.abs(n.py - y) < 19).length;
        if (!best || hits < best.hits) best = {x: center, w, y, hits};
      }
    }
    if (!best || best.hits > 3) { el.hidden = true; return; }
    placed.push(best);
    el.style.left = `${best.x}px`;
    el.style.top = `${best.y}px`;
  });
}

function zoom(by, x = (width + leftEdge()) / 2, y = height / 2) {
  const next = clamp(scale * by, .45, 8);
  panX = x - (x - panX) * next / scale;
  panY = y - (y - panY) * next / scale;
  scale = next;
  hover(null);
  requestDraw();
}

function requestDraw() {
  $("#labels").hidden = !!(hovered || selected) || scale > 1.7;
  $("#labels").style.transform = `translate(${panX}px, ${panY}px) scale(${scale})`;
  $("output").textContent = `${Math.round(scale * 100)}%`;
  if (!frame && !$("#graph").hidden) frame = requestAnimationFrame(draw);
}

function draw(now) {
  frame = null;
  if ($("#graph").hidden) return;
  if (!paused) {
    time += Math.min(50, now - lastFrame) / 1000;
    lastFrame = now;
    frame = requestAnimationFrame(draw);
  }
  ctx.clearRect(0, 0, width, height);
  const focus = hovered || selected;
  const progress = paused ? 1 : 1 - Math.max(0, 1 - (time - focusStart) * 5) ** 3;
  const size = clamp(Math.sqrt(width * height / 1200000) * Math.sqrt(scale), .65, 1.7);
  for (const n of nodes) {
    const drift = n === hovered ? 0 : 2;
    n.sx = n.px * scale + panX + drift * Math.cos(time * .64 + n.id * 3);
    n.sy = n.py * scale + panY + drift * Math.sin(time * .8 + n.id);
    n.lit = focus ? focus === n || focus.related.includes(n) : n.active;
    if (focus && focus !== n && n.lit) {
      const dx = (n.px - focus.px) * scale, dy = (n.py - focus.py) * scale;
      const stretch = 32 * progress / Math.max(12, Math.hypot(dx, dy));
      n.sx += dx * stretch;
      n.sy += dy * stretch;
    }
  }
  for (const [a, b, weight] of links) {
    if (topic >= 0 && (!a.active || !b.active) && !focus) continue;
    const highlight = focus && (a === focus || b === focus);
    const same = a.topic === b.topic;
    ctx.strokeStyle = highlight ? focus.color : same ? a.color : "#a3b4dd";
    ctx.globalAlpha = highlight ? .92 : focus || results ? .035 :
      same ? clamp((weight - .5) * 1.2, .1, .54) : .1;
    ctx.lineWidth = highlight ? 1.8 : .85;
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    ctx.stroke();
  }
  for (const n of nodes) {
    if (topic >= 0 && !n.active && !n.lit) continue;
    const r = size * (2.8 + Math.min(4.5, Math.max(0, n.related.length - 5) * .42))
      + (n === focus ? 5 * progress : n.lit && (focus || results) ? 1.5 : 0);
    n.radius = r;
    ctx.globalAlpha = n.lit ? 1 : .15;
    if (n.lit) ctx.drawImage(n.glow, n.sx - r * 4, n.sy - r * 4, r * 8, r * 8);
    ctx.fillStyle = n.color;
    ctx.beginPath();
    ctx.arc(n.sx, n.sy, r, 0, 2 * Math.PI);
    ctx.fill();
    if (n === focus || (results && n.lit && !focus)) {
      ctx.strokeStyle = n === focus ? "#fff" : n.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(n.sx, n.sy, r + 4, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

function glow(tint) {
  const image = document.createElement("canvas");
  image.width = image.height = 80;
  const brush = image.getContext("2d");
  const light = brush.createRadialGradient(40, 40, 0, 40, 40, 40);
  light.addColorStop(0, tint);
  light.addColorStop(1, "transparent");
  brush.fillStyle = light;
  brush.globalAlpha = .32;
  brush.fillRect(0, 0, 80, 80);
  return image;
}

function hit(x, y) {
  let best = Infinity, found = null;
  for (const n of nodes) {
    if (!n.active && !n.lit) continue;
    const d = Math.hypot(n.sx - x, n.sy - y);
    if (d < Math.max(10, n.radius + 4) && d < best) { found = n; best = d; }
  }
  return found;
}

function hover(n) {
  if (hovered === n) return;
  hovered = n;
  focusStart = time;
  canvas.style.cursor = n ? "pointer" : "";
  const tip = $("#preview");
  tip.hidden = !n;
  if (n) {
    describe(tip, n);
    $("#preview strong").textContent = n.title;
    const x = n.sx + 72 + tip.offsetWidth < width ? n.sx + 72 : n.sx - 72 - tip.offsetWidth;
    tip.style.left = `${Math.max(6, x)}px`;
    tip.style.top = `${clamp(n.sy - 45, 6, height - tip.offsetHeight - 6)}px`;
  }
  requestDraw();
}

function togglePause(value) {
  paused = value;
  const label = paused ? "Play animation" : "Pause animation";
  $("#pause").title = label;
  $("#pause").setAttribute("aria-label", label);
  $("#pause path").setAttribute("d", paused ? "M6 5l12 7-12 7z" : "M8 5v14m8-14v14");
  requestDraw();
}

function bindControls() {
  $("#toggle").onclick = () => filtersOpen($("#filters").hidden);
  $("#help").onclick = () => $("dialog").showModal();
  $("#mapView").onclick = () => setList(false);
  $("#listView").onclick = () => setList(true);
  $("#clear").onclick = () => focusTopic(-1);
  $("#close").onclick = () => { closeReader(); fit(); };
  $("#fit").onclick = fit;
  $("#plus").onclick = () => zoom(1.25);
  $("#minus").onclick = () => zoom(.8);
  $("#pause").onclick = () => togglePause(!paused);
  $("form").onsubmit = runSearch;
  $("#query").oninput = () => {
    $("#clear").hidden = !$("#query").value && !results;
    $("kbd").hidden = !$("#clear").hidden;
  };
  window.onkeydown = event => {
    if ($("dialog").open) return;
    if (event.key === "/" && document.activeElement !== $("#query")) {
      event.preventDefault();
      $("#query").focus();
    }
    if (event.key === "Escape") {
      if (selected) $("#close").click();
      else { $("#query").blur(); focusTopic(-1); }
    }
  };
  canvas.onwheel = e => {
    e.preventDefault();
    zoom(Math.exp(-e.deltaY * .0015), e.offsetX, e.offsetY);
  };
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId);
    drag = {x: e.offsetX, y: e.offsetY, panX, panY, moved: false};
  };
  canvas.onpointermove = e => {
    if (!drag) return hover(hit(e.offsetX, e.offsetY));
    const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    hover(null);
    panX = drag.panX + dx;
    panY = drag.panY + dy;
    requestDraw();
  };
  canvas.onpointerleave = () => hover(null);
  canvas.onpointercancel = () => { drag = null; };
  canvas.onpointerup = e => {
    if (drag && !drag.moved) {
      const node = hit(e.offsetX, e.offsetY);
      if (node) openReader(node);
      else if (selected) $("#close").click();
    }
    drag = null;
  };
  window.onresize = resize;
  narrow.onchange = () => filtersOpen(!narrow.matches);
}

async function start() {
  const response = await fetch("/api/map");
  ({nodes, links, topics} = await response.json());
  groups = topics.map((label, i) => {
    const button = document.createElement("button");
    button.textContent = label;
    button.style.setProperty("--color", color(i));
    button.onclick = () => focusTopic(i);
    $("#labels").append(button);
    return [];
  });
  const glows = topics.map((_, i) => glow(color(i)));
  nodes.forEach((n, id) => {
    Object.assign(n, {id, color: color(n.topic), glow: glows[n.topic], related: []});
    groups[n.topic].push(n);
  });
  links = links.map(([i, j, weight]) => [nodes[i], nodes[j], weight]).sort((a, b) => b[2] - a[2]);
  for (const [a, b] of links) {
    a.related.push(b);
    b.related.push(a);
  }
  bindControls();
  togglePause(paused);
  updateView();
}

start().catch(error => {
  console.error(error);
  $("#status").textContent = "Could not load the map. Check the local server and reload.";
});
