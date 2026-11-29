/* LabelLens - front-end (plain JavaScript, no framework).
 *
 * Views, switched by the URL hash:
 *   #/             projects: list + create (name, labels)
 *   #/p/ID         one project: upload, gallery, export, settings (labels, AI model)
 *   #/image/ID     annotation canvas for one image
 *
 * Labels come from the project (database) - nothing is hard-coded here.
 * Box coordinates are kept in ORIGINAL IMAGE PIXELS; the canvas only applies a
 * zoom/pan transform when drawing.
 */
"use strict";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
async function api(url, opts = {}) {
  if (opts.json !== undefined) {
    opts = { ...opts, method: opts.method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts.json) };
  }
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = await r.text();
    try { msg = JSON.parse(msg).detail || msg; } catch (_) {}
    throw new Error(msg || r.statusText);
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
function toast(msg, ms = 2500) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}
let CONFIG = null;
const views = ["projects", "project", "annotate"];
function show(v) { views.forEach((x) => ($("#" + x).hidden = x !== v)); }
function crumbs(parts) {
  $("#crumbs").innerHTML = parts.map(([t, h]) => (h ? `<a href="${h}">${esc(t)}</a>` : `<span>${esc(t)}</span>`)).join(" <span>›</span> ");
}

/* ======================================================================
 * Router
 * ==================================================================== */
async function route() {
  if (!CONFIG) CONFIG = await api("/api/config");
  await Ann.leave();
  clearTimeout(Project.poll);
  let m;
  if ((m = location.hash.match(/^#\/image\/(\d+)/))) { show("annotate"); Ann.open(+m[1]); }
  else if ((m = location.hash.match(/^#\/p\/(\d+)/))) { show("project"); Project.open(+m[1]); }
  else { show("projects"); crumbs([["Projects"]]); Projects.load(); }
}
window.addEventListener("hashchange", route);

/* ======================================================================
 * Label editor rows (used by "new project" and "settings")
 * ==================================================================== */
function labelRow(l, i, onRemove) {
  const row = document.createElement("div");
  row.className = "lrow";
  row.innerHTML = `
    <input type="color" value="${esc(l.color || CONFIG.palette[i % CONFIG.palette.length])}" title="Colour">
    <input type="text" class="lname" placeholder="Label name (e.g. car)" value="${esc(l.name || "")}">
    <input type="text" class="lprompt" placeholder="AI prompt (optional, e.g. 'small white insect')" value="${esc(l.prompt || "")}">
    <button class="x" title="Remove label">✕</button>`;
  row.querySelector(".x").onclick = () => onRemove(row);
  return row;
}
const readRow = (row) => ({
  name: row.querySelector(".lname").value.trim(),
  prompt: row.querySelector(".lprompt").value.trim(),
  color: row.querySelector("input[type=color]").value,
});

/* ======================================================================
 * Projects list
 * ==================================================================== */
const Projects = {
  async load() {
    const ps = await api("/api/projects");
    $("#no-projects").hidden = ps.length > 0;
    $("#project-grid").innerHTML = ps.map((p) => `
      <div class="card pcard" style="padding:0;overflow:hidden;margin:0" onclick="location.hash='#/p/${p.id}'">
        <div class="thumbbox">${p.thumb_image ? `<img src="/api/images/${p.thumb_image}/thumb" alt="">` : "no images yet"}</div>
        <div class="body">
          <h4>${esc(p.name)}</h4>
          <div class="muted small">${p.n_images} images · ${p.n_done} done · ${p.model_type === "custom" ? "project model" : "zero-shot AI"}</div>
          <div class="label-chips">${p.labels.map((l) => `<span class="lchip"><i class="dot" style="background:${esc(l.color)}"></i>${esc(l.name)}</span>`).join("")}</div>
        </div>
      </div>`).join("");
    document.querySelectorAll(".pcard").forEach((c) => (c.style.cursor = "pointer"));
  },
  openForm() {
    $("#new-project").hidden = false; $("#np-name").value = ""; $("#np-desc").value = ""; $("#np-tiled").checked = false;
    $("#np-labels").innerHTML = "";
    [{}, {}].forEach(() => this.addRow());
    $("#np-name").focus();
  },
  addRow() {
    const box = $("#np-labels");
    box.appendChild(labelRow({}, box.children.length, (r) => r.remove()));
  },
  async create() {
    const labels = [...$("#np-labels").children].map(readRow).filter((l) => l.name);
    if (!$("#np-name").value.trim()) return toast("Give the project a name.");
    try {
      const p = await api("/api/projects", { json: { name: $("#np-name").value, description: $("#np-desc").value, labels, tiled: $("#np-tiled").checked } });
      location.hash = `#/p/${p.id}`;
    } catch (e) { toast(e.message, 4000); }
  },
};
$("#new-project-btn").onclick = () => Projects.openForm();
$("#np-add-label").onclick = () => Projects.addRow();
$("#np-cancel").onclick = () => ($("#new-project").hidden = true);
$("#np-create").onclick = () => Projects.create();

/* ======================================================================
 * One project: gallery + settings
 * ==================================================================== */
const Project = {
  p: null, poll: null,
  async open(pid, keepSettings = false) {
    this.p = await api(`/api/projects/${pid}`);
    const p = this.p;
    crumbs([["Projects", "#/"], [p.name]]);
    $("#p-title").textContent = p.name;
    $("#p-labels").innerHTML = p.labels.map((l) => `<span class="lchip"><i class="dot" style="background:${esc(l.color)}"></i>${esc(l.name)}</span>`).join("")
      || '<span class="muted small">No labels yet — upload images and the AI will find all objects; create labels from its suggestions.</span>';
    if (!keepSettings) $("#settings").hidden = true;
    this.renderSettings();
    this.loadImages();
  },
  async loadImages() {
    clearTimeout(this.poll);
    const p = this.p, imgs = await api(`/api/projects/${p.id}/images`);
    const color = Object.fromEntries(p.labels.map((l) => [l.id, l.color]));
    const name = Object.fromEntries(p.labels.map((l) => [l.id, l.name]));
    $("#empty").hidden = imgs.length > 0;
    let done = 0, busy = 0; const totals = {};
    $("#grid").innerHTML = "";
    for (const im of imgs) {
      done += im.status === "done"; busy += im.status === "queued" || im.status === "processing";
      for (const [lid, n] of Object.entries(im.counts)) totals[lid] = (totals[lid] || 0) + n;
      const card = document.createElement("div");
      card.className = "card-img";
      const st = { queued: "AI queued", processing: "AI working…", ready: "to review", done: "done" }[im.status];
      card.innerHTML = `
        <img loading="lazy" src="/api/images/${im.id}/thumb" alt="">
        <button class="del" title="Delete image">✕</button>
        <div class="meta"><span class="name" title="${esc(im.filename)}">${esc(im.filename)}</span><span class="pill ${im.status}">${st}</span></div>
        <div class="chips">${im.mode === "manual" ? '<span class="pill manual">manual</span>' : ""}
          ${Object.entries(im.counts).filter(([l]) => name[l]).map(([l, n]) => `<span class="chip"><i class="dot" style="background:${color[l]}"></i>${n} ${esc(name[l])}</span>`).join("")}</div>`;
      card.onclick = () => (location.hash = `#/image/${im.id}`);
      card.querySelector(".del").onclick = async (e) => {
        e.stopPropagation();
        if (confirm(`Delete ${im.filename} and its labels?`)) { await api(`/api/images/${im.id}`, { method: "DELETE" }); this.loadImages(); }
      };
      $("#grid").appendChild(card);
    }
    $("#summary").innerHTML = imgs.length ? `
      <div class="stat"><b>${imgs.length}</b><span>images</span></div>
      <div class="stat"><b>${done}</b><span>marked done</span></div>
      <div class="stat"><b>${busy}</b><span>waiting for AI</span></div>
      ${p.labels.map((l) => `<div class="stat"><b style="color:${esc(l.color)}">${totals[l.id] || 0}</b><span>${esc(l.name)}</span></div>`).join("")}` : "";
    if (busy) this.poll = setTimeout(() => !$("#project").hidden && this.loadImages(), 3000);
  },

  /* ---- settings ---- */
  renderSettings() {
    const p = this.p, list = $("#label-list");
    list.innerHTML = "";
    p.labels.forEach((l, i) => {
      const row = labelRow(l, i, async () => {
        try { await api(`/api/labels/${l.id}`, { method: "DELETE" }); }
        catch (e) {
          if (!confirm(e.message)) return;
          await api(`/api/labels/${l.id}?force=true`, { method: "DELETE" });
        }
        this.open(p.id, true);
      });
      row.dataset.id = l.id;
      list.appendChild(row);
    });
    document.querySelectorAll("input[name=model]").forEach((r) => (r.checked = r.value === p.model_type));
    $("#s-tiled").checked = !!p.tiled; $("#s-conf").value = p.default_conf; $("#s-scale").value = p.sam_box_scale;
    this.modelStatus();
  },
  async modelStatus() {
    const info = await api(`/api/projects/${this.p.id}/model`);
    const el = $("#model-status");
    if (info.custom_model && info.model_classes.length) {
      el.innerHTML = `Uploaded: <b>${esc(info.custom_model)}</b><br>Model classes: ${info.model_classes.map(esc).join(", ")}`
        + (info.unmatched_labels.length ? `<br><span class="warn">No model class for: ${info.unmatched_labels.map(esc).join(", ")} (names must match)</span>` : "");
    } else el.innerHTML = '<span class="muted">No project model uploaded yet.</span>';
  },
  async saveSettings() {
    const p = this.p;
    try {
      for (const row of $("#label-list").children) {
        const l = readRow(row);
        if (l.name) await api(`/api/labels/${row.dataset.id}`, { method: "PATCH", json: l });
      }
      const model = document.querySelector("input[name=model]:checked")?.value || "open_vocab";
      await api(`/api/projects/${p.id}`, { method: "PATCH", json: {
        model_type: model, tiled: $("#s-tiled").checked, default_conf: +$("#s-conf").value, sam_box_scale: +$("#s-scale").value } });
      toast("Settings saved. Use ↻ Re-run AI to update existing suggestions.");
      this.open(p.id, true);
    } catch (e) { toast(e.message, 4000); }
  },
};
$("#settings-btn").onclick = () => ($("#settings").hidden = !$("#settings").hidden);
$("#add-label").onclick = async () => {
  const name = prompt("New label name:"); if (!name) return;
  await api(`/api/projects/${Project.p.id}/labels`, { json: { name } }); Project.open(Project.p.id, true);
};
$("#save-settings").onclick = () => Project.saveSettings();
$("#rerun-ai").onclick = async () => {
  const r = await api(`/api/projects/${Project.p.id}/prelabel`, { method: "POST" });
  toast(`AI re-running on ${r.queued} image(s)…`); Project.loadImages();
};
$("#model-file").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  toast("Uploading model…", 60000);
  try { await api(`/api/projects/${Project.p.id}/model`, { method: "POST", body: fd }); toast("Model uploaded and selected."); Project.open(Project.p.id, true); }
  catch (err) { toast(err.message, 5000); }
  e.target.value = "";
};
$("#delete-project").onclick = async () => {
  if (!confirm(`Delete the project "${Project.p.name}" with all its images and labels?`)) return;
  await api(`/api/projects/${Project.p.id}`, { method: "DELETE" }); location.hash = "#/";
};
$("#file-input").addEventListener("change", async (e) => {
  const files = [...e.target.files]; if (!files.length) return;
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f)); fd.append("mode", $("#upload-mode").value);
  toast(`Uploading ${files.length} image(s)…`, 60000);
  try { await api(`/api/projects/${Project.p.id}/images`, { method: "POST", body: fd }); toast("Uploaded — the AI is pre-labelling in the background."); }
  catch (err) { toast("Upload failed: " + err.message, 5000); }
  e.target.value = ""; Project.loadImages();
});
$("#export-btn").addEventListener("click", () => {
  // A normal navigation lets the browser download the (possibly large) zip itself,
  // with its own progress bar; preparing it in JavaScript first can be blocked by the browser.
  const done = document.querySelectorAll("#grid .pill.done").length;
  if (!done) { toast("No finished images to export yet — mark images as done first (Enter).", 4000); return; }
  toast(`Preparing the export of ${done} image(s)… the download starts in a few seconds.`, 6000);
  window.location.href = `/api/projects/${Project.p.id}/export?format=${$("#export-format").value}`;
});

/* ======================================================================
 * Annotation view
 * ==================================================================== */
const canvas = $("#canvas"), ctx = canvas.getContext("2d");

const Ann = {
  meta: null, project: null, labels: [], image: null, boxes: [], selected: null, tool: "select", label: null,
  minConf: 0.25, confProject: null, view: { s: 1, x: 0, y: 0 }, history: [], events: [], hideBoxes: false,
  drag: null, saveTimer: null, pollTimer: null, work: 0, lastActive: 0, tick: null, dpr: 1,

  color(id) { return this.labels.find((l) => l.id === id)?.color || "#9aa0a6"; },   // grey = not named yet
  lname(id) { return this.labels.find((l) => l.id === id)?.name || "unlabelled"; },
  isAI(b) { return b.source === "model" || b.source === "discover"; },

  /* ---------- lifecycle ---------- */
  async open(id) {
    this.meta = await api(`/api/images/${id}`);
    this.project = this.meta.project; this.labels = this.project.labels;
    crumbs([["Projects", "#/"], [this.project.name, `#/p/${this.project.id}`], [this.meta.filename]]);
    if (this.confProject !== this.project.id) { this.minConf = this.project.default_conf; this.confProject = this.project.id; }
    if (!this.labels.some((l) => l.id === this.label)) this.label = this.labels[0]?.id ?? null;
    this.boxes = this.meta.boxes.map((b) => ({ ...b }));
    this.selected = null; this.history = []; this.events = []; this.work = this.meta.work_seconds || 0;
    this.manual = this.meta.mode === "manual";
    $("#img-title").textContent = this.meta.filename; $("#img-title").title = this.meta.filename;
    $("#img-mode").textContent = this.manual ? "manual baseline" : "AI-assisted";
    $("#img-mode").className = "pill " + (this.manual ? "manual" : "ready");
    $("#sam-tool").disabled = this.manual; $("#review-block").hidden = this.manual;
    $("#prev-btn").disabled = !this.meta.prev_id; $("#next-btn").disabled = !this.meta.next_id;
    $("#conf").value = this.minConf; $("#conf-val").textContent = this.minConf.toFixed(2);
    this.setTool("select");
    this.image = new Image();
    this.image.onload = () => { this.fit(); this.render(); };
    this.image.src = `/api/images/${id}/file`;
    this.renderLabels(); this.updatePanel();
    this.lastActive = Date.now();
    this.tick = setInterval(() => this.timerTick(), 1000);
    this.pollStatus();
  },
  async leave() {
    clearInterval(this.tick); clearTimeout(this.pollTimer);
    if (this.meta && (this.saveTimer || this.events.length)) await this.save();
    this.meta = null;
  },
  pollStatus() {
    const banner = $("#status-banner");
    if (["queued", "processing"].includes(this.meta.status)) {
      banner.hidden = false; banner.textContent = "⏳ The AI is pre-labelling this image… you can already start.";
      this.pollTimer = setTimeout(async () => {
        if (!this.meta) return;
        const fresh = await api(`/api/images/${this.meta.id}`);
        this.meta.status = fresh.status;
        if (fresh.status === "ready" || fresh.status === "done") {
          const have = new Set(this.boxes.map((b) => b.id));
          fresh.boxes.filter((b) => this.isAI(b) && !have.has(b.id)).forEach((b) => this.boxes.push(b));
          this.render(); this.updatePanel(); toast("AI suggestions are ready.");
        }
        this.pollStatus();
      }, 2000);
    } else banner.hidden = true;
  },
  timerTick() {   // active time only: tab visible and input within the last 60 s
    if (document.visibilityState === "visible" && Date.now() - this.lastActive < 60000) this.work += 1;
    $("#timer").textContent = `Active time on this image: ${Math.floor(this.work / 60)}m ${String(Math.round(this.work % 60)).padStart(2, "0")}s`;
  },

  /* ---------- data ---------- */
  visible(b) { return !(this.isAI(b) && !b.verified && !b.edited && b.conf < this.minConf); },
  reviewQueue() {
    return this.boxes.filter((b) => this.isAI(b) && !b.verified && !b.edited && this.visible(b)).sort((a, b) => a.conf - b.conf);
  },
  snapshot() { this.history.push(JSON.stringify(this.boxes)); if (this.history.length > 100) this.history.shift(); },
  log(action, box = null, detail = null) {
    this.events.push({ ts: Date.now() / 1000, action, box_id: box?.id ?? null, detail: detail ?? box?.source ?? null });
  },
  changed() { this.render(); this.updatePanel(); clearTimeout(this.saveTimer); this.saveTimer = setTimeout(() => this.save(), 800); },
  async save(extra = {}) {
    clearTimeout(this.saveTimer); this.saveTimer = null;
    const events = this.events; this.events = [];
    try {
      await api(`/api/images/${this.meta.id}`, { method: "PUT", json: { boxes: this.boxes, events, work_seconds: this.work, ...extra } });
    } catch (e) {
      this.events = events.concat(this.events); toast("Save failed — retrying", 2000);
      this.saveTimer = setTimeout(() => this.save(), 3000);
    }
  },
  newId() { return Math.random().toString(36).slice(2, 14); },
  clamp(b) {
    const W = this.image.width, H = this.image.height, w = b.x2 - b.x1, h = b.y2 - b.y1, mv = this.drag?.type === "move";
    if (b.x1 < 0) { b.x1 = 0; if (mv) b.x2 = w; }
    if (b.y1 < 0) { b.y1 = 0; if (mv) b.y2 = h; }
    if (b.x2 > W) { b.x2 = W; if (mv) b.x1 = W - w; }
    if (b.y2 > H) { b.y2 = H; if (mv) b.y1 = H - h; }
    return b;
  },

  /* ---------- view ---------- */
  resize() {
    const r = canvas.parentElement.getBoundingClientRect(); this.dpr = window.devicePixelRatio || 1;
    canvas.width = r.width * this.dpr; canvas.height = r.height * this.dpr;
  },
  fit() {
    this.resize(); if (!this.image) return;
    const s = Math.min(canvas.width / this.image.width, canvas.height / this.image.height) * 0.98;
    this.view = { s, x: (canvas.width - this.image.width * s) / 2, y: (canvas.height - this.image.height * s) / 2 };
  },
  toImg(ev) {
    const r = canvas.getBoundingClientRect();
    const px = (ev.clientX - r.left) * this.dpr, py = (ev.clientY - r.top) * this.dpr;
    return { x: (px - this.view.x) / this.view.s, y: (py - this.view.y) / this.view.s, px, py };
  },
  zoomTo(b) {
    const fitS = Math.min(canvas.width / this.image.width, canvas.height / this.image.height) * 0.98;
    const want = Math.min(canvas.width, canvas.height) / (Math.max(b.x2 - b.x1, b.y2 - b.y1) * 6);
    this.view.s = Math.max(fitS, Math.min(want, 3 * this.dpr));   // zoom in on small objects, never below "fit"
    this.view.x = canvas.width / 2 - ((b.x1 + b.x2) / 2) * this.view.s;
    this.view.y = canvas.height / 2 - ((b.y1 + b.y2) / 2) * this.view.s;
  },
  render() {
    if (!this.image?.complete || !this.meta) return;
    const { s, x, y } = this.view;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = "#2a2b2e"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(s, 0, 0, s, x, y); ctx.imageSmoothingEnabled = s < 1; ctx.drawImage(this.image, 0, 0);
    if (!this.hideBoxes) {
      const lw = Math.max((1.5 * this.dpr) / s, 1.5);
      for (const b of this.boxes) {
        if (!this.visible(b)) continue;
        const sel = b.id === this.selected, pending = this.isAI(b) && !b.verified && !b.edited;
        const side = Math.min(b.x2 - b.x1, b.y2 - b.y1);
        ctx.strokeStyle = this.color(b.label_id); ctx.lineWidth = sel ? lw * 2.2 : lw;
        // dashed = AI suggestion not yet reviewed (dash length scales with the box)
        ctx.setLineDash(pending ? [Math.max(side / 4, lw * 2), Math.max(side / 8, lw)] : []);
        ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
        if (b.label_id == null && b.hint) {   // show the AI's own name for objects not labelled yet
          const fs = (12 * this.dpr) / s;
          ctx.setLineDash([]); ctx.font = `${fs}px system-ui, sans-serif`;
          const tw = ctx.measureText(b.hint).width;
          ctx.fillStyle = "rgba(40,40,40,.75)"; ctx.fillRect(b.x1, b.y1 - fs * 1.4, tw + fs * 0.6, fs * 1.4);
          ctx.fillStyle = "#fff"; ctx.fillText(b.hint, b.x1 + fs * 0.3, b.y1 - fs * 0.4);
        }
        if (sel) {
          ctx.setLineDash([]); ctx.fillStyle = "#fff"; const hs = (7 * this.dpr) / s;
          for (const [hx, hy] of this.corners(b)) { ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs); ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs); }
        }
      }
      ctx.setLineDash([]);
    }
    if (this.drag?.type === "draw") {
      const d = this.drag; ctx.strokeStyle = this.color(this.label); ctx.lineWidth = (2 * this.dpr) / s;
      ctx.strokeRect(Math.min(d.x0, d.x), Math.min(d.y0, d.y), Math.abs(d.x - d.x0), Math.abs(d.y - d.y0));
    }
  },
  corners(b) { return [[b.x1, b.y1], [b.x2, b.y1], [b.x1, b.y2], [b.x2, b.y2]]; },

  /* ---------- panel ---------- */
  renderLabels() {
    $("#classes").innerHTML = this.labels.map((l, i) => `
      <div class="cls ${l.id === this.label ? "active" : ""}" data-id="${l.id}" style="color:${esc(l.color)}">
        <span class="left"><i class="dot" style="background:${esc(l.color)}"></i>${esc(l.name)}</span>${i < 9 ? `<kbd>${i + 1}</kbd>` : ""}</div>`).join("")
      || '<p class="muted small">No labels yet: select a grey AI box and add its name as a label, or use Settings.</p>';
    document.querySelectorAll(".cls").forEach((el) => (el.onclick = () => this.setLabel(+el.dataset.id)));
  },
  updatePanel() {
    const vis = this.boxes.filter((b) => this.visible(b));
    $("#counts").innerHTML = this.labels.map((l) =>
      `<div class="count"><b style="color:${esc(l.color)}">${vis.filter((b) => b.label_id === l.id).length}</b><span>${esc(l.name)}</span></div>`).join("")
      + (vis.some((b) => b.label_id == null) ? `<div class="count"><b style="color:#9aa0a6">${vis.filter((b) => b.label_id == null).length}</b><span>not labelled yet</span></div>` : "");
    const ai = this.boxes.filter((b) => this.isAI(b) && this.visible(b)), left = this.reviewQueue().length, doneN = ai.length - left;
    $("#review-bar").style.width = ai.length ? `${(100 * doneN) / ai.length}%` : "0";
    $("#review-text").textContent = ai.length ? `${doneN} of ${ai.length} suggestions reviewed · ${left} left` : "No AI suggestions above this threshold.";
    const b = this.boxes.find((x) => x.id === this.selected);
    $("#selected-info").textContent = b ? (b.label_id == null
      ? `AI found: "${b.hint}" (confidence ${b.conf.toFixed(2)}) — press 1–9 to label it`
      : `Selected: ${this.lname(b.label_id)} · ${this.isAI(b)
        ? `AI suggestion, confidence ${b.conf.toFixed(2)}${b.verified ? " · accepted" : ""}` : b.source === "sam" ? "AI-click box" : "manual box"}`) : "";
    const hb = $("#hint-label-btn");
    hb.hidden = !(b && b.label_id == null && b.hint);
    if (!hb.hidden) hb.textContent = this.labels.some((x) => x.name.toLowerCase() === b.hint.toLowerCase())
      ? `Label as "${b.hint}" (+ all other "${b.hint}" boxes)` : `+ Add "${b.hint}" as a new label`;
  },
  setTool(t) {
    if (t === "sam" && this.manual) return;
    this.tool = t;
    document.querySelectorAll(".tool").forEach((el) => el.classList.toggle("active", el.dataset.tool === t));
    canvas.style.cursor = t === "select" ? "default" : "crosshair";
  },
  setLabel(id) {
    this.label = id; this.renderLabels();
    const b = this.boxes.find((x) => x.id === this.selected);
    if (b && b.label_id !== id) {
      this.snapshot();
      if (b.label_id == null) { b.label_id = id; b.verified = 1; this.log("label_found", b); }
      else { b.label_id = id; if (this.isAI(b)) b.edited = 1; this.log("reclass", b); }
      this.changed();
    }
  },

  /* ---------- actions ---------- */
  hit(p) {
    const tol = (9 * this.dpr) / this.view.s, sel = this.boxes.find((b) => b.id === this.selected);
    if (sel) {
      const i = this.corners(sel).findIndex(([hx, hy]) => Math.abs(hx - p.x) < tol && Math.abs(hy - p.y) < tol);
      if (i >= 0) return { box: sel, corner: i };
    }
    const inside = this.boxes.filter((b) => this.visible(b) && p.x >= b.x1 - tol / 2 && p.x <= b.x2 + tol / 2 && p.y >= b.y1 - tol / 2 && p.y <= b.y2 + tol / 2);
    inside.sort((a, b) => (a.x2 - a.x1) * (a.y2 - a.y1) - (b.x2 - b.x1) * (b.y2 - b.y1));
    return inside.length ? { box: inside[0], corner: -1 } : null;
  },
  accept(b) {
    if (b && b.label_id == null) { toast("Give it a label first: press 1–9, or add the AI's name as a new label."); return; }
    if (!b || !this.isAI(b) || b.verified) return; this.snapshot(); b.verified = 1; this.log("accept", b); this.changed(); },
  remove(b) { if (!b) return; this.snapshot(); this.boxes = this.boxes.filter((x) => x !== b); this.selected = null; this.log("delete", b); this.changed(); },
  nextReview(dir = 1) {
    const q = this.reviewQueue();
    if (!q.length) { toast("All visible suggestions are reviewed 🎉"); return; }
    const cur = this.boxes.find((b) => b.id === this.selected);
    let i = cur ? q.indexOf(cur) : -1;
    i = i < 0 ? (dir > 0 ? 0 : q.length - 1) : (i + dir + q.length) % q.length;
    this.selected = q[i].id; this.zoomTo(q[i]); this.render(); this.updatePanel();
  },
  async samClick(p) {
    if (p.x < 0 || p.y < 0 || p.x > this.image.width || p.y > this.image.height) return;
    const banner = $("#status-banner"); banner.hidden = false; banner.textContent = "✦ Finding the object…";
    try {
      const r = await api(`/api/images/${this.meta.id}/click`, { json: { x: p.x, y: p.y, label_id: this.label } });
      this.snapshot();
      const b = this.clamp({ id: this.newId(), label_id: r.label_id ?? this.label, x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2,
        source: "sam", conf: r.conf ?? null, verified: 1, edited: 0 });
      this.boxes.push(b); this.selected = b.id; this.log("add_sam", b, r.method); this.changed();
      if (r.method === "detector") toast(`AI recognised: ${this.lname(b.label_id)} (confidence ${r.conf.toFixed(2)})`, 1500);
      else if (!r.found) toast("No clear outline found — placed a default box, adjust if needed.");
    } catch (e) { toast("AI click failed: " + e.message, 4000); }
    banner.hidden = !["queued", "processing"].includes(this.meta.status);
  },
  async done() {
    await this.save({ status: "done", min_conf: this.minConf });
    toast("Saved as done ✓");
    location.hash = this.meta.next_id ? `#/image/${this.meta.next_id}` : `#/p/${this.project.id}`;
  },
};

/* ---------- mouse ---------- */
canvas.addEventListener("mousedown", (ev) => {
  if (!Ann.meta) return;
  Ann.lastActive = Date.now();
  const p = Ann.toImg(ev);
  if (ev.button === 1 || ev.button === 2) { Ann.drag = { type: "pan", sx: p.px, sy: p.py, vx: Ann.view.x, vy: Ann.view.y }; return; }
  if (Ann.tool === "sam") { Ann.samClick(p); return; }
  if (Ann.tool === "draw") {
    if (Ann.label == null) { toast("This project has no labels yet."); return; }
    Ann.drag = { type: "draw", x0: p.x, y0: p.y, x: p.x, y: p.y }; return;
  }
  const h = Ann.hit(p);
  if (h) {
    Ann.selected = h.box.id;
    Ann.drag = { type: h.corner >= 0 ? "resize" : "move", box: h.box, corner: h.corner, sx: p.x, sy: p.y, orig: { ...h.box }, before: JSON.stringify(Ann.boxes), moved: false };
  } else { Ann.selected = null; Ann.drag = { type: "pan", sx: p.px, sy: p.py, vx: Ann.view.x, vy: Ann.view.y }; }
  Ann.render(); Ann.updatePanel();
});
window.addEventListener("mousemove", (ev) => {
  const d = Ann.drag; if (!d || !Ann.meta) return;
  const p = Ann.toImg(ev);
  if (d.type === "pan") { Ann.view.x = d.vx + p.px - d.sx; Ann.view.y = d.vy + p.py - d.sy; }
  else if (d.type === "draw") { d.x = p.x; d.y = p.y; }
  else {
    const dx = p.x - d.sx, dy = p.y - d.sy, b = d.box, o = d.orig;
    if (Math.abs(dx) + Math.abs(dy) > 1) d.moved = true;
    if (d.type === "move") { b.x1 = o.x1 + dx; b.x2 = o.x2 + dx; b.y1 = o.y1 + dy; b.y2 = o.y2 + dy; }
    else {
      if (d.corner === 0 || d.corner === 2) b.x1 = Math.min(o.x1 + dx, b.x2 - 4); else b.x2 = Math.max(o.x2 + dx, b.x1 + 4);
      if (d.corner === 0 || d.corner === 1) b.y1 = Math.min(o.y1 + dy, b.y2 - 4); else b.y2 = Math.max(o.y2 + dy, b.y1 + 4);
    }
    Ann.clamp(b);
  }
  Ann.render();
});
window.addEventListener("mouseup", () => {
  const d = Ann.drag; Ann.drag = null; if (!d || !Ann.meta) return;
  if (d.type === "draw") {
    if (Math.abs(d.x - d.x0) * Ann.view.s > 4 && Math.abs(d.y - d.y0) * Ann.view.s > 4) {
      const b = Ann.clamp({ id: Ann.newId(), label_id: Ann.label, x1: Math.min(d.x0, d.x), y1: Math.min(d.y0, d.y), x2: Math.max(d.x0, d.x),
        y2: Math.max(d.y0, d.y), source: "manual", conf: null, verified: 1, edited: 0 });
      if (b.x2 - b.x1 > 2 && b.y2 - b.y1 > 2) { Ann.snapshot(); Ann.boxes.push(b); Ann.selected = b.id; Ann.log("add_manual", b); Ann.changed(); return; }
    }
    Ann.render();
  } else if ((d.type === "move" || d.type === "resize") && d.moved) {
    Ann.history.push(d.before); if (d.box.source === "model") d.box.edited = 1;
    Ann.log(d.type, d.box); Ann.changed();
  }
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("dblclick", (ev) => { const h = Ann.hit(Ann.toImg(ev)); if (h) Ann.accept(h.box); });
canvas.addEventListener("wheel", (ev) => {
  ev.preventDefault(); if (!Ann.meta) return;
  const p = Ann.toImg(ev), s = Math.min(Math.max(Ann.view.s * Math.exp(-ev.deltaY * 0.0015), 0.02), 4 * Ann.dpr);
  Ann.view.x = p.px - p.x * s; Ann.view.y = p.py - p.y * s; Ann.view.s = s; Ann.render();
}, { passive: false });
window.addEventListener("resize", () => { if (Ann.meta) { Ann.fit(); Ann.render(); } });

/* ---------- keyboard ---------- */
window.addEventListener("keydown", (ev) => {
  if (!Ann.meta || $("#annotate").hidden || (["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName) && ev.target.type !== "range")) return;
  Ann.lastActive = Date.now();
  const sel = Ann.boxes.find((b) => b.id === Ann.selected), k = ev.key.toLowerCase();
  if ((ev.ctrlKey || ev.metaKey) && k === "z") {
    ev.preventDefault();
    if (Ann.history.length) { Ann.boxes = JSON.parse(Ann.history.pop()); Ann.selected = null; Ann.log("undo"); Ann.changed(); }
    return;
  }
  if (/^[1-9]$/.test(k)) { const l = Ann.labels[+k - 1]; if (l) Ann.setLabel(l.id); }
  else if (k === "v") Ann.setTool("select");
  else if (k === "b") Ann.setTool("draw");
  else if (k === "s") Ann.setTool("sam");
  else if (k === "a") Ann.accept(sel);
  else if (k === "delete" || k === "backspace") { ev.preventDefault(); Ann.remove(sel); }
  else if (k === "tab") { ev.preventDefault(); Ann.nextReview(ev.shiftKey ? -1 : 1); }
  else if (k === "f") { Ann.fit(); Ann.render(); }
  else if (k === "h") { Ann.hideBoxes = !Ann.hideBoxes; Ann.render(); }
  else if (k === "escape") { Ann.selected = null; Ann.render(); Ann.updatePanel(); }
  else if (k === "enter") { ev.preventDefault(); Ann.done(); }
});

/* ---------- panel buttons ---------- */
document.querySelectorAll(".tool").forEach((el) => (el.onclick = () => Ann.setTool(el.dataset.tool)));
$("#conf").addEventListener("input", (e) => { Ann.minConf = +e.target.value; $("#conf-val").textContent = Ann.minConf.toFixed(2); Ann.render(); Ann.updatePanel(); });
$("#next-review").onclick = () => Ann.nextReview(1);
$("#accept-all").onclick = () => {
  const q = Ann.reviewQueue().filter((b) => b.label_id != null); if (!q.length) return;
  Ann.snapshot(); q.forEach((b) => (b.verified = 1)); Ann.log("accept_all", null, `n=${q.length}`); Ann.changed();
};
$("#discover-btn").onclick = async () => {
  const banner = $("#status-banner"); banner.hidden = false; banner.textContent = "✦ Looking for every object…";
  try {
    const r = await api(`/api/images/${Ann.meta.id}/discover`, { method: "POST" });
    // skip objects that already have a box at (almost) the same place
    const iou = (a, b) => { const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)), iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
      const i = ix * iy; return i / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i); };
    const fresh = r.boxes.filter((n) => !Ann.boxes.some((o) => iou(n, o) > 0.6));
    Ann.snapshot(); fresh.forEach((b) => Ann.boxes.push(b)); Ann.log("find_all", null, `n=${fresh.length}`); Ann.changed();
    toast(`Found ${fresh.length} new object(s) in ${r.seconds}s. Grey = not labelled yet.`, 3500);
  } catch (e) { toast("Find all objects failed: " + e.message, 4000); }
  banner.hidden = !["queued", "processing"].includes(Ann.meta.status);
};
$("#hint-label-btn").onclick = async () => {
  const b = Ann.boxes.find((x) => x.id === Ann.selected); if (!b?.hint) return;
  try {
    // reuse a label with the same name if the project already has one
    let l = Ann.labels.find((x) => x.name.trim().toLowerCase() === b.hint.trim().toLowerCase());
    if (!l) { l = await api(`/api/projects/${Ann.project.id}/labels`, { json: { name: b.hint } }); Ann.labels.push(l); Ann.project.labels = Ann.labels; }
    Ann.snapshot();
    // every unlabelled box with the same AI name gets the new label
    const same = Ann.boxes.filter((x) => x.label_id == null && x.hint === b.hint);
    same.forEach((x) => { x.label_id = l.id; x.verified = 1; });
    Ann.label = l.id; Ann.log("label_created", b, `${b.hint} x${same.length}`);
    Ann.renderLabels(); Ann.changed(); toast(`Label "${l.name}" given to ${same.length} box(es).`);
  } catch (e) { toast(e.message, 4000); }
};
$("#undo-btn").onclick = () => window.dispatchEvent(new KeyboardEvent("keydown", { key: "z", ctrlKey: true }));
$("#done-btn").onclick = () => Ann.done();
$("#prev-btn").onclick = () => Ann.meta?.prev_id && (location.hash = `#/image/${Ann.meta.prev_id}`);
$("#next-btn").onclick = () => Ann.meta?.next_id && (location.hash = `#/image/${Ann.meta.next_id}`);
window.addEventListener("beforeunload", () => {
  if (Ann.meta && (Ann.saveTimer || Ann.events.length))
    fetch(`/api/images/${Ann.meta.id}`, { method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ boxes: Ann.boxes, events: Ann.events, work_seconds: Ann.work }) });
});

route();
