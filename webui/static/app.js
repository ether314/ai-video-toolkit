"use strict";
// Everything shown here comes from files and feeds, so text is only ever added as text, never as HTML.

const TOKEN = document.querySelector("meta[name=token]").content;
const view = document.getElementById("view");
let STATUS = {};
let visit = 0;          // changes on every navigation, so late replies for an old screen are dropped

// Typed but not saved yet. Moving away, or a step that finishes, rebuilds the panel; this puts it back.
const drafts = new Map();
window.addEventListener("beforeunload", (event) => {
  if (!drafts.size) return;
  event.preventDefault();
  event.returnValue = "";
});
// the steps that would use the saved file while something else is on screen
const READ_BY = {
  "plan.json": ["voice", "direct", "probe", "video", "finish", "critique"],
  "video_prompt.txt": ["video", "critique"],
};

// Choices made on a panel, so that they are still there when it is rebuilt.
const choices = new Map();
function remembered(key, control) {
  const what = control.type === "checkbox" ? "checked" : "value";
  if (choices.has(key)) control[what] = choices.get(key);
  for (const event of ["input", "change"]) control.addEventListener(event, () => choices.set(key, control[what]));
  return control;
}

// What a video file is, in plain words: every run names them alike.
function plainName(name) {
  const cut = name.match(/^final_(native|joe)(?:_(.+))?\.mp4$/);
  if (cut) {
    return `finished cut, ${cut[1] === "joe" ? "recorded voice" : "the video's own voice"}`
      + (cut[2] === "edit" ? ", repaired picture" : cut[2] ? `, ${cut[2]}` : "");
  }
  return { "muse_raw.mp4": "the render", "clip.mp4": "the render", "muse_edit.mp4": "repaired copy",
    "probe.mp4": "4-second test" }[name] || "";
}

// --------------------------------------------------------------------------- small helpers
function h(tag, props, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key === "value" || key === "checked" || key === "selected") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json", "X-Studio-Token": TOKEN }, body: JSON.stringify(body),
  };
  const reply = await fetch(path, options);
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.error || `request failed (${reply.status})`);
  return data;
}

async function upload(kind, file) {
  const reply = await fetch(`/api/upload?kind=${kind}&name=${encodeURIComponent(file.name)}`, {
    method: "POST", headers: { "X-Studio-Token": TOKEN }, body: file,
  });
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.error || `upload failed (${reply.status})`);
  return data;
}

let toastTimer;
function toast(message, bad) {
  const box = document.getElementById("toast");
  box.textContent = message;
  box.className = bad ? "bad" : "";
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, bad ? 9000 : 4000);
}

/** Run an action from a button: disable it meanwhile and show what went wrong. */
function guard(work) {
  return async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try { await work(event); }
    catch (error) { toast(error.message, true); }
    finally { button.disabled = false; }
  };
}

const chip = (text, kind) => h("span", { class: `chip ${kind || ""}` }, text);
// Three separate answers about a video: is it broken, does its format fit, will it hold viewers.
const CONDITION = { pass: ["no flaws found", "pass"], warn: ["possible flaw", "warn"], fail: ["broken", "fail"] };
const SHAPE = { pass: ["format ok", "hollow"], warn: ["small format issue", "hollow"], fail: ["wrong format", "shape"] };
const verdictChips = (item, always) => !item?.verdict ? [chip("not tested", "hollow")] : [
  // The free checks cannot see an extra arm or garbled text, so say so until something has looked.
  item.verdict === "pass" && item.unchecked?.includes("looks")
    ? chip("passes free checks", "pass") : chip(...CONDITION[item.verdict]),
  always || item.format_verdict !== "pass" ? chip(...SHAPE[item.format_verdict]) : null,
  item.hook_verdict !== "pass" ? chip("may lose viewers", "hollow") : null,
];
const option = (value, label, chosen) => h("option", { value, selected: value === chosen }, label ?? value);
const select = (values, chosen, props) =>
  h("select", props || {}, values.map((v) => Array.isArray(v) ? option(v[0], v[1], chosen) : option(v, v, chosen)));
const field = (label, control, wide) => h("label", { class: wide ? "wide" : "" }, label, control);
const checkbox = (label, checked) => {
  const box = h("input", { type: "checkbox", checked });
  return [h("label", { class: "check" }, box, label), box];
};

// --------------------------------------------------------------------------- paid steps and jobs
function confirmSpend(quote, what) {
  const dialog = document.getElementById("confirm");
  document.getElementById("confirm-what").textContent = what;
  document.getElementById("confirm-price").textContent = quote.price;
  document.getElementById("confirm-note").textContent = quote.demo
    ? "Demo mode: nothing real is bought."
    : "An estimate. The service bills your own account.";
  const warning = document.getElementById("confirm-warning");     // what is out of date, if anything is
  warning.textContent = quote.warning || "";
  warning.hidden = !quote.warning;
  document.getElementById("confirm-yes").textContent = quote.warning ? "Spend anyway" : "Spend and run";
  dialog.showModal();
  return new Promise((resolve) => {
    const done = (answer) => { dialog.close(); resolve(answer); };
    document.getElementById("confirm-yes").onclick = () => done(true);
    document.getElementById("confirm-no").onclick = () => done(false);
    dialog.oncancel = () => resolve(false);
  });
}

/** Price it, ask if it costs money, then start. Returns the job, or null if the person said no. */
async function startStep(request, what) {
  const mine = visit;
  const quote = await api("/api/quote", request);
  if (quote.missing_keys.length) {
    throw new Error(`No ${quote.missing_keys.join(" or ")} key. Add it to .env and restart studio.`);
  }
  if (quote.paid) {
    if (mine !== visit) {             // never ask about one screen's purchase while another is showing
      toast("The screen changed before the price came back, so nothing was started.", true);
      return null;
    }
    if (!(await confirmSpend(quote, what))) return null;
  }
  return api("/api/start", { ...request, quote_id: quote.quote_id });
}

/** Keep a log box up to date until the job ends; resolves with the finished job. */
async function follow(jobId, log) {
  const mine = visit;
  for (;;) {
    const job = await api(`/api/job?id=${jobId}`);
    const stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
    log.textContent = job.lines.join("\n") || "starting...";
    if (stick) log.scrollTop = log.scrollHeight;
    if (mine !== visit) return null;
    if (job.state !== "running") return job;
    await new Promise((resolve) => setTimeout(resolve, 800));
  }
}

// --------------------------------------------------------------------------- flow
const STATE_LABEL = {
  done: "done", ready: "ready", blocked: "waiting", stale: "out of date", running: "running",
  failed: "failed", optional: "optional",
};

let askedRun = "";      // the run the address named last time
let startedJob = "";    // the job this page started last, to say when it ends

const stampOf = (id) => id.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d).*$/, "$1-$2-$3 $4:$5");

async function flowView(runId, stageId) {
  const mine = visit;
  const asked = runId;
  const listing = await api("/api/runs");
  if (mine !== visit) return;
  if (!runId && listing.runs.length) runId = listing.runs[0].id;

  const side = h("div", { class: "stack" },
    h("a", { href: "#/new" }, h("button", { class: "primary" }, "+ New video")),
    h("div", { class: "list" }, listing.runs.map((run) =>
      h("a", { class: `item ${run.id === runId ? "on" : ""}`, href: `#/flow/${run.id}` },
        h("b", {}, run.title),
        h("span", { class: "muted small" },
          `${run.kind === "clip" ? "clip" : "vlog"} · ${run.running ? "running…" : run.finished ? "finished" : run.rendered ? "rendered" : "in progress"}`
          + (run.reused ? " · reused" : "") + (stampOf(run.id) === run.id ? "" : ` · ${stampOf(run.id)}`)),
        run.theme ? h("div", { class: "muted small" }, run.theme) : null))));
  const main = h("div", { class: "stack" });
  const columns = h("div", { class: "columns" }, side, main);
  if (listing.new_jobs.length) side.append(h("p", {}, h("a", { href: "#/new" }, "A new video is being made…")));

  if (!runId) {
    view.replaceChildren(columns);
    main.append(h("div", { class: "card" },
      h("h2", {}, "No videos yet"),
      h("p", {}, "Start one with “New video”, or pick a theme on the Trends tab.")));
    return;
  }
  const run = await api(`/api/run?id=${encodeURIComponent(runId)}`);
  if (mine !== visit) return;
  const stage = run.stages.find((s) => s.id === stageId)
    || run.stages.find((s) => ["running", "failed"].includes(s.state))
    || run.stages.find((s) => s.id !== "trend" && ["ready", "stale"].includes(s.state))
    || run.stages[run.stages.length - 1];

  const panel = await stagePanel(run, stage);
  if (mine !== visit) return;
  main.append(
    h("div", { class: "row" },
      h("h1", {}, run.title),
      chip(`${run.duration}s · ${run.aspect}`),
      run.cost_usd && !STATUS.demo ? chip(`$${run.cost_usd.toFixed(2)} billed for renders`) : null,
      h("span", { class: "muted small" }, run.id)),
    h("div", { class: "pipeline" }, run.stages.map((s) =>
      h("button", {
        class: `stage ${s.state} ${s.verdict || ""} ${s.id === stage.id ? "on" : ""}`,
        onclick: () => { location.hash = `#/flow/${run.id}/${s.id}`; },
      },
        h("span", { class: "state" }, STATE_LABEL[s.state]),
        h("b", {}, s.title),
        h("span", { class: "what" }, s.summary)))),
    panel);
  view.replaceChildren(columns);        // only now: an empty column in between would scroll the page to the top
  const chosen = main.querySelector(".stage.on"), strip = main.querySelector(".pipeline");
  if (chosen && strip) strip.scrollLeft = chosen.offsetLeft - strip.offsetLeft - (strip.clientWidth - chosen.clientWidth) / 2;
  // In one column the run list comes first: go to the run that was picked from it.
  if (asked && asked !== askedRun && window.matchMedia("(max-width: 900px)").matches) main.scrollIntoView();
  askedRun = asked;
}

function mediaGrid(files) {
  return h("div", { class: "media" }, files.map((file) => h("figure", {},
    file.kind === "video" ? h("video", { src: file.url, controls: true, preload: "metadata", playsinline: true })
      : file.kind === "audio" ? h("audio", { src: file.url, controls: true })
        : file.kind === "image" ? h("img", { src: file.url, alt: file.name })
          : h("a", { href: file.url, target: "_blank", rel: "noopener" }, "open"),
    h("figcaption", {}, [file.name, plainName(file.name)].filter(Boolean).join(" · ")))));
}

/** What Claude said about the keyframes, with its revised prompt ready to be used. */
function reviewCard(run, review) {
  const behind = run.stages.some((s) => (s.id === "voice" || s.id === "direct") && s.state === "stale");
  const list = (title, items) => items.length ? [h("b", {}, title), h("ul", {}, items.map((t) => h("li", {}, t)))] : null;
  return h("div", { class: "stack" },
    h("h3", {}, review.old ? "Claude's review of an earlier render" : "Claude's review of the keyframes"),
    h("div", { class: "row" }, Object.entries(review.scores).map(([name, score]) => chip(`${name.replaceAll("_", " ")} ${score}/10`))),
    review.verdict ? h("p", {}, review.verdict) : null,
    list("Problems", review.problems), list("Suggested fixes", review.fixes),
    review.revised ? [
      h("details", {}, h("summary", {}, "Revised prompt"), h("p", { class: "text" }, review.revised)),
      behind && !review.applied
        ? h("p", { class: "muted small" }, "The script or the voice changed after this prompt was made: write the prompt again instead.") : null,
      !behind && review.overtaken
        ? h("p", { class: "muted small" }, "The prompt was changed after this review.") : null,
      h("div", { class: "row" }, h("button", {
        disabled: review.applied || behind, onclick: guard(async () => {
          if (drafts.has(`${run.id}/video_prompt.txt`)) throw new Error("The prompt has changes you have not saved. Save or discard them first.");
          if (review.overtaken && !window.confirm(
            "The prompt was changed after this review. The revised prompt was made from the one before, so those changes would be lost. Use it anyway?")) return;
          await api("/api/save", { run: run.id, name: "video_prompt.txt", text: review.revised });
          toast("That is the prompt now. The one before is kept in previous/.");
          route();
        }),
      }, review.applied ? "The revised prompt is in use" : "Use the revised prompt"))] : null);
}

async function stagePanel(run, stage) {
  const panel = h("div", { class: "card stack" }, h("h2", {}, stage.title));
  const log = h("pre", { class: "log", hidden: true });

  let edits = null;                              // the file being edited on this panel, if any
  const action = (label, step, options, cls) => h("button", {
    class: cls || "primary", disabled: stage.state === "running",
    onclick: guard(async () => {
      const unsaved = Object.keys(READ_BY).find((name) => READ_BY[name].includes(step) && drafts.has(`${run.id}/${name}`));
      if (unsaved) {
        throw new Error(`The ${unsaved === "plan.json" ? "script" : "prompt"} has changes you have not saved. Save or discard them first.`);
      }
      if (step === "retouch") await edits?.flush?.();       // apply what is on screen, not what was saved before
      const job = await startStep({ step, run: run.id, options: options() }, `${run.title} · ${stage.title} · ${run.id}`);
      if (!job) return;
      startedJob = job.id;
      history.replaceState(null, "", `#/flow/${run.id}/${stage.id}`);     // stay on this stage when it ends
      await route();                             // the rebuilt panel shows it running and follows its log
    }),
  }, label);

  if (stage.id === "trend") {
    if (!run.theme) {
      panel.append(h("p", {}, "This video was made without a trend theme. ", h("a", { href: "#/trends" }, "Pick a theme"), " when you start the next one."));
    } else {
      panel.append(
        h("p", {}, run.theme.description),
        run.theme.hook ? h("p", {}, h("b", {}, "Opening: "), run.theme.hook) : null,
        h("div", { class: "row" }, (run.theme.hashtags || []).map((tag) => chip("#" + tag))),
        run.theme.ai_defects?.length ? h("p", { class: "muted" }, "Watch for: " + run.theme.ai_defects.join("; ")) : null,
        sourceLinks(run.theme.sources));
    }
  }

  if (stage.files.length) panel.append(mediaGrid(stage.files));
  if (stage.critique) panel.append(reviewCard(run, stage.critique));
  if (stage.editable) {
    edits = await editor(run, stage);
    panel.append(edits);
  }

  const buttons = h("div", { class: "row" });
  const done = stage.state === "done" || stage.state === "stale";
  if (stage.id === "voice") {
    const [label, trim] = checkbox("Let Claude shorten a script that runs long", true);
    remembered(`${run.id}/trim`, trim);
    buttons.append(action(done ? "Record again" : "Record voice", "voice", () => ({ trim: trim.checked }), "paid"), label);
  } else if (stage.id === "direct") {
    buttons.append(
      action("Claude writes the prompt", "direct", () => ({ claude: true }), "paid"),
      action("Use the built-in prompt (free)", "direct", () => ({ claude: false })));
  } else if (stage.id === "probe" || stage.id === "video") {
    const url = h("input", { type: "url", placeholder: "https://… voice.mp3 (optional)", size: 34 });
    const [label, native] = checkbox("If Muse rejects the voice, render with its own", false);
    const collecting = run.pending[stage.id];
    buttons.append(action(collecting ? "Collect the paid render" : done ? "Render again (billed again)" : stage.id === "probe" ? "Render probe" : "Render",
      stage.id, () => stage.id === "video"
        ? { audio_url: url.value, allow_native_voice: native.checked } : { audio_url: url.value }, collecting ? "primary" : "paid"));
    if (run.kind === "vlog") buttons.append(url, stage.id === "video" ? label : "");
  } else if (stage.id === "retouch") {
    buttons.append(action("Apply retouch (free)", "retouch", () => ({})),
      h("span", { class: "muted small" }, "Needs numpy and opencv-python. The settings are described in README, “Repairing a render”."));
  } else if (stage.id === "finish") {
    const captions = select([["full", "every phrase"], ["punch", "emphasis only"], ["none", "none"]], "full");
    // the repaired copy comes first only while it is up to date with the render
    const repaired = run.stages.find((s) => s.id === "retouch");
    const sources = select(!repaired?.files.length ? ["muse_raw.mp4"]
      : repaired.state === "done" ? ["muse_edit.mp4", "muse_raw.mp4"] : ["muse_raw.mp4", "muse_edit.mp4"]);
    const [sttLabel, stt] = checkbox("Listen for word timing (paid, cents)", true);
    const [receiptLabel, receipt] = checkbox("Show the input photo at the end", true);
    remembered(`${run.id}/captions`, captions);
    remembered(`${run.id}/source/${sources.options[0].value}`, sources);       // forgotten when the default changes
    remembered(`${run.id}/stt`, stt);
    remembered(`${run.id}/receipt`, receipt);
    buttons.append(action(done ? "Finish again" : "Make phone cuts", "finish",
      () => ({ captions: captions.value, source: sources.value, stt: stt.checked, receipt: receipt.checked })),
      h("label", {}, "Captions", captions), h("label", {}, "Picture", sources), sttLabel, receiptLabel);
  } else if (stage.id === "tests") {
    panel.append(h("div", { class: "list" }, (stage.videos || []).map((t) =>
      h("a", { class: "item", href: `#/report/${encodeURIComponent(t.video)}` },
        h("div", { class: "row" }, h("b", {}, t.name), verdictChips(t),
          t.problems ? chip(`${t.problems} to look at`, "warn") : null,
          t.unchecked.includes("looks") ? chip("looks: not checked", "hollow") : null)))));
    if (!stage.videos?.length) panel.append(h("p", { class: "muted" }, "Render the video first."));
  }
  if (stage.id === "video" && done) {
    if (run.kind === "vlog") buttons.append(action("Claude reviews keyframes", "critique", () => ({}), "paid"));
  }
  if (buttons.childNodes.length) panel.append(buttons);
  if (stage.state === "blocked") panel.append(h("p", { class: "muted" }, "An earlier step has to finish first."));
  if (stage.why) panel.append(h("p", { class: "warning" }, stage.why));

  panel.append(log);
  if (stage.job) {
    log.hidden = false;
    follow(stage.job, log).then((job) => {
      if (!job || (stage.state !== "running" && stage.job !== startedJob)) return;
      startedJob = "";
      toast(job.state === "failed" ? "That step failed. The log below says why." : "Done.", job.state === "failed");
      if (stage.state === "running") route();
    }).catch(() => {});
  }
  return panel;
}

async function editor(run, stage) {
  const name = stage.editable;
  const { text, saved } = await api(`/api/text?id=${encodeURIComponent(run.id)}&name=${name}`);
  if (!text) return h("p", { class: "muted" }, name === "video_prompt.txt" ? "No prompt yet." : "Nothing to edit yet.");

  const key = `${run.id}/${name}`;
  const draft = drafts.get(key);
  const base = draft ? draft.base : text;        // what the typing was done on
  const raw = h("textarea", { rows: name === "video_prompt.txt" ? 14 : 10, spellcheck: "false" });
  raw.value = draft?.raw ?? base;
  const mark = h("div", { class: "row", hidden: !draft },
    h("span", { class: "warning" }, base === text ? "Not saved yet."
      : "Not saved. The file has changed since you started: saving keeps your version, discarding shows the new one."),
    h("button", { onclick: () => { drafts.delete(key); route(); } }, "Discard"));
  const box = h("div", { class: "stack" }, mark);
  let rows = [];
  const tableChanged = () => rows.some((r) => r.words.value !== r.line.text
    || Number(r.speed.value) !== Number(r.line.speed) || Number(r.pause.value) !== Number(r.line.pause_after));
  box.addEventListener("input", () => {
    const table = tableChanged() ? rows.map((r) => [r.words.value, r.speed.value, r.pause.value]) : null;
    const typed = raw.value === base ? null : raw.value;
    if (table || typed !== null) drafts.set(key, { base, table, raw: typed });
    else drafts.delete(key);
    mark.hidden = !drafts.has(key);
  });
  const save = async (content) => {
    const result = await api("/api/save", { run: run.id, name, text: content });
    drafts.delete(key);
    toast(result.notes.length ? result.notes.join("; ") : "Saved.");
    route();
  };

  if (name === "plan.json") {
    let plan;
    try { plan = JSON.parse(base); } catch { plan = null; }
    if (plan?.lines) {
      rows = plan.lines.map((line, i) => {
        const [typed, fast, rest] = draft?.table?.[i] || [line.text, line.speed, line.pause_after];
        const words = h("textarea", { rows: 2 }); words.value = typed;
        const speed = h("input", { type: "number", step: "0.05", min: "0.75", max: "1.25", value: fast });
        const pause = h("input", { type: "number", step: "0.1", min: "0", max: "2", value: rest });
        return { line, words, speed, pause };
      });
      box.append(
        h("div", { class: "scroll" }, h("table", {},
          h("tr", {}, ["Beat", "Line", "Speed", "Pause"].map((t) => h("th", {}, t))),
          rows.map((r) => h("tr", {},
            h("td", {}, chip(r.line.beat), h("div", { class: "muted small" }, r.line.emotion)),
            h("td", {}, r.words), h("td", {}, r.speed), h("td", {}, r.pause))))),
        h("div", { class: "row" }, h("button", {
          onclick: guard(async () => {
            if (raw.value !== base && !window.confirm("The JSON box has changes too, and they would be lost. Save the table?")) return;
            const next = JSON.parse(base);
            rows.forEach((r, i) => Object.assign(next.lines[i], { text: r.words.value, speed: Number(r.speed.value), pause_after: Number(r.pause.value) }));
            await save(JSON.stringify(next));
          }),
        }, "Save script")),
        h("details", { open: draft?.raw != null }, h("summary", {}, "Edit the whole plan as JSON"), raw,
          h("button", {
            onclick: guard(async () => {
              if (tableChanged() && !window.confirm("The table has changes too, and they would be lost. Save the JSON?")) return;
              await save(raw.value);
            }),
          }, "Save JSON")));
      return box;
    }
  }
  box.append(h("h3", {}, name), raw,
    h("div", { class: "row" }, h("button", { onclick: guard(() => save(raw.value)) }, "Save " + name)));
  box.flush = async () => {
    if (!saved && raw.value === text) {
      throw new Error("These are example values. Set the frames to cut or the spots to repair, then apply.");
    }
    if (raw.value !== text) await api("/api/save", { run: run.id, name, text: raw.value });
    drafts.delete(key);
  };
  if (!saved) box.prepend(h("p", { class: "muted small" }, "An example to edit: “cut” removes frames “from” up to “to” (24 frames are one second)."));
  return box;
}

// --------------------------------------------------------------------------- new video
/** Follow the job making a new video: open it when it is ready, or say so if the person has moved on. */
async function watchNew(jobId, log) {
  log.hidden = false;
  let job = await follow(jobId, log);
  if (job) {
    if (job.result.run) location.hash = `#/flow/${job.result.run}`;
    else toast("It did not work. The log says why.", true);
    return;
  }
  for (;;) {
    job = await api(`/api/job?id=${jobId}`);
    if (job.state !== "running") break;
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  if (location.hash.startsWith("#/new")) return;             // that page is following it itself
  toast(job.result.run ? "Your new video is ready, on the Flow tab."
    : `The new video was not made: ${job.lines.at(-1) || "no reason was given"}`, !job.result.run);
}

async function newView(themeId) {
  const mine = visit;
  const [listing, trends] = await Promise.all([api("/api/runs"), api("/api/trends")]);
  if (mine !== visit) return;
  const themes = trends.themes.filter((t) => t.status !== "ignored");

  const kind = select([["plan", "Vlog: script, voice, render, captions"], ["clip", "Trend clip: one prompt, no script"]], themeId ? "clip" : "plan");
  const theme = select([["", "no theme"], ...themes.map((t) => [t.id, t.name])], themeId || "");
  const faces = select([["", "no photo picked"], ...listing.faces.map((f) => [f.ref, f.label])], "");
  let facePicked = false;              // only a photo the person chose is ever sent for a clip
  faces.addEventListener("change", () => { facePicked = true; });
  const picker = h("input", { type: "file", accept: "image/jpeg,image/png,image/webp" });
  const mode = select([["sample", "Built-in sample script (free)"], ["claude", "Claude writes it (paid, cents)"], ["file", "Paste my own plan JSON"]], "sample");
  const planText = h("textarea", { rows: 8 });
  const reveal = select(Object.keys(STATUS.reveals), STATUS.default_reveal);
  const speaker = h("input", { value: "Joe" });
  const duration = h("input", { type: "number", min: 4, max: 30, placeholder: "seconds" });
  const aspect = select(STATUS.aspects, "9:16");
  const brief = h("textarea", { rows: 3, placeholder: "Leave empty for the usual brief, or the theme's" });
  const log = h("pre", { class: "log", hidden: true });

  picker.addEventListener("change", async () => {
    const file = picker.files[0];
    if (!file) return;                           // the selection was cleared
    picker.value = "";                           // so that choosing the same file again is noticed
    try {
      const { face } = await upload("face", file);
      faces.append(option(face, face));
      faces.value = face;
      facePicked = true;
    } catch (error) { toast(error.message, true); }
  });

  const vlogOnly = [field("Script", mode), field("Reveal", reveal), field("Speaker's name", speaker), field("Brief", brief, true)];
  const planField = field("Plan JSON", planText, true);
  const hint = h("p", { class: "muted" });
  const sync = () => {
    const clip = kind.value === "clip";
    for (const node of vlogOnly) node.hidden = clip;
    if (!facePicked) faces.value = clip ? "" : listing.faces[0]?.ref || "";
    planField.hidden = clip || mode.value !== "file";
    const chosen = themes.find((t) => t.id === theme.value);
    duration.placeholder = clip ? `${chosen?.seconds || 12} (from the theme)` : "30";
    hint.textContent = chosen ? chosen.description : "";
    if (chosen && !clip && mode.value === "sample") {
      hint.textContent += " The built-in sample is always the same rooftop script, whatever the theme: let Claude write it to use the theme.";
    }
  };
  for (const node of [kind, mode, theme]) node.addEventListener("change", sync);

  const create = h("button", {
    class: "primary",
    onclick: guard(async () => {
      const options = { theme: theme.value, face: faces.value, duration: duration.value, aspect: aspect.value };
      if (kind.value === "plan") {
        Object.assign(options, { mode: mode.value, reveal: reveal.value, name: speaker.value, brief: brief.value, plan_text: planText.value });
      }
      const job = await startStep({ step: kind.value, options }, "New video");
      if (job) await watchNew(job.id, log);
    }),
  }, "Create");
  const [going] = listing.new_jobs;
  if (going) create.disabled = true;

  view.replaceChildren(h("div", { class: "card stack" },
    h("h2", {}, "New video"),
    h("div", { class: "form" },
      field("Kind", kind), field("Trend theme", theme), field("Face photo (optional for a clip)", faces),
      field("…or upload one", picker), field("Length", duration), field("Shape", aspect), vlogOnly, planField),
    hint,
    h("p", { class: "muted small" }, "Use your own face, or a synthetic one. Turn on the platform's AI label when you post."),
    h("div", { class: "row" }, create, going ? h("span", { class: "muted small" }, "A new video is being made.") : null),
    log));
  // A theme picked on Trends decides the kind; everything else is as it was left.
  if (!themeId) {
    remembered("new/kind", kind);
    remembered("new/theme", theme);
  }
  for (const [name, control] of Object.entries({ mode, planText, reveal, speaker, duration, aspect, brief })) {
    remembered(`new/${name}`, control);
  }
  sync();
  if (going) watchNew(going, log).finally(() => { create.disabled = false; }).catch(() => {});
}

// --------------------------------------------------------------------------- trends
// A spreadsheet's export may be UTF-16 or Windows-1252 rather than UTF-8.
async function textOf(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const wide = bytes[0] === 0xff && bytes[1] === 0xfe ? "utf-16le" : bytes[0] === 0xfe && bytes[1] === 0xff ? "utf-16be" : "";
  try { return new TextDecoder(wide || "utf-8", { fatal: true }).decode(bytes); }
  catch { return new TextDecoder("windows-1252").decode(bytes); }
}

function sourceLinks(sources) {
  return h("div", { class: "row small" }, (sources || []).filter((s) => /^https?:\/\//i.test(s.url)).map((s) => {
    let site = s.url;
    try { site = new URL(s.url).hostname.replace(/^www\./, ""); } catch { /* saved before links were checked */ }
    return h("a", { href: s.url, target: "_blank", rel: "noopener noreferrer" }, `${site}${s.date ? " " + s.date : ""}`);
  }));
}

async function trendsView() {
  const mine = visit;
  const data = await api("/api/trends");
  if (mine !== visit) return;

  const themeCard = (t) => h("div", { class: `card theme ${t.status === "ignored" ? "ignored" : ""}` },
    h("div", { class: "row" }, h("span", { class: "score", title: "freshness × number of sources, plus new or rising hashtags" }, t.score.toFixed(2)),
      h("b", {}, t.name), chip(t.category),
      t.seen_in_your_data.length ? chip("rising in your data", "ok") : null),
    h("div", {}, t.description),
    t.hook ? h("div", { class: "muted" }, "Opening: " + t.hook) : null,
    h("div", { class: "small muted" }, [
      t.hashtags.map((tag) => "#" + tag).join(" "),
      t.typical_seconds ? `about ${t.typical_seconds}s${t.length_is_estimate ? " (estimate)" : ""}` : "",
      `${t.age_days} day${t.age_days === 1 ? "" : "s"} old`,
    ].filter(Boolean).join(" · ")),
    sourceLinks(t.sources),
    h("div", { class: "row" },
      h("button", { class: "primary", onclick: () => { location.hash = `#/new/${t.id}`; } }, "Make this"),
      h("button", { onclick: guard(async () => { await api("/api/trends/status", { id: t.id, status: t.status === "ignored" ? "active" : "ignored" }); route(); }) },
        t.status === "ignored" ? "Show again" : "Ignore")));

  const pasted = h("textarea", { rows: 5, placeholder: "1  #example  1.2M Posts  3.4B Views\n2  #another …" });
  const region = h("input", { size: 5, placeholder: "US" });
  const windowDays = select(["7d", "30d", "120d", ""], "7d");
  const csv = h("input", { type: "file", accept: ".csv,.json,text/csv,application/json" });
  csv.addEventListener("change", async () => {
    const file = csv.files[0];
    if (!file) return;
    csv.value = "";
    try {
      const result = await api("/api/trends/import", { name: file.name, text: await textOf(file) });
      toast(`${result.added} row(s) added.`);
      route();
    } catch (error) { toast(error.message, true); }
  });

  const link = h("input", { type: "url", placeholder: "Paste a TikTok video link", size: 36 });
  const player = h("div", {});
  const preview = () => {
    const found = link.value.match(/tiktok\.com\/(?:@[\w.-]+\/video|player\/v1|embed(?:\/v2)?)\/(\d{6,25})/);
    if (!found) { toast("Paste a full video link, like tiktok.com/@name/video/123…", true); return; }
    player.replaceChildren(h("iframe", {
      class: "tiktok", src: `https://www.tiktok.com/player/v1/${found[1]}?music_info=1&description=1`,
      title: "TikTok video preview", allow: "fullscreen", sandbox: "allow-scripts allow-same-origin allow-popups",
    }));
  };

  const name = h("input", {});
  const what = h("textarea", { rows: 2 });
  const hook = h("input", {});
  const tags = h("input", {});
  const seconds = h("input", { type: "number", min: 0, max: 600 });
  const source = h("input", { type: "url" });
  const themeFields = { name, what, hook, tags, seconds, source };
  for (const [key, control] of Object.entries({ pasted, region, windowDays, ...themeFields })) remembered(`trends/${key}`, control);

  view.replaceChildren(h("div", { class: "columns half" },
    h("div", { class: "stack" },
      h("h2", {}, `Themes (${data.themes.filter((t) => t.status !== "ignored").length}), best first`),
      data.themes.map(themeCard)),
    h("div", { class: "stack" },
      h("div", { class: "card stack" },
        h("h2", {}, "Add this week's numbers"),
        h("p", { class: "muted small" }, "Copy rows from TikTok's trend page and paste them here. Do it on two different days to see what is rising."),
        pasted,
        h("div", { class: "row" }, h("label", {}, "Region", region), h("label", {}, "Window", windowDays),
          h("button", {
            class: "primary", onclick: guard(async () => {
              const result = await api("/api/trends/paste", { text: pasted.value, region: region.value, window: windowDays.value });
              choices.delete("trends/pasted");
              toast(`${result.added} hashtag(s) added.`);
              route();
            }),
          }, "Add rows")),
        h("div", { class: "row" }, h("label", {}, "Or a CSV / JSON file", csv),
          h("button", {
            onclick: guard(async () => {
              const result = await api("/api/trends/collect", {});
              toast(`${result.headlines} headline(s), ${result.hashtags} hashtag mention(s).${result.problems.length ? " " + result.problems.join("; ") : ""}`);
              route();
            }),
          }, "Read public feeds"))),
      h("div", { class: "card" },
        h("h2", {}, "Rising in your data"),
        data.momentum.length ? h("div", { class: "scroll" }, h("table", {},
          h("tr", {}, ["Name", "Change", "Posts", "Views", "Seen"].map((t) => h("th", {}, t))),
          data.momentum.map((row) => h("tr", {},
            h("td", {}, (row.kind === "hashtag" ? "#" : "") + row.name),
            h("td", {}, row.change === null ? "new" : `${row.change > 0 ? "+" : ""}${Math.round(row.change * 100)}% ${row.change_basis}${row.window ? ` (${row.window})` : ""}`),
            h("td", {}, row.posts?.toLocaleString() ?? ""), h("td", {}, row.views?.toLocaleString() ?? ""),
            h("td", { class: "muted small" }, row.last_seen)))))
          : h("p", { class: "muted" }, "Nothing yet. Paste some rows above.")),
      h("div", { class: "card stack" },
        h("h2", {}, "Headlines"),
        data.headlines.length ? data.headlines.slice(0, 12).map((item) => h("div", {},
          /^https?:\/\//i.test(item.source_url) ? h("a", { href: item.source_url, target: "_blank", rel: "noopener noreferrer" }, item.name) : item.name,
          h("span", { class: "muted small" }, `  ${item.observed_at}`)))
          : h("p", { class: "muted" }, "None yet. “Read public feeds” collects TikTok-related headlines.")),
      h("div", { class: "card stack" },
        h("h2", {}, "Watch a TikTok here"),
        h("div", { class: "row" }, link, h("button", { onclick: preview }, "Preview")),
        h("p", { class: "muted small" }, "Uses TikTok's own embed player, so pressing Preview contacts tiktok.com."),
        player),
      h("div", { class: "card stack" },
        h("h2", {}, "Add a theme you spotted"),
        h("div", { class: "form" }, field("Name", name), field("Hashtags", tags), field("Usual seconds", seconds),
          field("Link where you saw it", source), field("What happens in it", what, true), field("First second", hook, true)),
        h("div", { class: "row" }, h("button", {
          onclick: guard(async () => {
            await api("/api/trends/theme", { name: name.value, description: what.value, hook: hook.value, hashtags: tags.value, seconds: seconds.value, url: source.value });
            for (const key of Object.keys(themeFields)) choices.delete(`trends/${key}`);
            toast("Theme added.");
            route();
          }),
        }, "Add theme"))))));
}

// --------------------------------------------------------------------------- tests
async function testsView() {
  const mine = visit;
  const data = await api("/api/tests");
  if (mine !== visit) return;
  const outcomes = h("div", { class: "stack" });
  const file = h("input", { type: "file", accept: "video/mp4,video/quicktime,video/webm,.mkv" });
  file.addEventListener("change", async () => {
    const picked = file.files[0];
    if (!picked) return;
    file.value = "";
    try {
      toast("Uploading…");
      const { video } = await upload("video", picked);
      await api("/api/tests/run", { video });
      if (mine !== visit) toast(`${picked.name} has been tested. Its report is on the Tests tab.`);
      else location.hash = `#/report/${encodeURIComponent(video)}`;
    } catch (error) { toast(error.message, true); }
  });

  // A round of tests takes minutes, so say how far it has come.
  const counting = async (work) => {
    let over = false;
    const timer = setInterval(async () => {
      const { text } = await api("/api/progress").catch(() => ({ text: "" }));
      if (!over && text) outcomes.replaceChildren(h("p", {}, text));
    }, 1000);
    try { return await work(); }
    finally { over = true; clearInterval(timer); outcomes.replaceChildren(); }
  };

  view.replaceChildren(h("div", { class: "stack" },
    h("div", { class: "card stack" },
      h("div", { class: "row" }, h("h2", {}, "Test cases"), chip(`${data.cases.length} kept`)),
      h("div", { class: "row" },
        h("button", {
          class: "primary", onclick: guard(async () => {
            toast("Testing new videos…");
            const result = await counting(() => api("/api/tests/sweep", {}));
            toast(`${result.added} new case(s).`);
            route();
          }),
        }, "Test new videos"),
        h("button", {
          onclick: guard(async () => {
            const result = await counting(() => api("/api/tests/rerun", {}));
            const changed = result.outcomes.filter((o) => o.state === "changed");
            const missing = result.outcomes.filter((o) => o.state === "missing").length;
            const here = result.outcomes.length - missing;
            outcomes.replaceChildren(
              h("p", {}, `${here - changed.length} of ${here} cases agree with what was recorded.`),
              missing ? h("p", { class: "muted small" },
                `${missing} more have no video on this computer. "python vtest.py samples" fetches the sample ones.`) : "",
              ...changed.map((o) => h("div", {}, chip(o.state, "fail"), " ", o.case,
                o.mismatches.map((m) => h("div", { class: "muted small" }, `${m[0]}: should be ${m[1]}, got ${m[2]}`)))));
          }),
        }, "Re-run all cases"),
        h("label", {}, "Test any video", file)),
      outcomes,
      h("p", { class: "muted small" }, "Tell a check it was wrong on a video's report. Those reviews become the answers the checks are held to.")),
    h("div", { class: "card" },
      h("h2", {}, "How often the checks agreed with you"),
      data.score.length ? h("table", {},
        h("tr", {}, ["Check", "Agreed", "False alarms", "Missed"].map((t) => h("th", {}, t))),
        data.score.map((row) => h("tr", {}, h("td", {}, row.check), h("td", {}, `${row.agreed}/${row.reviewed}`),
          h("td", {}, row.false_alarms), h("td", {}, row.missed))))
        : h("p", { class: "muted" }, "Nothing reviewed yet.")),
    h("div", { class: "list" }, data.videos.map((v) =>
      h("a", { class: "item", href: `#/report/${encodeURIComponent(v.video)}` },
        h("div", { class: "row" }, verdictChips(v), h("span", {}, v.video),
          v.unchecked.includes("looks") ? chip("looks: not checked", "hollow") : null),
        v.problems.length ? h("div", { class: "muted small" }, v.problems.join(" · ")) : null,
        v.format_problems?.length ? h("div", { class: "muted small" }, "Format: " + v.format_problems.join(" · ")) : null))),
    data.videos.length ? null : h("p", { class: "muted" }, "No videos yet. Render one, or upload one above.")));
}

async function reportView(ref) {
  const mine = visit;
  const data = await api(`/api/report?video=${encodeURIComponent(ref)}`);
  if (mine !== visit) return;
  const player = h("video", { src: data.url, controls: true, preload: "metadata", playsinline: true });
  const log = h("pre", { class: "log", hidden: true });
  const seek = (t) => { player.currentTime = t; player.play().catch(() => {}); };
  const report = data.report;

  const run = async () => { await api("/api/tests/run", { video: ref }); route(); };
  const last = data.jobs.at(-1);                  // the latest paid review of this video in this session
  const reviewing = last?.state === "running";
  const look = async () => {
    if (await startStep({ step: "looks", video: ref }, ref)) await route();   // the rebuilt page follows it
  };

  const checkRow = (r) => {
    const review = data.case?.reviews?.[r.id];
    const unseen = r.status === "skip" && r.category === "looks";
    const none = review ? "remove my mark" : unseen ? "what did you see?" : "right?";
    const pick = select(unseen
      ? [["", none], ["pass", "looks right"], ["warn", "small flaw"], ["fail", "obvious flaw"]]
      : [["", none], ["pass", "should pass"], ["warn", "should warn"], ["fail", "should fail"]], review?.should_be || "");
    pick.addEventListener("change", async () => {
      if (!pick.value && !review) return;
      try {
        const note = pick.value ? window.prompt("Why? (optional)", review?.note || "") : "";
        if (note === null) { pick.value = review?.should_be || ""; return; }
        await api("/api/tests/review", { video: ref, check: r.id, should_be: pick.value, note });
        toast(pick.value ? "Recorded in this video's test case." : "Your mark is removed.");
        route();
      } catch (error) { toast(error.message, true); }
    });
    return h("div", { class: "check-row" },
      unseen ? chip("not checked", "hollow") : statusChip(r, r.status),
      h("div", {}, h("b", {}, r.title), review ? statusChip(r, review.should_be, "you: ") : null, h("div", { class: "muted small" }, r.detail),
        h("div", { class: "row" }, r.times.map(([a, b]) =>
          h("button", { class: `chip ${r.status}`, onclick: () => seek(a) }, `▶ ${a.toFixed(1)}–${b.toFixed(1)}s`))),
        review?.note ? h("div", { class: "small" }, "Your note: " + review.note) : null),
      r.status === "skip" && !unseen ? h("span", {}) : pick);
  };

  const order = { fail: 0, warn: 1, pass: 2, skip: 3 };
  // A format check is never "fail": the video is not broken, it is the wrong shape or level.
  const statusChip = (r, status, prefix = "") => r.category === "format" && (status === "fail" || status === "warn")
    ? chip(prefix + (status === "fail" ? "wrong" : "check"), status === "fail" ? "shape" : "hollow")
    : chip(prefix + status, status === "skip" ? "hollow" : status);
  // What a person marked counts over what a check said.
  const seen = (r) => data.case?.reviews?.[r.id]?.should_be || r.status;
  const called = Object.fromEntries((report?.flagged || []).map((f) => [f.id, f.title]));
  const own = (report?.flagged || []).filter((r) => r.id === "other").map((r) => ({ ...r, times: [] }));
  const problems = [...(report?.results || []), ...own].filter((r) => seen(r) === "fail" || seen(r) === "warn")
    .sort((a, b) => order[seen(a)] - order[seen(b)]);
  const toLook = [["Broken or flawed", ["technical", "speech", "looks"]],
    [report?.format_verdict === "fail" ? "Wrong format" : "Format", ["format"]], ["May lose viewers", ["hold"]]]
    .map(([title, keys]) => [title, problems.filter((r) => keys.includes(r.category))])
    .filter(([, rows]) => rows.length);
  const groups = report ? Object.entries(data.categories).map(([key, label]) => {
    const rows = report.results.filter((r) => r.category === key).sort((a, b) => order[a.status] - order[b.status]);
    return h("div", { class: "card" },
      h("div", { class: "row" }, h("h2", {}, label), report.unchecked?.includes(key) ? chip("not checked", "hollow") : null),
      key === "format" ? h("p", { class: "muted small" },
        "These do not mean the video is broken. It needs reshaping or a sound change before it is posted.") : null,
      rows.map(checkRow),
      key === "looks" ? h("div", { class: "row" },
        h("button", { class: "paid", disabled: reviewing, onclick: guard(look) },
          rows.some((r) => r.status !== "skip") ? "Ask Claude to look again" : "Ask Claude to look"),
        h("span", { class: "muted small" }, report.looks_summary || "Faces, teeth, hands, garbled text and morphing need a model to look.")) : null);
  }) : [h("div", { class: "card" }, h("p", {}, "This video has not been tested yet."))];

  view.replaceChildren(h("div", { class: "columns report" },
    h("div", { class: "stack" },
      h("a", { href: data.folder === "inbox" ? "#/tests" : `#/flow/${data.folder.slice(5)}/tests` }, "← back"),
      player,
      h("div", { class: "row" }, verdictChips(report, true)),
      h("div", { class: "row" }, h("button", { onclick: guard(run) }, report ? "Test again" : "Run the free tests")),
      toLook.length ? h("div", { class: "card" }, toLook.map(([title, rows]) => [h("h3", {}, title), rows.map((r) =>
        h("div", { class: "row" }, statusChip(r, seen(r)),
          r.times.length ? h("button", { class: "chip", onclick: () => seek(r.times[0][0]) }, `▶ ${r.times[0][0].toFixed(1)}s`) : null,
          h("span", {}, called[r.id] || r.title),
          data.case?.reviews?.[r.id] ? h("span", { class: "muted small" }, "your mark") : null))])) : null,
      h("div", { class: "muted small" }, ref),
      report ? h("div", { class: "muted small" }, `${report.info.width}×${report.info.height} · ${report.info.duration.toFixed(1)}s · ${report.info.fps} fps`) : null,
      log),
    h("div", { class: "stack" }, groups)));
  if (last && (reviewing || last.state === "failed")) {
    log.hidden = false;
    follow(last.id, log).then((job) => {
      if (!job || !reviewing) return;
      toast(job.state === "failed" ? "The review failed. The log says why." : "The review is done.", job.state === "failed");
      route();
    }).catch(() => {});
  }
}

// --------------------------------------------------------------------------- library
const ROLES = [["", "all videos"], ["final", "finished cuts"], ["render", "renders"], ["retouched", "repaired"],
  ["probe", "probes"], ["imported", "imported"], ["voice", "voices"], ["face", "face photos"]];
const libraryFilter = { q: "", role: "", verdict: "", format: "" };      // kept while moving to a video and back

const when = (stamp) => stamp.slice(0, 16).replace("T", " ");
const length = (a) => a.duration ? `${a.duration.toFixed(1)}s · ${a.width}×${a.height}` : a.kind;

async function libraryView() {
  const mine = visit;
  const results = h("div", { class: "stack" });
  const search = h("input", { type: "search", placeholder: "Search titles, prompts, scripts, themes, tags", size: 40, value: libraryFilter.q });
  const role = select(ROLES, libraryFilter.role);
  const verdict = select([["", "any condition"], ["pass", "no flaws found"], ["warn", "possible flaw"], ["fail", "broken"]],
    libraryFilter.verdict, { "aria-label": "Condition" });
  const format = select([["", "any format"], ...Object.entries(SHAPE).map(([key, [text]]) => [key, text])],
    libraryFilter.format, { "aria-label": "Format" });
  let asked = 0;

  const load = async () => {
    Object.assign(libraryFilter, { q: search.value, role: role.value, verdict: verdict.value, format: format.value });
    const turn = ++asked;
    const data = await api(`/api/assets?${new URLSearchParams(libraryFilter)}`);
    if (mine !== visit || turn !== asked) return;
    const narrowed = Object.values(libraryFilter).some(Boolean);
    results.replaceChildren(
      h("p", { class: "muted small" }, libraryFilter.role ? `${data.assets.length} shown of ${data.total} kept in ${data.folder}`
        : `${data.assets.length} video${data.assets.length === 1 ? "" : "s"} shown · ${data.total} files kept in ${data.folder}, counting voices and face photos`),
      data.assets.length ? h("div", { class: "assets" }, data.assets.map((a) =>
        h("a", { class: "asset", href: `#/asset/${a.sha256}` },
          a.thumb || a.kind === "image" ? h("img", { class: "shot", src: a.thumb || a.url, alt: "", loading: "lazy" })
            : h("div", { class: "shot" }, a.kind),
          h("b", { title: a.title }, a.title || a.name),
          h("div", { class: "muted small" }, [a.name, plainName(a.name)].filter(Boolean).join(" · ")),
          h("div", { class: "row" }, chip(a.role), a.kind === "video" ? verdictChips(a) : null),
          h("div", { class: "muted small" }, `${length(a)} · ${when(a.made)}`),
          a.tags ? h("div", { class: "small" }, a.tags) : null)))
        : h("p", { class: "muted" }, narrowed ? "Nothing matches." : "Nothing kept yet. New renders are added by themselves; older ones with the button above."));
  };
  let pause;
  search.addEventListener("input", () => { clearTimeout(pause); pause = setTimeout(() => load().catch((e) => toast(e.message, true)), 250); });
  for (const node of [role, verdict, format]) node.addEventListener("change", () => load().catch((e) => toast(e.message, true)));

  view.replaceChildren(h("div", { class: "stack" },
    h("div", { class: "card stack" },
      h("h2", {}, "Library"),
      h("div", { class: "row" }, search, role, verdict, format,
        h("button", {
          onclick: guard(async () => {
            toast("Looking through runs/ and inbox/…");
            const result = await api("/api/asset/index", {});
            toast(result.log.length ? `${result.added} added. ${result.log.join(" ")}` : `${result.added} added.`, result.log.length > 0);
            await load();
          }),
        }, "Add what is on this computer"))),
    results));
  await load();
}

async function assetView(id) {
  const mine = visit;
  const a = await api(`/api/asset?id=${encodeURIComponent(id)}`);
  if (mine !== visit) return;
  const show = a.kind === "video" ? h("video", { src: a.url, controls: true, preload: "metadata", playsinline: true, poster: a.thumb })
    : a.kind === "audio" ? h("audio", { src: a.url, controls: true })
    : h("img", { src: a.url, alt: a.name, class: "shot" });
  const key = `asset/${a.sha256}`;
  const draft = drafts.get(key);
  const tags = h("input", { value: draft?.tags ?? a.tags, placeholder: "hook, best, winter" });
  const note = h("textarea", { rows: 3 }); note.value = draft?.note ?? a.note;
  const mark = h("span", { class: "warning", hidden: !draft }, "Not saved yet.");
  for (const box of [tags, note]) {
    box.addEventListener("input", () => {
      if (tags.value !== a.tags || note.value !== a.note) drafts.set(key, { tags: tags.value, note: note.value });
      else drafts.delete(key);
      mark.hidden = !drafts.has(key);
    });
  }
  const again = (footage) => guard(async () => {
    const made = await api("/api/asset/reuse", { id: a.sha256, footage });
    toast("New run made.");
    // Without the footage the run opens at whatever it needs first, which may be the voice.
    location.hash = `#/flow/${made.run}${footage ? "/finish" : ""}`;
  });
  const carry = a.can_footage && !a.clip;        // a clip has no captions or repair to do over
  const notAgain = {
    voice: "The recorded voice from a run. Making a video that used it again brings it along.",
    face: "The face photo from a run. Making a video that used it again brings it along.",
    imported: "Imported, so there is no script or prompt to start from. Download it to use it elsewhere.",
  }[a.role] || a.why_not.replace(/^./, (first) => first.toUpperCase());
  const about = !a.can_again ? notAgain
    : a.clip ? "Make it again: the same prompt, and photo if it had one, ready to render (the render is paid)."
      : "Make it again: same script, prompt, face and voice, ready to render (the render is paid)."
        + (carry ? " Start from this footage: no render to pay; caption or repair it again." : "");
  const block = (title, text) => text ? h("div", { class: "card" }, h("h3", {}, title), h("p", { class: "text" }, text)) : null;

  view.replaceChildren(h("div", { class: "columns report" },
    h("div", { class: "stack" },
      h("a", { href: "#/library" }, "← library"),
      show,
      h("div", { class: "row" }, chip(a.role), a.kind === "video" ? verdictChips(a, true) : null),
      h("div", { class: "muted small" }, `${length(a)} · made ${when(a.made)}`),
      h("div", { class: "muted small" }, [a.name, a.run_id].filter(Boolean).join(" · ")),
      h("a", { href: a.url, download: [a.run_id, a.name].filter(Boolean).join("-") }, "Download")),
    h("div", { class: "stack" },
      h("div", { class: "card stack" },
        h("h2", {}, a.title || a.name),
        a.theme ? h("div", {}, h("b", {}, "Trend: "), a.theme) : null,
        a.can_again ? h("div", { class: "row" },
          h("button", { class: "primary", onclick: again(false) }, "Make it again"),
          carry ? h("button", { onclick: again(true) }, "Start from this footage") : null) : null,
        h("p", { class: "muted small" }, about)),
      h("div", { class: "card stack" },
        field("Tags", tags), field("Note", note),
        h("div", { class: "row" }, h("button", {
          onclick: guard(async () => {
            await api("/api/asset/update", { id: a.sha256, tags: tags.value, note: note.value });
            drafts.delete(key);
            toast("Saved.");
            route();
          }),
        }, "Save"), mark)),
      a.problems.length || a.format_problems.length ? h("div", { class: "card" },
        [["Broken, flawed or may lose viewers", a.problems],
          [a.format_verdict === "fail" ? "Wrong format" : "Format", a.format_problems]]
          .filter(([, list]) => list.length)
          .map(([title, list]) => [h("h3", {}, title), list.map((p) => h("div", {}, p))])) : null,
      a.used_by?.length ? h("div", { class: "card" }, h("h3", {}, "Videos made with it"), a.used_by.map((v) =>
        h("div", {}, h("a", { href: `#/asset/${v.sha256}` }, v.title || v.name),
          h("span", { class: "muted small" }, ` ${v.name} · ${when(v.made)}`)))) : null,
      block("Script", a.script),
      block("Prompt", a.prompt),
      a.uses.length ? h("div", { class: "card" }, h("h3", {}, "Used again in"), a.uses.map((u) =>
        h("div", {}, h("a", { href: `#/flow/${u.run_id}` }, u.run_id), h("span", { class: "muted small" }, ` ${when(u.at)}`)))) : null)));
}

// --------------------------------------------------------------------------- routing
function header() {
  const box = document.getElementById("status");
  box.replaceChildren(
    chip("OpenRouter key", STATUS.keys.openrouter ? "ok" : "hollow"),
    chip("Cartesia key", STATUS.keys.cartesia ? "ok" : "hollow"));
  // Missing tools go in the banner, which can wrap; in the header they pushed it to a third row on phones.
  const missing = Object.entries(STATUS.tools).filter(([, found]) => !found).map(([name]) => name);
  const notes = [
    STATUS.problem || (STATUS.demo ? "DEMO: a stand-in replaces the video and voice services. Nothing is real or billed." : ""),
    missing.length ? `Not found on this computer: ${missing.join(", ")}. Steps that need ${missing.length > 1 ? "them" : "it"} will fail.` : "",
  ].filter(Boolean);
  const banner = document.getElementById("banner");
  banner.hidden = !notes.length;
  banner.textContent = notes.join(" ");
}

async function route() {
  visit += 1;
  const [, tab = "flow", first = "", second = ""] = location.hash.split("/");
  const current = tab === "report" ? "tests" : tab === "new" ? "flow" : tab === "asset" ? "library" : tab;
  for (const link of document.querySelectorAll("nav a")) link.classList.toggle("on", link.dataset.tab === current);
  try {
    if (tab === "trends") await trendsView();
    else if (tab === "tests") await testsView();
    else if (tab === "library") await libraryView();
    else if (tab === "asset") await assetView(first);
    else if (tab === "report") await reportView(decodeURIComponent(first));
    else if (tab === "new") await newView(first);
    else await flowView(first, second);
  } catch (error) {
    view.replaceChildren(h("div", { class: "card" }, h("h2", {}, "Something went wrong"), h("p", {}, error.message)));
  }
}

(async () => {
  STATUS = await api("/api/status");
  header();
  // Going back must not leave a price on screen for a step that is no longer shown.
  window.addEventListener("hashchange", () => {
    if (document.getElementById("confirm").open) document.getElementById("confirm-no").click();
  });
  window.addEventListener("hashchange", route);
  route();
})();
