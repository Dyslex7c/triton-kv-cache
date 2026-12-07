"use strict";
const el = id => document.getElementById(id);
const labels = { device: "Device", format: "KV cache format", native: "Native KV cache",
  tokens: "Max new tokens", batch: "Batch size", context: "Context length", block: "Token block size",
  check: "Kernel check", prompt: "Prompt" };
const display = {eos: "Until response ends", cpu: "CPU interpreter", cuda: "NVIDIA CUDA", mps: "Apple Metal", int8: "Group-wise INT8",
  fp8: "Software FP8", fp16: "FP16", auto: "FP16 (auto)", growing_cache: "Growing cache"};
let lastSummaryKey = "";
let state, view = "bench", selected, lastLog = null, sending = false, initialized = false;
function node(tag, text, cls) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}
async function api(path, body) {
  const options = body ? {method:"POST", headers:{"Content-Type":"application/json","X-KVQT":state.token},
                          body:JSON.stringify(body)} : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Request failed");
  return data;
}
function nav(next) {
  view = next;
  document.body.dataset.view = next;
  for (const key of ["bench", "history", "ref"]) el(key).hidden = key !== next;
  el("workspace").hidden = next === "ref";
  el("config").hidden = next !== "bench";
  el("workspace").classList.toggle("review", next === "history");
  document.querySelectorAll("nav button").forEach(b => {
    if (b.dataset.view === next) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
}
document.querySelectorAll("[data-view]").forEach(b => b.onclick = e => { e.preventDefault(); nav(b.dataset.view); });
function configure() {
  const [, desc, fields] = state.tasks[el("task").value];
  el("desc").textContent = desc;
  el("fields").replaceChildren();
  el("error").textContent = "";
  const ordered = el("task").value === "generate" ? ["device","tokens","format","prompt"] : fields;
  for (const field of ordered) {
    if (field === "format" || field === "native") {
      const fieldset = node("fieldset", undefined, "wide");
      fieldset.append(node("legend", labels[field]));
      const group = node("div", undefined, "segments");
      for (const value of state.options[field]) {
        const label = node("label"), radio = node("input");
        radio.type = "radio"; radio.name = field; radio.value = value;
        radio.checked = value === state.defaults[field];
        label.append(radio, node("span", field === "native" && value === "auto" ? "FP16" : value.toUpperCase()));
        group.append(label);
      }
      fieldset.append(group); el("fields").append(fieldset); continue;
    }
    const label = node("label", labels[field]);
    const input = node(field === "prompt" ? "textarea" : "select");
    if (field === "prompt") { label.className = "wide"; input.maxLength = 4000; input.required = true; }
    else for (const v of state.options[field]) {
      if (v === "eos" && el("task").value !== "generate") continue;
      input.append(new Option(field === "native" && v === "fp8" ? "vLLM native FP8" : display[v] || v, v));
    }
    input.name = field; input.value = field === "tokens" && el("task").value === "generate" ? "eos" : state.defaults[field];
    label.append(input); el("fields").append(label);
  }
}
function controls() {
  const busy = state?.runs.some(r => ["Running","Stopping"].includes(r.status));
  el("run").disabled = !initialized || busy || sending;
  el("activity").textContent = busy ? "Host is running an experiment" : "";
}
function history() {
  const list = el("historyList");
  const signature = selected + "|" + state.runs.map(r=>r.id+r.status).join("|");
  if (list.dataset.signature === signature) return;
  list.dataset.signature = signature;
  el("runCount").textContent = state.runs.length + " saved run" + (state.runs.length === 1 ? "" : "s");
  list.replaceChildren();
  if (!state.runs.length) list.append(node("p", "Your completed and in-progress runs will appear here."));
  for (const r of state.runs) {
    const b = node("button", undefined, "runrow");
    b.append(node("b", state.tasks[r.task]?.[0] || r.task), node("span", r.status),
             node("span", new Date(r.started).toLocaleString()));
    b.setAttribute("aria-pressed",String(selected===r.id));
    b.onclick = () => { selected = r.id; lastLog = null; refresh(); el("output").scrollIntoView({block:"nearest"}); };
    list.append(b);
  }
}
function metric(label, value) {
  const card = node("div");
  card.append(node("span", label), node("strong", value));
  el("metrics").append(card);
}
async function summary(run, data) {
  const key = run.id + run.status;
  if (key === lastSummaryKey) return;
  el("metrics").replaceChildren();
  if (run.status === "Completed") {
    const base = "/runs/" + run.id + "/";
    if (run.task === "generate") {
      const rate = [...data.log.matchAll(/^([0-9.]+) decode tokens\/s\s+\|\s+(\d+) token intervals in ([0-9.]+) s/gm)].pop();
      if (rate) {
        metric("Decode rate", rate[1] + " tok/s");
        metric("Timed intervals", rate[2]);
        metric("Decode time", rate[3] + " s");
      }
    } else if (["quality", "growing", "attention", "offline"].includes(run.task)) {
      const file = run.task === "offline" ? "offline/summary.json" : "result.json";
      if (data.files.includes(file)) {
        const report = await api(base + file);
        if (run.id !== selected) return;
        if (run.task === "quality") {
          for (const [mode, stats] of Object.entries(report.results))
            metric(mode.toUpperCase() + " perplexity", stats.perplexity.toFixed(5));
        } else if (run.task === "offline") {
          metric("Generated tokens", report.throughput.output_tokens_per_s.mean.toFixed(2) + " tok/s");
          for (const [batch, stats] of Object.entries(report.batch_latency_s))
            metric("Batch " + batch + " latency", stats.mean.toFixed(3) + " s");
        } else {
          for (const row of report.shapes[0].variants) {
            if (run.task === "growing") metric(row.mode.toUpperCase() + " append + decode", row.wall_ms_per_step.median.toFixed(3) + " ms");
            else metric(row.cache_format.toUpperCase() + " queued attention", row.queued_wall_us_per_launch.median.toFixed(1) + " µs");
          }
        }
      }
    }
  }
  lastSummaryKey = key;
}
function inspect(id) {
  for (const tab of document.querySelectorAll("[data-panel]")) {
    const on = tab.dataset.panel === id;
    tab.setAttribute("aria-pressed", String(on));
    el(tab.dataset.panel).hidden = !on;
    if (on) {
      el(id).classList.remove("swap"); void el(id).offsetWidth; el(id).classList.add("swap");
    }
  }
}
document.querySelectorAll("[data-panel]").forEach(b=>b.onclick=()=>inspect(b.dataset.panel));
let feedRun, feedSignature;
function activity(run, data) {
  const live = ["Running","Stopping"].includes(run.status);
  const phases = data.events.filter(e=>e.kind==="phase");
  const current = phases.at(-1);
  const repeats = run.task === "repeat";
  const starts = [];
  if (repeats) data.events.forEach((e,i)=>{
    if (e.kind==="phase" && e.label==="Prefilling layer caches") starts.push(i);
  });
  const choice = el("passChoice");
  el("passControl").hidden = !repeats;
  if (choice.dataset.run !== run.id) {
    choice.replaceChildren(); choice.dataset.run = run.id;
  }
  for (let n=choice.options.length; n<starts.length; n++) {
    choice.add(new Option("Pass "+(n+1)+" · "+data.events[starts[n]].mode.toUpperCase(), String(n)));
  }
  const n = choice.selectedIndex;
  const pass = repeats && n>=0 ? data.events.slice(starts[n],starts[n+1]) : data.events;
  const tokens = pass.filter(e=>e.kind==="token");
  const intervals = tokens.map(e=>e.interval_ms).filter(Number.isFinite);
  const elapsedMs = intervals.reduce((sum, ms)=>sum+ms, 0);
  el("responseStage").hidden = run.task !== "generate" && !repeats;
  el("rateLabel").textContent = live ? "Live decode rate" : "Decode rate";
  el("liveRate").textContent = elapsedMs > 0
    ? (1000 * intervals.length / elapsedMs).toFixed(2)
    : "—";
  const details = e=>Object.entries(e).filter(([k])=>!["time","kind","label"].includes(k))
    .map(([k,v])=>k.replaceAll("_"," ")+" "+v).join(" · ");
  const began = Date.parse(run.started)/1000;
  const end = run.finished ? Date.parse(run.finished)/1000 : (live ? Date.now()/1000 : null);
  el("elapsed").textContent = end===null ? "—" : Math.max(0,end-began).toFixed(live?0:1)+" s";
  el("pid").textContent = run.pid || "—";
  el("runName").textContent = state.tasks[run.task]?.[0] || run.task;
  el("output").classList.toggle("live",live);
  el("phase").textContent = live ? (run.status==="Stopping" ? "Stopping process" :
    current ? current.label + (details(current) ? " · "+details(current) : "") :
    (data.child_name ? "Writing "+data.child_name : "Running "+(run.command?.find(s=>s.endsWith(".py")||s.endsWith(".sh")) || run.task))) :
    run.status + (run.exit_code != null ? " · exit "+run.exit_code : "");
  const stopped = pass.findLast(e=>["Response complete","Token limit reached","Context limit reached"].includes(e.label));
  el("stageStatus").textContent = stopped?.label || (repeats && tokens.length===32 ? "32-token benchmark sample" : run.status);
  el("stagePrompt").textContent = run.settings.prompt || "";
  el("stageMeta").textContent = ["Qwen2.5-1.5B-Instruct", repeats ? pass.find(e=>e.mode)?.mode : run.settings.format, run.settings.device].filter(Boolean).join(" / ");
  if (!tokens.length) {
    el("generated").textContent = live ? (current?.label || "Starting generation…") : "See raw output for this run.";
    el("tokenInfo").textContent = "";
  }
  const showGroup = !!tokens.length && run.task==="generate" && run.settings.format==="int8";
  el("groupView").hidden = !showGroup;
  if (showGroup) {
    const position=tokens.at(-1).visible;
    const used=(position-1)%32+1;
    el("groupLabel").textContent="Group "+Math.ceil(position/32)+" · "+used+" / 32 positions";
    const cells=el("cells");
    if (!cells.children.length) for (let i=0;i<32;i++) cells.append(node("i"));
    Array.from(cells.children).forEach((cell,i)=>cell.classList.toggle("filled",i<used));
    cells.setAttribute("aria-valuenow",String(used));
  }
  el("cmdBox").hidden = !run.command;
  if (run.command) el("cmd").textContent = run.command.map(arg=>/^[a-zA-Z0-9_./:=+-]+$/.test(arg)?arg:JSON.stringify(arg)).join(" ");
  el("workspace").classList.toggle("executing", live);
  if (tokens.length) {
    const last=tokens.at(-1);
    const text = pass.filter(e=>e.kind==="text").map(e=>e.text).join("") || (n===starts.length-1 && data.savedText) || (live ? "Waiting for decoded text…" : "Text was not recorded for this trial.");
    const reader = el("reader");
    if (text !== el("generated").textContent) {
      const follow = reader.scrollHeight-reader.clientHeight-reader.scrollTop < 40;
      el("generated").textContent = text;
      if (live && follow) reader.scrollTop = reader.scrollHeight;
    }
    el("tokenInfo").textContent="Token "+last.index+" · ID "+last.token_id+" · "+last.visible+" cached positions per layer · "+last.layers+" layer updates";
  }
  const events=[{time:began,label:"Run started",kind:"phase"},...phases];
  if (!live && run.finished) events.push({time:end,label:run.status,kind:"phase"});
  const signature=events.length+"|"+run.status+"|"+(current?.time||"");
  if (feedRun!==run.id || feedSignature!==signature) {
    const fresh=feedRun===run.id;
    feedRun=run.id;feedSignature=signature;
    el("emptyFeed").hidden=true;
    el("timeline").replaceChildren(...events.reverse().map((e,i)=>{
      const li=node("li",undefined,fresh&&i===0?"new-event":undefined);
      const timeText = "+"+Math.max(0,e.time-began).toFixed(2)+"s";
      let stamp = node("time",timeText);
      if (data.samples.length) {
        stamp = node("button",timeText,"stamp");
        stamp.title = "Inspect nearest process sample";
        stamp.setAttribute("aria-label", "Inspect process sample near "+e.label+" at "+timeText);
        stamp.onclick=()=>trace.inspectTime(e.time);
      }
      li.append(stamp,node("span",e.label),node("em",details(e)));return li;
    }));
  }
  trace.update(run,data);
}
async function output() {
  const r = state.runs.find(row => row.id === selected);
  if (!r) return;
  const data = await api("/runs/" + r.id);
  if (r.id !== selected) return;
  data.events ??= []; data.samples ??= [];
  if (r.task === "repeat" && data.files.includes("decoded-response.txt")) {
    data.savedText = await (await fetch("/runs/"+r.id+"/decoded-response.txt")).text();
    if (r.id !== selected) return;
  }
  activity(r,data);
  await summary(r, data);
  if (r.id !== selected) return;
  el("status").textContent = r.status;
  el("settings").textContent = [state.tasks[r.task][0], ...Object.entries(r.settings)
    .filter(([k]) => k !== "prompt").map(([k,v]) => labels[k] + " · " + v)].join("   /   ");
  const log = data.log + (data.child_name ? "\n"+data.child_name+"\n"+data.child_log : "");
  if (log !== lastLog) {
    el("log").textContent = log || "Starting process…";
    if (el("follow").checked) el("log").scrollTop = el("log").scrollHeight;
    lastLog = log;
  }
  el("stop").hidden = !["Running","Stopping"].includes(r.status);
  el("stop").disabled = r.status === "Stopping";
  const links = r.id+"|"+data.files.join("|");
  if (el("downloads").dataset.signature===links) return;
  el("downloads").dataset.signature=links;
  el("downloads").replaceChildren();
  for (const file of data.files) {
    const a = node("a", file);
    a.href = "/runs/" + r.id + "/" + file.split("/").map(encodeURIComponent).join("/");
    a.download = file.split("/").pop(); el("downloads").append(a);
  }
}
let refreshing = false;
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    state = await api("/api/state");
    el("host").textContent = state.platform + " / " + state.host;
    el("connection").className = "online";
    if (!initialized) {
      Object.entries(state.tasks).forEach(([key,[title]]) => el("task").append(new Option(title,key)));
      el("task").value = "generate";
      configure(); initialized = true;
    }
    if (!selected) selected = state.runs[0]?.id;
    history(); controls(); await output();
  } catch (e) {
    el("host").textContent = "Host disconnected"; el("connection").className = ""; el("run").disabled = true;
  } finally { refreshing = false; }
}
el("passChoice").onchange = refresh;
el("task").onchange = configure;
el("form").onsubmit = async e => {
  e.preventDefault();
  if (sending) return;
  sending = true; controls(); el("error").textContent = "";
  try {
    const r = await api("/api/run", {task:el("task").value,settings:Object.fromEntries(new FormData(e.target))});
    selected = r.id; lastLog = null;
    el("status").textContent = r.status; el("log").textContent = "Starting process…";
    await refresh();
    inspect("activityPanel");
    el(["generate","repeat"].includes(r.task) ? "responseStage" : "output").scrollIntoView({block:"start",behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth"});
  } catch (err) { el("error").textContent = err.message; }
  finally { sending = false; controls(); }
};
el("stop").onclick = async () => {
  try { await api("/api/stop",{id:selected}); await refresh(); }
  catch (err) { el("log").textContent = err.message; }
};
async function poll() {
  await refresh();
  const busy = state?.runs.some(r=>["Running","Stopping"].includes(r.status));
  setTimeout(poll, busy && !document.hidden ? 450 : 1800);
}
poll();
