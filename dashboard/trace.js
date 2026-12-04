/* Draw recorded samples at their timestamps, including irregular intervals. */
const trace = (() => {
  const host = document.getElementById("plot"), canvas = document.getElementById("trace");
  const select = document.getElementById("signal"), ctx = canvas.getContext("2d");
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let series = {}, origin = 0, id, pointer = null, manual = false, frame, previous = "";
  const specs = {
    rss_mib:["Runner memory","MiB"], cpu:["Runner CPU","%"],
    interval_ms:["Token interval","ms"], gpu:["GPU 0 utilization","%"], gpu_mib:["GPU 0 memory","MiB"]
  };
  const num = x => x.toLocaleString(undefined,{maximumFractionDigits:x < 10 ? 2 : 1});
  function paint(reveal=1) {
    const rows = series[select.value] || [], key = select.value;
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
      canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,w,h);
    const tip = document.getElementById("tooltip");
    tip.hidden = true; document.getElementById("plotEmpty").hidden = rows.length > 0;
    document.getElementById("axisEnd").textContent = rows.length ? num(rows.at(-1).time-origin) + " s" : "—";
    document.getElementById("reading").textContent = "—";
    if (!rows.length) return;
    const first = Math.max(0,rows[0].time-origin), last = rows.at(-1).time-origin;
    document.getElementById("axisStart").textContent = num(first) + " s";
    const scale = Math.max(...rows.map(r=>r[key]),1)*1.14;
    const x = r => 3+(w-8)*(r.time-origin-first)/Math.max(.001,last-first);
    const y = r => h-3-(h-8)*r[key]/scale;
    const index = pointer === null ? rows.length-1 : Math.min(pointer,rows.length-1);
    const row = rows[index], value = num(row[key]) + " " + specs[key][1];
    document.getElementById("reading").textContent = value;
    ctx.save();
    const prevX = x(rows[Math.max(0,rows.length-2)]);
    ctx.beginPath();ctx.rect(0,0,prevX+(w-prevX)*reveal,h);ctx.clip();
    ctx.beginPath(); rows.forEach((r,i)=> i ? ctx.lineTo(x(r),y(r)) : ctx.moveTo(x(r),y(r)));
    ctx.strokeStyle="#ff9869";ctx.lineWidth=2;ctx.stroke();
    ctx.lineTo(x(rows.at(-1)),h);ctx.lineTo(x(rows[0]),h);ctx.closePath();
    const tint=ctx.createLinearGradient(0,0,0,h);tint.addColorStop(0,"#ff986937");tint.addColorStop(1,"#ff986905");ctx.fillStyle=tint;ctx.fill();
    ctx.restore();
    ctx.fillStyle="#c1c7b9";ctx.font="11px ui-monospace, monospace";
    ctx.fillText(num(scale)+" "+specs[key][1],5,13);
    ctx.fillText("0",5,h-5);
    if (pointer !== null) {
      ctx.beginPath();ctx.moveTo(x(row),0);ctx.lineTo(x(row),h);ctx.strokeStyle="#ded4af";ctx.setLineDash([3,4]);ctx.stroke();ctx.setLineDash([]);
      tip.textContent = (row.index ? "Token "+row.index+" · " : "") + num(row.time-origin)+" s · "+value;
      tip.hidden=false;tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(row)-tip.offsetWidth/2))+"px";
    }
    ctx.beginPath();ctx.arc(x(row),y(row),3,0,Math.PI*2);ctx.fillStyle="#ffd1ab";ctx.fill();
  }
  function update(run,data) {
    const changed = id !== run.id;
    if (changed) {id=run.id;pointer=null;manual=false;previous="";}
    origin = Date.parse(run.started)/1000;
    series = {};
    for (const key of Object.keys(specs)) {
      const rows = (key==="interval_ms" ? data.events : data.samples).filter(r=>Number.isFinite(r[key]));
      if (rows.length) series[key]=rows;
    }
    const keys=Object.keys(series);
    const fallback=keys.length ? keys : ["rss_mib"];
    const choice = manual && keys.includes(select.value) ? select.value :
      (series.interval_ms ? "interval_ms" : fallback[0]);
    if ([...select.options].map(o=>o.value).join()!==fallback.join())
      select.replaceChildren(...fallback.map(k=>new Option(specs[k][0],k)));
    select.value=choice;select.disabled=fallback.length===1;
    document.getElementById("plotEmpty").textContent = run.status==="Running" ? "Waiting for the first sample" : "No trace recorded for this run";
    const signature = run.id+choice+(series[choice]?.at(-1)?.time||"");
    if (signature!==previous) {
      const animate = previous && !changed && run.status==="Running" && !reduceMotion.matches && pointer===null;
      previous=signature;cancelAnimationFrame(frame);
      if (animate) {
        const start=performance.now();
        const draw=t=>{const f=Math.min(1,(t-start)/190);paint(f);if(f<1)frame=requestAnimationFrame(draw);};frame=requestAnimationFrame(draw);
      } else paint();
    }
  }
  select.onchange=()=>{manual=true;pointer=null;paint();};
  host.onpointermove=e=>{
    const rows=series[select.value];if(!rows?.length)return;
    const rect=host.getBoundingClientRect(), ratio=Math.max(0,Math.min(1,(e.clientX-rect.left)/rect.width));
    const at=rows[0].time+(rows.at(-1).time-rows[0].time)*ratio;
    pointer=rows.reduce((best,r,i)=>Math.abs(r.time-at)<Math.abs(rows[best].time-at)?i:best,0);
    paint();
  };
  host.onpointerleave=host.onblur=()=>{pointer=null;paint();};
  host.onkeydown=e=>{
    const n=series[select.value]?.length;
    if(!n || !["ArrowLeft","ArrowRight","Escape"].includes(e.key))return;
    e.preventDefault();pointer=e.key==="Escape" ? null : Math.min(n-1,Math.max(0,(pointer??n-1)+(e.key==="ArrowLeft"?-1:1)));paint();
  };
  new ResizeObserver(()=>paint()).observe(host);
  function inspectTime(time) {
    // Phase timestamps span initialization too, before any token can be timed.
    const key = series.rss_mib ? "rss_mib" : select.value;
    const rows = series[key];
    if (!rows?.length) return;
    select.value=key;manual=true;
    pointer=rows.reduce((best,r,i)=>Math.abs(r.time-time)<Math.abs(rows[best].time-time)?i:best,0);
    paint();
  }
  return {update,inspectTime};
})();
