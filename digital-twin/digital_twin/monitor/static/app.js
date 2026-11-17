// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const $ = id => document.getElementById(id);
let state, selected, detail, inspection, alignment, frameTimes = [], viewTimer, viewBusy = false, viewPending = false;
let orbit = {azimuth:125,elevation:-28,distance:1.2,x:0,y:0,z:.1};
const file = path => "/files/" + path.split("/").map(encodeURIComponent).join("/");
const prefix = () => "round_" + String(selected).padStart(3,"0") + "/";
const fmt = value => value == null ? "unavailable" : value.toLocaleString();
function usageText(u) {
  if (!u) return "Usage unavailable";
  const tokens = u.total_tokens == null ? fmt(u.known_total_tokens) + " reported tokens (partial)" : fmt(u.total_tokens) + " tokens";
  const cost = u.estimated_cost_usd == null
    ? (u.known_estimated_cost_usd > 0 ? "$"+u.known_estimated_cost_usd.toFixed(4)+" estimated subtotal; total unavailable" : "cost unavailable")
    : "$" + u.estimated_cost_usd.toFixed(4) + " estimated";
  return tokens + " · " + cost;
}
async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(()=>({detail:response.statusText}));
    throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  }
  return response.json();
}
function text(id, value) { $(id).textContent = value ?? ""; }
function resetView() {
  const r=inspection?.render;
  if(r) orbit={azimuth:r.azimuth,elevation:r.elevation,distance:r.distance,x:r.lookat[0],y:r.lookat[1],z:r.lookat[2]};
  requestView();
}
function requestView() {
  clearTimeout(viewTimer);
  viewTimer=setTimeout(updateView,100);
}
async function updateView() {
  if(!selected || !detail?.replay_result) return;
  if(viewBusy) { viewPending=true; return; }
  viewBusy=true; text("view-status","Rendering…");
  const round=selected;
  try {
    const query=new URLSearchParams({...orbit,frame:$("frame").value});
    const response=await fetch("/api/rounds/"+round+"/view?"+query);
    if(!response.ok) throw new Error("Scene view unavailable");
    const url=URL.createObjectURL(await response.blob());
    if(round===selected) {
      const previous=$("scene").src;
      $("scene").src=url;
      if(previous.startsWith("blob:")) URL.revokeObjectURL(previous);
      text("view-status","Drag to orbit");
    } else URL.revokeObjectURL(url);
  } catch(error) { text("view-status",error.message); }
  finally {viewBusy=false;if(viewPending){viewPending=false;requestView();}}
}
function buildRounds() {
  $("rounds").replaceChildren();
  const oldBase=$("base").value;
  $("base").replaceChildren(new Option("Latest completed round",""));
  for(const round of state.rounds) {
    const button=document.createElement("button");
    button.textContent="Round "+round.number+" · "+round.status+(round.outcome==="no_scene_changes"?" · no scene changes":"")+(round.initial_round ? " · automatic "+round.initial_round+"/"+state.initial_rounds : "");
    button.classList.toggle("selected",round.number===selected);
    button.onclick=()=>loadRound(round.number);
    $("rounds").append(button);
    if(round.status==="completed") $("base").append(new Option("Round "+round.number,round.number));
  }
  $("base").value=oldBase;
}
async function loadRound(number) {
  selected=number;
  const d=await api("/api/rounds/"+number);
  if(selected!==number) return;
  detail=d;
  $("empty").hidden=true;$("content").hidden=false;
  text("round-title","Round "+number);text("round-usage",usageText(d.usage?.totals));
  $("download").href="/api/rounds/"+number+"/download";
  text("summary",d.summary);
  if(!d.replay_result) {$('scene').src=file('inputs/initial_scene.png');text('view-status','Initial scene · replay in progress');}
  const evaluation=d.evaluation;
  text("milestone",evaluation?.real_world_milestone?.replaceAll("_"," ") || "Evaluation pending");
  text("evaluation-summary",evaluation?.agent_assessment?.summary || evaluation?.reason || d.error?.error || "");
  $("metrics").replaceChildren();
  if(evaluation?.comparisons?.length) {
    const table=document.createElement("table");
    for(const [index,row] of [["Object","Time","Position error","Angle error","Within tolerance"],
      ...evaluation.comparisons.map(c=>[c.body,c.time_s.toFixed(3)+" s",
        c.position_error_m == null?"—":(c.position_error_m*1000).toFixed(2)+" mm",
        c.angle_error_rad == null?"—":(c.angle_error_rad*180/Math.PI).toFixed(2)+"°",
        c.within_declared_tolerances==null?"unavailable":String(c.within_declared_tolerances)])].entries()) {
      const tr=document.createElement("tr");
      for(const value of row){const td=document.createElement(index?"td":"th");td.textContent=value;tr.append(td);}
      table.append(tr);
    }
    $("metrics").append(table);
  }
  const physics=evaluation?.physics, grip=evaluation?.hardware?.mapping?.right;
  const physicsLines=[];
  if(physics?.gravity_m_per_s2) physicsLines.push("Gravity: ["+physics.gravity_m_per_s2.join(", ")+"] m/s²");
  if(physics?.integrator) physicsLines.push("Integrator: "+physics.integrator.replace("mjINT_", ""));
  if(physics?.contact_cone) physicsLines.push("Contact: "+physics.contact_cone.replace("mjCONE_", "").toLowerCase()+" friction cone");
  if(physics?.max_contact_penetration_m!=null) physicsLines.push("Peak penetration: "+(1000*physics.max_contact_penetration_m).toFixed(3)+" mm");
  if(grip) {
    physicsLines.push("Right gripper: "+grip.physical_position_stiffness_N_per_m+" N/m stiffness, "+grip.physical_damping_N_s_per_m+" N·s/m damping");
    if(grip.generalized_force_limit_N!=null) physicsLines.push("Actuated jaw force cap: "+grip.generalized_force_limit_N+" N (shared between coupled fingers)");
    if(grip.collision_mode) physicsLines.push("Finger collision geometry: "+grip.collision_mode.replaceAll("_"," "));
  }
  text("physics-summary",physicsLines.length?physicsLines.join(" · "):"Physics diagnostics are unavailable for this saved round.");
  $("physics-metrics").replaceChildren();
  const grasp=evaluation?.grasp_diagnostics;
  if(grasp?.available) {
    const table=document.createElement("table");
    const rows=[["Object","Peak lift","Peak summed contact force","First finger contact"]];
    for(const [name,v] of Object.entries(grasp.objects)) rows.push([name,(v.peak_lift_m*1000).toFixed(1)+" mm",v.peak_normal_force_sum_N.toFixed(2)+" N",v.first_contact_s==null?"none":v.first_contact_s.toFixed(3)+" s"]);
    rows.forEach((row,index)=>{const tr=document.createElement("tr");row.forEach(value=>{const cell=document.createElement(index?"td":"th");cell.textContent=value;tr.append(cell);});table.append(tr);});
    $("physics-metrics").append(table);
    const note=document.createElement("p");note.className="hint";note.textContent="Forces and lift are simulation measurements. See grasp_trace.json for recorded versus simulated opening and contact histories; these do not certify real-world matching.";$("physics-metrics").append(note);
  }
  const row=evaluation?.row_diagnostics;
  $("row-panel").hidden=!row?.available;
  text("row-metrics",row?.available ? "Final cross-row spread: "+(row.final_row.cross_row_spread_m*1000).toFixed(2)+" mm · Line-fit RMS: "+(row.final_row.best_fit_line_rms_m*1000).toFixed(2)+" mm · Finger contacts with existing tiles: "+row.finger_contacts_with_existing_tiles.length+" pairs. Simulation diagnostics; real pose error remains unmeasured." : "Row diagnostics unavailable for this saved revision.");
  const resolution=d.feedback_resolution;
  text("revision-outcome",evaluation?.review ? "Local replay completed · awaiting your review" : resolution ? (resolution.scene_changed?"Scene changes applied":"No scene changes applied")+(resolution.all_addressed?" · feedback assessed as addressed":" · feedback remains unresolved or partial") : "Per-item feedback reporting unavailable for this older revision.");
  $("feedback-results").replaceChildren();
  for(const item of resolution?.items || []) {
    const p=document.createElement("p");const strong=document.createElement("strong");
    strong.textContent=item.status+": "+item.request;p.append(strong,document.createTextNode(" — "+item.evidence+(item.remaining?" Remaining: "+item.remaining:"")));$("feedback-results").append(p);
  }
  $("trial-results").replaceChildren();
  if(d.experiments) {
    const p=document.createElement("p");p.textContent="Selected: "+(d.experiments.selected || "pending")+(d.experiments.reason?" · "+d.experiments.reason:"");$("trial-results").append(p);
    for(const trial of d.experiments.trials || []) {
      const line=document.createElement("p");const a=document.createElement("a");
      a.href=file(prefix()+"trials/"+trial.id+"/"+(trial.status==="completed"?"replay.mp4":"error.json"));a.target="_blank";a.textContent=trial.id+" · "+trial.status;
      line.append(a);if(trial.row_diagnostics?.available)line.append(document.createTextNode(" · Cross-row spread "+(trial.row_diagnostics.final_row.cross_row_spread_m*1000).toFixed(2)+" mm"));$("trial-results").append(line);
    }
  }
  $("additional-views").replaceChildren();
  for(const [name,report] of Object.entries(d.additional_views || {})) {
    const group=document.createElement("div"),title=document.createElement("h4");title.textContent=name+" camera";group.append(title);
    const view=inspection?.views?.[name];
    if(view?.playback){const a=document.createElement("a");a.href=file(view.playback);a.target="_blank";a.textContent="Play "+name+" reference video";group.append(a);}
    const pairs=document.createElement("div");pairs.className="comparisons";
    for(const pair of report.pairs || [])if(pair.available){const a=document.createElement("a");a.href=file(prefix()+pair.comparison);a.target="_blank";const img=document.createElement("img");img.src=a.href;img.alt=name+" reference / simulation at "+pair.time_s.toFixed(3)+" s";a.append(img);pairs.append(a);}
    group.append(pairs);$("additional-views").append(group);
  }
  $("files").replaceChildren();
  for(const name of d.files.filter(n=>!n.startsWith("assets/"))) {
    const a=document.createElement("a");a.textContent=name;a.href=file(prefix()+name);a.target="_blank";$("files").append(a);
  }
  const simUrl=file(prefix()+"replay.mp4");
  if(d.files.includes("replay.mp4") && $("sim-video").getAttribute("src")!==simUrl) $("sim-video").src=simUrl;
  $("no-reference").hidden=!!inspection?.video;
  $("real-video").hidden=!inspection?.video;
  if(inspection?.video) {
    const provenance=inspection.inputs?.action_provenance?.classification;
    const referenceLabel=provenance==="human"?"Human demonstration":provenance==="policy_rollout"?"Policy rollout":provenance==="mixed"?"Recording with mixed action sources":"Real recording";
    text("reference-label",inspection.video.source==="real"?referenceLabel+(inspection.inputs?.recording_name?" · "+inspection.inputs.recording_name:""):"Synthetic reference — not real-world evidence");
    if(!$("real-video").getAttribute("src")) $("real-video").src=file("reference_playback.mp4");
  }
  text("alignment",inspection?.video?.alignment_evidence || "Reference timing is unavailable.");
  $("comparisons").replaceChildren();
  for(const pair of d.video_comparison?.pairs || []) if(pair.available) {
    const a=document.createElement("a");a.href=file(prefix()+pair.comparison);a.target="_blank";
    const img=document.createElement("img");img.src=a.href;img.alt="Reference / simulation at "+pair.time_s.toFixed(3)+" seconds";a.append(img);
    $("comparisons").append(a);
  }
  if(d.replay_result) {
    const config=await api(file(prefix()+"replay_config.json"));
    frameTimes=config.video_frame_times_s;
    $("frame").max=frameTimes.length-1;$("frame").value=frameTimes.length-1;
    text("frame-time",frameTimes.at(-1).toFixed(3)+" s");
    requestView();
  }
  buildRounds();
}
async function poll() {
  try {
    const previousPhase=state?.phase;
    const previousStatus=state?.rounds.find(r=>r.number===selected)?.status;
    state=await api("/api/state");
    text("status",state.status.replaceAll("_"," "));text("task",state.task);text("phase",state.phase.replaceAll("_"," ")+(state.initial_rounds_completed != null ? " · "+state.initial_rounds_completed+"/"+state.initial_rounds+" automatic rounds completed" : ""));
    const local=state.execution_mode==='local_replay';
    text("model",local ? "Local physics replay · no API calls" : state.agent.model+" · effort "+state.agent.reasoning_effort);
    text('submit-feedback',local ? 'Save feedback' : 'Run one revision');
    if(local) text('feedback-help','Your feedback is saved for review. Submitting it does not start another replay.');
    $("usage").replaceChildren();
    const strong=document.createElement("strong");strong.textContent=usageText(state.usage);
    const small=document.createElement("small");small.textContent="Cumulative API usage · cost estimate in USD";
    $("usage").append(strong,small);
    $("notice").hidden=!state.notice;text("notice",state.notice);
    $("error").hidden=!state.error;text("error",state.error);
    $("submit-feedback").disabled=!["waiting_for_feedback","error","completed"].includes(state.status);
    if(!inspection || !inspection.inputs) {
      inspection=await api("/api/inspection");resetView();

    }
    if(inspection?.video && !alignment) alignment=await api(file("inputs/video_alignment.json")).catch(()=>null);
    buildRounds();
    const last=state.rounds.at(-1);
    const current=state.rounds.find(r=>r.number===selected);
    if(!selected && last) await loadRound(last.number);
    else if(current && (current.status!==previousStatus || state.phase!==previousPhase)) await loadRound(selected);
    if(current) text("round-usage",usageText(current.usage));
  } catch(error) {text("phase","Monitor: "+error.message);}
}
$("feedback-form").onsubmit=async event=>{
  event.preventDefault();
  $("submit-feedback").disabled=true;text("feedback-status","Submitting…");
  try {
    const data=await api("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({
      text:$("feedback").value,request_id:crypto.randomUUID(),base_round:$("base").value?Number($("base").value):null,robot_profile:$("robot-profile").value||null})});
    text("feedback-status",data.feedback_saved ? "Feedback saved for review. No replay started." : "Round "+data.round+" queued");$("feedback").value="";if(!data.feedback_saved)selected=null;await poll();
  } catch(error){text("feedback-status",error.message);await poll();}
};
$("reset-view").onclick=resetView;
$("frame").oninput=()=>{text("frame-time",frameTimes[Number($("frame").value)]?.toFixed(3)+" s");requestView();};
let drag;
$("scene").onpointerdown=e=>{drag={x:e.clientX,y:e.clientY};$("scene").setPointerCapture(e.pointerId);};
$("scene").onpointermove=e=>{
  if(!drag)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag={x:e.clientX,y:e.clientY};
  if(e.shiftKey) {orbit.x-=dy*orbit.distance*.002;orbit.y-=dx*orbit.distance*.002;}
  else {orbit.azimuth+=dx*.45;orbit.elevation=Math.max(-89,Math.min(89,orbit.elevation+dy*.35));}
  requestView();
};
$("scene").onpointerup=()=>{drag=null;requestView();};$("scene").onpointercancel=()=>{drag=null;};
$("scene").addEventListener("wheel",e=>{e.preventDefault();orbit.distance=Math.max(.03,Math.min(30,orbit.distance*Math.exp(e.deltaY*.001)));requestView();},{passive:false});
function referenceTime(t) {
  if(!alignment)return t;
  if(alignment.timing==="action_samples") {
    let lo=0,hi=alignment.action_times.length-1;
    while(lo<hi){const mid=Math.floor((lo+hi)/2);if(alignment.action_times[mid]<t)lo=mid+1;else hi=mid;}
    if(lo>0 && Math.abs(alignment.action_times[lo-1]-t)<Math.abs(alignment.action_times[lo]-t))lo--;
    return lo/alignment.fps;
  }
  return alignment.time_offset_s==null ? t/Math.max(inspection.inputs.duration_s,.001)*alignment.duration_s : alignment.time_offset_s+t*alignment.time_scale;
}
$("sim-video").ontimeupdate=()=>{
  if(!$("sync").checked || !$("real-video").getAttribute("src"))return;
  const t=referenceTime($("sim-video").currentTime);
  if(Math.abs($("real-video").currentTime-t)>.06)$("real-video").currentTime=t;
};
$("sim-video").onpause=()=>{$("real-video").pause();};
await poll();setInterval(poll,2000);
