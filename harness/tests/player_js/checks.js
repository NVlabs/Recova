// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Assertions run after the player script; exits non-zero on any failure.
;(() => {
  meta = {duration:100, fps:5, cams:[], events:EVENTS, tasks:TASKS};
  buildHolds();
  const A = [];
  const ok = (n, c, got) => A.push((c?"ok  ":"FAIL") + " " + n
                                   + (c?"":"  <- " + got));
  resetPanel(); shown = 0; t = 10; syncDialog();
  ok("counts: base+recover+expand, empty success not counted",
     panel.counts.success===2 && panel.counts.recover===2
     && panel.counts.expand===1, JSON.stringify(panel.counts));
  ok("collected skill incremented", panel.collected.get("Stack the tiles.")===2,
     JSON.stringify([...panel.collected]));
  ok("learned list kept", panel.learned[0]==="Push the bowl back.",
     panel.learned);
  ok("actor none after round_end", panel.actor==="none", panel.actor);
  ok("task instruction + requirement filled from the meta json",
     panel.instr==="Draw a tile." && panel.req==="a tile stands",
     panel.instr + "|" + panel.req);
  ok("policy-recovered round counted without a save",
     panel.counts.policy_recovered===1, JSON.stringify(panel.counts));
  t = 8.7; syncDialog(); renderPanel();
  ok("recover-policy pill: RECOVER POLICY / rollout, no step details",
     texts["actor-txt"]==="RECOVER POLICY" && texts["actor-mode"]==="rollout",
     texts["actor-txt"] + "/" + texts["actor-mode"]);
  ok("policy-recovered stays 0 until its round_end",
     panel.counts.policy_recovered===0, JSON.stringify(panel.counts));
  t = 10; syncDialog(); renderPanel();
  ok("pill idle after the recover round ended",
     texts["actor-txt"]==="IDLE", texts["actor-txt"]);
  panel.actor = "human"; panel.mode = "intervention"; renderPanel();
  ok("human/intervention renders as IDLE",
     texts["actor-txt"]==="IDLE", texts["actor-txt"]);
  panel.actor = "human"; panel.mode = "awaiting_human"; renderPanel();
  ok("human/awaiting_human renders as IDLE",
     texts["actor-txt"]==="IDLE", texts["actor-txt"]);
  panel.actor = "human"; panel.mode = "takeover"; renderPanel();
  ok("takeover renders as HUMAN / takeover",
     texts["actor-txt"]==="HUMAN" && texts["actor-mode"]==="takeover",
     texts["actor-txt"] + "/" + texts["actor-mode"]);
  panel.actor = "policy"; panel.mode = "rollout"; renderPanel();
  ok("main policy renders as POLICY / rollout",
     texts["actor-txt"]==="POLICY" && texts["actor-mode"]==="rollout",
     texts["actor-txt"] + "/" + texts["actor-mode"]);
  ok("hold spans built from hold_span events",
     holds.length === 1 && holds[0][0] === 4.2 && holds[0][1] === 4.6,
     JSON.stringify(holds));
  ok("playback jumps over a hold", holdAdjust(4.4) === 4.6);
  ok("no jump outside holds", holdAdjust(3.0) === 3.0);
  showHolds = true;
  ok("show-holds toggle disables the jump", holdAdjust(4.4) === 4.4);
  showHolds = false;
  resetPanel();
  ok("legacy single-task bag prefills the task card",
     panel.task==="t" && panel.instr==="Draw a tile.", panel.task);
  t = 1.5; syncDialog();
  ok("scrub-back rebuilds baseline", panel.counts.success===2
     && panel.counts.recover===1
     && panel.collected.get("Stack the tiles.")===1,
     JSON.stringify(panel.counts));
  ok("scrub-back actor policy", panel.actor==="policy", panel.actor);
  ok("info dialog suppressed", !isHighlight(EVENTS[2]));
  ok("not-complete completion card suppressed", !isHighlight(EVENTS[3]));
  ok("complete=true card shown as Agent", whoLabel({type:"vlm",
      check:"completion", complete:true})==="agent");
  ok("intervene=true card shown as Agent", whoLabel(EVENTS[4])==="agent");
  ok("keep-going intervention card suppressed", !isHighlight({type:"vlm",
      check:"intervention", intervene:false}));
  ok("alert suppressed by default", !isHighlight({type:"dialog",
                                                  kind:"alert"}));
  ok("gesture prompt suppressed", !isHighlight({type:"dialog", kind:"alert",
      text:"sync gesture armed — release now to finish"}));
  ok("save-recover shown as System", whoLabel({type:"dialog",
      kind:"save-recover"})==="system");
  resetPanel();
  applyPanel({type:"round_end", outcome:"success", saved:"/z"});
  ok("legacy round_end counts via saved path", panel.counts.success===1,
     JSON.stringify(panel.counts));
  ok("bubble escapes html", bubble("<img x>", 1, "").includes("&lt;img x>"),
     bubble("<img x>", 1, ""));
  console.log(A.join(String.fromCharCode(10)));
  if (A.some(l => l.startsWith("FAIL"))) process.exit(1);
})();
