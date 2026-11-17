// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// DOM/fetch stand-ins and a scripted event list for the replay player logic test.
const texts = {};
const _el = id => new Proxy({classList:{toggle:()=>false,add:()=>{}},
    children:[], style:{}, appendChild:()=>{}, querySelectorAll:()=>[]},
  {get:(t,p)=> p==="textContent"? texts[id]
             : p==="innerHTML"? texts[id+".html"]
             : (p in t? t[p] : (()=>{})),
   set:(t,p,v)=>{ if(p==="textContent") texts[id]=v;
                  if(p==="innerHTML") texts[id+".html"]=v; return true; }});
global.document = {getElementById:_el, createElement:()=>_el("tmp")};
global.fetch = async () => ({json: async () => ({duration:100,fps:5,cams:[],
                                                 events:EVENTS, tasks:TASKS}),
                             text: async () => ""});
global.performance = {now:()=>0};
global.setInterval = ()=>{}; global.setTimeout = ()=>{};
const TASKS = {t: {task: "Draw a tile.", completion_requirement: "a tile stands"}};
const EVENTS = [
  {type:"round_start", rel_t:1, counts:{success:2,recover:1,expand:0},
   collected_skills:[{instruction:"Stack the tiles.",count:1}],
   learned_skills:["Push the bowl back."], kind:"policy", task:"t"},
  {type:"actor", rel_t:1.1, actor:"policy", mode:"rollout"},
  {type:"dialog", rel_t:2, kind:"info", text:"system chatter"},
  {type:"vlm", rel_t:3, check:"completion", complete:false, reason:"n",
   latency_s:1},
  {type:"vlm", rel_t:4, check:"intervention", intervene:true,
   reason:"<b>tiles</b> fell", latency_s:1},
  {type:"hold_span", rel_t:4.2, phase:"start"},
  {type:"hold_span", rel_t:4.6, phase:"end"},
  {type:"actor", rel_t:5, actor:"human", mode:"takeover"},
  {type:"round_end", rel_t:6, outcome:"recover", saved:"/x", saved_ok:true,
   recovery:"Stack the tiles."},
  {type:"round_end", rel_t:7, outcome:"success", saved:null, saved_ok:false},
  {type:"round_end", rel_t:8, outcome:"expand", saved:"/y"},  // legacy shape
  {type:"actor", rel_t:8.2, actor:"policy", mode:"recover_policy"},
  {type:"recover_progress", rel_t:8.5, steps:150, max_steps:1000},
  {type:"round_end", rel_t:9, outcome:"policy_recovered"},    // no save
];
