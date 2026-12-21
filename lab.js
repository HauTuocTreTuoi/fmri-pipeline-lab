"use strict";
const $ = s => document.querySelector(s);
const fmt = n => Number(n).toLocaleString("en-US");
const pct = n => n == null ? "—" : Number(n).toFixed(2)+"%";
const delta = (a,b) => (b>a?"+":"")+(b-a).toFixed(2)+" pp";
const esc = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const colors = ["#315bea","#0c9a8e","#a0b2d1"];
const pages = {overview:"Overview",guide:"Walkthrough",experiment:"Experiment",results:"Results",compare:"Compare"};
const modes = {demo:"Simulated · 40 subjects",scans:"Nilearn 40 scans (upstream)",public:"Public ADHD-200 · fMRIPrep",roi:"Regional signals",saved:"Windows coefficients",paper:"Paper embedding",paper_saved:"Paper coefficients"};
const names = {all:"All connections",selected:"Selected connections",pde:"PDE model",loo:"PDE · leave-one-out"};
const terms = ["1","u","uₓ","u·uₓ","uₓₓ","u·uₓₓ"];
let cohort=40, step=0, runtime=null, page="overview", cfg, report=null, sample=null, current=0, region=0, branch="pde", repeat=0;
let lastRun=null, timeout, busy=false, pending=0;
const option = (v,label,sel) => `<option value="${esc(v)}" ${String(v)===String(sel)?"selected":""}>${esc(label)}</option>`;
const options = (items,sel) => Object.entries(items).map(([k,v])=>option(k,v,sel)).join("");
const btn = (label,act,v="",cls="") => `<button type="button" class="btn ${cls}" data-act="${act}" data-v="${v}">${label}</button>`;
const link = (label,to,cls="")=>`<a class="btn ${cls}" href="#${to}">${label}</a>`;
const stat = (l,v,caption,accent=false)=>`<div class="stat ${accent?"accent":""}"><span>${l}</span><strong>${v}</strong><em>${caption}</em></div>`;
const panel = (title,sub,body,cls="") => `<section class="panel ${cls}"><h2>${title}</h2>${sub?`<p class="small">${sub}</p>`:""}${body}</section>`;
const line = (l,v)=>`<div class="row line"><span>${l}</span><strong>${v}</strong></div>`;
const legend = labels=>`<div class="legend">${labels.map((t,i)=>`<span><i style="background:${colors[i]}"></i>${t}</span>`).join("")}</div>`;
const bar = (n,i=0)=>`<div class="bar"><i style="width:${Math.max(0,Math.min(n,100))}%;background:${colors[i]}"></i></div>`;
const pair = (name,vals)=>`<div class="pair"><span>${name}</span>${vals.map((v,i)=>bar(v,i)+`<b>${pct(v)}</b>`).join("")}</div>`;
const axis = '<div class="axis"><span>0%</span><span>50%</span><span>100%</span></div>';
const table = (heads,rows)=>`<div class="table"><table><thead><tr>${heads.map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const selector = ()=>`<div class="seg" aria-label="Cohort">${[40,226].map(n=>`<button data-act="cohort" data-v="${n}" aria-pressed="${cohort===n}">${STUDY[n].name}</button>`).join("")}</div>`;
const heading = (tag,title,desc,extra="")=>`<div class="row title"><div><div class="kicker">${tag}</div><h1>${title}</h1><p>${desc}</p></div>${extra}</div>`;
const note=(s,warn=false)=>`<div class="${warn?'warn':'note'}">${s}</div>`;
function art(){
  const path = j => {
    const t=j/37;
    let p="";
    for(let x=0; x<=660; x+=3){
      const y=135+90*(t-.5)+Math.sin(x/66+t*4)*22+
        Math.exp(-Math.pow((x-370)/174,2))*Math.sin(x/33-t*4)*92;
      p+=(x?"L":"M")+x+" "+y.toFixed(1);
    }
    return `<path d="${p}" stroke="url(#t${Math.floor(t*3)})" stroke-width="${j%6===0?1.55:.8}"/>`;
  };
  return `<svg class="art" aria-hidden="true" viewBox="0 0 660 270" preserveAspectRatio="xMidYMid slice" fill="none"><defs>${["#48f6cb","#67d5ff","#9eacff","#b896ff"].map((c,i)=>`<linearGradient id="t${i}"><stop stop-color="#5282ec" stop-opacity="0"/><stop offset=".54" stop-color="${c}" stop-opacity=".8"/><stop offset="1" stop-color="#7299ff" stop-opacity=".28"/></linearGradient>`).join("")}</defs>${Array.from({length:38},(_,j)=>path(j)).join("")}</svg>`;
}
function contrast(d){
  return panel("Model accuracy",d.design,legend(["Windows","Google Colab"])+["all","selected","pde","loo"].map(k=>pair(names[k]+(k==="selected"?" *":""),d[k])).join("")+axis+
    '<p class="small">* Global feature selection used held-out labels. The selected score is optimistic. Leave-one-out uses a separate split design.</p>');
}
function discord(d){
  const count=cohort*d.repeats, share=d.flips/count*100;
  return panel("PDE prediction changes",`${fmt(count)} paired test predictions`,
   `<div class="ringrow"><div class="donut" style="background:conic-gradient(${colors[0]} ${share}%,#e5ebf7 0)"><div><strong>${share.toFixed(1)}%</strong><small>changed</small></div></div>
   <div class="legend"><span><i style="background:${colors[0]}"></i>Different<strong>${fmt(d.flips)}</strong></span><span><i style="background:#d5e0f4"></i>Same<strong>${fmt(count-d.flips)}</strong></span></div></div>`+
   line("Only Windows correct",fmt(d.winOnly))+line("Only Colab correct",fmt(d.colabOnly))+line("Subjects affected",d.affected+" / "+cohort));
}
function overview(){
  const d=STUDY[cohort];
  return `<section class="hero">${art()}<div class="kicker">ADHD-200 &nbsp; / &nbsp; Reproducibility study</div>
   <h1>fMRI classification lab</h1><p>Follow a brain scan from regional signals to a prediction. See where Windows and Colab diverge, then run your own experiment.</p>
   <div class="actions">${link("New experiment &nbsp; →","experiment","primary")}${link("Walk through the pipeline","guide","ghost")}</div></section>
   <div class="row section"><div><h2>Study overview</h2><p class="small">Archived results · Same regional inputs across environments</p></div>${selector()}</div>
   <div class="stats">${stat("Participants",cohort,`${d.cases} ADHD · ${cohort-d.cases} controls`)}${stat("Time points",fmt(d.frames),"20 regional signals each")}${stat("PDE accuracy gap",delta(...d.pde),"Colab minus Windows",true)}${stat("UMAP agreement",d.rho.toFixed(3),"Rank correlation of distances")}</div>
   <div class="grid">${contrast(d)}${discord(d)}</div>
   ${panel("Where did the results diverge?",null,`<p class="prose">The filtered regional inputs matched. UMAP coordinates diverged and all ${cohort} fitted surfaces and coefficient rows changed. The environment matters, but these comparisons do not isolate hardware as the cause.</p><div class="actions buttonbar">${link("Explore the evidence →","compare","primary")}${btn("Export study CSV","csv")}</div>`)}`;
}
function studyCompare(){
  const d=STUDY[cohort];
  return heading("Paired experiments","Compare environments","Historic Windows and Colab runs with regional input held fixed.",selector())+
    `<div class="grid">${panel("Matched input, different outputs","Numbers refer to the full selected cohort.",
    line("FFT-filtered input","Identical")+line("UMAP distance correlation",d.rho.toFixed(4))+line("Changed XGBoost surfaces",cohort+" / "+cohort)+line("Changed PDE rows",cohort+" / "+cohort)+line("Spatial terms · Windows vs Colab",d.spatial.join(" vs "))+note("The first observed divergence after filtering was UMAP. Software builds, numerical libraries, optimization and CPU instructions can all vary between machines."))}
    ${discord(d)}</div>
    <div class="cards">${panel("Selection leakage","Connectivity model · separate validation check",legend(["Whole cohort","Training fold only"])+pair("Accuracy",d.validation)+axis+note(d.validationNote+" Screening before splitting lets test labels influence feature choice.",true))}
    ${panel("Numerical library sensitivity","Local BLAS test · starts earlier in the pipeline",legend(["Cooperlake","Haswell"])+pair("PDE accuracy",d.blas)+axis+note("Changing the BLAS computation path also changed upstream inputs. This experiment cannot attribute the Windows–Colab gap to one component."))}</div>`+
    (d.checkpoints?panel("Restarting from different checkpoints","40 subjects · identical split design, different starting points",table(["Start","5-fold","Leave-one-out"],d.checkpoints.map(([k,a,b])=>[k,pct(a),pct(b)]))+note("Retaining the paper embedding recovered the archived score. Relearning it from the paper signals did not.")):"")+
    panel("Accuracy by model","Signed change in percentage points (pp).",table(["Model","Windows","Colab","Change"],Object.keys(names).map(k=>[names[k],...d[k].map(pct),delta(...d[k])]))+
     `<div class="actions buttonbar">${btn("Download CSV","csv")}${link("Try these settings","experiment","primary")}</div>`)+
    panel("Compare local runs","Compare models, settings, software versions and paired predictions.",localCompare())+
    panel("Study sources","Archived summaries from the earlier project runs. New runs are kept separately.",`<p><a href="https://doi.org/10.1186/s40708-025-00283-w">Bica et al. (2025) ↗</a> &nbsp; · &nbsp; <a href="https://nilearn.github.io/stable/modules/description/adhd.html">ADHD-200 subset ↗</a> &nbsp; · &nbsp; <a href="https://github.com/snagcliffs/PDE-FIND">PDE-FIND ↗</a></p>`);
}
function walkthrough(){
 const d=STUDY[cohort], k=STEPS[step];
 const flows=[
  [cohort+" participants",fmt(d.frames)+" frames",d.cases+" ADHD labels"],
  ["4D scans","20 CanICA maps","Frames × 20"],
  ["20 signals","20 × 20 matrix","210 features"],
  ["FFT filter","2D UMAP","Smooth trajectory"],
  ["x and frame t","XGBoost","Surface u(x,t)"],
  ["Time derivative","6 candidate terms","2 curvature features"],
  ["Stratified folds","Train SVM","Test predictions"]
 ];
 const checks=[
   line("Control records",cohort-d.cases)+line("ADHD records",d.cases),
   line("Regional components",20)+line("Total time points",fmt(d.frames)),
   legend(["Whole cohort","Training fold only"])+pair("Selection",d.validation)+axis,
   line("Identical filtered inputs","Yes")+line("Distance rank correlation",d.rho.toFixed(4)),
   line("Matching surfaces","0 / "+cohort),
   legend(["Windows","Colab"])+pair("Spatial terms",d.spatial.map(v=>v*100/cohort))+axis,
   legend(["Windows","Colab"])+pair("PDE accuracy",d.pde)+axis
 ];
 return heading("Methods","Pipeline walkthrough","Follow the connectivity and PDE branches from a shared input.",selector())+
 `<div class="stepgrid"><aside class="panel steps">${STEPS.map(([s],i)=>`<button aria-pressed="${i===step}" data-act="step" data-v="${i}"><span>${i+1}</span>${s}</button>`).join("")}</aside>
 <section class="panel"><div class="kicker">Step ${step+1} of 7 · ${k[0]}</div><h2>${k[1]}</h2><p class="prose">${k[2]}</p>
 <div class="flow">${flows[step].map(l=>`<span>${l}</span>`).join("<b>→</b>")}</div>
 ${note(k[3])}<div class="section"><h3>${d.short} · study check</h3></div>${checks[step]}
 <div class="actions">${step?btn("← Previous","step",step-1):link("Overview","overview")}${step===6?link("Configure experiment →","experiment","primary"):btn("Next step →","step",step+1,"primary")}</div></section></div>`;
}


function defaults(){
  const full = runtime?.data.files.includes("roi_"+cohort+".npz");
  return {cohort,mode:full?"roi":cohort===226?"public":"demo",neighbors:31,distance:.1,seed:42,cutoff:.1136,
    cost:2.5,selection:"within",folds:5,repeats:1,splitSeed:0,shuffle:cohort===226,terms:"pair",kernel:"rbf"};
}
function field(k,label,choices,help="",disabled=false){
  const off=disabled?"disabled":"";
  const input=Array.isArray(choices)?`<input type="number" required min="${choices[0]}" max="${choices[1]}" step="${choices[2]||1}" value="${cfg[k]}" name="${k}" ${off}>`:
    `<select name="${k}" ${off}>${options(choices,cfg[k])}</select>`;
  return `<label><span>${label}</span>${input}${help?`<small>${help}</small>`:""}</label>`;
}
function requirement(){
  return ({roi:"roi_"+cohort+".npz",saved:"features_"+cohort+".npz",paper:"paper_40.npz",paper_saved:"paper_40.npz"})[cfg.mode];
}
function setup(){
 return `<p>Extract the GitHub ZIP into a writable folder. Open <b>Start_Windows.cmd</b> on Windows or run <code>sh Start_macOS_Linux.command</code> on macOS or Linux. Keep the terminal open and use the browser tab it opens.</p>
 <p>The first launch downloads Python and its libraries. Simulated data needs no study files. For both real cohorts, place your original <code>fMRI_Pipeline_Lab.zip</code> beside the launcher and rescan. Public ADHD-200 derivatives can be downloaded automatically for new experiments. The Nilearn scan option depends on upstream access. <a href="https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/workflows/run-pipeline.yml" target="_blank" rel="noreferrer">Run using GitHub Actions ↗</a></p>`;
}
function progress(){
 const a=runtime?.runs.find(r=>r.id===(runtime.active||lastRun));
 if(!a||(page==="results"&&a.state==="complete"))return "";
 return panel(a.state==="running"?"Running · "+a.percent+"%":a.state==="complete"?"Run complete":"Run "+esc(a.state),esc(a.message),
 `<progress max="100" value="${a.percent}"></progress><div class="actions">${a.state==="running"?btn("Stop run","stop",a.id):a.state==="complete"?btn("View results →","load",a.id,"primary"):""}
 <a href="/api/${a.id}/run.log" target="_blank" rel="noreferrer">Run log ↗</a></div>`);
}
function experiment(){
 const m=cfg.mode, fixed=["paper_saved","paper","saved"].includes(m);
 const req=requirement(), missing=req&&!runtime?.data.files.includes(req);
 const choices=cohort===226?{public:modes.public,roi:modes.roi,saved:modes.saved}:modes;
 const runtimeInfo= !runtime?note("<b>Preview mode.</b> Launch the local app to compute new results."+setup()):
   (missing?note("This source needs <code>"+req+"</code>. Place the original study ZIP next to the launcher or in Downloads, then rescan.",true):"")+
   `<div class="row line"><span class="small">${runtime.data.files.length} of 5 local datasets found</span>${btn("Rescan","rescan","","small")}</div>`;
 const help={
   demo:"Generated, correlated time series. This run tests the software and has no scientific interpretation.",
   public:"Downloads published fMRIPrep CIFTI files from INDI S3. Schaefer parcel averages and PCA give 20 signals. This is a new cohort/preprocessing experiment; it does not reproduce the archived CanICA data.",
   roi:"Start from verified regional time series. Refit UMAP, XGBoost, PDE coefficients and the SVM.",
   saved:"Reuse fixed Windows features. Only the classifier and validation settings apply.",
   scans:"Downloads roughly 2 GB of preprocessed images to this computer. CanICA needs substantial memory and can take hours. Check the dataset terms before starting.",
   paper:"Hold the paper trajectory fixed. Rebuild the surfaces before classification.",
   paper_saved:"Use the paper coefficients and connectivity features. Skip directly to classification."
 };
 const selection=cfg.selection==="benchmark"?note("<b>Leakage risk.</b> This historical setting selects connections using all labels, including held-out subjects.",true):
    note("Shared maps and embeddings can use the full cohort. Treat the scores as exploratory even with training-fold selection.");
 return heading("Local analysis","New experiment","Choose a starting point, then adjust the model and validation settings.",selector())+
 `<form id="config"><div class="grid"><div>
 ${panel("1 &nbsp; Data source",null,`<div class="section">${field("mode","Start from",choices,help[m])}</div>${m==="scans"?'<p class="small"><a href="https://nilearn.github.io/stable/modules/description/adhd.html" target="_blank" rel="noreferrer">View the dataset ↗</a></p>':""}${runtimeInfo}
 <details><summary>Setup and local files</summary>${setup()}</details>`)}
 ${panel("2 &nbsp; Signal processing",fixed?"These stages are fixed by the selected checkpoint.":"Both FFT filters use the same cutoff. UMAP uses two dimensions.",
 `<fieldset class="fields" ${fixed?"disabled":""}>${field("cutoff","FFT cutoff · cycles per frame",[.03,.49,"any"],"Fraction of the sequence length used for the cutoff bin.")}${field("neighbors","UMAP neighbors",[5,100],"Higher values emphasize broader structure.")}${field("distance","Minimum distance",[0,1,"any"])}${field("seed","Embedding seed",[0,999999])}</fieldset>`)}
 ${panel("3 &nbsp; Classification","The same SVM settings apply to every branch.",`<div class="fields">
 ${field("terms","PDE features",{pair:"2 curvature terms",six:"All 6 terms"})}
 ${field("selection","Connectivity selection",{within:"Inside training folds",benchmark:"Global · legacy",off:"All connections only"})}
 ${field("kernel","SVM kernel",{rbf:"RBF",linear:"Linear"})}${field("cost","SVM cost C",[.01,100,"any"])}</div>${selection}`)}
 ${panel("4 &nbsp; Validation","Each repeat increments the split seed by one.",`<div class="fields">
 ${field("folds","Stratified folds",{3:"3 folds",5:"5 folds",10:"10 folds"})}
 ${field("repeats","Repeats",[1,cfg.selection==="within"?10:200],cfg.selection==="within"?"Up to 10 with training-fold selection.":"Up to 200 shuffled splits.",!cfg.shuffle)}
 ${field("splitSeed","First split seed",[0,999999],"",!cfg.shuffle)}
 <label><input type="checkbox" name="shuffle" ${cfg.shuffle?"checked":""}>Shuffle subjects</label></div>`)}
 </div><aside class="sticky stack"><div id="progress" ${progress()?"":"hidden"}>${progress()}</div>
 ${panel("Run plan","Review these settings before starting.",
 `<div class="section">${line("Input",modes[m])}${line("Participants",m==="public"&&cohort===226?"All eligible public NYU records":cohort)}
 ${line("PDE",["paper_saved","saved"].includes(m)?"Saved coefficients":m!=="demo"&&m!=="public"&&runtime?.data.studyCode?"Local study solver":"Independent solver")}
 ${line("Evaluation",cfg.repeats+" × "+cfg.folds+" folds")}</div>
 <div class="actions"><button type="submit" class="btn primary" ${!runtime||missing||runtime?.active||busy?"disabled":""}>${runtime?.active?"Running…":(m==="scans"||m==="public")?"Download & run →":"Run pipeline →"}</button>${btn("Reset","reset")}</div>
 <p class="small">Results and individual predictions stay in this computer’s <code>runs</code> folder.</p>
 <details><summary>Study settings and export</summary><p>Apply the archived split design with global selection. The starting point stays the same. New fits may differ from the archived results.</p><div class="actions buttonbar">${btn("Apply study settings","legacy","","small")}${btn("Save JSON","settings","","small")}</div></details>`)}
 </aside></div></form>`;
}
function completed(){return runtime?.runs.filter(r=>r.state==="complete")||[]}
function runLabel(r){
 const id=r.id;
 return `${id.slice(0,4)}-${id.slice(4,6)}-${id.slice(6,8)} · ${id.slice(9,11)}:${id.slice(11,13)}:${id.slice(13,15)} · ${r.settings.cohort} · ${modes[r.settings.mode]}`;
}

function localCompare(){
 const list=completed();
 const sel=(id,v)=>`<label>Run ${id}<select id="compare${id}">${list.map(r=>option(r.id,runLabel(r),v)).join("")}</select></label>`;
 const picker=id=>`<label>Report ${id}<input type="file" id="file${id}" accept=".json,application/json"></label>`;
 return (list.length>=2?`<div class="fields">${sel("A",list[0].id)}${sel("B",list[1].id)}</div><div class="actions buttonbar">${btn("Compare runs","compare","","primary")}</div>`:"")+
   `<div class="section"><h3>Reports from different computers</h3><p class="small">Extract the <code>report.json</code> file from each results ZIP. Both files are read in this browser and stay on this computer.</p>
   <div class="fields">${picker("A")}${picker("B")}</div><div class="actions buttonbar">${btn("Compare reports","files","","primary")}</div></div><div id="diff" aria-live="polite"></div>`;
}
async function readReport(id){
 const file=$("#file"+id).files[0];
 if(!file)throw Error("Choose both report.json files.");
 if(file.size>12*1024*1024)throw Error("Report is too large. Select report.json from the extracted results.");
 let r;
 try{
  r=JSON.parse(await file.text());
  const {cohort:cohortOption,repeats:m,mode}=r.settings;
  const n=mode==="public"&&cohortOption===226?r.labels?.length:cohortOption;
  if(![40,226].includes(cohortOption)||!Number.isInteger(n)||n<40||n>226||!Number.isInteger(m)||m<1||m>200||!Array.isArray(r.labels)||r.labels.length!==n||
    !Array.isArray(r.lengths)||r.lengths.length!==n||!r.environment||!r.branches.pde||!r.checksums)throw Error();
  for(const k of Object.keys(r.branches)){
    const b=r.branches[k];
    if(!["all","selected","pde"].includes(k)||!Number.isFinite(b.mean)||b.mean<0||b.mean>100||
       b.predictions.length!==m||!b.predictions.every(row=>Array.isArray(row)&&row.length===n&&row.every(v=>v===0||v===1)))throw Error();
  }
 }catch{throw Error("Report "+id+" is not a valid Pipeline Lab report.json.")}
 return r;
}
async function compareRuns(files=false){
 $("#diff").innerHTML="";
 const [a,b]=await Promise.all(["A","B"].map(id=>files?readReport(id):getReport($("#compare"+id).value)));
 if(!$("#diff"))return;
 const same=k=>JSON.stringify(a[k])===JSON.stringify(b[k]);
 const keys=Object.keys(a.settings).filter(k=>a.settings[k]!==b.settings[k]);
 const paired=!keys.some(k=>["cohort","mode","folds","splitSeed","shuffle","repeats"].includes(k))&&same("labels")&&same("lengths")&&same("checksums")&&same("splitDigest")&&same("inputDigest")&&a.inputDigest&&a.splitDigest;
 const common=Object.keys(a.branches).filter(k=>Object.hasOwn(b.branches,k));
 const rows=common.map(k=>{
   const x=a.branches[k], y=b.branches[k], p=x.predictions.flat(), q=y.predictions.flat();
   return [names[k],pct(x.mean),pct(y.mean),delta(x.mean,y.mean),paired?fmt(p.filter((v,i)=>v!==q[i]).length)+" / "+fmt(p.length):"—"];
 });
 const versions=r=>[r.environment.os,r.environment.machine,"Python "+r.environment.python].map(esc).join(" · ");
 const libs=Object.keys(a.environment.libraries||{}).filter(k=>a.environment.libraries[k]!==b.environment.libraries?.[k]);
 $("#diff").innerHTML=legend(["Report A","Report B"])+common.map(k=>pair(names[k],[a.branches[k].mean,b.branches[k].mean])).join("")+axis+
    table(["Model","A","B","B − A","Flips"],rows)+
    (paired?note("Matching input and test-fold fingerprints. Flips count changes in held-out predictions across all repeats."):note("Matching input and split fingerprints could not be established. Only aggregate scores are shown.",true))+
    table(["Setting","A","B"],[["System",versions(a),versions(b)],["Solver",esc(a.solver),esc(b.solver)],...keys.map(k=>[esc(k),esc(a.settings[k]),esc(b.settings[k])]),...libs.map(k=>[esc(k),esc(a.environment.libraries[k]),esc(b.environment.libraries?.[k])])])+
    (a.id===b.id?note("These reports have the same run ID.",true):"");
}
function plot(datasets,kind,desc){
 const all=datasets.flat(), xs=all.map(x=>x[0]), ys=all.map(x=>x[1]);
 const low=Math.min(...ys),high=Math.max(...ys),start=Math.min(...xs),end=Math.max(...xs);
 const map=(v,a,b)=>b===a?.5:(v-a)/(b-a);
 const x=v=>44+412*map(v,start,end),y=v=>172-154*map(v,low,high);
 const t=(x,y,s,anchor="end")=>`<text x="${x}" y="${y}" font-size="11" text-anchor="${anchor}" fill="#556784">${s}</text>`;
 const grid=[0,.5,1].map(r=>`<path d="M44 ${18+r*77*2}h412" stroke="#e2e7f1"/>`+t(40,22+r*154,(high-r*(high-low)).toFixed(1))).join("");
 const layers=datasets.map((points,i)=>{
  const marks=points.map(([a,b],j)=>`<circle cx="${x(a)}" cy="${y(b)}" r="${kind==="embedding"&&i===0?2.6:kind==="scores"?3:1.6}" fill="${colors[i]}" opacity="${kind==="embedding"&&i===0?.48:.88}"><title>${esc(desc)} · ${j+1} · (${a.toFixed(2)}, ${b.toFixed(3)})</title></circle>`).join("");
  if(kind==="embedding"&&i===0)return marks;
  return `<polyline fill="none" stroke="${colors[i]}" stroke-width="1.8" stroke-linejoin="round" points="${points.map(([a,b])=>x(a)+","+y(b)).join(" ")}"/>`+marks;
 }).join("");
 return `<svg class="chart" role="img" aria-label="${esc(desc)}" viewBox="0 0 480 210">${grid}${layers}${t(44,195,+start.toFixed(2),"start")}${t(456,195,+end.toFixed(2))}</svg>`;
}
function heat(matrix,title,correlation=false){
 const n=matrix.length,all=matrix.flat();
 const low=correlation?-1:Math.min(...all), high=correlation?1:Math.max(...all);
 let body="";
 matrix.forEach((row,i)=>row.forEach((v,j)=>{
   const f=2*(v-low)/(high-low||1)-1;
   const rgb=(f<0?[32,68,194]:[8,148,126]).map(ch=>Math.round(242+(ch-242)*Math.abs(f)));
   body+=`<rect x="${j*10}" y="${i*10}" width="10" height="10" fill="rgb(${rgb.join(",")})"><title>${i+1}, ${j+1} · ${v.toFixed(4)}</title></rect>`;
 }));
 return `<svg class="heat" role="img" aria-label="${title}" viewBox="0 0 ${n*10} ${n*10}" shape-rendering="crispEdges">${body}</svg>`+
   `<div class="row small"><span>${low.toFixed(2)}</span><div style="flex:1;height:7px;background:linear-gradient(90deg,#2044c2,#f2f2f2,#08947e)"></div><span>${high.toFixed(2)}</span></div>`;
}
function matrix(){
 const m=Array.from({length:20},()=>Array(20).fill(0));
 let k=0;
 for(let i=0;i<20;i++)for(let j=0;j<=i;j++){
   const v=sample.connection[k++];
   m[i][j]=m[j][i]=i===j?v*Math.SQRT2:v;
 }
 return m;
}
function indexed(a){return a.map((v,i)=>[i+1,v])}
function explore(){
 if(!sample)return "<p>Loading participant…</p>";
 const p=report.branches[branch], pred=p.predictions[repeat][current], truth=report.labels[current];
 const select=(id,label,n,v)=>`<label>${label}<select id="${id}">${Array.from({length:n},(_,i)=>option(i,i+1,v)).join("")}</select></label>`;
 const grid=p.folds[repeat], cm=[[0,0],[0,0]];
 p.predictions[repeat].forEach((q,i)=>cm[report.labels[i]][q]++);
 const scorePlot=panel("Validation accuracy",p.scores.length===1?"Percent correct by fold":"Percent correct by repeat · mean of fold accuracies",
   plot([indexed(p.scores.length===1?grid:p.scores)],"scores","Accuracy (%)")+line("Mean accuracy",pct(p.mean))+line("Balanced accuracy",pct(p.balancedMean)));
 const confusion=panel("Confusion matrix","Rows are study labels. Columns are held-out predictions.",
   `<div class="matrix"><span></span><span>Control</span><span>ADHD</span><span>Control</span><b class="hit">${cm[0][0]}</b><b>${cm[0][1]}</b><span>ADHD</span><b>${cm[1][0]}</b><b class="hit">${cm[1][1]}</b></div>`+line("Repeat "+(repeat+1),pct(p.scores[repeat])));
 const co=report.coefficients[current];
 return `<div class="section row"><h2>Validation details</h2><div class="actions"><label>Model<select id="branch">${Object.keys(report.branches).map(k=>option(k,names[k],branch)).join("")}</select></label>${select("repeat","Repeat",p.scores.length,repeat)}</div></div>
 <div class="cards">${scorePlot}${confusion}</div>
 <div class="section row"><div><h2>Participant explorer</h2><p class="small">Local row index · ${report.lengths[current]} time points · ${pred===truth?"Correct":"Incorrect"} prediction on this split</p></div>
 <div class="actions">${select("subject","Participant",report.labels.length,current)}${sample.signals?select("region","Component",20,region):""}</div></div>
 <div class="cards">
 ${sample.signals?panel("Regional signal","Component "+(region+1)+" · amplitude by frame",plot([indexed(sample.signals.map(r=>r[region]))],"signal","Signal")):""}
 ${panel("UMAP trajectory","Coordinate 2 against coordinate 1",legend(["Embedding","Smoothed path"])+plot([sample.embedding,sample.smooth],"embedding","UMAP"))}
 ${panel("Functional connectivity","Correlation by component pair · 20 × 20",heat(matrix(),"Correlation matrix",true))}
 ${sample.tile?panel("Fitted surface","32 × 32 sample · time across and first coordinate down",heat(sample.tile,"XGBoost surface")):""}
 ${panel("PDE coefficients","Signed estimates and the number of nonzero rows in this run.",table(["Term","Estimate","Nonzero rows"],terms.map((t,i)=>[t,co[i].toPrecision(5),report.coefficients.filter(a=>a[i]!==0).length+" / "+report.labels.length])))}
 </div>`;
}
function results(){
 const list=completed();
 const head=heading("Run history","Local results","Each completed run stays on the computer that produced it.",link("New experiment →","experiment","primary"));
 if(!list.length)return head+progress()+panel("No completed runs",null,!runtime?setup():"<p>Start with simulated signals to test the app, or choose a study source.</p>")+
    `<div class="section row"><h2>Archived study results</h2>${selector()}</div>${contrast(STUDY[cohort])}`;
 if(!report)return head+"<p>Opening the most recent report…</p>";
 const r=report,c=r.settings;
 return head+progress()+panel("Run summary",esc(r.solver)+" · "+r.labels.length+" participants · "+r.elapsed+" s",
  `<div class="fields"><label>Completed runs<select id="report">${list.map(a=>option(a.id,runLabel(a),r.id)).join("")}</select></label>
  <div class="actions"><a class="btn primary" href="/api/${r.id}/results.zip">Export ZIP ↓</a>${btn("Reuse settings","reuse")}</div></div>`+
  note((c.mode==="demo"?"<b>Simulated data.</b> These results only test the software. ":c.mode==="public"?"<b>Public derivative experiment.</b> Uses a different cohort/preprocessing from the archived study. ":"")+(c.selection==="benchmark"?"Global feature selection used held-out labels. ":"")+"Exports contain individual predictions and features. Keep them private.",true)+
  table(["Model","Accuracy","Balanced","Leave-one-out"],Object.entries(r.branches).map(([k,v])=>[names[k],pct(v.mean),pct(v.balancedMean),pct(v.loo)]))+
  (c.selection==="within"?'<p class="small">Training-fold selection is repeated within each outer fold. Its separate leave-one-out score is omitted.</p>':"")+
  `<details><summary>Settings, versions and checksums</summary><pre>${esc(JSON.stringify({settings:c,environment:r.environment,source:r.sourceManifest,checksums:r.checksums,selectedColumns:r.chosen,innerSelectionCounts:r.foldSizes},null,2))}</pre></details>`)+
  `<div id="explore">${explore()}</div>`;
}


function toast(msg){
 const box=$("#toast"); box.textContent=msg;box.hidden=false;clearTimeout(timeout);
 timeout=setTimeout(()=>{box.hidden=true},6500);
}
function save(text,name,mime){
 const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([text],{type:mime}));
 a.download=name; a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
}
function exportStudy(){
 const d=STUDY[cohort];
 const rows=[["cohort","measure","windows_percent","colab_percent","change_pp"],...Object.keys(names).map(k=>[cohort,names[k],...d[k],+(d[k][1]-d[k][0]).toFixed(6)])];
 save(rows.map(r=>r.join(",")).join("\r\n"),"archived-"+cohort+".csv","text/csv");
}
async function api(path,data){
 const r=await fetch("/api/"+path,data===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Lab":"local"},body:JSON.stringify(data)});
 const body=await r.json(); if(!r.ok)throw Error(body.error||"Unable to load local file.");return body;
}
function getReport(id){return api(id+"/report.json")}
async function openRun(id){
 const token=++pending;
 const [r,s]=await Promise.all([getReport(id),api(id+"/views/0.json")]);
 if(token!==pending)return;
 report=r; sample=s; current=0; region=0; repeat=0; branch="pde";
 if(page==="results")render();
}
async function subject(i){
 const token=++pending;
 const s=await api(report.id+"/views/"+i+".json");
 if(token!==pending)return;
 current=i; sample=s; if($("#explore"))$("#explore").innerHTML=explore();
}
function render(){
 $("#status").innerHTML=`<span class="status ${runtime?"live":""}">${runtime?(runtime.active?"Run active":"Local engine"):"View only"}</span>`;
 $("#nav").innerHTML=Object.entries(pages).map(([k,v])=>`<a href="#${k}" ${page===k?'aria-current="page"':""}>${v}</a>`).join("");
 $("#main").innerHTML=({overview,guide:walkthrough,experiment,results,compare:studyCompare})[page]();
 document.title=pages[page]+" · fMRI Pipeline Lab";
 if(page==="guide")$(".steps [aria-pressed=true]")?.scrollIntoView({block:"nearest",inline:"nearest"});
}
function route(){
 const name=location.hash.slice(1);
 page=Object.hasOwn(pages,name)?name:"overview";
 render(); window.scrollTo(0,0);
 if(page==="results"&&!report&&completed().length)openRun(completed()[0].id).catch(error);
}
function error(e){toast(e.message||"Unable to reach the local app.")}
async function action(act,v){
 switch(act){
  case "cohort": if(cohort===+v)return;cohort=+v;cfg=defaults();break;
  case "step": step=+v;break;
  case "csv": return exportStudy();
  case "settings": return save(JSON.stringify(cfg,null,2),"fmri-settings.json","application/json");
  case "rescan": runtime=await api("rescan",{});toast(runtime.data.files.length+" local datasets found.");break;
  case "stop":runtime=await api("stop",{id:v});break;
  case "load":await openRun(v);if(page!=="results")location.hash="results";return;
  case "reuse":cfg={...report.settings};cohort=cfg.cohort;location.hash="experiment";return;
  case "legacy":cfg={...defaults(),mode:cfg.mode,selection:"benchmark",repeats:cohort===40?1:200};break;
  case "reset":cfg=defaults();break;
  case "compare":return compareRuns();
  case "files":return compareRuns(true);
 }
 render();
}
function change(el){
 if(el.form?.id==="config"&&el.name){
   cfg[el.name]=el.type==="checkbox"?el.checked:typeof cfg[el.name]==="number"?+el.value:el.value;
   if(!cfg.shuffle)cfg.repeats=1;
   if(cfg.selection==="within")cfg.repeats=Math.min(cfg.repeats,10);
   if(el.tagName==="SELECT"||el.type==="checkbox")render();
   else if(el.name==="repeats"&&el.checkValidity()){
     const last=$("#config .sticky .section .line:last-child strong");if(last)last.textContent=cfg.repeats+" × "+cfg.folds+" folds";
   }
   return;
 }
 if(el.id==="report")return openRun(el.value).catch(error);
 if(el.id==="subject")return subject(+el.value).catch(error);
 if(el.id==="region")region=+el.value;
 else if(el.id==="branch")branch=el.value;
 else if(el.id==="repeat")repeat=+el.value;
 else return;
 $("#explore").innerHTML=explore();
}
async function start(e){
 e.preventDefault();
 if(busy||!runtime||runtime.active)return;
 busy=true;
 try{
  runtime=await api("run",cfg);
  lastRun=runtime.active||runtime.runs[0]?.id;
  toast("Local run started.");
 }catch(err){error(err)}
 finally{busy=false;render()}
}
async function poll(){
 if(!runtime?.active||busy)return;
 const id=runtime.active;
 try{
  const next=await api("status");
  if(runtime.active!==id)return;
  runtime=next;
  if(!runtime.active){
   const r=runtime.runs.find(r=>r.id===id);
   if(r?.state==="complete"){toast("Run complete. Open Results to explore.");await openRun(id)}
   else toast(r?.message||"Run stopped.");
   render();
  }else if($("#progress"))$("#progress").innerHTML=progress();
 }catch(err){error(err)}
}
async function boot(){
 if(location.protocol==="http:"&&location.hostname==="127.0.0.1"){
   try{runtime=await api("status")}catch(e){runtime=null}
 }
 cfg=defaults();lastRun=runtime?.active||null;
 document.addEventListener("click",event=>{
  const el=event.target.closest("[data-act]");
  if(el)action(el.dataset.act,el.dataset.v).catch(error);
 });
 document.addEventListener("change",e=>change(e.target));
 document.addEventListener("submit",start);
 window.addEventListener("hashchange",route);
 route();setInterval(poll,1500);
}
boot();
