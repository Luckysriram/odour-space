let generation = 0;
const pinned = [];
const tabs = document.querySelectorAll("[data-mode]");
function mode(id) {
  for (const tab of tabs) {
    const active = tab.dataset.mode === id;
    tab.setAttribute("aria-pressed", active);
    $(tab.dataset.mode).hidden = !active;
  }
}
for (const tab of tabs) tab.onclick = () => {
  mode(tab.dataset.mode);
  $("err").textContent = "";
  if (tab.dataset.mode === "byname") $("query").focus();
};
$("f").onsubmit = e => { e.preventDefault(); run($("smiles").value.trim()); };
$("byname").onsubmit = e => { e.preventDefault(); run(null, "byname"); };
$("useSketch").onclick = () => run(null, "sketch");
const post = data => ({method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});

async function run(smi, source="f") {
  const id = ++generation;
  const name = $("query").value.trim();
  mode(source);
  $("err").textContent = "";
  $("progress").textContent = source === "byname" ? "Looking up the name…" : "Predicting…";
  $("stereo").classList.remove("show");
  try {
    let hit;
    if (source === "byname") {
      if (!name) throw Error("Enter a molecule name.");
      hit = await api("/resolve?" + new URLSearchParams({name}));
      smi = hit.smiles;
    } else if (source === "sketch") {
      if (!atoms.length) throw Error("Draw a molecule first.");
      smi = (await api("/sketch", post({atoms:atoms.map(a => a.symbol), bonds}))).smiles;
    }
    if (id !== generation) return;
    $("smiles").value = smi;
    $("stereo").classList.toggle("show", /[@\/\\]/.test(smi));
    $("progress").textContent = "Predicting…";
    const [p,n,sub] = await Promise.all([
      api("/predict", post({smiles:smi,top_k:138})),
      api("/neighbours?" + new URLSearchParams({smiles:smi,k:8})),
      SEARCH ? api("/substitutes?" + new URLSearchParams({smiles:smi,k:8})) : null
    ]);
    if (id !== generation) return;
    const example = EXAMPLES.find(pair => pair[1] === smi);
    current = {p,n,sub,hit,smi,title: hit?.title || example?.[0] || p.smiles};
    resetFeedback(p.labels);
    render();
    drawMap();
  } catch (e) {
    if (id === generation) $("err").textContent = e.message + (current ? " Previous prediction retained." : "");
  } finally {
    if (id === generation) $("progress").textContent = "";
  }
}

function resetFeedback(labels) {
  $("feedback").hidden = false;
  $("feedback").open = false;
  $("flagLabel").replaceChildren(...labels.map(({label, probability}) =>
    new Option(label + " · " + (probability * 100).toFixed(1) + "%", label)));
  $("flagIssue").value = "";
  $("flagStatus").textContent = "";
  for (const field of $("flagForm").elements) field.disabled = false;
}

$("flagForm").onchange = () => { $("flagStatus").textContent = ""; };
$("flagForm").onsubmit = async event => {
  event.preventDefault();
  const target = current;
  const label = $("flagLabel").value;
  const issue = $("flagIssue").value;
  for (const field of $("flagForm").elements) field.disabled = true;
  $("flagStatus").textContent = "Sending…";
  try {
    await api("/feedback", post({smiles:target.smi, model:target.p.model, label, issue}));
    if (current === target) {
      $("flagStatus").textContent = "Flag received for " + label + ". The prediction is unchanged.";
      $("flagIssue").value = "";
    }
  } catch (err) {
    if (current === target) $("flagStatus").textContent = "Flag could not be confirmed. " + err.message;
  } finally {
    if (current === target) {
      for (const field of $("flagForm").elements) field.disabled = false;
    }
  }
};

function renderConfidence(c) {
  const box = $("conf");
  box.replaceChildren();
  if (!c) return;
  box.classList.toggle("warn", c.level === "unlike the training data");
  const heading = document.createElement("b");
  heading.textContent = "How much to trust this prediction";
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Training matches" + (c.agreement ? " and model votes" : "");
  details.append(summary);
  if (c.agreement) {
    const names = {chemprop:"Chemprop", shape:"Chemprop + shape", chemeleon:"CheMeleon", openpom:"OpenPOM"};
    for (const [id, label] of Object.entries(c.agreement.first_choices)) {
      const row = document.createElement("div");
      row.textContent = names[id] + " · " + label;
      details.append(row);
    }
  }
  const title = document.createElement("p");
  title.textContent = "Closest " + (c.in_training ? "other " : "") + "training structures by Tanimoto similarity";
  details.append(title);
  for (const neighbour of c.neighbours) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = neighbour.similarity.toFixed(3) + " · " + neighbour.smiles;
    button.title = "Predict this training molecule";
    button.onclick = () => run(neighbour.smiles);
    details.append(button);
  }
  const history = document.createElement("p");
  history.textContent = c.note;
  details.append(history);
  box.append(heading, document.createElement("br"), c.summary, details);
}

function renderIngredients(info) {
  const box = $("ingredients");
  const heading = document.createElement("b");
  heading.textContent = "Ingredient references";
  box.replaceChildren(heading, document.createElement("br"));
  function link(label, url) {
    const a = document.createElement("a");
    a.textContent = label;
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }
  if (info.record) {
    const roles = info.roles.map(r => r === "flavouring" ? "Flavouring agent" : "Fragrance");
    box.append(link(info.record.name, info.record.url), " · " + roles.join(" · "),
               document.createElement("br"), "A listed role does not establish safety or approval.");
  } else if (info.status === "related") {
    box.append("A related structure is listed, but the full InChIKey differs. No role assigned.");
  } else if (info.status === "unavailable") {
    box.append("Could not generate an InChIKey for this input.");
  } else {
    box.append("No flavouring or fragrance match in this snapshot. Coverage is incomplete.");
  }
  box.append(document.createElement("br"), info.source + " · Release " + info.release + " · ",
             link("CC BY 4.0", info.license));
}

function renderTools() {
  const {title, hit, p} = current;
  renderIngredients(p.ingredients);
  $("identity").textContent = title;
  if (hit) {
    const link = document.createElement("a");
    link.textContent = "PubChem CID " + hit.cid;
    link.href = "https://pubchem.ncbi.nlm.nih.gov/compound/" + hit.cid;
    link.target = "_blank";
    link.rel = "noopener";
    $("identity").append(" · ", link);
  }
  const added = pinned.some(x => x.p.smiles === p.smiles);
  $("pin").disabled = added || pinned.length === 3;
  $("pin").textContent = added ? "In comparison" : pinned.length === 3 ? "Comparison full" : "Add to comparison";
  for (const b of document.querySelectorAll("[data-report]")) b.disabled = false;
  renderComparison();
  syncEdits();
}
for (const button of document.querySelectorAll("[data-report]")) {
  button.onclick = async () => {
    const fmt = button.dataset.report;
    const smi = current.p.smiles;
    button.disabled = true;
    button.textContent = "Preparing…";
    try {
      const r = await fetch("/report/" + fmt + "?" + new URLSearchParams({smiles:smi}));
      if (!r.ok) throw Error("Report unavailable. Please retry.");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await r.blob());
      a.download = "odour-profile." + fmt;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    } catch (e) { $("err").textContent = e.message; }
    finally { button.disabled = false; button.textContent = "Download " + fmt.toUpperCase(); }
  };
}
$("pin").onclick = () => {
  if (pinned.length >= 3 || pinned.some(x => x.p.smiles === current.p.smiles)) return;
  pinned.push(current);
  renderTools();
  $("comparison").scrollIntoView({block:"nearest"});
};
$("resetCompare").onclick = () => { pinned.length = 0; renderTools(); };
function renderComparison() {
  $("comparison").hidden = !pinned.length;
  const table = $("matrix");
  table.replaceChildren();
  if (!pinned.length) return;
  $("compareNote").textContent = pinned.length === 1 ? "Predict another molecule above, then add it here. Compare up to three." :
    "Each row compares the same descriptor. Showing the top five from each molecule, ordered by peak probability.";
  const header = table.insertRow();
  header.insertCell().textContent = "Molecule";
  const profiles = [];
  const labels = new Set();
  for (const item of pinned) {
    const cell = header.insertCell();
    const image = document.createElement("img");
    image.src = "/depict?" + new URLSearchParams({smiles:item.p.smiles,size:160,dark:isDark()});
    image.alt = item.p.smiles;
    const remove = document.createElement("button");
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", "Remove " + item.title);
    remove.onclick = () => { pinned.splice(pinned.indexOf(item), 1); renderTools(); };
    cell.append(image, item.title, document.createElement("br"), remove);
    cell.title = item.p.smiles;
    profiles.push(Object.fromEntries(item.p.labels.map(l => [l.label,l.probability])));
    item.p.labels.slice(0,5).forEach(l => labels.add(l.label));
  }
  const peak = label => Math.max(...profiles.map(p => p[label]));
  for (const label of [...labels].sort((a,b) => peak(b)-peak(a))) {
    const row = table.insertRow();
    row.insertCell().textContent = label;
    for (const profile of profiles) {
      const cell = row.insertCell();
      cell.textContent = (100*profile[label]).toFixed(1) + "%";
      cell.style.setProperty("--score", profile[label]*100 + "%");
    }
  }
}

// Neutral atoms with implicit hydrogens. RDKit checks valence on submission.
const board = $("board");
function fitBoard() {
  const height = board.clientWidth < 520 ? 420 : 260;
  board.setAttribute("viewBox", "0 0 700 " + height);
}
new ResizeObserver(fitBoard).observe(board);
let atoms = [], bonds = [], active = -1, erasing = false, start = null;
const historyStack = [];
function snapshot() {
  if (historyStack.length >= 100) historyStack.shift();
  historyStack.push(JSON.stringify({atoms,bonds,active}));
}
function paint() {
  $("undo").disabled = !historyStack.length;
  $("erase").setAttribute("aria-pressed",erasing);
  board.replaceChildren();
  function shape(tag,attrs,content="") {
    const el = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
    el.textContent = content;
    board.append(el);
  }
  bonds.forEach(([a,b,count],i) => {
    const u=atoms[a], v=atoms[b], dx=v.x-u.x, dy=v.y-u.y, len=Math.hypot(dx,dy) || 1;
    for (let j=0;j<count;j++) {
      const off=5*(j-(count-1)/2)/len;
      shape("line",{x1:u.x-dy*off,y1:u.y+dx*off,x2:v.x-dy*off,y2:v.y+dx*off,stroke:"currentColor","stroke-width":2});
    }
    shape("line",{x1:u.x,y1:u.y,x2:v.x,y2:v.y,stroke:"transparent","stroke-width":18,"data-bond":i});
  });
  atoms.forEach(({x,y,symbol},i) => {
    shape("circle",{cx:x,cy:y,r:15,fill:"var(--surface-1)",stroke:i===active?"var(--series-1)":"var(--axis)","stroke-width":i===active?3:1,"data-atom":i});
    shape("text",{x,y:y+5,"text-anchor":"middle",fill:"currentColor","pointer-events":"none"},symbol);
  });
}
function join(a,b) {
  const old = bonds.find(pair => pair.slice(0,2).includes(a) && pair.slice(0,2).includes(b));
  if (old) old[2] = +$("order").value;
  else bonds.push([a,b,+$("order").value]);
}
board.onpointerdown = e => {
  if (!e.isPrimary) return;
  start = e.target.dataset.atom ?? "";
  board.setPointerCapture(e.pointerId);
};
board.onpointercancel = () => { start = null; };
board.onpointerup = e => {
  if (start === null || !e.isPrimary) return;
  const from = start;
  start = null;
  const pos = new DOMPoint(e.clientX,e.clientY).matrixTransform(board.getScreenCTM().inverse());
  if (pos.x < 0 || pos.x > 700 || pos.y < 0 || pos.y > board.viewBox.baseVal.height) return;
  const x = Math.min(682,Math.max(18,pos.x)), y = Math.min(board.viewBox.baseVal.height-18,Math.max(18,pos.y));
  const idx = atoms.findIndex(a => Math.hypot(a.x-x,a.y-y) <= 17);
  const bi = document.elementFromPoint(e.clientX,e.clientY)?.dataset.bond;
  if (idx >= 0) {
    if (erasing) {
      snapshot();
      atoms.splice(idx,1);
      bonds = bonds.filter(([a,b]) => a!==idx && b!==idx).map(([a,b,k]) => [a-(a>idx),b-(b>idx),k]);
      active = -1;
    } else {
      if (from !== "" && +from !== idx) { snapshot(); join(+from,idx); }
      active = idx;
    }
  } else if (bi !== undefined && from === "") {
    snapshot();
    if (erasing) bonds.splice(+bi,1);
    else bonds[bi][2] = +$("order").value;
  } else if (!erasing && atoms.length < 100) {
    snapshot();
    if (from !== "") active = +from;
    atoms.push({x,y,symbol:$("element").value});
    if (active >= 0) join(active,atoms.length-1);
    active = atoms.length-1;
  }
  paint();
};
$("undo").onclick = () => { if (historyStack.length) ({atoms,bonds,active}=JSON.parse(historyStack.pop())); paint(); };
$("clear").onclick = () => { snapshot(); atoms=[]; bonds=[]; active=-1; erasing=false; paint(); };
$("erase").onclick = () => { erasing=!erasing; paint(); };
$("ring").onclick = () => {
  snapshot(); atoms=[]; bonds=[];
  for (let i=0;i<6;i++) {
    const angle = i*Math.PI/3;
    atoms.push({x:350+85*Math.cos(angle),y:130+85*Math.sin(angle),symbol:"C"});
    bonds.push([i,(i+1)%6,1+i%2]);
  }
  active=0; erasing=false; paint();
};
paint();
