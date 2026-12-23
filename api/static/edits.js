let editSource = null, editToken = 0, editResponse = null;
function setupEdits(labels) {
  for (const id of ["more","less"]) {
    $(id).add(new Option("No preference", ""));
    for (const label of [...labels].sort()) $(id).add(new Option(label.replaceAll("_"," "), label));
    $(id).onchange = resetEdits;
  }
  $("more").value = "fruity";
  $("less").value = "phenolic";
  if (current) syncEdits();
}
function resetEdits() {
  editToken++;
  editResponse = null;
  $("edit-results").replaceChildren();
  $("edit-status").textContent = "";
  $("find-edits").disabled = false;
}
function syncEdits() {
  if (!$("more").options.length) return;
  $("edit-card").hidden = false;
  $("edit-source").textContent = current.title;
  if (editSource !== current.p.smiles) {
    resetEdits();
    editSource = current.p.smiles;
  } else if (editResponse) {
    showEdits(editResponse);
  }
}
$("edit-form").onsubmit = async e => {
  e.preventDefault();
  resetEdits();
  const ticket = editToken;
  const more = $("more").value, less = $("less").value;
  const status = $("edit-status");
  if (!more && !less) { status.textContent = "Choose at least one descriptor."; return; }
  if (more === less) { status.textContent = "Choose different descriptors for more and less."; return; }
  $("find-edits").disabled = true;
  status.textContent = "Scoring nearby structures with the full model…";
  try {
    const result = await api("/edits", post({smiles:editSource,more:more?[more]:[],less:less?[less]:[],k:6}));
    if (ticket !== editToken) return;
    editResponse = result;
    showEdits(result);
  } catch (error) {
    if (ticket === editToken) status.textContent = error.message;
  } finally {
    if (ticket === editToken) $("find-edits").disabled = false;
  }
};
function showEdits(r) {
  const root = $("edit-results");
  root.replaceChildren();
  const count = "Scored " + r.scored + " of " + r.generated + " unique edits. ";
  $("edit-status").textContent = !r.generated ? "No supported edits for this structure." :
    count + (r.matched ? "Showing " + r.candidates.length + " of " + r.matched +
      " matches, ranked by mean improvement in percentage points." :
      "None improved every target by at least 0.1 percentage point. Try removing one preference.");
  for (const hit of r.candidates) {
    const row = document.createElement("article");
    const make = (tag, text, parent=row) => {
      const element = document.createElement(tag);
      element.textContent = text;
      parent.append(element);
      return element;
    };
    const image = make("img","");
    image.alt = "Edited structure of " + hit.smiles;
    image.src = "/depict?" + new URLSearchParams({smiles:hit.smiles,site:hit.site,size:195,dark:isDark()});
    const body = make("div","");
    make("strong",hit.change,body);
    make("code",hit.smiles,body);
    for (const [label,before] of Object.entries(r.before)) {
      const metric = make("div","",body);
      metric.className="edit-metric";
      const percent = v => (v*100).toFixed(1) + "%";
      make("span",label.replaceAll("_"," "),metric);
      make("span",percent(before)+" → "+percent(hit.after[label]),metric);
      const delta = hit.delta[label];
      make("b",(delta>0?"+":"")+(delta*100).toFixed(1)+" pp",metric);
    }
    const info = "Structure similarity " + hit.similarity.toFixed(2) + " · " +
      (hit.in_dataset ? "In catalog" : "Outside catalog") +
      (hit.confidence ? " · " + hit.confidence.level : "");
    make("p",info,body).className="sub";
    const view = make("button","View prediction",body);
    view.onclick = () => {
      $("smiles").value = hit.smiles;
      run(hit.smiles);
      window.scrollTo({top:0,behavior:"smooth"});
    };
    root.append(row);
  }
}
