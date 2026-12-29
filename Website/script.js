// Fields shown on the form, grouped. "model: true" = counts toward the minimum-fields rule.
const GROUPS = [
  { title: "Brand & build", fields: [
    { name: "Company",  label: "Company",          ico: "🏷️", hint: "e.g. Dell",          model: true },
    { name: "Product",  label: "Product",          ico: "📦", hint: "e.g. Inspiron 3567", model: false, optional: true },
    { name: "TypeName", label: "Type",             ico: "🧳", hint: "e.g. Notebook",      model: true },
    { name: "OpSys",    label: "Operating system", ico: "🪟", hint: "e.g. Windows 10",    model: true },
    { name: "Weight",   label: "Weight",           ico: "⚖️", hint: "e.g. 2.2kg",         model: true },
  ]},
  { title: "Display", fields: [
    { name: "Inches",           label: "Screen size (in)",  ico: "📏", hint: "e.g. 15.6",              model: true },
    { name: "ScreenResolution", label: "Screen resolution", ico: "🖥️", hint: "e.g. Full HD 1920x1080", model: true },
  ]},
  { title: "Performance", fields: [
    { name: "Cpu",    label: "CPU",     ico: "⚡", hint: "e.g. Intel Core i5 2.5GHz", model: true },
    { name: "Ram",    label: "RAM",     ico: "🧠", hint: "e.g. 8GB",                  model: true },
    { name: "Memory", label: "Storage", ico: "💾", hint: "e.g. 256GB SSD",            model: true },
    { name: "Gpu",    label: "GPU",     ico: "🎮", hint: "e.g. Intel HD Graphics",    model: true },
  ]},
];
const ALL_FIELDS = GROUPS.flatMap((g) => g.fields);

let MIN_FIELDS = 3;
const $ = (id) => document.getElementById(id);
const inr = (x) => "INR " + Math.round(x).toLocaleString("en-IN");

function el(tag, attrs = {}, text = "") {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
}

// ---------- build the form ----------
async function init() {
  let data;
  try {
    const res = await fetch("/api/options");
    data = await res.json();
  } catch (e) {
    $("error").textContent = "Cannot reach the server. Start it with 'python app.py' and open http://127.0.0.1:5000";
    return;
  }
  MIN_FIELDS = data.min_fields;
  $("minFields").textContent = MIN_FIELDS;

  const box = $("fields");
  for (const g of GROUPS) {
    box.appendChild(el("div", { class: "group-title" }, g.title));
    const grid = el("div", { class: "grid" });
    for (const f of g.fields) {
      // <input list> = pick from the dropdown OR type anything
      const label = el("label", { class: "field" });
      const span = el("span");
      span.appendChild(el("span", { class: "ico" }, f.ico));
      span.appendChild(document.createTextNode(f.label));
      if (f.optional) span.appendChild(el("em", {}, "optional"));
      label.appendChild(span);

      const input = el("input", { type: "text", name: f.name, list: "dl-" + f.name,
                                  placeholder: f.hint, autocomplete: "off" });
      input.addEventListener("input", () => { input.classList.toggle("filled", input.value.trim() !== ""); updateCounter(); });
      label.appendChild(input);

      const dl = el("datalist", { id: "dl-" + f.name });
      for (const v of (data.options[f.name] || [])) dl.appendChild(el("option", { value: v }));
      label.appendChild(dl);
      grid.appendChild(label);
    }
    box.appendChild(grid);
  }
  updateCounter();
}

function filledModelFields() {
  return ALL_FIELDS.filter((f) => f.model && document.querySelector(`[name="${f.name}"]`).value.trim() !== "").length;
}

function updateCounter() {
  const n = filledModelFields();
  $("counter").textContent = `${n} / ${MIN_FIELDS} required fields filled`;
  $("progressTop").classList.toggle("ok", n >= MIN_FIELDS);
  $("barFill").style.width = Math.min(100, (n / MIN_FIELDS) * 100) + "%";
}

// ---------- submit ----------
$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("error").textContent = "";

  if (filledModelFields() < MIN_FIELDS) {
    $("error").textContent = `Please fill at least ${MIN_FIELDS} fields (Product doesn't count).`;
    return;
  }

  const payload = {};
  new FormData($("form")).forEach((v, k) => { payload[k] = v; });

  const btn = $("submitBtn");
  btn.disabled = true;
  btn.textContent = "Crunching numbers...";
  showSkeleton();
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      $("results").classList.add("hidden");
      $("error").textContent = data.error || "Something went wrong.";
      return;
    }
    render(data);
  } catch (err) {
    $("results").classList.add("hidden");
    $("error").textContent = "Request failed. Is the server running?";
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict & Recommend";
  }
});

$("resetBtn").addEventListener("click", () => {
  $("form").reset();
  document.querySelectorAll("input.filled").forEach((i) => i.classList.remove("filled"));
  $("error").textContent = "";
  $("results").classList.add("hidden");
  updateCounter();
});

function showSkeleton() {
  const p = $("prediction");
  p.textContent = "";
  const sk = el("div", { class: "skeleton" });
  for (let i = 0; i < 3; i++) sk.appendChild(el("div", { class: "sk" }));
  p.appendChild(sk);
  $("matches").textContent = "";
  $("matchNote").textContent = "";
  $("search").textContent = "";
  $("results").classList.remove("hidden");
}

// animate a number counting up
function countUp(node, target) {
  const start = performance.now(), dur = 900;
  const tick = (now) => {
    const t = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - t, 3);
    node.textContent = inr(target * eased);
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ---------- render results ----------
function render(d) {
  // prediction
  const p = $("prediction");
  p.textContent = "";
  if (d.prediction) {
    const wrap = el("div", { class: "price-wrap" });
    const price = el("div", { class: "price gradient-text" }, inr(0));
    wrap.appendChild(price);
    wrap.appendChild(el("p", { class: "muted" }, "estimated price"));
    p.appendChild(wrap);
    countUp(price, d.prediction.mean);

    const { low, high, mean } = d.prediction;
    const pos = high > low ? ((mean - low) / (high - low)) * 100 : 50;
    const range = el("div", { class: "range" });
    const track = el("div", { class: "range-track" });
    track.appendChild(el("div", { class: "range-fill" }));
    const dot = el("div", { class: "range-dot" });
    dot.style.left = pos + "%";
    track.appendChild(dot);
    range.appendChild(track);
    const labels = el("div", { class: "range-labels" });
    labels.appendChild(el("span", {}, "Low " + inr(low)));
    labels.appendChild(el("span", {}, "High " + inr(high)));
    range.appendChild(labels);
    p.appendChild(range);

    for (const c of d.prediction.unseen)
      p.appendChild(el("p", { class: "warn" }, `Your ${c} value was not seen in training data; it adds no information.`));
  } else {
    p.appendChild(el("p", { class: "warn" }, "Too little information for a price estimate."));
  }
  for (const w of d.warnings) p.appendChild(el("p", { class: "warn" }, w));

  // matches
  $("matchNote").textContent = d.match_note || "";
  const m = $("matches");
  m.textContent = "";
  d.matches.forEach((r, i) => {
    const card = el("div", { class: "match" });
    card.appendChild(el("div", { class: "rank" }, "#" + (i + 1)));
    card.appendChild(el("h3", {}, `${r.company || ""} ${r.product || ""}`));
    card.appendChild(el("div", { class: "price-tag" }, inr(r.price)));

    const sim = el("div", { class: "sim" });
    sim.appendChild(el("span", {}, "Similarity"));
    sim.appendChild(el("span", {}, Math.round(r.similarity * 100) + "%"));
    card.appendChild(sim);
    const bar = el("div", { class: "bar" });
    const fill = el("i");
    bar.appendChild(fill);
    card.appendChild(bar);
    setTimeout(() => { fill.style.width = Math.round(r.similarity * 100) + "%"; }, 50);

    const dl = el("dl");
    const rows = [["Type", r.type], ["Screen", r.inches ? r.inches + " in" : null], ["Weight", r.weight],
                  ["RAM", r.ram], ["Storage", r.memory], ["CPU", r.cpu], ["GPU", r.gpu]];
    for (const [k, v] of rows) { dl.appendChild(el("dt", {}, k)); dl.appendChild(el("dd", {}, v || "n/a")); }
    card.appendChild(dl);

    card.appendChild(el("p", { class: "muted small" }, "Dataset price (recorded, not live)"));
    const links = el("div", { class: "links" });
    links.appendChild(el("a", { href: r.amazon, target: "_blank", rel: "noopener" }, "Amazon India"));
    links.appendChild(el("a", { href: r.flipkart, target: "_blank", rel: "noopener" }, "Flipkart"));
    card.appendChild(links);
    m.appendChild(card);
  });

  // search links
  const s = $("search");
  s.textContent = "";
  if (d.search) {
    s.appendChild(el("div", { class: "phrase" }, d.search.phrase));
    const links = el("div", { class: "search-links" });
    links.appendChild(el("a", { href: d.search.amazon, target: "_blank", rel: "noopener" }, "Amazon India"));
    links.appendChild(el("a", { href: d.search.flipkart, target: "_blank", rel: "noopener" }, "Flipkart"));
    s.appendChild(links);
  } else {
    s.appendChild(el("p", { class: "muted" }, "No search link generated."));
  }

  $("results").classList.remove("hidden");
  $("results").scrollIntoView({ behavior: "smooth" });
}

init();