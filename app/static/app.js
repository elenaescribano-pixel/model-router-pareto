const $ = (id) => document.getElementById(id);
const percent = (v) => `${(v * 100).toFixed(1).replace(".0", "")}%`;
const usd = (v) => `$${v.toFixed(2)}`;
const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
const CATEGORY = {
  extraction: "Structured extraction", sql_analysis: "SQL and data analysis",
  support_triage: "Support triage", policy_qa: "Policy and compliance QA",
};
const state = { summary: null, sweep: [], policies: [], tasks: [], selected: null };

async function api(path, options) {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
  return response.status === 204 ? null : response.json();
}
const post = (path, body) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// All text goes through textContent, so recorded model output can never inject markup.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
function svg(tag, attributes = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
function fillTable(table, headers, rows) {
  const head = el("tr", {}, ...headers.map((h) => el("th", { textContent: h, scope: "col" })));
  const body = rows.map(([first, ...rest]) =>
    el("tr", {}, el("th", { textContent: first, scope: "row" }), ...rest.map((v) => el("td", { textContent: v }))));
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, ...body));
}

function showTooltip(target, title, m) {
  const tip = $("tooltip");
  tip.replaceChildren(
    el("strong", { textContent: `${percent(m.quality)} quality, ${usd(m.cost_per_1k)} per 1k` }),
    el("span", { textContent: `${title}. P95 ${seconds(m.p95_latency_ms)}` }),
  );
  tip.hidden = false;
  const box = target.getBoundingClientRect();
  const left = Math.min(innerWidth - tip.offsetWidth - 8, Math.max(8, box.left + box.width / 2 - tip.offsetWidth / 2));
  tip.style.left = `${left}px`;
  tip.style.top = `${box.top > tip.offsetHeight + 12 ? box.top - tip.offsetHeight - 8 : box.bottom + 8}px`;
}

function drawPareto() {
  const width = Math.max(340, $("pareto").clientWidth), height = width < 600 ? 340 : 420;
  const pad = { left: 52, right: 28, top: 28, bottom: 46 };
  const { small, frontier, models } = state.summary;
  const others = models.filter((m) => m.id !== small && m.id !== frontier);
  const all = [...state.policies.map((p) => p.metrics), ...state.sweep, ...others];
  const maxCost = Math.max(...all.map((m) => m.cost_per_1k)) * 1.15;
  const minQuality = Math.max(0, Math.floor(Math.min(...all.map((m) => m.quality)) * 10 - 1) / 10);
  const x = (v) => pad.left + (v / maxCost) * (width - pad.left - pad.right);
  const y = (v) => height - pad.bottom - ((v - minQuality) / (1.05 - minQuality)) * (height - pad.top - pad.bottom);
  const maxLatency = Math.max(...all.map((m) => m.p95_latency_ms));
  const radius = (ms) => Math.max(6, 26 * Math.sqrt(ms / maxLatency));
  const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Quality against cost for each policy. The table below has the same values." });

  for (let q = minQuality; q <= 1.001; q += 0.1) {
    chart.append(svg("line", { class: "grid", x1: pad.left, x2: width - pad.right, y1: y(q), y2: y(q) }));
    chart.append(svg("text", { x: pad.left - 8, y: y(q) + 4, "text-anchor": "end" }, percent(q)));
  }
  const step = [0.1, 0.25, 0.5, 1, 2, 5, 10].find((s) => maxCost / s <= 7) ?? 20;
  for (let c = 0; c <= maxCost; c += step)
    chart.append(svg("text", { x: x(c), y: height - pad.bottom + 20, "text-anchor": "middle" }, usd(c)));
  chart.append(svg("text", { x: width - pad.right, y: height - 6, "text-anchor": "end" }, "Cost per 1,000 requests (USD)"));
  chart.append(svg("text", { x: 4, y: 14 }, "Tasks passed"));

  chart.append(svg("polyline", {
    points: state.sweep.map((m) => `${x(m.cost_per_1k)},${y(m.quality)}`).join(" "),
    fill: "none", stroke: "var(--sweep)", "stroke-width": 2, "stroke-linejoin": "round",
  }));
  const marks = [
    ...others.map((m) => ({ label: m.label, m, color: "var(--other)" })),
    ...state.policies.map((p) => ({ label: p.id === "always_frontier" && state.summary.frontier_is_assumed ? `${p.label} (assumed)` : p.label, m: p.metrics, color: "var(--policy)" })),
  ].sort((a, b) => b.m.p95_latency_ms - a.m.p95_latency_ms);
  for (const { m, color } of marks)
    chart.append(svg("circle", {
      cx: x(m.cost_per_1k), cy: y(m.quality), r: radius(m.p95_latency_ms),
      fill: color, "fill-opacity": 0.72, stroke: "var(--surface)", "stroke-width": 2,
    }));
  const placed = [];
  for (const { label, m } of marks) {
    const r = radius(m.p95_latency_ms), half = label.length * 3.9;
    const cx = Math.min(width - half - 4, Math.max(pad.left + half, x(m.cost_per_1k)));
    const free = (py) => py > 12 && py < height - pad.bottom && placed.every((q) => Math.abs(q.py - py) > 16 || Math.abs(q.cx - cx) > q.half + half);
    const options = [y(m.quality) + r + 16, y(m.quality) - r - 8, y(m.quality) + r + 34, y(m.quality) - r - 26];
    const py = options.find(free) ?? options[0];
    placed.push({ cx, py, half });
    chart.append(svg("text", { class: "name", x: cx, y: py, "text-anchor": "middle" }, label));
  }
  for (const { label, m } of marks) {
    const hit = svg("circle", {
      class: "hit", cx: x(m.cost_per_1k), cy: y(m.quality), r: Math.max(14, radius(m.p95_latency_ms)), tabindex: 0, role: "img",
      "aria-label": `${label}: ${percent(m.quality)} quality, ${usd(m.cost_per_1k)} per 1,000 requests, P95 ${seconds(m.p95_latency_ms)}`,
    });
    for (const type of ["pointerenter", "focus"]) hit.addEventListener(type, () => showTooltip(hit, label, m));
    for (const type of ["pointerleave", "blur"]) hit.addEventListener(type, () => { $("tooltip").hidden = true; });
    chart.append(hit);
  }
  $("pareto").replaceChildren(chart);

  const legend = [["Policy", "--policy", ""], ["ML router at every threshold", "--sweep", "path"]];
  if (others.length) legend.push(["Other recorded model", "--other", ""]);
  $("legend").replaceChildren(...legend.map(([text, color, cls]) => {
    const item = el("span", { textContent: text, className: cls });
    item.style.setProperty("--key", `var(${color})`);
    return item;
  }));
}

async function loadPolicies() {
  const threshold = Number($("threshold").value);
  $("threshold-value").textContent = threshold.toFixed(2);
  const answer = await api(`/policies?threshold=${threshold}`);
  if (Number($("threshold").value) !== answer.threshold) return; // a newer request is on its way
  state.policies = answer.policies;
  drawPareto();
  fillTable($("policy-table"),
    ["Policy", "Tasks passed", "95% interval", "Cost per 1k", "P95 latency", "To small model", "Pareto optimal"],
    state.policies.map(({ label, metrics: m, on_frontier }) => [
      label, percent(m.quality), `${percent(m.quality_low)} to ${percent(m.quality_high)}`,
      usd(m.cost_per_1k), seconds(m.p95_latency_ms), percent(m.small_share), on_frontier ? "Yes" : "No",
    ]));
}

async function loadSimulation() {
  const share = Number($("share").value) / 100;
  $("share-value").textContent = percent(share);
  const result = await api(`/simulate?small_share=${share}`);
  if (Number($("share").value) / 100 !== share) return;
  fillTable($("sim-table"), ["How the share is chosen", "Tasks passed", "Cost per 1k", "P95 latency"],
    [["At random", result.random], ["By router confidence", result.guided]].map(([label, m]) =>
      [label, percent(m.quality), usd(m.cost_per_1k), seconds(m.p95_latency_ms)]));
  const gap = (result.guided.quality - result.random.quality) * 100;
  $("sim-text").textContent = Math.abs(gap) < 0.05
    ? "At this share the router and a random split pass the same number of tasks."
    : `At this share the router passes ${Math.abs(gap).toFixed(1)} points ${gap > 0 ? "more" : "fewer"} than a random split.`;
}

async function loadScenarios() {
  const rows = await api("/scenarios");
  $("scenarios").replaceChildren(...rows.map((row) => {
    const open = el("button", { className: "quiet", textContent: "Load", ariaLabel: `Load ${row.name}` });
    const remove = el("button", { className: "quiet", textContent: "Delete", ariaLabel: `Delete ${row.name}` });
    open.onclick = () => { $("share").value = row.small_share * 100; loadSimulation(); };
    remove.onclick = async () => { await api(`/scenarios/${row.id}`, { method: "DELETE" }); loadScenarios(); };
    return el("li", {}, `${row.name}: ${percent(row.small_share)} to the small model `, open, remove);
  }));
}

function answerPanel(title, row) {
  const verdict = el("span", { className: row.passed ? "pass" : "fail", textContent: row.passed ? "✓ Passed" : "✗ Failed" });
  return el("div", {},
    el("h3", { textContent: title }), verdict,
    el("pre", { textContent: row.output, tabIndex: 0 }),
    el("p", { className: "note", textContent: row.reason }),
    el("p", { className: "note", textContent: `${seconds(row.latency_ms)}, ${usd(row.cost_usd * 1000)} per 1k` }));
}
function showTask(task) {
  state.selected = task.id;
  for (const button of $("task-list").querySelectorAll("button")) button.setAttribute("aria-current", button.dataset.id === task.id);
  const { summary } = state;
  const smallLabel = summary.models.find((m) => m.id === summary.small).label;
  const frontierLabel = summary.frontier_is_assumed ? "Reference answer (assumed ceiling)" : summary.models.find((m) => m.id === summary.frontier).label;
  $("task-detail").replaceChildren(
    el("h3", { textContent: `${task.id}: ${task.title}` }),
    el("p", { className: "note", textContent: `Router confidence in the small model: ${percent(task.confidence)}` }),
    el("pre", { textContent: task.prompt, tabIndex: 0 }),
    el("div", { className: "answers" }, answerPanel(smallLabel, task.small), answerPanel(frontierLabel, task.frontier)));
}
async function loadTasks() {
  const query = new URLSearchParams({ only_failures: $("only-failures").checked });
  if ($("category").value) query.set("category", $("category").value);
  state.tasks = await api(`/tasks?${query}`);
  $("task-list").replaceChildren(...state.tasks.map((task) => {
    const button = el("button", {}, `${task.small.passed ? "✓" : "✗"} ${task.title}`, el("small", { textContent: CATEGORY[task.category] }));
    button.dataset.id = task.id;
    button.onclick = () => showTask(task);
    return el("li", {}, button);
  }));
  const current = state.tasks.find((t) => t.id === state.selected) ?? state.tasks[0];
  if (current) showTask(current);
  else $("task-detail").replaceChildren(el("p", { textContent: "No tasks match these filters." }));
}

async function start() {
  [state.summary, state.sweep] = await Promise.all([api("/summary"), api("/sweep")]);
  const { summary } = state;
  if (summary.frontier_is_assumed) {
    $("notice").hidden = false;
    $("notice").textContent = "Small model results are measured. The frontier model is an assumed ceiling: reference answers with list prices and a fixed latency formula. Run a live benchmark to replace it with measurements.";
  }
  const smallId = summary.small;
  fillTable($("category-table"), ["Category", "Tasks", "Small model passed"],
    summary.categories.map((c) => [CATEGORY[c.category], c.tasks, percent(c.pass_rate[smallId])]));
  $("category").append(...summary.categories.map((c) => new Option(CATEGORY[c.category], c.category)));
  if (summary.break_even_error_cost !== null)
    $("economics").textContent = `Break-even: if one wrong answer costs more than $${summary.break_even_error_cost.toFixed(4)}, Always Frontier is cheaper overall than Always Small. At $${summary.error_cost} per error, the recommended threshold is ${summary.recommended_threshold.toFixed(2)}.`;
  const { model, training_size, scores, benchmark_roc_auc } = summary.router;
  $("router-quality").textContent = `How far to trust the ML router: ${model}, trained on ${training_size} separate tasks. ROC AUC is ${scores[model].familiar_roc_auc.toFixed(2)} on familiar templates, ${scores[model].unseen_roc_auc.toFixed(2)} on unseen templates and ${benchmark_roc_auc.toFixed(2)} on this benchmark, where 0.50 is chance.`;
  $("footer").textContent = `Cost basis. ${summary.models.map((m) => `${m.label}: ${m.price_note}`).join(". ")}.`;
  await Promise.all([loadPolicies(), loadSimulation(), loadTasks(), loadScenarios()]);
}

const fail = (error) => { $("notice").hidden = false; $("notice").textContent = `Could not load data. ${error.message}. Reload the page to try again.`; };
$("threshold").oninput = () => loadPolicies().catch(fail);
$("share").oninput = () => loadSimulation().catch(fail);
$("category").onchange = $("only-failures").onchange = () => loadTasks().catch(fail);
$("scenario-form").onsubmit = async (event) => {
  event.preventDefault();
  try {
    await post("/scenarios", { name: $("scenario-name").value, small_share: Number($("share").value) / 100 });
    $("scenario-name").value = "";
    await loadScenarios();
  } catch (error) { fail(error); }
};
$("route-form").onsubmit = async (event) => {
  event.preventDefault();
  try {
    const answer = await post("/route", { prompt: $("prompt").value, threshold: Number($("threshold").value) });
    const label = (id) => state.summary.models.find((m) => m.id === id).label;
    const signals = answer.heuristic_signals.length ? ` (${answer.heuristic_signals.join(", ")})` : "";
    $("route-result").textContent = `ML router: ${label(answer.ml_target)}, with ${percent(answer.ml_confidence)} confidence in the small model. Heuristic router: ${label(answer.heuristic_target)}, complexity ${answer.heuristic_score}${signals}.`;
  } catch (error) { fail(error); }
};
let resizing;
addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(() => state.policies.length && drawPareto(), 100); });
start().catch(fail);
