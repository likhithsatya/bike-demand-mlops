const $ = (id) => document.getElementById(id);
const make = (tag, text) => { const e = document.createElement(tag); if (text != null) e.textContent = text; return e; };
const svg = (tag, attrs, text) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
let key = "";

async function api(path, body) {
  const options = body ? { method: "POST", body: JSON.stringify(body) } : {};
  const response = await fetch(path, { ...options, headers: { "Content-Type": "application/json", ...(key && { "X-API-Key": key }) } });
  if (response.status === 401 && (key = prompt("This server needs an API key.") || "")) return api(path, body);
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Check the values and try again.");
  return result;
}

$("predict").onsubmit = async (event) => {
  event.preventDefault();
  const button = event.target.querySelector("button"), values = Object.fromEntries(new FormData(event.target));
  for (const name of ["temp", "hum", "windspeed"]) values[name] = +values[name];
  button.disabled = true;
  try {
    const r = await api("predict", values);
    $("result").textContent = `About ${r.rentals.toLocaleString("en-US")} rentals, from model version ${r.version}.`;
  } catch (error) { $("result").textContent = error.message; }
  button.disabled = false;
};

function chart(replay) {
  const lines = [["Never retrained", "var(--a)", "never", "mae"], ["Retrained when error rises", "var(--c)", "when error rises", "mae"], ["Repeating last week", "var(--b)", "never", "baseline_mae"]];
  const W = 820, H = 300, L = 48, B = 28, months = replay.never, top = Math.ceil(Math.max(...lines.flatMap(([, , p, f]) => replay[p].map((m) => m[f]))) / 500) * 500;
  const x = (i) => L + (i * (W - L - 12)) / (months.length - 1), y = (v) => 10 + (1 - v / top) * (H - B - 10);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": lines.map(([name, , p, f]) => `${name}: ${Math.round(replay[p].reduce((s, m) => s + m[f], 0) / months.length)} average error`).join(". ") });
  for (let v = 0; v <= top; v += 500) root.append(svg("line", { x1: L, x2: W, y1: y(v), y2: y(v), stroke: "var(--line)" }), svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toLocaleString("en-US")));
  months.forEach((m, i) => root.append(svg("text", { x: x(i), y: H - 6, "text-anchor": "middle" }, new Date(m.month + "-15").toLocaleString("en-US", { month: "short" }))));
  for (const [name, color, policy, field] of lines) {
    root.append(svg("polyline", { points: replay[policy].map((m, i) => `${x(i)},${y(m[field])}`).join(" "), fill: "none", stroke: color, "stroke-width": 2.5 }));
    replay[policy].forEach((m, i) => { const dot = svg("circle", { cx: x(i), cy: y(m[field]), r: 4, fill: color }); dot.append(svg("title", {}, `${name}, ${m.month}: ${m[field]}`)); root.append(dot); });
    const item = make("span"), swatch = make("i");
    swatch.style.background = color;
    item.append(swatch, name);
    $("legend").append(item);
  }
  $("chart").append(root);
}

api("replay").then((r) => (r.never ? chart(r) : $("chart").append(make("p", "Run python -m demand.replay to create this chart."))));
api("model").then((models) => {
  const head = make("tr");
  ["Version", "Trained until", "Error on its last 28 days", ""].forEach((h) => head.append(make("th", h)));
  $("models").append(head);
  for (const m of models) { const row = make("tr"); [m.version, m.trained_until, Math.round(m.holdout_mae), m.serving ? "Serving" : ""].forEach((v) => row.append(make("td", v))); $("models").append(row); }
  const next = new Date(models[0].trained_until + "T12:00");
  next.setDate(next.getDate() + 2);
  $("predict").elements.day.value = next.toISOString().slice(0, 10);
});
