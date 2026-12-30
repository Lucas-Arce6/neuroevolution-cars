// La página que rodea la carrera: el idioma, la espera, los botones, lo pintado en el pasto, la red del
// que va primero y la tira de generaciones. La carrera (Python) corre adentro del iframe y solo dibuja
// la pista; se hablan por variables de su ventana (la clase Page de web/main.py). Publicada, arriba lleva
// la barra del portfolio (frame.js), que cambia el idioma y pone la grabación mientras Python carga.
"use strict";

const LANG_KEY = "demo-lang";
const GIVE_UP_MS = 60000; // si en un minuto no arrancó, se dice y se ofrece el README
const SCREEN = { width: 940, height: 800 }; // la pista que dibuja Python (autos/config.py)
const TOP_LAPS = 5.5; // hasta dónde llega la tira: el mejor del entrenamiento dio 5,25 vueltas
const CARS = 200;
const SETTLE_MS = 160; // si se arrastra por varias generaciones, se pide recién donde frena
// Cómo se ven los pesos, igual que en autos/render_race.py.
const WEIGHT_FULL = 2.5;
const EDGE = { width: [0.6, 4.4], alpha: [0.18, 0.9] };
const COLORS = { adds: "#257de0", takes: "#c8661a", panel: [236, 239, 241], blue: [37, 125, 224], orange: [200, 102, 26] };

const WORDS = {
  en: {
    generation: (g) => `Generation ${g}`,
    racing: (n) => `${n} of ${CARS} still racing`,
    out: "Everyone is out",
    timeUp: (n) => `Time's up, with ${n} still racing`,
    start: "Its 200 cars, about to start",
    got: (g, lapped, best) =>
      `Generation ${g}: ${lapped ? `${lapped} of ${CARS}` : "no car"} finished a lap. The best one drove ${best} ${best === "1.0" ? "lap" : "laps"}.`,
    unseen: (g) => `Generation ${g}: new, it has never raced before.`,
    laps: (n) => (n === 1 ? "1 lap" : `${n} laps`),
    pause: "Pause",
    go: "Go on",
    sees: ["left", "front left", "front", "front right", "right", "its speed"],
    wheel: "Wheel",
    gas: "Gas",
    turns: ["left", "right"],
    straight: "straight",
    failed: "The demo didn't start in this browser. ",
    recording: "Watch the recording on GitHub",
    other: "En español",
  },
  es: {
    generation: (g) => `Generación ${g}`,
    racing: (n) => (n === 1 ? `Sigue 1 de ${CARS}` : `Siguen ${n} de ${CARS}`),
    out: "Quedaron todos afuera",
    timeUp: (n) => (n === 1 ? "Se acabó el tiempo, y seguía 1" : `Se acabó el tiempo, y seguían ${n}`),
    start: "Sus 200 autos, por largar",
    got: (g, lapped, best) =>
      `Generación ${g}: ${lapped ? `${lapped} de ${CARS} ${lapped === 1 ? "completó" : "completaron"}` : "ningún auto completó"} una vuelta. El mejor hizo ${best.replace(".", ",")} ${best === "1.0" ? "vuelta" : "vueltas"}.`,
    unseen: (g) => `Generación ${g}: es nueva, nunca corrió.`,
    laps: (n) => (n === 1 ? "1 vuelta" : `${n} vueltas`),
    pause: "Pausa",
    go: "Seguir",
    sees: ["izquierda", "adelante izq.", "adelante", "adelante der.", "derecha", "su velocidad"],
    wheel: "Volante",
    gas: "Acelerador",
    turns: ["izq.", "der."],
    straight: "derecho",
    failed: "La demo no arrancó en este navegador. ",
    recording: "Mirá la grabación en GitHub",
    other: "In English",
  },
};

const $ = (id) => document.getElementById(id);
const frame = $("demo");
const pick = $("pick");
const chart = $("chart");
const dots = $("dots");
const brain = $("brain");
const calm = matchMedia("(prefers-reduced-motion: reduce)");

let lang = "en";
let words = WORDS.en;
let startedAt = 0;
let waiting = null; // la espera de frame.js, si está
let gaveUp = false;
let inside = null; // la ventana de la carrera, cuando ya dibujó

let lap = 360; // cuántas muestras tiene una vuelta
let results = []; // [generación - 1] = hasta dónde llegó cada auto; del entrenamiento o de esta visita
let live = null; // la que está corriendo: { generation, over, progress }
let state = null; // lo último que contó la carrera
let asked = null; // la generación que se pidió y todavía no largó
let noted = false; // si llegó el cuaderno del entrenamiento
let settle = 0;
let focused = null; // dónde estaba el teclado antes de que la carrera se lo lleve
const seen = {}; // el último texto de cada variable: si no cambió, no hay nada que hacer

// --- El idioma ---------------------------------------------------------------------------------------
function pickLanguage() {
  const wanted = new URLSearchParams(location.search).get("lang");
  let saved = null;
  try {
    saved = localStorage.getItem(LANG_KEY);
  } catch {
    // sin localStorage (modo privado estricto): se elige por el navegador
  }
  const choice = wanted || saved || navigator.language || "";
  return choice.toLowerCase().startsWith("es") ? "es" : "en";
}

// Cada texto en castellano vive al lado del inglés, en data-es (o data-es-aria). La primera vez se anota
// la versión en inglés al lado (data-en...), para poder volver.
const TEXTS = [["es", "textContent"], ["esAria", "ariaLabel"]];
function setLanguage(next) {
  lang = next;
  words = WORDS[next];
  document.documentElement.lang = next;
  for (const el of document.querySelectorAll("[data-es], [data-es-aria]")) {
    for (const [es, property] of TEXTS) {
      if (!(es in el.dataset)) continue;
      const en = es.replace("es", "en");
      el.dataset[en] ??= el[property];
      el[property] = el.dataset[next === "es" ? es : en];
    }
  }
  $("lang").textContent = words.other;
  $("lang").lang = next === "es" ? "en" : "es";
  $("more").href = next === "es" ? "https://lucas-arce6.github.io/es/" : "https://lucas-arce6.github.io/";
  if (gaveUp) offerRecording();
  layOutBrain();
  layOutChart();
  showGeneration();
  showState();
}

function chooseLanguage(next) {
  try {
    localStorage.setItem(LANG_KEY, next);
  } catch {
    // sin localStorage: el idioma dura hasta recargar
  }
  setLanguage(next);
}

// --- La carrera: arrancarla, escucharla y pedirle cosas ------------------------------------------------
function start() {
  startedAt = performance.now();
  waiting = window.demoFrame?.wait($("film"), "python") ?? null;
  $("loading").hidden = Boolean(waiting); // la espera de frame.js ya lo dice
  document.body.classList.toggle("waiting", Boolean(waiting));
  frame.src = document.body.dataset.play;
}

function findRace() {
  try {
    return frame.contentWindow?.demoReady ? frame.contentWindow : null;
  } catch {
    return null;
  }
}

function ask(what) {
  if (inside) inside.demoActions = `${inside.demoActions || ""} ${what}`;
}

// La carrera ya dibujó: se saca la espera, y su dibujo ocupa todo el iframe (pygbag lo mide por su cuenta
// una sola vez, y si la página todavía se estaba acomodando queda más chico), y sin el contorno que le pone
// el navegador.
function arrived() {
  inside.document.head.insertAdjacentHTML(
    "beforeend",
    "<style>canvas { position: fixed !important; inset: 0 !important; width: 100% !important; height: 100% !important; outline: 0 !important }</style>",
  );
  waiting?.done();
  waiting = null;
  document.body.classList.remove("waiting");
  gaveUp = false;
  $("loading").hidden = true;
  $("painted").hidden = false;
  for (const button of document.querySelectorAll("[data-action]")) button.disabled = false;
  if (asked !== null) ask(asked);
  else if (calm.matches) ask("pause"); // quien pidió menos movimiento decide cuándo arranca
}

function offerRecording() {
  const link = document.createElement("a");
  link.href = $("code").href;
  link.textContent = words.recording;
  $("loading").replaceChildren(words.failed, link);
}

function giveUp() {
  gaveUp = true;
  waiting?.fail();
  offerRecording();
  $("loading").hidden = Boolean(waiting);
}

// Lo que cambió desde el cuadro anterior en una variable de la carrera, o null.
function news(name) {
  const text = inside[name];
  if (!text || text === seen[name]) return null;
  seen[name] = text;
  return JSON.parse(text);
}

// pygbag se lleva el foco del teclado al arrancar. Quien estaba en un botón lo recupera ahí mismo.
function keepFocus() {
  if (document.activeElement !== frame) return void (focused = document.activeElement);
  frame.blur();
  focused?.focus({ preventScroll: true });
}

function everyFrame() {
  keepFocus();
  if (!inside && (inside = findRace())) arrived();
  if (inside) {
    inside.onbeforeunload = null; // pygbag pregunta "¿seguro que te vas?" al salir: acá no hay nada que perder
    const weights = news("demoBrain");
    if (weights) drawWeights(weights);
    const now = news("demoState");
    if (now) follow(now);
    const progress = news("demoProgress");
    if (progress) climb(progress);
  } else if (!gaveUp && performance.now() - startedAt > GIVE_UP_MS) {
    giveUp();
  }
  requestAnimationFrame(everyFrame);
}

function follow(now) {
  const before = state?.generation;
  state = now;
  if (asked === now.generation) asked = null;
  if (now.generation !== before && asked === null) showGeneration();
  showState();
}

// --- Lo pintado en el pasto, el cartelito y los botones -------------------------------------------------
const setText = (el, text) => {
  if (el.textContent !== text) el.textContent = text;
};

function showState() {
  if (!state) return;
  const { alive, time, over, pace } = state;
  setText($("which"), words.generation(state.generation));
  setText($("racing"), !over ? words.racing(alive) : alive ? words.timeUp(alive) : words.out);
  const tenths = Math.round(time * 10);
  const clock = `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, "0")}.${tenths % 10}`;
  setText($("clock"), lang === "es" ? clock.replace(".", ",") : clock);
  $("tag").hidden = !pace;
  if (pace) {
    $("tag").style.left = `clamp(56px, ${(pace[0] / SCREEN.width) * 100}%, 100% - 56px)`; // que no se salga
    $("tag").style.top = `${(pace[1] / SCREEN.height) * 100}%`;
  }
  setText($("pause"), state.paused ? words.go : words.pause);
  $("sensors").setAttribute("aria-pressed", String(state.sensors));
  think(state);
}

// --- La red del que va primero --------------------------------------------------------------------------
const svg = (tag, attributes, text) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
  if (text !== undefined) el.textContent = text;
  return el;
};
let net = null; // dónde va cada cosa, y sus círculos y textos
let weights = null;

// Se arma a la medida justa que tiene: así la letra se lee igual en una compu que en un celular.
function layOutBrain() {
  const [width, height] = [brain.clientWidth, brain.clientHeight];
  if (!width || !height) return;
  brain.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const spread = (n, gap) => {
    const step = Math.min(gap, (height - 26) / (n - 1));
    return Array.from({ length: n }, (_, i) => height / 2 + (i - (n - 1) / 2) * step);
  };
  const radius = Math.min(9, height / 26);
  const letter = parseFloat(getComputedStyle(brain).fontSize);
  const side = letter * (lang === "es" ? 6.1 : 5.4); // lo que ocupa el rótulo más largo
  const x = { inputs: side + radius + 8, decision: width - letter * 7 };
  x.hidden = (x.inputs + x.decision) / 2;
  const y = { inputs: spread(6, 46), hidden: spread(8, 36), decision: spread(2, 100) };
  const edges = svg("g", {});
  const nodes = {};
  const all = [edges];
  for (const column of ["inputs", "hidden", "decision"]) {
    nodes[column] = y[column].map((cy) => svg("circle", { cx: x[column], cy, r: radius, fill: "#eceff1" }));
    all.push(...nodes[column]);
  }
  words.sees.forEach((text, i) => {
    all.push(svg("text", { x: side, y: y.inputs[i] + 5, "text-anchor": "end" }, text));
  });
  const says = [words.wheel, words.gas].map((name, i) => {
    const at = { x: x.decision + radius + 10 };
    all.push(svg("text", { ...at, y: y.decision[i] - 5, class: "soft" }, name));
    const value = svg("text", { ...at, y: y.decision[i] + 15, class: "strong" }, "");
    all.push(value);
    return value;
  });
  brain.replaceChildren(...all);
  net = { x, y, edges, nodes, says };
  if (weights) drawWeights(weights);
  if (state) think(state);
}

function drawWeights(next) {
  weights = next;
  if (!net) return;
  const { x, y } = net;
  const lines = [];
  next.hidden.forEach((row, h) => row.forEach((w, i) => lines.push([w, x.inputs, y.inputs[i], x.hidden, y.hidden[h]])));
  next.output.forEach((row, o) => row.forEach((w, h) => lines.push([w, x.hidden, y.hidden[h], x.decision, y.decision[o]])));
  lines.sort((a, b) => Math.abs(a[0]) - Math.abs(b[0])); // las fuertes, arriba de las débiles
  const between = ([from, to], k) => (from + (to - from) * k).toFixed(2);
  net.edges.replaceChildren(
    ...lines.map(([w, x1, y1, x2, y2]) => {
      const k = Math.min(Math.abs(w) / WEIGHT_FULL, 1);
      const stroke = w >= 0 ? COLORS.adds : COLORS.takes;
      return svg("line", { x1, y1, x2, y2, stroke, "stroke-width": between(EDGE.width, k), "stroke-opacity": between(EDGE.alpha, k) });
    }),
  );
}

// Cada neurona se llena según su valor: apagada en 0, azul si suma y naranja si resta.
function think({ inputs, hidden, decision }) {
  if (!net) return;
  const values = { inputs, hidden, decision };
  for (const [column, circles] of Object.entries(net.nodes)) {
    circles.forEach((circle, i) => {
      const k = Math.min(Math.abs(values[column][i]), 1);
      const full = values[column][i] >= 0 ? COLORS.blue : COLORS.orange;
      circle.setAttribute("fill", `rgb(${COLORS.panel.map((c, j) => Math.round(c + (full[j] - c) * k)).join(" ")})`);
    });
  }
  const percent = (v) => `${Math.round(Math.abs(v) * 100)}${lang === "es" ? " %" : "%"}`;
  const [wheel, gas] = decision;
  const turned = Math.round(Math.abs(wheel) * 100) > 0;
  setText(net.says[0], turned ? `${words.turns[Number(wheel > 0)]} ${percent(wheel)}` : words.straight);
  setText(net.says[1], percent(gas));
}

// --- La tira de generaciones ------------------------------------------------------------------------------
const shown = () => asked ?? state?.generation ?? 1; // la elegida, o la que corre
const scatter = Array.from({ length: CARS }, (_, i) => ((i * 0.618034) % 1) - 0.5); // dónde va cada auto a lo ancho
const heightOf = (laps) => 1 - laps / TOP_LAPS; // 0 arriba, 1 abajo

function layOutChart() {
  const columns = Math.max(results.length, state?.generation ?? 0, asked ?? 0, 30);
  pick.max = columns;
  chart.style.setProperty("--columns", columns);
  for (const old of chart.querySelectorAll("span")) old.remove();
  for (const n of [1, 5]) {
    const label = Object.assign(document.createElement("span"), { className: "laps", textContent: words.laps(n), ariaHidden: "true" });
    label.style.bottom = `${(1 - heightOf(n)) * 100}%`;
    chart.append(label);
  }
  for (let g = 1; g <= columns; g += g === 1 ? 4 : 5) {
    const label = Object.assign(document.createElement("span"), { className: "number", textContent: g, ariaHidden: "true" });
    label.style.left = `${((g - 0.5) / columns) * 100}%`;
    chart.append(label);
  }
  drawDots();
}

function drawDots() {
  const [width, height] = [chart.clientWidth, chart.clientHeight];
  if (!width) return;
  const k = Math.min(devicePixelRatio || 1, 2);
  if (dots.width !== Math.round(width * k) || dots.height !== Math.round(height * k)) {
    dots.width = Math.round(width * k);
    dots.height = Math.round(height * k);
  }
  const pen = dots.getContext("2d");
  pen.setTransform(k, 0, 0, k, 0, 0);
  pen.clearRect(0, 0, width, height);
  pen.fillStyle = "rgb(243 251 247)";
  pen.globalAlpha = 0.3;
  for (const laps of [0, 1, 5]) pen.fillRect(0, Math.round(heightOf(laps) * (height - 3)) + 1, width, 1);
  const column = width / Number(pick.max);
  const size = Math.max(1.6, Math.min(3, column / 12));
  const draw = (progress, g, alpha) => {
    pen.globalAlpha = alpha;
    pen.beginPath();
    progress.forEach((reached, i) => {
      const x = (g - 0.5 + scatter[i] * 0.72) * column;
      const y = heightOf(Math.min(reached / lap, TOP_LAPS)) * (height - 3) + 1;
      pen.moveTo(x + size / 2, y);
      pen.arc(x, y, size / 2, 0, Math.PI * 2);
    });
    pen.fill();
  };
  const chosen = shown();
  results.forEach((progress, i) => {
    const racing = live && !live.over && live.generation === i + 1;
    draw(progress, i + 1, racing ? 0.25 : i + 1 === chosen ? 1 : 0.62);
  });
  // La que corre ahora: sus autos van subiendo hasta donde llegaron aquella vez.
  if (live && !live.over) draw(live.progress, live.generation, 1);
}

function climb(progress) {
  live = progress;
  const fresh = progress.generation > results.length;
  if (progress.over) results[progress.generation - 1] = progress.progress;
  if (progress.generation > Number(pick.max)) layOutChart();
  else drawDots();
  if (progress.over && progress.generation === shown() && fresh) showGeneration();
}

function describe(generation) {
  const progress = results[generation - 1];
  if (!progress) return noted ? words.unseen(generation) : words.generation(generation);
  const lapped = progress.filter((reached) => reached >= lap).length;
  return words.got(generation, lapped, (Math.max(...progress) / lap).toFixed(1));
}

function showGeneration() {
  const generation = shown();
  if (generation > Number(pick.max)) layOutChart();
  pick.value = generation;
  const text = describe(generation);
  pick.setAttribute("aria-valuetext", text);
  setText($("read"), results.length ? text : "");
  drawDots();
}

pick.addEventListener("input", () => {
  const wanted = Number(pick.value);
  asked = wanted;
  showGeneration();
  clearTimeout(settle);
  settle = setTimeout(() => ask(wanted), SETTLE_MS);
});
// Apretar la columna que ya está elegida no la cambia, pero la hace largar de nuevo.
pick.addEventListener("click", () => {
  if (asked === null && state) ask(state.generation);
});

for (const button of document.querySelectorAll("[data-action]")) {
  button.disabled = true; // hasta que haya carrera
  button.addEventListener("click", () => ask(button.dataset.action));
}
$("lang").addEventListener("click", () => chooseLanguage(lang === "es" ? "en" : "es"));
addEventListener("demo:lang", (event) => chooseLanguage(event.detail));
new ResizeObserver(layOutBrain).observe(brain);
new ResizeObserver(layOutChart).observe(chart);

setLanguage(pickLanguage());
fetch("training.json")
  .then((answer) => answer.json())
  .then((tape) => {
    lap = tape.lap;
    noted = true;
    // Lo que ya corrió en esta visita le gana a lo anotado.
    results = tape.progress.map((progress, i) => results[i] ?? progress);
    layOutChart();
    showGeneration();
  })
  .catch(() => {}); // sin el cuaderno la carrera anda igual, y la tira se llena a medida que corren
start();
requestAnimationFrame(everyFrame);
