// La página que rodea la demo: el idioma, el cartel de carga, los botones y, en el celular, el
// panel en grande. La demo (Python) corre adentro del iframe; se hablan por tres variables de su
// ventana: demoActions (qué botones se apretaron y qué idioma se eligió), demoReady (ya dibujó) y
// ?lang= (el idioma con el que arranca). Publicada, arriba lleva la barra del portfolio (frame.js),
// que cambia el idioma y pone la grabación mientras Python carga.
"use strict";

const LANG_KEY = "demo-lang";
const GIVE_UP_MS = 60000; // si en un minuto no arrancó, se dice y se ofrece el README
// Las medidas de la ventana de la demo (autos/config.py): la pista y el panel.
const WINDOW = { width: 1280, height: 800, panel: 340 };
const PANEL_SHOWN = Number(document.body.dataset.panelHeight); // sin la lista de teclas

const $ = (id) => document.getElementById(id);
const frame = $("demo");
const loading = $("loading");
const panel = $("panel");
// Dónde está cada versión en castellano y qué cambia: el texto, el rótulo para lectores de pantalla
// o el título. La primera vez se anota la versión en inglés al lado (data-en...), para poder volver.
const TEXTS = [["es", "textContent"], ["esAria", "ariaLabel"], ["esTitle", "title"]];
let lang = "en";
let startedAt = 0;
let stale = null; // el documento que el iframe tenía antes de la última carga: ya no cuenta
let waiting = null; // la espera de frame.js, si está
let gaveUp = false;
let fitted = null; // el documento al que ya se le corrigió la forma (ver fitRace)

function pickLanguage() {
  const asked = new URLSearchParams(location.search).get("lang");
  let saved = null;
  try {
    saved = localStorage.getItem(LANG_KEY);
  } catch {
    // sin localStorage (modo privado estricto): se elige por el navegador
  }
  const choice = asked || saved || navigator.language || "";
  return choice.toLowerCase().startsWith("es") ? "es" : "en";
}

// Cada texto en castellano vive al lado del inglés, en data-es (o data-es-aria, data-es-title).
function setLanguage(next) {
  lang = next;
  document.documentElement.lang = next;
  for (const el of document.querySelectorAll("[data-es], [data-es-aria], [data-es-title]")) {
    for (const [es, property] of TEXTS) {
      if (!(es in el.dataset)) continue;
      const en = es.replace("es", "en");
      el.dataset[en] ??= el[property];
      el[property] = el.dataset[next === "es" ? es : en];
    }
  }
  $("lang").textContent = next === "es" ? "In English" : "En español";
  $("lang").lang = next === "es" ? "en" : "es";
  // Si la demo ya anda, cambia sus textos sin perder la carrera. Si no, arranca en ese idioma.
  if (demo()) press(next === "es" ? "S" : "E");
  else start();
}

function start() {
  startedAt = performance.now();
  gaveUp = false;
  loading.hidden = false;
  waiting?.done(); // el idioma cambió antes de que arranque: vuelve a empezar
  waiting = window.demoFrame?.wait($("stage"), "python") ?? null;
  stale = frame.contentDocument;
  frame.src = `${document.body.dataset.play}?lang=${lang}`;
}

// La ventana de la demo, o null mientras carga.
function demo() {
  try {
    const inside = frame.contentWindow;
    return inside && inside.document !== stale && inside.demoReady ? inside : null;
  } catch {
    return null;
  }
}

function press(action) {
  const inside = demo();
  if (inside) inside.demoActions = `${inside.demoActions || ""}${action}`;
}

function giveUp() {
  gaveUp = true;
  waiting?.fail();
  const link = document.createElement("a");
  link.href = document.querySelector(".links a").href;
  link.textContent = lang === "es" ? "Mirá la grabación en GitHub" : "Watch the recording on GitHub";
  const words = lang === "es" ? "La demo no arrancó en este navegador. " : "The demo didn't start in this browser. ";
  const line = document.createElement("span");
  line.append(words, link);
  loading.replaceChildren(line);
}

// En el celular el panel mide un tercio de la pantalla y no se lee: se copia abajo, a todo el ancho.
function mirrorPanel(inside) {
  if (getComputedStyle(panel).display === "none") return;
  const source = inside.document.getElementById("canvas");
  if (!source || !source.width) return;
  const k = source.width / WINDOW.width;
  const [w, h] = [Math.round(WINDOW.panel * k), Math.round(PANEL_SHOWN * k)];
  if (panel.width !== w || panel.height !== h) [panel.width, panel.height] = [w, h];
  panel.getContext("2d").drawImage(source, source.width - w, 0, w, h, 0, 0, w, h);
}

// pygbag le da tamaño a la carrera una sola vez, al arrancar. Si el juego todavía no abrió su ventana,
// la mide cuadrada y queda angosta, con franjas grises. Cuando la demo avisa que ya dibujó, se le pide
// que mida de nuevo (lo mismo que hace si alguien agranda el navegador).
function fitRace(inside) {
  if (fitted === inside.document) return;
  fitted = inside.document;
  inside.dispatchEvent(new Event("resize"));
}

function everyFrame() {
  const inside = demo();
  if (inside) {
    loading.hidden = true;
    waiting?.done();
    waiting = null;
    fitRace(inside);
    inside.onbeforeunload = null; // pygbag pregunta "¿seguro que te vas?" al salir: acá no hay nada que perder
    mirrorPanel(inside);
  } else if (!gaveUp && performance.now() - startedAt > GIVE_UP_MS) {
    giveUp();
  }
  requestAnimationFrame(everyFrame);
}

for (const button of document.querySelectorAll("[data-action]")) {
  button.addEventListener("click", () => press(button.dataset.action));
}
// Un clic con el mouse no se queda con el foco: si no, la barra espaciadora repetiría ese botón.
for (const button of document.querySelectorAll("button")) {
  button.addEventListener("mousedown", (event) => event.preventDefault());
}
const actions = new Set([...document.querySelectorAll("[data-action]")].map((b) => b.dataset.action));

// Las teclas andan sin tener que hacer clic antes en la carrera. La acción se llama como su tecla,
// menos la pausa, que es la barra espaciadora y se llama "s". Quien navega con el teclado aprieta el
// botón elegido con la barra espaciadora: ahí la página no se mete.
addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === " " && event.target.closest?.("a, button")) return;
  const key = event.key.toLowerCase();
  const action = key === " " ? "s" : key;
  if (key === "s" || !actions.has(action) || !demo()) return;
  event.preventDefault(); // si no, la barra espaciadora baja la página
  press(action);
});

function chooseLanguage(next) {
  try {
    localStorage.setItem(LANG_KEY, next);
  } catch {
    // sin localStorage: el idioma dura hasta recargar
  }
  setLanguage(next);
}

$("lang").addEventListener("click", () => chooseLanguage(lang === "es" ? "en" : "es"));
addEventListener("demo:lang", (event) => chooseLanguage(event.detail));

setLanguage(pickLanguage());
requestAnimationFrame(everyFrame);
