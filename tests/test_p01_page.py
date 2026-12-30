"""La página de la demo en un navegador de verdad: lo que solo se sabe midiéndola.

Un Chrome (o Edge) sin ventana abre una página en blanco, la sala de pruebas, que le va pidiendo
trabajos a este archivo: abrir la página en un marco del tamaño de un celular o de una compu, tocarla y
contestar con lo que midió. Es un control remoto con un solo botón: "hacé esto y contame". Sin librerías
nuevas: el navegador ya está en la compu y en las máquinas de GitHub. Donde no hay, estos tests se saltean.

La carrera es de mentira: un marco vacío con las mismas variables que deja la de verdad (la clase Page de
web/main.py), que cada test cambia a su gusto. La de verdad se prueba en test_p01_web.py.
"""

import importlib.util
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "web"
PROGRAMS = ["google-chrome", "google-chrome-stable", "chromium", "chrome", "msedge"]
FOLDERS = [
    os.environ.get(name, "") for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
]
WINDOWS = ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"]
MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load("p01_web_build_page", WEB / "build.py")
PLAY = '<!doctype html><canvas id="canvas" width="940" height="800" style="width: 300px; outline: 1px solid" tabindex="0"></canvas>'

# Lo que corre en la sala de pruebas. `open` abre la página en un marco.
ROOM = r"""<!doctype html><meta charset="utf-8"><title>sala de pruebas</title><script>
const until = async (ask, what, ms = 15000) => {
  for (const end = performance.now() + ms; performance.now() < end; ) {
    const answer = ask();
    if (answer) return answer;
    await new Promise((done) => setTimeout(done, 15));
  }
  throw new Error(`esperaba ${what}`);
};
const pause = (ms) => new Promise((done) => setTimeout(done, ms));
// Una carrera a los 7 segundos: lo que contaría la de verdad.
const RACING = { generation: 1, alive: 26, time: 7.04, over: false, paused: false, sensors: true, pace: [470, 400],
  inputs: [0.1, 0.5, 1, 0.5, 0.1, 0.7], hidden: [1, -1, 0.5, -0.5, 0, 0.2, 0.9, -0.3], decision: [-0.42, 0.71] };
const BRAIN = { hidden: Array.from({ length: 8 }, (_, h) => Array.from({ length: 6 }, (_, i) => Math.sin(h * 6 + i) * 3)),
  output: Array.from({ length: 2 }, (_, o) => Array.from({ length: 8 }, (_, h) => Math.cos(o * 8 + h) * 3)) };
// `racing`: con la carrera ya cargada. `calm`: como quien pidió menos movimiento.
// `notebook: false`: sin el cuaderno del entrenamiento.
// `before(page)`: corre adentro de la página antes que page.js.
const open = async ({ width = 1440, height = 900, lang = "es", framed = false, calm = false, racing = true,
  notebook = true, before = () => {} } = {}) => {
  document.querySelector("iframe")?.remove();
  localStorage.clear(); // como alguien que entra por primera vez
  window.prepare = (page) => {
    if (framed) {
      page.document.documentElement.dataset.framed = "";
      page.document.head.insertAdjacentHTML("beforeend", "<style>:root { --frame-bar: 60px } body { padding-top: 60px }</style>"); // la barra
    }
    const media = page.matchMedia.bind(page);
    page.matchMedia = (query) => (query.includes("reduced-motion") ? { matches: calm } : media(query));
    if (!notebook) page.fetch = () => Promise.reject(new Error("sin cuaderno"));
    before(page);
  };
  const box = Object.assign(document.createElement("iframe"), { width, height, src: `/app/index.html?lang=${lang}` });
  box.style.border = 0;
  document.body.append(box);
  await new Promise((done) => (box.onload = done));
  const page = box.contentWindow;
  const $ = (one) => page.document.querySelector(one);
  const $$ = (many) => [...page.document.querySelectorAll(many)];
  if (notebook) await until(() => $("#read").textContent, "el cuaderno del entrenamiento");
  const play = $("#demo").contentWindow;
  await until(() => play.document.querySelector("canvas"), "la carrera de mentira");
  // Lo que cuenta la carrera. Lo que la página le pide queda en `asked()`, y se lee una sola vez.
  const race = async (state = {}, progress = null) => {
    if (!play.demoBrain) play.demoBrain = JSON.stringify(BRAIN);
    play.demoState = JSON.stringify({ ...RACING, ...state });
    if (progress) play.demoProgress = JSON.stringify(progress);
    play.demoActions ??= "";
    play.demoReady = true;
    await until(() => page.eval("inside && seen.demoState") === play.demoState, "que la página se entere");
    if (progress) await until(() => page.eval("seen.demoProgress") === play.demoProgress, "que mire hasta dónde llegaron");
  };
  const asked = () => {
    const actions = (play.demoActions || "").trim();
    play.demoActions = "";
    return actions;
  };
  // Mueve la perilla como la mueve una persona: cambia el valor y avisa.
  const choose = (generation) => {
    $("#pick").value = generation;
    $("#pick").dispatchEvent(new page.Event("input", { bubbles: true }));
  };
  if (racing) await race();
  await page.document.fonts.ready;
  return { page, $, $$, play, race, asked, choose };
};
(async () => {
  for (;;) {
    const { code } = await (await fetch("/room/next")).json();
    let answer;
    try {
      answer = { value: await new (async () => {}).constructor("open", code)(open) };
    } catch (error) {
      answer = { error: String(error?.stack ?? error) };
    }
    await fetch("/room/answer", { method: "POST", body: JSON.stringify(answer) });
  }
})();
</script>"""


def find_browser() -> str | None:
    paths = [Path(folder) / one for folder in FOLDERS if folder for one in WINDOWS] + [Path(MAC)]
    found = [shutil.which(name) for name in PROGRAMS] + [str(p) for p in paths if p.is_file()]
    return next(filter(None, found), None)


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    """`ask(código)`: lo corre en la sala de pruebas y devuelve lo que contestó."""
    program = find_browser()
    if program is None:
        pytest.skip("no hay Chrome ni Edge para mirar la página")
    # La página, armada como para publicarla, alrededor de una carrera de mentira.
    play = tmp_path_factory.mktemp("play")
    (play / "index.html").write_text(PLAY, encoding="utf-8")
    site = tmp_path_factory.mktemp("sitio") / "site"
    build.assemble(play, site)
    jobs: queue.Queue[str] = queue.Queue()
    answers: queue.Queue[dict] = queue.Queue()

    class Desk(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            file = site / path.removeprefix("/app/")
            if path == "/room":
                self.send(ROOM.encode(), "text/html; charset=utf-8")
            elif path == "/room/next":
                self.send(json.dumps({"code": jobs.get()}).encode(), "application/json")
            elif path == "/app/index.html":
                # La página tal cual, más un aviso a la sala antes de que arranque page.js.
                hook = "<script>parent.prepare(window)</script></head>"
                html = file.read_text(encoding="utf-8").replace("</head>", hook)
                self.send(html.encode(), "text/html; charset=utf-8")
            elif path.startswith("/app/") and file.is_file():
                self.send(file.read_bytes(), mimetypes.guess_type(file)[0] or "font/woff2")
            else:
                self.send(b"", "text/plain", 404)

        def do_POST(self) -> None:
            answers.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(b"", "text/plain")

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Desk)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    chrome = subprocess.Popen(
        [
            program,
            "--headless=new",
            "--hide-scrollbars",  # como en un celular: no ocupan ancho
            "--window-size=1960,1100",
            "--no-first-run",
            "--disable-gpu",
            f"--user-data-dir={tmp_path_factory.mktemp('chrome')}",
            *(["--no-sandbox"] if os.name == "posix" else []),
            f"http://127.0.0.1:{server.server_port}/room",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def run(code: str):
        jobs.put(code)
        try:
            answer = answers.get(timeout=60)
        except queue.Empty:
            pytest.fail("el navegador no contestó en un minuto")
        assert "error" not in answer, answer["error"]
        return answer.get("value")

    yield run
    chrome.terminate()
    try:
        chrome.wait(timeout=10)
    except subprocess.TimeoutExpired:
        chrome.kill()
    jobs.put("")  # el pedido que quedó esperando
    server.shutdown()


# --- La espera ------------------------------------------------------------------------------------
def test_the_30_generations_are_there_before_python(ask):
    # Python tarda unos 15 segundos: la tira se ve antes, y se puede elegir. Lo elegido larga al llegar.
    seen = ask(
        """
        const { page, $, race, asked, choose } = await open({ racing: false });
        const first = [$("#read").textContent, $("#pick").max, $("#painted").hidden, $("#pause").disabled];
        const pen = $("#dots").getContext("2d");
        const { data } = pen.getImageData(0, 0, $("#dots").width, $("#dots").height);
        let ink = 0;
        for (let i = 3; i < data.length; i += 4) ink += data[i] > 100;
        choose(20);
        const chosen = $("#read").textContent;
        await new Promise((done) => setTimeout(done, 250));
        await race();
        return { first, ink, chosen, kept: $("#pick").value, asked: asked(), after: [$("#painted").hidden, $("#pause").disabled] };
        """
    )
    assert seen["first"] == [
        "Generación 1: ningún auto completó una vuelta. El mejor hizo 0,8 vueltas.",
        "30",
        True,
        True,
    ]
    assert seen["ink"] > 3000  # los puntos de los autos
    assert (
        seen["chosen"]
        == "Generación 20: 155 de 200 completaron una vuelta. El mejor hizo 5,1 vueltas."
    )
    assert seen["asked"] == "20" and seen["kept"] == "20"  # aunque la carrera arranque en la 1
    assert seen["after"] == [False, False]


def test_the_wait_lies_exactly_over_the_track(ask):
    # La grabación muestra la misma pista que después corre: la imagen no salta al terminar de cargar. Los
    # renglones de la espera miden --band y van sobre los botones, que mientras tanto no están.
    seen = ask(
        """
        const waits = [];
        let done = 0;
        const before = (page) => (page.demoFrame = { wait: (box, kind) => { waits.push([box.id, kind]); return { done: () => done++, fail: () => {} }; } });
        const { page, $, race } = await open({ before, racing: false });
        const box = (one) => $(one).getBoundingClientRect();
        const [film, stage, under] = [box("#film"), box("#stage"), box(".under")];
        const loading = { film: [film.left - stage.left, film.top - stage.top, film.width - stage.width, film.height - stage.height],
          under: under.top - stage.bottom, buttons: $("#pause").checkVisibility({ visibilityProperty: true }), text: $("#loading").checkVisibility() };
        await race();
        return { ...loading, waits, done, after: $("#pause").checkVisibility({ visibilityProperty: true }) };
        """
    )
    assert seen.pop("film") == pytest.approx([0, 0, 0, 48], abs=0.5)
    assert seen.pop("under") == pytest.approx(0, abs=0.5)
    assert seen == {
        "waits": [["film", "python"]],
        "buttons": False,
        "text": False,
        "done": 1,
        "after": True,
    }


def test_if_it_does_not_start_the_page_says_so(ask):
    seen = ask(
        """
        // El reloj adelanta un minuto de golpe.
        const before = (page) => { const now = page.performance.now.bind(page.performance); let jump = 0; page.later = () => (jump = 61000); page.performance.now = () => now() + jump; };
        const { page, $ } = await open({ before, racing: false });
        page.later();
        await new Promise((done) => setTimeout(done, 200));
        const spanish = $("#loading").textContent;
        page.dispatchEvent(new page.CustomEvent("demo:lang", { detail: "en" }));
        return [spanish, $("#loading").textContent, $("#loading a").href];
        """
    )
    assert seen == [
        "La demo no arrancó en este navegador. Mirá la grabación en GitHub",
        "The demo didn't start in this browser. Watch the recording on GitHub",
        "https://github.com/Lucas-Arce6/neuroevolution-cars",
    ]


# --- Lo que se ve de la carrera ---------------------------------------------------------------------
def test_the_page_tells_the_race(ask):
    seen = ask(
        """
        const { page, $, $$, race } = await open({});
        const say = () => ["#which", "#racing", "#clock"].map((one) => $(one).textContent);
        const seen = { racing: say(), decides: $$("#brain .strong").map((one) => one.textContent), edges: $$("#brain line").length, neurons: $$("#brain circle").length };
        await race({ alive: 0, over: true, time: 65.2, pace: null });
        seen.out = [...say(), $("#tag").hidden];
        await race({ generation: 20, alive: 151, over: true, time: 120 });
        seen.timeUp = say();
        return seen;
        """
    )
    assert seen == {
        "racing": ["Generación 1", "Siguen 26 de 200", "0:07,0"],
        "decides": ["izq. 42 %", "71 %"],
        "edges": 6 * 8 + 8 * 2,
        "neurons": 6 + 8 + 2,
        "out": ["Generación 1", "Quedaron todos afuera", "1:05,2", True],
        "timeUp": ["Generación 20", "Se acabó el tiempo, y seguían 151", "2:00,0"],
    }


@pytest.mark.parametrize("width", [1440, 390])
def test_the_track_fills_its_place_and_the_label_follows_the_yellow_car(ask, width):
    # pygbag le da tamaño al dibujo una sola vez, y puede quedar chico: la página lo estira.
    seen = ask(
        f"""
        const {{ page, $, play, race }} = await open({{ width: {width} }});
        const canvas = play.document.querySelector("canvas").getBoundingClientRect();
        const stage = $("#stage").getBoundingClientRect();
        const label = (box = $("#tag").getBoundingClientRect()) => [box.left - stage.left + box.width / 2, box.bottom - stage.top].map((v) => (v / stage.width) * 940);
        const middle = label();
        await race({{ pace: [900, 400] }});
        const edge = $("#tag").getBoundingClientRect();
        return {{ canvas: [canvas.width - stage.width, canvas.height - stage.height], outline: play.getComputedStyle(play.document.querySelector("canvas")).outlineStyle, ratio: stage.width / stage.height, middle, edge: stage.right - edge.right, k: stage.width / 940 }};
        """
    )
    assert seen["canvas"] == pytest.approx([0, 0], abs=1) and seen["outline"] == "none"
    assert seen["ratio"] == pytest.approx(940 / 800, abs=0.005)
    x, y = seen["middle"]
    assert x == pytest.approx(470, abs=2) and y == pytest.approx(400 - 14 / seen["k"], abs=3)
    assert seen["edge"] >= 0  # cerca del borde no se sale


def test_the_stripes_of_the_page_go_on_from_the_ones_of_the_track(ask):
    # Python las pinta de 56 de sus píxeles, desde la izquierda. Afuera sigue el mismo pasto.
    seen = ask(
        """
        const seen = [];
        for (const width of [1920, 1440, 1024]) {
          const { page, $ } = await open({ width });
          const look = page.getComputedStyle($(".room"));
          const stage = $("#stage").getBoundingClientRect();
          seen.push({ stripe: parseFloat(look.backgroundSize) / 2, from: parseFloat(look.backgroundPositionX) - stage.left, k: stage.width / 940 });
        }
        return seen;
        """
    )
    for one in seen:
        assert one["stripe"] == int(one["stripe"])  # píxeles enteros: bordes nítidos
        assert one["stripe"] == pytest.approx(56 * one["k"], abs=0.02)
        assert one["from"] == pytest.approx(0, abs=0.02)


def test_the_buttons_talk_to_the_race(ask):
    seen = ask(
        """
        const { $, race, asked } = await open({});
        $("#pause").click();
        $("#sensors").click();
        const said = asked();
        await race({ paused: true, sensors: false });
        return { said, pause: $("#pause").textContent, sensors: $("#sensors").getAttribute("aria-pressed") };
        """
    )
    assert seen == {"said": "pause sensors", "pause": "Seguir", "sensors": "false"}


def test_who_asked_for_less_motion_decides_when_it_starts(ask):
    seen = ask(
        """
        const quiet = await open({ calm: true });
        const said = [quiet.asked()];
        const moving = await open({ calm: false });
        return [...said, moving.asked()];
        """
    )
    assert seen == ["pause", ""]


def test_the_race_never_takes_the_keyboard_away(ask):
    # pygbag se lleva el foco al arrancar: quien estaba en un botón lo perdía, y Tab empezaba de nuevo.
    seen = ask(
        """
        const { page, $, play, race } = await open({ racing: false });
        $("#pick").focus();
        await new Promise((done) => setTimeout(done, 60));
        play.document.querySelector("canvas").focus();
        await race();
        return page.document.activeElement.id;
        """
    )
    assert seen == "pick"


# --- El gesto: elegir una generación -----------------------------------------------------------------
def test_dragging_through_the_generations_asks_only_for_the_last(ask):
    seen = ask(
        """
        const { $, race, asked, choose } = await open({});
        for (const one of [5, 9, 14]) choose(one);
        const now = [$("#pick").getAttribute("aria-valuetext"), asked()];
        await race({ time: 7.2 }); // la 1 sigue corriendo: la perilla no vuelve atrás
        const kept = $("#pick").value;
        await new Promise((done) => setTimeout(done, 250));
        const later = asked();
        await race({ generation: 14, time: 0.1, alive: 200 });
        await race({ generation: 15, time: 0.1, alive: 200 }); // terminó, y larga la que sigue
        return { now, kept, later, next: [$("#pick").value, $("#read").textContent.split(":")[0]] };
        """
    )
    assert seen["now"][0].startswith("Generación 14: ") and seen["now"][1] == ""
    assert seen == seen | {"kept": "14", "later": "14", "next": ["15", "Generación 15"]}


def test_the_chosen_column_is_the_one_under_the_finger(ask):
    # El recuadro mide lo mismo que una columna, así que tocar una columna elige esa y no la de al lado.
    seen = ask(
        """
        const { page, $, $$ } = await open({});
        const chart = $("#chart").getBoundingClientRect();
        const columns = Number(page.getComputedStyle($("#chart")).getPropertyValue("--columns"));
        const numbers = $$(".chart .number").map((one) => { const box = one.getBoundingClientRect(); return [Number(one.textContent), (box.left + box.width / 2 - chart.left) / chart.width]; });
        return { columns, numbers, same: $("#pick").getBoundingClientRect().width - chart.width };
        """
    )
    assert seen["columns"] == 30 and seen["same"] == 0
    assert [number for number, _ in seen["numbers"]] == [1, 5, 10, 15, 20, 25, 30]
    for number, place in seen["numbers"]:
        assert place == pytest.approx((number - 0.5) / 30, abs=0.002)


def test_a_generation_that_was_never_seen_gets_its_column(ask):
    # Después de la 30 la evolución sigue: la tira crece, y al terminar cuenta cómo le fue.
    seen = ask(
        """
        const { $, race } = await open({});
        const progress = Array.from({ length: 200 }, (_, i) => i * 9); // el último, casi 5 vueltas
        await race({ generation: 31 }, { generation: 31, over: false, progress: progress.map(() => 0) });
        const fresh = [$("#pick").max, $("#pick").value, $("#read").textContent];
        await race({ generation: 31, over: true, alive: 0 }, { generation: 31, over: true, progress });
        return { fresh, over: $("#read").textContent };
        """
    )
    assert seen["fresh"] == ["31", "31", "Generación 31: es nueva, nunca corrió."]
    assert (
        seen["over"]
        == "Generación 31: 160 de 200 completaron una vuelta. El mejor hizo 5,0 vueltas."
    )


def test_without_the_notebook_it_does_not_make_things_up(ask):
    seen = ask(
        """
        const { $, race, choose } = await open({ notebook: false });
        const progress = Array.from({ length: 200 }, (_, i) => (i ? 90 : 360)); // uno solo dio la vuelta
        await race({ over: true, alive: 0 }, { generation: 1, over: true, progress });
        const first = $("#read").textContent;
        choose(5);
        return [first, $("#read").textContent];
        """
    )
    assert seen == [
        "Generación 1: 1 de 200 completó una vuelta. El mejor hizo 1,0 vuelta.",
        "Generación 5",
    ]


# --- La sala, en cada pantalla ------------------------------------------------------------------------
SIZES = [
    (320, 640),
    (390, 664),
    (390, 844),
    (768, 1024),
    (1024, 700),
    (1366, 650),
    (1920, 1000),
    (2560, 1440),
]


@pytest.mark.parametrize("lang", ["en", "es"])
def test_every_screen_fits(ask, lang):
    seen = ask(
        f"""
        const seen = [];
        for (const [width, height] of {json.dumps(SIZES)}) for (const framed of [true, false]) {{
          const {{ page, $, $$ }} = await open({{ width, height, lang: "{lang}", framed }});
          const root = page.document.documentElement;
          const box = (one) => one.getBoundingClientRect();
          const shown = $$("body *").filter((one) => one.checkVisibility());
          const out = shown.filter((one) => !one.closest("#stage, #film") && box(one).width && (box(one).right > width + 0.5 || box(one).left < -0.5)).map((one) => one.className?.baseVal ?? (one.className || one.tagName));
          const cut = shown.filter((one) => one.matches("button, a, h1, h2, p, span") && one.scrollWidth > one.clientWidth + 1 && one.clientWidth > 1 && page.getComputedStyle(one).display !== "inline").map((one) => one.textContent.trim());
          const small = shown.filter((one) => one.matches("button, a.button") && one.offsetHeight < 38).map((one) => one.textContent);
          const brain = box($("#brain"));
          const spill = $$("#brain text").filter((one) => box(one).left < brain.left - 1 || box(one).right > brain.right + 1).map((one) => one.textContent);
          seen.push({{ at: [width, height, framed], extra: Math.max(0, root.scrollWidth - width), out, cut, small, spill }});
        }}
        return seen;
        """
    )
    assert len(seen) == 2 * len(SIZES)
    fine = {"extra": 0, "out": [], "cut": [], "small": [], "spill": []}
    for one in seen:
        assert one == {"at": one["at"], **fine}


@pytest.mark.parametrize("lang", ["en", "es"])
@pytest.mark.parametrize(("width", "height"), [(390, 844), (1440, 900), (1920, 1000)])
def test_the_race_and_the_generations_are_seen_together(ask, width, height, lang):
    # Con la barra del portfolio: elegir una generación y verla correr, sin bajar la página.
    seen = ask(
        f"""
        const {{ $ }} = await open({{ width: {width}, height: {height}, lang: "{lang}", framed: true }});
        return ["#stage", "#chart"].map((one) => $(one).getBoundingClientRect().bottom);
        """
    )
    assert max(seen) <= height, seen


CONTRAST = """
    const paint = Object.assign(page.document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
    // El color que llega a la pantalla: `color` pintado arriba de `back`.
    const over = (color, back, opacity = 1) => {
      for (const [one, alpha] of [[back, 1], [color, opacity]]) {
        paint.globalAlpha = alpha;
        paint.fillStyle = one;
        paint.fillRect(0, 0, 1, 1);
      }
      const [r, g, b] = paint.getImageData(0, 0, 1, 1).data;
      return `rgb(${r} ${g} ${b})`;
    };
    const light = (color) => color.match(/[\\d.]+/g).map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    // El pasto tiene dos tonos: vale el más claro, que es donde peor se lee.
    const LAWN = page.getComputedStyle(page.document.documentElement).getPropertyValue("--stripe");
    const behind = (node) => !node ? "rgb(255 255 255)" : node.matches(".room") ? over(LAWN, "#fff") : over(page.getComputedStyle(node).backgroundColor, behind(node.parentElement));
    const ratio = (front, back) => { const [a, b] = [light(front), light(back)]; return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05); };
"""


def test_every_text_can_be_read(ask):
    # Contraste de cada texto con el fondo que tiene atrás: 4,5 como mínimo (nivel AA).
    seen = ask(
        f"""
        const {{ page, $ }} = await open({{}});
        {CONTRAST}
        const seen = [];
        const walker = page.document.createTreeWalker(page.document.body, 4);
        for (let text; (text = walker.nextNode()); ) {{
          const node = text.parentElement;
          if (!text.data.trim() || !node.checkVisibility() || node.closest("script")) continue;
          const look = page.getComputedStyle(node);
          const back = behind(node);
          const color = node.closest("svg") ? look.fill : look.color;
          seen.push([ratio(over(color, back, Number(look.opacity)), back), text.data.trim().slice(0, 40)]);
        }}
        return seen;
        """
    )
    assert len(seen) > 40
    assert {"Generación 1", "Ya entrenado", "Volante", "5 vueltas"} <= {text for _, text in seen}
    assert [one for one in seen if one[0] < 4.5] == []


def test_the_keyboard_focus_can_be_seen(ask):
    seen = ask(
        f"""
        const {{ page, $, $$ }} = await open({{}});
        {CONTRAST}
        return $$("button, a, input").filter((one) => one.checkVisibility()).map((one) => {{
          one.focus({{ focusVisible: true, preventScroll: true }});
          const look = page.getComputedStyle(one);
          const back = behind(one.parentElement);
          return [look.outlineStyle === "none" ? 0 : ratio(over(look.outlineColor, back), back), one.id || one.textContent];
        }});
        """
    )
    assert len(seen) >= 7
    assert [one for one in seen if one[0] < 3] == []


def test_with_the_frame_nothing_is_said_twice(ask):
    seen = ask(
        """
        const looks = {};
        for (const framed of [true, false]) {
          const { page, $ } = await open({ framed });
          looks[framed] = { bar: $(".masthead").checkVisibility(), letter: page.getComputedStyle(page.document.body).fontFamily.split(",")[0] };
        }
        return looks;
        """
    )
    # Sola, la página dice de quién es, cambia el idioma y trae su letra. Con la barra, usa la de ella.
    assert seen["false"] == {"bar": True, "letter": "Archivo"}
    assert seen["true"] == {"bar": False, "letter": '"Archivo Frame"'}


def test_the_page_changes_language_without_losing_the_race(ask):
    seen = ask(
        """
        const { page, $, $$, play } = await open({ lang: "en" });
        const say = () => [page.document.documentElement.lang, $("h1").textContent, $("#which").textContent, $("#clock").textContent,
          $("#pause").textContent, $("#brain text").textContent, $(".chart .laps").textContent, $("#pick").ariaLabel, $("#more").href];
        const english = say();
        page.dispatchEvent(new page.CustomEvent("demo:lang", { detail: "es" }));
        const spanish = say();
        $("#lang").click();
        return { english, spanish, back: say(), same: $("#demo").contentWindow === play && play.demoReady };
        """
    )
    home = "https://lucas-arce6.github.io/"
    english = ["en", "200 cars learn to drive", "Generation 1", "0:07.0", "Pause", "left", "1 lap"]
    spanish = ["es", "200 autos aprenden a manejar", "Generación 1", "0:07,0", "Pausa"]
    assert seen["english"] == [*english, "Generation", home]
    assert seen["spanish"] == [*spanish, "izquierda", "1 vuelta", "Generación", f"{home}es/"]
    assert seen["back"] == seen["english"] and seen["same"]


# --- Lo que se ve leyendo los archivos -----------------------------------------------------------------
PAGE = (WEB / "page" / "index.html").read_text(encoding="utf-8")
CSS = (WEB / "page" / "page.css").read_text(encoding="utf-8")


def test_every_text_has_its_spanish_version():
    # Cada texto suelto del cuerpo tiene al lado su data-es, salvo los nombres propios.
    body = re.sub(
        r"<!--.*?-->|<script.*?</script>", "", PAGE.partition("<body")[2], flags=re.DOTALL
    )
    texts = re.findall(r"<(\w+)([^>]*)>([^<>]*[A-Za-z][^<>]*)<", body)
    alone = [text for _, attributes, text in texts if "data-es=" not in attributes]
    assert alone == ["neuroevolution-cars", "Lucas Arce", "LinkedIn", "En español", "Pause"]


def test_the_browser_paints_its_edges_like_the_room():
    room = re.search(r"--room: (#\w{6});", CSS).group(1)
    assert f'<meta name="theme-color" content="{room}">' in PAGE


def test_the_letters_travel_with_the_page(tmp_path):
    # Nada se le pide a otro sitio, y cada letra va con su licencia al lado.
    play = tmp_path / "play"
    play.mkdir()
    (play / "index.html").write_text(PLAY)
    build.assemble(play, tmp_path / "site")
    fonts = re.findall(r'url\("([^"]+)"\)', CSS)
    assert len(fonts) == 2
    for font, name in zip(fonts, ["Barlow", "Archivo"], strict=True):
        path = tmp_path / "site" / font
        assert path.is_file() and path.stat().st_size < 120_000
        assert (path.parent / f"{name}-OFL.txt").is_file()
