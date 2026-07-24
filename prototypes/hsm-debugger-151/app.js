const VARIANTS = [
  { key: "a", name: "Board-first" },
  { key: "b", name: "Context lens" },
  { key: "c", name: "Semantic layers" },
];

const SCENARIOS = [
  ["all-follow", "All diagnoses Follow"],
  ["all-violate", "All diagnoses Violate"],
  ["follow-violate", "Follow vs Violation"],
  ["violate-neither", "Violation vs neither"],
  ["same-identity", "Same identity, different reasons"],
  ["connections", "Incompatible Play Connections"],
  ["prompt", "Prompt Current vs Waiting"],
  ["authorized", "Save Principle authorization"],
  ["hindsight", "Action-time vs hindsight"],
  ["perspective", "HSM Debug Perspective switch"],
  ["truth", "Physical Truth Overlay"],
  ["failure", "HSM Evaluation Failure"],
  ["loading", "Loading without stale results"],
  ["many", "Many unranked diagnoses"],
  ["privacy", "Still-hidden identity privacy"],
];

const CARDS = {
  alice: ["r2", "b3", "y1", "g4", "k5"],
  bob: ["b3", "g2", "r4", "y1", "b5"],
  carol: ["g1", "b4", "r1", "y5", "y2"],
  diana: ["r2", "g5", "y3", "b1", "r4"],
};

const MEANINGS = ["Play", "Finesse", "Varies", "Save", "Prompt"];
const state = {
  variant: queryValue("variant", "a"),
  scenario: queryValue("scenario", "follow-violate"),
  diagnosis: queryValue("diagnosis", "consensus"),
  drawerOpen: queryValue("drawer", "open") !== "closed",
  selectedCard: 12,
  selectedAction: "Blue",
  historical: true,
  perspective: "Bob",
  physicalTruth: false,
};

function queryValue(key, fallback) {
  return new URLSearchParams(window.location.search).get(key) ?? fallback;
}

function setQuery(updates) {
  const url = new URL(window.location.href);
  for (const [key, value] of Object.entries(updates)) {
    url.searchParams.set(key, value);
  }
  window.history.replaceState({}, "", url);
}

function icon(kind) {
  const label = {
    follow: "✓",
    violation: "⊘",
    disagree: "◐",
    neither: "—",
  }[kind];
  return `<span class="status-icon" aria-hidden="true">${label}</span>`;
}

function aggregateForScenario() {
  switch (state.scenario) {
    case "all-follow":
      return ["follow", "Follow in all diagnoses"];
    case "all-violate":
      return ["violation", "Violation in all diagnoses"];
    case "violate-neither":
      return ["disagree", "Violation possible — 2 of 4 diagnoses"];
    case "failure":
      return ["neither", "HSM diagnostics unavailable"];
    case "loading":
      return ["neither", "Computing Diagnostic Snapshot…"];
    default:
      return ["disagree", "Diagnoses disagree"];
  }
}

function cardImage(code, hidden = false) {
  const name = hidden ? "back" : code;
  return `../../third_party/hanabi-live/public/img/unused/cards/${name}.png`;
}

function renderCard(code, index, owner, orientation = "") {
  const hidden = owner === "alice" || state.scenario === "privacy";
  const meaning = MEANINGS[(index + owner.length) % MEANINGS.length];
  const selected = state.selectedCard === index + owner.length * 2;
  return `
    <button
      class="game-card ${orientation} ${selected ? "selected" : ""}"
      data-card="${index + owner.length * 2}"
      aria-label="${owner} card ${index + 1}; ${meaning}"
    >
      <img src="${cardImage(code, hidden)}" alt="" />
      <span class="meaning-tab meaning-${meaning.toLowerCase()}">${meaning}</span>
      ${owner === "alice" ? `<span class="action-rail rail-${index % 3 === 1 ? "disagree" : index % 2 === 0 ? "follow" : "violation"}">${index % 2 === 0 ? "PLAY" : "DISCARD"}</span>` : ""}
    </button>
  `;
}

function renderHand(owner, label, orientation = "") {
  return `
    <section class="hand hand-${owner}" aria-label="${label}'s hand">
      <div class="player-label"><span>${label}</span><small>${owner === "alice" ? "You · current actor" : "Roster Player"}</small></div>
      <div class="cards ${orientation}">
        ${CARDS[owner].map((card, index) => renderCard(card, index, owner, orientation)).join("")}
      </div>
    </section>
  `;
}

function actionKind(index) {
  const kinds = ["follow", "violation", "disagree", "follow", "disagree"];
  if (state.scenario === "all-follow") return "follow";
  if (state.scenario === "all-violate") return "violation";
  if (state.scenario === "violate-neither" && index === 2) return "neither";
  return kinds[index];
}

function renderClueSquares() {
  const labels = ["Red", "Yellow", "Green", "Blue", "White"];
  return `
    <div class="clue-actions" aria-label="Game-legal clue actions">
      ${labels.map((label, index) => {
        const kind = actionKind(index);
        return `
          <button class="clue-square status-${kind} ${state.selectedAction === label ? "selected" : ""}" data-action="${label}">
            <span class="clue-color clue-${label.toLowerCase()}"></span>
            <strong>${label}</strong>
            <span>${icon(kind)} ${kind === "disagree" ? "Disagree" : kind === "neither" ? "Neither" : titleCase(kind)}</span>
            <small>Game-legal</small>
          </button>
        `;
      }).join("")}
    </div>
  `;
}

function renderBoardCenter() {
  return `
    <section class="board-center">
      <div class="fireworks" aria-label="Firework stacks">
        ${["red", "yellow", "green", "blue", "white"].map((color, index) => `
          <div class="firework firework-${color}">
            <span>✹</span><strong>${index + 1}</strong>
          </div>
        `).join("")}
      </div>
      <div class="deck-area">
        <div class="deck-card"></div><strong>18</strong>
        <div class="token clue-token">5<small>Hints</small></div>
        <div class="token fuse-token">2<small>Lives</small></div>
      </div>
      ${renderClueSquares()}
    </section>
  `;
}

function renderNav() {
  return `
    <nav class="global-nav" aria-label="Hanabi.live">
      <div class="brand"><span class="brand-mark">✹</span> Hanabi<span>.live</span></div>
      <a>Play</a><a>Lobby</a><a>Games</a><a>Learn</a>
      <div class="nav-spacer"></div>
      <span>Table #151</span><button>Options</button><button>Chat</button>
    </nav>
  `;
}

function renderDebugBar() {
  const diagnosisInBar = state.variant === "c";
  return `
    <header class="debug-bar">
      <strong class="debug-label">HSM DEBUG</strong>
      <label>Perspective
        <select id="perspective">
          <option ${state.perspective === "Bob" ? "selected" : ""}>Bob</option>
          <option ${state.perspective === "Alice" ? "selected" : ""}>Alice</option>
          <option>Carol</option><option>Diana</option>
        </select>
      </label>
      <div class="viewpoint" role="group" aria-label="Viewpoint">
        <button data-mode="historical" aria-pressed="${state.historical}">Historical</button>
        <button data-mode="hindsight" aria-pressed="${!state.historical}">Hindsight</button>
      </div>
      <span class="coordinate">Target 18 · Evidence ${state.historical ? "18" : "24"}</span>
      ${diagnosisInBar ? renderDiagnosisTabs("bar") : ""}
      <button class="drawer-command" data-drawer-toggle>${state.drawerOpen ? "Hide inspector" : "Show inspector"}</button>
    </header>
  `;
}

function renderDiagnosisTabs(location = "") {
  const count = state.scenario === "many" ? 24 : 3;
  const diagnoses = Array.from({ length: count }, (_, index) => `d${index + 1}`);
  return `
    <div class="diagnosis-tabs diagnosis-${location}" role="tablist" aria-label="Coherent HSM Diagnosis">
      <button data-diagnosis="consensus" aria-selected="${state.diagnosis === "consensus"}">Consensus</button>
      ${diagnoses.map((key, index) => `
        <button data-diagnosis="${key}" aria-selected="${state.diagnosis === key}">D${index + 1}</button>
      `).join("")}
    </div>
  `;
}

function renderBoard() {
  const [kind, aggregate] = aggregateForScenario();
  return `
    <main class="game-board variant-${state.variant}" aria-busy="${state.scenario === "loading"}">
      <div class="board-status status-${kind}">${icon(kind)} <strong>${aggregate}</strong></div>
      ${renderHand("bob", "Bob")}
      ${renderHand("diana", "Diana", "vertical")}
      ${renderBoardCenter()}
      ${renderHand("carol", "Carol", "vertical")}
      ${renderHand("alice", "Alice")}
      ${renderCardPopover()}
    </main>
  `;
}

function renderCardPopover() {
  if (state.selectedCard === null) return "";
  const scenarioText = {
    "same-identity": "Same physical possibility; Play in D1, Critical Save in D2.",
    connections: "D1: Bob → Alice. D2: Diana → Alice. Connections remain separate.",
    prompt: "D1: Prompt Current. D2: Prompt Waiting.",
  }[state.scenario] ?? "D1: Play {b3}. D2: Critical Save {b4}.";
  return `
    <aside class="card-popover">
      <strong>Stable Card ${state.selectedCard}</strong>
      <span>Meaning varies by diagnosis</span>
      <p>${scenarioText}</p>
      <button>Open coherent detail →</button>
    </aside>
  `;
}

function renderDrawer() {
  if (!state.drawerOpen) {
    return `<button class="drawer-restore" data-drawer-toggle aria-label="Show HSM inspector"><span>HSM</span>‹</button>`;
  }
  if (state.scenario === "loading") {
    return `
      <aside class="inspector inspector-${state.variant}">
        ${drawerHeading()}
        <div class="unavailable loading"><span class="spinner"></span><strong>Computing Diagnostic Snapshot…</strong><p>Previous semantic indicators are not current.</p></div>
      </aside>`;
  }
  if (state.scenario === "failure") {
    return `
      <aside class="inspector inspector-${state.variant}">
        ${drawerHeading()}
        <div class="unavailable failure" role="alert"><strong>HSM diagnostics unavailable</strong><p>SEMANTIC_PROGRAM_UNSATISFIABLE</p><small>No partial diagnosis set or stale classification is displayed.</small></div>
      </aside>`;
  }
  const content = {
    a: renderSummaryDrawer,
    b: renderContextDrawer,
    c: renderLedgerDrawer,
  }[state.variant]();
  return `<aside class="inspector inspector-${state.variant}">${drawerHeading()}${content}</aside>`;
}

function drawerHeading() {
  return `
    <div class="drawer-heading">
      <div><span>HSM Inspector</span><small>${state.perspective} · ${state.historical ? "Historical" : "Hindsight"}</small></div>
      <button data-drawer-toggle aria-label="Fully hide inspector">›</button>
    </div>
  `;
}

function renderSummaryDrawer() {
  return `
    ${renderDiagnosisTabs("drawer")}
    ${panel("Legal Action Diagnostics", actionRows())}
    ${panel("Card summary", summaryTable())}
    ${panel("Connections & obligations", connectionRows())}
    ${renderPrivacyFooter()}
  `;
}

function renderContextDrawer() {
  return `
    <div class="context-layout">
      ${renderDiagnosisTabs("rail")}
      <div class="context-detail">
        <section class="context-title"><small>SELECTED CARD</small><h2>Stable Card 12</h2><span class="game-legal">${icon("follow")} Game-legal</span></section>
        ${panel("Physical possibilities", `<div class="possibilities"><span>b1</span><span>b2</span><strong>b3</strong><span>b4</span><span>b5</span></div>`)}
        ${panel("Meaning varies by diagnosis", diagnosisMeanings())}
        ${panel("Connections & obligations", connectionTimeline())}
        <details><summary>Legal Action Diagnostics</summary>${actionRows()}</details>
      </div>
    </div>
    ${renderPrivacyFooter()}
  `;
}

function renderLedgerDrawer() {
  return `
    <div class="ledger-tabs"><button aria-selected="true">Action ledger</button><button>Card ledger</button></div>
    <div class="ledger">${ledgerRows()}</div>
    <div class="ledger-boxes">
      ${panel("Legal Action Diagnostics", actionRows())}
      ${panel("Card summary", summaryTable())}
    </div>
    ${renderPrivacyFooter()}
  `;
}

function panel(title, body) {
  return `<section class="panel"><h3>${title}</h3>${body}</section>`;
}

function actionRows() {
  const labels = ["Blue", "Red", "Play slot 1", "Discard slot 2"];
  return `<div class="action-rows">${labels.map((label, index) => {
    const kind = actionKind(index);
    const extra = state.scenario === "authorized" && index === 1
      ? "<small>Good Touch breach authorized by Save Principle</small>"
      : `<small>${kind === "disagree" ? "2 Follow · 1 Violation" : "Hierarchy-resolved"}</small>`;
    return `<button data-action="${label}" class="status-${kind}">${icon(kind)}<span><strong>${label}</strong>${extra}</span></button>`;
  }).join("")}</div>`;
}

function summaryTable() {
  return `
    <dl class="summary-table">
      <div><dt>Cards with shared meaning</dt><dd>7</dd></div>
      <div><dt>Meaning varies</dt><dd>4</dd></div>
      <div><dt>Connections</dt><dd>2</dd></div>
      <div><dt>Obligations</dt><dd>1</dd></div>
    </dl>`;
}

function diagnosisMeanings() {
  return `
    <ul class="meaning-list">
      <li><span>D1</span><strong>Play {b3}</strong></li>
      <li><span>D2</span><strong>Critical Save {b4}</strong></li>
      <li><span>D3</span><strong>Neither Follow nor Violation</strong></li>
    </ul>`;
}

function connectionRows() {
  return `
    <div class="connection-rows">
      <article>${icon("follow")}<div><strong>Play Connection</strong><p>Bob clue → Alice slot 1 → Carol slot 4</p></div></article>
      <article>${icon("disagree")}<div><strong>Prompt</strong><p>Current in D1 · Waiting in D2</p></div></article>
    </div>`;
}

function connectionTimeline() {
  return `
    <ol class="timeline">
      <li><strong>Turn 15 · Bob clues Blue</strong><span>Obligation created for Diana.</span></li>
      <li><strong>Turn 16 · Diana plays 1</strong><span>Connection partially fulfilled.</span></li>
      <li><strong>Turn 18 · ${state.perspective}'s decision</strong><span>Prompt is Current in D1, Waiting in D2.</span></li>
    </ol>`;
}

function ledgerRows() {
  const rows = [
    ["18", "Bob clues Blue", "Follow", "Follow"],
    ["17", "Carol plays Green 2", "Follow", "Disagree"],
    ["16", "Diana discards White 4", "Violation possible", "Violation"],
    ["15", "Alice clues Red", "Follow", "Follow"],
    ["14", "Bob plays Yellow 1", "Neither", "Disagree"],
  ];
  if (state.scenario === "hindsight") {
    rows[0] = ["18", "Bob clues Blue", "Follow", "Violation possible"];
  }
  return `
    <div class="ledger-header"><span>#</span><span>Action</span><span>Used at action time</span><span>Current hindsight</span></div>
    ${rows.map((row) => `
      <button class="ledger-row">
        <span>${row[0]}</span><strong>${row[1]}</strong><span>${row[2]}</span><span>${row[3]}</span>
      </button>
    `).join("")}`;
}

function renderPrivacyFooter() {
  return `
    <footer class="privacy-footer">
      <label><input id="physical-truth" type="checkbox" ${state.physicalTruth ? "checked" : ""} /> Physical Truth overlay ${state.physicalTruth ? "on" : "off"}</label>
      <span><i></i> HSM diagnostics current</span>
    </footer>`;
}

function renderPrototypeSwitcher() {
  return `
    <div class="prototype-switcher" aria-label="Prototype controls">
      <button data-cycle="-1" aria-label="Previous variant">←</button>
      <strong>${state.variant.toUpperCase()} — ${VARIANTS.find((item) => item.key === state.variant)?.name}</strong>
      <button data-cycle="1" aria-label="Next variant">→</button>
      <label>Scenario
        <select id="scenario">
          ${SCENARIOS.map(([key, label]) => `<option value="${key}" ${state.scenario === key ? "selected" : ""}>${label}</option>`).join("")}
        </select>
      </label>
    </div>`;
}

function render() {
  const app = document.querySelector("#app");
  app.innerHTML = `
    <div class="prototype variant-${state.variant} ${state.drawerOpen ? "drawer-open" : "drawer-closed"}">
      ${renderNav()}
      ${renderDebugBar()}
      <div class="workspace">${renderBoard()}${renderDrawer()}</div>
      ${renderPrototypeSwitcher()}
    </div>`;
  bindEvents();
}

function bindEvents() {
  document.querySelectorAll("[data-drawer-toggle]").forEach((button) => {
    button.addEventListener("click", () => {
      state.drawerOpen = !state.drawerOpen;
      setQuery({ drawer: state.drawerOpen ? "open" : "closed" });
      render();
    });
  });
  document.querySelectorAll("[data-diagnosis]").forEach((button) => {
    button.addEventListener("click", () => {
      state.diagnosis = button.dataset.diagnosis;
      setQuery({ diagnosis: state.diagnosis });
      render();
    });
  });
  document.querySelectorAll("[data-card]").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedCard = Number(button.dataset.card);
      render();
    });
  });
  document.querySelectorAll("[data-action]").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedAction = button.dataset.action;
      render();
    });
  });
  document.querySelectorAll("[data-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      state.historical = button.dataset.mode === "historical";
      render();
    });
  });
  document.querySelectorAll("[data-cycle]").forEach((button) => {
    button.addEventListener("click", () => cycleVariant(Number(button.dataset.cycle)));
  });
  document.querySelector("#scenario")?.addEventListener("change", (event) => {
    state.scenario = event.target.value;
    setQuery({ scenario: state.scenario });
    render();
  });
  document.querySelector("#perspective")?.addEventListener("change", (event) => {
    state.perspective = event.target.value;
    if (state.scenario === "perspective") {
      state.selectedCard = null;
    }
    render();
  });
  document.querySelector("#physical-truth")?.addEventListener("change", (event) => {
    state.physicalTruth = event.target.checked;
    render();
  });
}

function cycleVariant(direction) {
  const index = VARIANTS.findIndex((item) => item.key === state.variant);
  state.variant = VARIANTS[(index + direction + VARIANTS.length) % VARIANTS.length].key;
  setQuery({ variant: state.variant });
  render();
}

function titleCase(value) {
  return value.charAt(0).toUpperCase() + value.slice(1);
}

document.addEventListener("keydown", (event) => {
  const tag = document.activeElement?.tagName;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(tag)) return;
  if (event.key === "ArrowLeft") cycleVariant(-1);
  if (event.key === "ArrowRight") cycleVariant(1);
  if (event.key.toLowerCase() === "i") {
    state.drawerOpen = !state.drawerOpen;
    setQuery({ drawer: state.drawerOpen ? "open" : "closed" });
    render();
  }
});

render();
