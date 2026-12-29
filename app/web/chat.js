"use strict";
const $ = (id) => document.getElementById(id);
const user = "local";
const shell = $("shell"),
  input = $("message"),
  feed = $("feed"),
  log = $("messages");
const num = (n) => Number(n).toLocaleString("en-US");
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  svg.setAttribute("aria-hidden", "true");
  return svg;
}
function button(text, fn, cls) {
  const b = el("button", text, cls);
  b.type = "button";
  b.onclick = fn;
  return b;
}
let session = crypto.randomUUID(),
  sessions = [],
  events = [],
  facts = [],
  selected = null,
  settings = null;
let busy = false,
  retry = null,
  revision = 0,
  timer;
const scope = () => ({ user_id: user, session_id: session });
const base = () => "/ui/sessions/" + encodeURIComponent(session);
const suffix = "?user_id=" + user;
function toast(text) {
  clearTimeout(timer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  timer = setTimeout(() => ($("toast").hidden = true), 2700);
}
function fail(e) {
  $("alert").hidden = false;
  $("alert").textContent = e.message || "Request failed.";
}
async function api(path, body, method = body ? "POST" : "GET", key) {
  const headers = { Accept: "application/json" };
  if (body) headers["Content-Type"] = "application/json";
  if (key) headers["Idempotency-Key"] = key;
  const result = await fetch(path, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store",
  });
  const data = await result.json().catch(() => ({}));
  if (!result.ok) {
    const detail = data.detail;
    throw new Error(
      (typeof detail === "string" ? detail : detail?.message) ||
        "Request failed (" + result.status + "). Try again.",
    );
  }
  return data;
}
function setBusy(value) {
  $("compare").disabled = value || !settings?.enable_memory;
  busy = value;
  for (const e of document.querySelectorAll(
    "#new,#delete,#memory,#budget,#sessions button,#starters button",
  ))
    e.disabled = value;
  $("send").disabled = value || !input.value.trim();
  $("composer").setAttribute("aria-busy", String(value));
}
function closePanels() {
  shell.classList.remove("inspecting", "navigating");
  $("shade").hidden = true;
}
function inspector(show) {
  closePanels();
  if (matchMedia("(max-width:1180px)").matches) {
    shell.classList.remove("fold");
    shell.classList.toggle("inspecting", show);
    $("shade").hidden = !show;
  } else shell.classList.toggle("fold", !show);
}
$("toggle").onclick = () =>
  inspector(
    matchMedia("(max-width:1180px)").matches
      ? !shell.classList.contains("inspecting")
      : shell.classList.contains("fold"),
  );
$("openNav").onclick = () => {
  closePanels();
  shell.classList.add("navigating");
  $("shade").hidden = false;
};
$("shade").onclick = closePanels;
document
  .querySelectorAll("[data-close]")
  .forEach((e) => (e.onclick = () => (e.closest("#inspector") ? inspector(false) : closePanels())));
window.addEventListener("resize", () => {
  if (innerWidth > 1180) closePanels();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closePanels();
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    if ($("comparison").open) return;
    if (innerWidth <= 820) $("openNav").click();
    $("filter").focus();
  }
});
function modal(title, ...children) {
  $("modalTitle").textContent = title;
  $("content").replaceChildren(...children);
  if (!$("modal").open) $("modal").showModal();
}
$("close").onclick = () => $("modal").close();
$("modal").onclick = (e) => {
  if (e.target === $("modal")) $("modal").close();
};
function confirmAction(title, desc, label, action, cls = "primary") {
  modal(
    title,
    el("p", desc),
    button(
      label,
      async () => {
        $("modal").close();
        setBusy(true);
        try {
          await action();
        } catch (e) {
          fail(e);
        } finally {
          setBusy(false);
        }
      },
      cls,
    ),
    button("Cancel", () => $("modal").close()),
  );
}
function renderSessions() {
  const list = $("sessions");
  list.replaceChildren();
  const q = $("filter").value.toLowerCase();
  for (const item of sessions.filter((s) => s.title.toLowerCase().includes(q))) {
    const b = button("", () => switchSession(item.id), item.id === session ? "active" : "");
    b.title = item.title;
    b.append(icon("chat"), el("span", item.title));
    b.disabled = busy;
    list.append(b);
  }
  if (!list.childNodes.length)
    list.append(
      el(
        "p",
        !settings?.enable_memory
          ? "Memory is off."
          : q
            ? "No matching chats."
            : "Your chats will appear here.",
        "empty",
      ),
    );
}
$("filter").oninput = renderSessions;
function reset(id) {
  if ($("comparison").open) $("comparison").close();
  revision++;
  session = id || crypto.randomUUID();
  events = [];
  facts = [];
  selected = null;
  retry = null;
  input.value = "";
  resize();
  $("alert").hidden = true;
  $("filter").value = "";
  $("messages").replaceChildren();
  $("welcome").hidden = false;
  $("delete").hidden = true;
  $("title").textContent = settings?.enable_memory ? "New chat" : "Temporary chat";
  renderSessions();
  renderInspector();
  closePanels();
}
$("new").onclick = () => {
  reset();
  input.focus();
};
async function switchSession(id) {
  if (busy) return;
  setBusy(true);
  reset(id);
  try {
    await refresh();
  } catch (e) {
    fail(e);
  } finally {
    setBusy(false);
  }
}
async function refresh() {
  if (!settings.enable_memory) return;
  const current = revision;
  const [list, rows, exp] = await Promise.all([
    api("/ui/sessions" + suffix),
    api(base() + suffix),
    api("/memory/export" + suffix + "&session_id=" + encodeURIComponent(session)),
  ]);
  if (current !== revision) return;
  sessions = list;
  events = rows;
  facts = exp.memories.filter((m) => m.status === "active");
  $("delete").hidden = !events.length;
  $("title").textContent = sessions.find((s) => s.id === session)?.title || "New chat";
  $("title").title = $("title").textContent;
  renderSessions();
  renderMessages();
  renderInspector();
  const latest = events.findLast((e) => e.trace_id);
  if (latest) await showTrace(latest.trace_id, false);
}
function syncSettings() {
  const on = settings.enable_memory;
  $("compare").disabled = busy || !on;
  $("memory").setAttribute("aria-checked", String(on));
  $("memory").querySelector("span").textContent = on ? "Memory on" : "Memory off";
  $("footnote").textContent = on
    ? "Chat stays local. The model can’t email, book or complete tasks."
    : "Temporary mode · Each message is independent and unsaved.";
  $("welcome").querySelector("h2").textContent = on ? "What should I remember?" : "How can I help?";
  $("intro").textContent = on
    ? "Start a conversation and see how context is selected for each reply."
    : "Memory is off. Each question starts with a clean slate.";
  $("starters").hidden = !on;
}
$("memory").onclick = () => {
  const on = !settings.enable_memory;
  confirmAction(
    on ? "Turn memory on?" : "Turn memory off?",
    on
      ? "Temporary messages will disappear. Your saved chats will be available again."
      : "Saved chats will be hidden, not deleted. New messages will be independent and disappear when you leave this chat. This affects all chats on this local workspace.",
    on ? "Turn on" : "Turn off",
    async () => {
      settings = await api("/memory/settings", { ...settings, enable_memory: on }, "PUT");
      sessions = [];
      syncSettings();
      reset();
      if (on) await refresh();
    },
  );
};
$("delete").onclick = () =>
  confirmAction(
    "Delete this chat?",
    "This permanently removes its messages, memories, summaries and prompt traces from this device.",
    "Delete chat",
    async () => {
      await api("/v2/memory/delete", scope());
      sessions = sessions.filter((s) => s.id !== session);
      reset();
      toast("Chat deleted");
    },
    "danger",
  );
function formatted(text) {
  const body = el("div", null, "body");
  // Only build text nodes and simple formatting. Never inject chat content as HTML.
  const tick = String.fromCharCode(96),
    fence = tick.repeat(3);
  text.split(fence).forEach((part, i) => {
    if (i % 2) {
      body.append(el("pre", part.trim()));
      return;
    }
    part.split(tick).forEach((plain, j) => {
      if (j % 2) {
        body.append(el("code", plain));
        return;
      }
      plain
        .split("**")
        .forEach((s, k) => body.append(k % 2 ? el("strong", s) : document.createTextNode(s)));
    });
  });
  return body;
}
function renderMessages() {
  log.replaceChildren();
  $("welcome").hidden = events.length > 0;
  for (const e of events) {
    const turn = el("article", null, "turn " + e.role);
    turn.id = "e-" + e.id;
    if (e.role === "user") turn.append(el("div", e.text, "body"));
    else {
      const avatar = el("span", null, "avatar");
      avatar.append(icon("logo"));
      const block = el("div");
      block.append(el("b", "Context Compiler"), formatted(e.text));
      const actions = el("div", null, "actions");
      const copy = button("", async () => {
        try {
          await navigator.clipboard.writeText(e.text);
          toast("Reply copied");
        } catch {
          toast("Select the reply to copy it.");
        }
      });
      copy.setAttribute("aria-label", "Copy reply");
      copy.append(icon("copy"));
      actions.append(copy);
      if (e.trace_id) {
        const inspect = button("Inspect context", () => showTrace(e.trace_id, true).catch(fail));
        inspect.prepend(icon("panel"));
        actions.append(inspect);
      }
      block.append(actions);
      turn.append(avatar, block);
    }
    if (e.visible === false) turn.append(el("small", "Superseded · excluded from context"));
    log.append(turn);
  }
  feed.scrollTop = feed.scrollHeight;
}
async function showTrace(id, open) {
  const current = revision;
  const trace = await api(base() + "/traces/" + id + suffix);
  if (current !== revision) return;
  selected = trace;
  renderInspector();
  if (open) inspector(true);
}
function jump(id) {
  const node = $("e-" + id);
  if (!node) return toast("This source is outside the last 200 messages.");
  closePanels();
  node.scrollIntoView({ block: "center" });
  node.classList.add("highlight");
  setTimeout(() => node.classList.remove("highlight"), 1500);
}
function renderInspector() {
  const t = selected,
    used = t?.count || 0,
    max = t?.accounting.effective || Number($("budget").value);
  $("used").textContent = num(used);
  $("limit").textContent = "of " + num(max) + " tokens";
  $("budgetTitle").textContent = t ? "Selected reply · input budget" : "Input budget";
  $("arc").setAttribute("stroke-dasharray", (100 * used) / max + " 100");
  const s = t?.sections || {};
  const detail = $("breakdown");
  detail.replaceChildren();
  const total = (names) => names.reduce((sum, k) => sum + (s[k] || 0), 0);
  for (const [label, n, color] of [
    ["Instructions", total(["system_and_policy", "developer_rules"]), "var(--instructions)"],
    ["Conversation", total(["recent_transcript", "current_user_message"]), "var(--accent)"],
    [
      "Memory & retrieval",
      total(["retrieved_memories", "active_constraints", "preferences", "task_state", "rolling_summary"]),
      "var(--retrieval)",
    ],
    ["Remaining", max - used, "var(--remaining)"],
  ]) {
    const line = el("div", null, "line"),
      dot = el("i");
    dot.style.background = color;
    line.append(dot, label, el("b", num(n)));
    detail.append(line);
  }
  $("trace").hidden = !t;
  if (t?.usage?.mode === "profile")
    detail.append(el("small", "Profile summary from selected user statements · no model generation"));
  if (t?.usage?.mode === "tasks")
    detail.append(el("small", "Task list · no model generation"));
  if (t?.usage?.mode === "schedule")
    detail.append(el("small", "Schedule acknowledgement · no model generation"));
  if (t?.usage?.mode === "preference")
    detail.append(el("small", "Preference acknowledgement · no model generation"));
  $("memCount").textContent = facts.length;
  $("facts").replaceChildren();
  if (!facts.length)
    $("facts").append(
      el(
        "p",
        settings?.enable_memory
          ? "Profile facts, preferences, tasks and constraints you share will appear here."
          : "Memory is off.",
        "empty",
      ),
    );
  for (const f of facts) {
    const b = button(f.value.text, () => jump(f.source_event_ids.at(-1)), "fact");
    const shortened = t?.accounting.search?.shortened_preferences?.includes(f.memory_id);
    const included = t?.selected.memory_ids.includes(f.memory_id);
    const label = shortened ? " · length only" : " · included";
    b.prepend(el("small", f.type + (included ? label : "")));
    $("facts").append(b);
  }
  const selectedIds = new Set([
    ...(t?.selected.recent_event_ids || []),
    ...Object.values(t?.sources || {}),
    ...facts.filter((f) => t?.selected.memory_ids.includes(f.memory_id)).flatMap((f) => f.source_event_ids),
  ]);
  const source = $("sources");
  source.replaceChildren();
  $("srcCount").textContent = selectedIds.size;
  if (!selectedIds.size)
    source.append(
      el(
        "p",
        t ? "No earlier messages selected." : "Inspect a reply to see which messages shaped its context.",
        "empty",
      ),
    );
  for (const id of selectedIds) {
    const ev = events.find((e) => e.id === id);
    const b = button(
      ev ? ev.text.slice(0, 110) + (ev.text.length > 110 ? "…" : "") : "Earlier message",
      () => jump(id),
      "source",
    );
    b.prepend(el("small", ev?.role === "assistant" ? "Assistant" : "You"));
    source.append(b);
  }
}
$("trace").onclick = () => {
  const t = selected,
    summary = el(
      "p",
      num(t.count) +
        " input tokens · " +
        num(t.usage?.completion_tokens || 0) +
        " output tokens · " +
        Object.values(t.dropped).flat().length +
        " items dropped",
    );
  const parts = [summary];
  for (const m of t.prompt)
    parts.push(el("h3", m.role === "system" ? "Instructions" : "Input"), el("pre", m.content));
  parts.push(
    el("h3", "Selection details"),
    el(
      "pre",
      JSON.stringify({ included: t.selected, dropped: t.dropped, accounting: t.accounting }, null, 2),
    ),
  );
  modal("Compiled prompt", ...parts);
};
$("budget").onchange = () => {
  if (selected) toast("New budget applies to the next message.");
  else renderInspector();
};
function resize() {
  input.style.height = "auto";
  input.style.height = Math.min(145, input.scrollHeight + 2) + "px";
  $("send").disabled = busy || !input.value.trim();
}
input.addEventListener("input", resize);
input.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!busy) $("composer").requestSubmit();
  }
};
for (const b of document.querySelectorAll("[data-prompt]"))
  b.onclick = () => {
    input.value = b.dataset.prompt;
    resize();
    input.focus();
  };
$("composer").onsubmit = async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text || busy || !settings) return;
  setBusy(true);
  $("alert").hidden = true;
  const data = { ...scope(), message: text, input_budget_tokens: Number($("budget").value) };
  const fingerprint = JSON.stringify(data);
  if (!retry || retry.fingerprint !== fingerprint) retry = { fingerprint, key: crypto.randomUUID() };
  const before = events;
  input.readOnly = true;
  events = [...before, { role: "user", id: crypto.randomUUID(), text }];
  input.value = "";
  resize();
  renderMessages();
  const pending = el("p", "Thinking locally…", "pending");
  log.append(pending);
  feed.scrollTop = feed.scrollHeight;
  let answer;
  try {
    answer = await api("/chat", data, "POST", retry.key);
    retry = null;
    events.push({
      role: "assistant",
      id: crypto.randomUUID(),
      text: answer.response_text,
      trace_id: settings.enable_memory ? answer.request_id : null,
    });
    renderMessages();
    if (settings.enable_memory) await refresh();
  } catch (err) {
    if (!answer) {
      events = before;
      renderMessages();
      input.value = text;
      resize();
    }
    fail(err);
  } finally {
    input.readOnly = false;
    setBusy(false);
    input.focus();
  }
};
$("results").onclick = async () => {
  try {
    const data = await api("/ui/report");
    const portfolio = el("a", "New study · 770 replies, load tests and demo ↗", "studyLink");
    portfolio.href = "/ui/portfolio/portfolio.html";
    portfolio.target = "_blank";
    portfolio.rel = "noopener";
    const study = el("a", "Original Qwen comparison ↗", "studyLink");
    study.href = "/ui/study";
    study.target = "_blank";
    study.rel = "noopener";
    const nodes = [
      portfolio,
      study,
      el("h3", "Earlier replay"),
      el(
        "p",
        "128 real conversations · 1,536 compilations. Each score measures how much earlier wording reused in a held-out reply survived in the prompt. Higher is better. These scores do not measure answer accuracy.",
      ),
    ];
    for (const key of ["wildchat", "oasst1"]) {
      const d = data[key];
      nodes.push(
        el(
          "h3",
          (key === "wildchat" ? "WildChat" : "OpenAssistant") +
            " · " +
            d.summary[0].eligible +
            " of " +
            d.conversations +
            " scored",
        ),
      );
      const table = el("table"),
        header = el("tr");
      for (const x of ["Strategy", "256", "512", "1,024"]) header.append(el("th", x));
      table.append(header);
      for (const [id, label] of [
        ["recent", "Recent"],
        ["structured", "+ Facts"],
        ["lexical", "+ Search"],
        ["combined", "+ Both"],
      ]) {
        const tr = el("tr");
        tr.append(el("td", label));
        for (const row of d.summary.filter((r) => r.method === id))
          tr.append(el("td", (100 * row.mean_retention).toFixed(1) + "%"));
        table.append(tr);
      }
      nodes.push(table);
    }
    nodes.push(
      el("h3", "Reading the results"),
      el(
        "p",
        "Columns are input limits in cl100k_base tokens. Only conversations with a distinctive word shared between an earlier message and the withheld reply qualify. Search can displace useful recent text. The local chat uses a separate Qwen tokenizer.",
      ),
    );
    closePanels();
    modal("Conversation benchmarks", ...nodes);
  } catch (e) {
    fail(e);
  }
};
async function init() {
  setBusy(true);
  try {
    settings = await api("/memory/settings" + suffix);
    syncSettings();
    reset();
    await refresh();
  } catch (e) {
    fail(e);
  } finally {
    setBusy(false);
  }
}
init();
