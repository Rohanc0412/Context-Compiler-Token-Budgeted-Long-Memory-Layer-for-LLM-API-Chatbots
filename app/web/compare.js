"use strict";

(() => {
  const dialog = $("comparison"), form = $("cmpForm"), question = $("cmpQuestion"),
    example = $("cmpExample"), budget = $("cmpBudget"), status = $("cmpStatus"),
    pair = $("cmpPair"), sources = $("cmpSources"), tabs = $("cmpTabs");
  const small = matchMedia("(max-width: 710px)");
  const panes = [$("cmpA"), $("cmpB")];
  let examples, pending, generation = 0, active = 0;

  function tab(index, focus = false) {
    active = index;
    Array.from(tabs.children).forEach((btn, i) => {
      btn.setAttribute("aria-selected", String(i === index));
      btn.tabIndex = i === index ? 0 : -1;
      panes[i].hidden = small.matches && i !== index;
      panes[i].setAttribute("role", small.matches ? "tabpanel" : "region");
    });
    if (focus) tabs.children[index].focus();
  }
  small.addEventListener("change", () => tab(active));
  Array.from(tabs.children).forEach((btn, i) => {
    btn.onclick = () => tab(i);
    btn.onkeydown = (e) => {
      if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) {
        e.preventDefault();
        tab(e.key === "Home" ? 0 : e.key === "End" ? 1 : 1 - i, true);
      }
    };
  });

  function lock(value) {
    for (const node of [question, example, budget, $("cmpStrategy")]) node.disabled = value;
    $("cmpCancel").hidden = !value;
    $("cmpRun").hidden = value;
    form.setAttribute("aria-busy", String(value));
  }
  function clear() {
    pair.hidden = sources.hidden = tabs.hidden = true;
    for (const node of [...panes, sources, status]) node.replaceChildren();
    status.className = "";
  }
  function cancel() {
    generation++;
    pending?.abort();
    pending = null;
    clear();
    lock(false);
  }
  function choose() {
    clear();
    const demo = examples?.[example.value];
    const history = demo ? demo.messages.map((text,i) => ({text, role:i%2?"assistant":"user"})) :
      events.filter((e) => e.visible !== false);
    question.value = demo?.question ?? input.value;
    const preview = $("cmpHistory");
    preview.querySelector("summary").textContent = "Preview history · " + history.length + " visible messages";
    const list = preview.querySelector("div");
    list.replaceChildren();
    if (!history.length) list.append(el("p","No earlier messages. Choose a sample to test recall."));
    history.forEach((e) => list.append(el("b",e.role === "user" ? "You" : "Assistant"),el("p", e.text)));
    preview.open = false;
    if (demo) budget.value = "512";
    else budget.value = $("budget").value;
  }
  $("compare").onclick = async () => {
    if (!settings?.enable_memory || busy) return;
    cancel();
    const current = generation;
    budget.replaceChildren(...Array.from($("budget").options, o => o.cloneNode(true)));
    dialog.showModal();
    lock(true);
    $("cmpCancel").hidden = true;
    dialog.scrollTop = 0;
    choose();
    try {
      examples ||= await api("/ui/examples");
      if (generation !== current || !dialog.open) return;
      example.replaceChildren(new Option("Current chat", ""));
      for (const [key, demo] of Object.entries(examples))
        example.add(new Option(demo.name + " · sample", key));
      example.value = input.value.trim() || events.length ? "" : "recall";
      choose();
      lock(false);
      question.focus();
    } catch (error) {
      if (generation !== current || !dialog.open) return;
      lock(false);
      status.textContent = error.message;
    }
  };
  $("cmpClose").onclick = () => dialog.close();
  $("cmpCancel").onclick = () => {
    cancel();
    status.textContent = "Cancelled. An in-progress model call may finish locally.";
  };
  dialog.onclose = () => {
    cancel();
    question.value = "";
    $("cmpHistory").querySelector("div").replaceChildren();
    example.value = "";
    $("compare").focus();
  };
  example.onchange = choose;
  $("cmpStrategy").onchange = budget.onchange = question.oninput = clear;

  const ms = n => n < 1000 ? n.toFixed(1) + " ms" : (n / 1000).toFixed(2) + " s";
  const readable = text => text.replaceAll("_", " ");
  function renderPane(row, i) {
    const pane = panes[i];
    const title = el("h3", i ? (row.strategy === "adaptive_v2" ? "Adaptive v2" : "Adaptive") : "Recent history");
    title.append(el("small", row.route ? readable(row.route) : "unavailable"));
    pane.append(title);
    if (row.status !== "ok") {
      pane.append(el("p",row.status === "infeasible_budget" ?
        "The required prompt exceeds this limit. Shorten the question or increase the budget." :
        "This trial could not finish (" + readable(row.status) + ")."));
      return;
    }
    const bar = el("div", null, "cmpBar"), fill = el("span");
    fill.style.width = (100 * row.input / row.effective) + "%";
    bar.append(fill);
    const metrics = el("dl");
    for (const [label, value] of [["Input",num(row.input)],["Output",num(row.output)],
          ["Compile", ms(row.compile_ms)],["Generate",ms(row.generation_ms)]]) {
      const item = el("div");
      item.append(el("dt",label),el("dd",value));
      metrics.append(item);
    }
    const detail = el("details");
    detail.append(el("summary","Inspect selection"));
    if (row.outside_suffix)
      detail.append(el("p",row.outside_suffix + " earlier messages outside the recent window."));
    for (const choice of row.choices)
      detail.append(el("p", readable(choice.reason) + " · " + choice.tokens + " tokens"));
    const why = [...new Set(row.excluded.map(e => readable(e[1])))];
    if (why.length) detail.append(el("p","Skipped candidates · " + why.join(", ")));
    detail.append(el("small","Compiled messages · contact patterns masked"));
    for (const message of row.prompt)
      detail.append(el("pre",message.content));
    pane.append(metrics,bar,formatted(row.answer),detail);
  }

  function show(data) {
    const [a,b] = data.trials;
    pair.setAttribute("aria-label", "Compared replies");
    $("cmpTabB").textContent = b.strategy === "adaptive_v2" ? "Adaptive v2" : "Adaptive";
    data.trials.forEach(renderPane);
    pair.hidden = tabs.hidden = false;
    tab(0);
    if (data.comparable) {
      const d = data.tokens_saved;
      const change = d ? num(Math.abs(d)) + (d > 0 ? " fewer" : " more") : "the same number of";
      const delta = key => (b[key] > a[key] ? "+" : b[key] < a[key] ? "−" : "") +
        ms(Math.abs(b[key] - a[key]));
      status.textContent = "Adaptive used " + change + " input tokens. " +
        "Compile " + delta("compile_ms") + " · Generate " + delta("generation_ms") + ". " +
        "Generation ran sequentially. Answers are unrated.";
    } else status.textContent = "Incomplete pair. No comparison score.";
    const merged = new Map();
    for (const [side,row] of [a,b].entries()) for (const item of row.source) {
      let entry = merged.get(item.id);
      if (!entry) {
        entry = {position:item.position,role:item.role, panels:[[],[]]};
        merged.set(item.id,entry);
      }
      entry.panels[side].push(item.text);
    }
    sources.hidden = false;
    sources.append(el("h3","Source comparison · " + merged.size));
    if (!merged.size) sources.append(el("p","Neither strategy selected earlier messages."));
    const chronological = [...merged.values()].sort((a,b) =>
      (a.position ?? Infinity) - (b.position ?? Infinity));
    for (const item of chronological) {
      const [left,right] = item.panels.map(list => list.join("\n"));
      const detail = el("details"), summary = el("summary");
      const label = left && right ? "Both" : left ? "Recent only" : "Adaptive only";
      summary.append(el("span", label, left && right ? "shared" : left ? "recent" : "adaptive"), document.createTextNode(" " +
        (item.position ? "Message " + item.position : "Saved evidence") + " · " + item.role));
      detail.append(summary);
      if (left && right && left !== right) {
        detail.append(el("b","Recent"),el("p",left),el("b","Adaptive"),el("p",right));
      } else detail.append(el("p",left || right));
      sources.append(detail);
    }
  }
  form.onsubmit = async e => {
    e.preventDefault();
    if (pending || !question.value.trim()) return;
    clear();
    const current = ++generation, rev = revision;
    const data = {...scope(), message:question.value.trim(), input_budget_tokens:Number(budget.value),
      strategy:$("cmpStrategy").value, example:example.value || null};
    pending = new AbortController();
    const controller = pending;
    const timeout = setTimeout(() => controller.abort(), 180000);
    lock(true);
    status.className = "working";
    status.textContent = "Generating two replies on this CPU. Cancellation takes effect between replies.";
    try {
      const response = await fetch("/ui/compare", {method:"POST",headers:{"Content-Type":"application/json"},
        signal:controller.signal,body:JSON.stringify(data),cache:"no-store"});
      const result = await response.json();
      if (generation !== current || rev !== revision || !dialog.open) return;
      if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Check the question and budget.");
      show(result);
    } catch(error) {
      if (generation === current && dialog.open) status.textContent =
        error.name === "AbortError" ? "Timed out. Try a shorter question." : error.message;
    } finally {
      clearTimeout(timeout);
      if (generation === current) {
        pending = null;
        status.className = "";
        lock(false);
      }
    }
  };
})();

