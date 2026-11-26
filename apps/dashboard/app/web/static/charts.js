(() => {
  const tooltip = document.createElement("div");
  tooltip.className = "chart-tooltip";
  tooltip.setAttribute("role", "tooltip");
  tooltip.hidden = true;
  document.body.append(tooltip);

  let active;
  let crosshair;
  let content;

  function hide(target) {
    if (target && target !== active) return;
    tooltip.hidden = true;
    if (crosshair) crosshair.hidden = true;
    active = crosshair = content = null;
  }

  function show(target, lines, x, y, line = null) {
    if (crosshair && crosshair !== line) crosshair.hidden = true;
    active = target;
    crosshair = line;
    if (content !== lines) {
      tooltip.replaceChildren(...lines.map((text, index) => {
        const item = document.createElement(index === 0 ? "strong" : "div");
        item.textContent = text;
        return item;
      }));
      content = lines;
    }
    tooltip.hidden = false;
    const left = Math.max(8, Math.min(x + 12, document.documentElement.clientWidth - tooltip.offsetWidth - 8));
    const above = y - tooltip.offsetHeight - 10;
    const top = above > 8 ? above : Math.min(y + 10, window.innerHeight - tooltip.offsetHeight - 8);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${Math.max(8, top)}px`;
  }

  for (const mark of document.querySelectorAll(".chart [data-tip]")) {
    if (mark.hasAttribute("data-best-epoch")) continue;
    const lines = JSON.parse(mark.dataset.tip);
    const showMark = () => {
      const bounds = mark.getBoundingClientRect();
      show(mark, lines, bounds.left + bounds.width / 2, bounds.top);
    };
    mark.addEventListener("pointerenter", showMark);
    mark.addEventListener("pointerleave", () => {
      if (document.activeElement !== mark) hide(mark);
    });
    mark.addEventListener("focus", showMark);
    mark.addEventListener("blur", () => hide(mark));
  }

  for (const plot of document.querySelectorAll("[data-line-plot]")) {
    const epochs = JSON.parse(plot.querySelector("[data-line-epochs]").textContent);
    const line = plot.querySelector(".chart-crosshair");
    const bestPoints = new Map();
    let index = 0;
    plot.tabIndex = 0;

    function inspect(bounds, y, lines = epochs[index].lines) {
      const epoch = epochs[index];
      line.style.setProperty("--at", `${epoch.x}%`);
      line.hidden = false;
      show(plot, lines, bounds.left + bounds.width * epoch.x / 100, y, line);
    }

    for (const mark of plot.querySelectorAll("[data-best-epoch]")) {
      const bestIndex = epochs.findIndex(epoch => epoch.epoch === Number(mark.dataset.bestEpoch));
      const lines = [...JSON.parse(mark.dataset.tip), ...epochs[bestIndex].lines];
      bestPoints.set(mark, { index: bestIndex, lines });
      mark.addEventListener("focus", () => {
        index = bestIndex;
        inspect(plot.getBoundingClientRect(), mark.getBoundingClientRect().top, lines);
      });
      mark.addEventListener("blur", () => hide(plot));
    }

    plot.addEventListener("pointermove", (event) => {
      const bounds = plot.getBoundingClientRect();
      const best = bestPoints.get(event.target.closest("[data-best-epoch]"));
      const x = 100 * (event.clientX - bounds.left) / bounds.width;
      index = best?.index ?? epochs.reduce((nearest, epoch, i) =>
        Math.abs(epoch.x - x) < Math.abs(epochs[nearest].x - x) ? i : nearest, 0);
      inspect(bounds, event.clientY, best?.lines);
    });
    plot.addEventListener("pointerleave", () => {
      if (document.activeElement !== plot) hide(plot);
    });
    plot.addEventListener("focus", () => {
      const bounds = plot.getBoundingClientRect();
      inspect(bounds, bounds.top);
    });
    plot.addEventListener("blur", () => hide(plot));
    plot.addEventListener("keydown", (event) => {
      if (event.target !== plot) return;
      switch (event.key) {
        case "ArrowLeft": index = Math.max(0, index - 1); break;
        case "ArrowRight": index = Math.min(epochs.length - 1, index + 1); break;
        case "Home": index = 0; break;
        case "End": index = epochs.length - 1; break;
        default: return;
      }
      event.preventDefault();
      const bounds = plot.getBoundingClientRect();
      inspect(bounds, bounds.top);
    });
  }

  for (const selector of document.querySelectorAll("[data-heat-selector]")) {
    const [model, arm] = selector.querySelectorAll("select");
    const matrices = Array.from(selector.querySelectorAll("[data-matrix]"));
    const update = () => {
      hide();
      const choices = matrices.filter(matrix => matrix.dataset.matrix === model.value);
      if (arm) {
        const available = choices.map(matrix => matrix.dataset.arm);
        for (const option of arm.options) option.disabled = !available.includes(option.value);
        if (!available.includes(arm.value)) arm.value = available[0];
      }
      for (const matrix of matrices) matrix.hidden = !(choices.includes(matrix) &&
        (!arm || matrix.dataset.arm === arm.value));
    };
    model.addEventListener("change", update);
    arm?.addEventListener("change", update);
    update();
  }

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") hide();
  });
  window.addEventListener("scroll", () => hide(), { passive: true });
  window.addEventListener("resize", () => hide());
})();
