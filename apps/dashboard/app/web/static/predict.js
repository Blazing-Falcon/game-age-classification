document.addEventListener("alpine:init", () => {
  Alpine.data("predictPage", () => ({
    files: [],
    model: "",
    busy: false,
    explaining: false,
    dragging: false,
    message: "",

    init() {
      this.model = this.$root.dataset.model;
    },

    get networkError() {
      return this.$root.closest("[data-network-error]").dataset.networkError;
    },

    get locked() {
      return this.busy || this.explaining;
    },

    get count() {
      const { counts, countTemplate } = this.$root.dataset;
      return countTemplate.replace("{count}", JSON.parse(counts)[this.files.length]);
    },

    destroy() {
      for (const [, url] of this.files) URL.revokeObjectURL(url);
    },

    clear() {
      this.destroy();
      this.files = [];
      this.$refs.picker.value = "";
      this.$refs.result.replaceChildren();
      this.message = "";
    },

    selectFiles(selection) {
      this.dragging = false;
      if (this.locked || this.$refs.picker.disabled || !selection.length) return;
      const files = Array.from(selection);
      this.clear();
      const { maxFiles, maxBytes, fileCount, fileSize } = this.$root.dataset;
      if (files.length > Number(maxFiles)) {
        this.message = fileCount;
      } else if (files.some(file => file.size > Number(maxBytes))) {
        this.message = fileSize;
      } else {
        this.files = files.map(file => [file, URL.createObjectURL(file)]);
      }
    },

    async submit(form) {
      if (this.locked || this.$refs.picker.disabled || !this.files.length) return;
      this.busy = true;
      this.message = "";
      this.$refs.result.replaceChildren();
      try {
        const body = new FormData();
        if (this.model) body.append("model", this.model);
        for (const [file] of this.files) body.append("screenshots", file);
        const response = await fetch(form.action, {
          method: "POST",
          headers: { "X-Predict-Partial": "1" },
          body,
        });
        if (response.headers.get("X-Predict-Partial") !== "1") {
          throw new Error();
        }
        this.$refs.result.innerHTML = await response.text();
        for (const preview of this.$refs.result.querySelectorAll("[data-preview-index]")) {
          preview.querySelector("img").src = this.files[Number(preview.dataset.previewIndex)][1];
          preview.hidden = false;
        }
      } catch {
        this.message = this.$root.dataset.networkError;
      } finally {
        this.busy = false;
      }
    },
  }));

  Alpine.data("predictCard", index => ({
    running: "",
    explained: "",

    async explain(method) {
      if (this.locked) return;
      const target = this.$refs.explanation;
      if (this.explained === method) {
        this.explained = "";
        target.replaceChildren();
        return;
      }
      this.running = method;
      this.explaining = true;
      const [file, url] = this.files[index];
      try {
        const body = new FormData();
        body.append("model", this.$root.closest("[data-model]").dataset.model);
        body.append("method", method);
        body.append("screenshots", file);
        const response = await fetch("/predict/explain", {
          method: "POST",
          headers: { "X-Predict-Partial": "1" },
          body,
        });
        if (response.headers.get("X-Predict-Partial") !== "1") throw new Error();
        target.innerHTML = await response.text();
        const shot = target.querySelector("[data-explain-shot]");
        if (shot) shot.src = url;
        this.explained = shot ? method : "";
      } catch {
        this.explained = "";
        target.textContent = this.networkError;
      } finally {
        this.running = "";
        this.explaining = false;
      }
    },
  }));
});
