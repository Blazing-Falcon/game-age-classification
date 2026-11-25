document.addEventListener("alpine:init", () => {
  Alpine.data("predictPage", () => ({
    files: [],
    busy: false,
    dragging: false,
    message: "",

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
      if (this.busy || this.$refs.picker.disabled || !selection.length) return;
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
      if (this.busy || this.$refs.picker.disabled || !this.files.length) return;
      this.busy = true;
      this.message = "";
      this.$refs.result.replaceChildren();
      try {
        const body = new FormData();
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
});
