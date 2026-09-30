// Gallery viewer: opens a screenshot over the grid without leaving the page, keeps the open
// image in the URL (Back closes it, a copied link reopens it), and steps with the arrow keys.
document.addEventListener("alpine:init", () => {
  Alpine.data("gallery", (initialImage) => ({
    showLabels: false,
    revealAll: false,
    revealed: [],
    current: null,
    pushed: false,

    init() {
      window.addEventListener("popstate", () => this.syncWithUrl());
      if (initialImage) this.show(initialImage, { push: false });
    },

    selectionQuery() {
      const params = new URLSearchParams(window.location.search);
      params.delete("image");
      return params.toString();
    },

    async show(id, { push = true } = {}) {
      this.current = id;
      await htmx.ajax("GET", `/gallery/view/${id}?${this.selectionQuery()}`, {
        target: "#viewer-body",
        swap: "innerHTML",
      });
      if (!this.$refs.dialog.open) this.$refs.dialog.showModal();
      const url = new URL(window.location.href);
      url.searchParams.set("image", id);
      if (push && !this.pushed) {
        history.pushState({ image: id }, "", url);
        this.pushed = true;
      } else {
        history.replaceState({ image: id }, "", url);
      }
      this.loadFullResolution(id);
    },

    // The local thumbnail shows at once; the full image comes from Steam and replaces it once
    // loaded. If Steam fails, the thumbnail stays.
    loadFullResolution(id) {
      const img = document.getElementById("viewer-img");
      const full = img && img.dataset.full;
      if (!full) return;
      const loader = new Image();
      loader.onload = () => {
        if (this.current === id) img.src = full;
      };
      loader.src = full;
    },

    step(direction) {
      const grid = document.querySelector("#viewer-body .viewer-grid");
      const id = grid && grid.dataset[direction];
      if (id) this.show(Number(id), { push: false });
    },

    reveal(id) {
      if (!this.revealed.includes(id)) this.revealed.push(id);
    },

    close() {
      if (this.pushed) {
        history.back(); // popstate hides the dialog
        return;
      }
      this.hide();
      const url = new URL(window.location.href);
      url.searchParams.delete("image");
      history.replaceState(null, "", url);
    },

    hide() {
      this.current = null;
      if (this.$refs.dialog.open) this.$refs.dialog.close();
    },

    syncWithUrl() {
      const id = new URLSearchParams(window.location.search).get("image");
      this.pushed = false;
      if (id) this.show(Number(id), { push: false });
      else this.hide();
    },

    onKey(event) {
      if (!this.$refs.dialog.open) return;
      if (event.key === "ArrowRight") this.step("next");
      else if (event.key === "ArrowLeft") this.step("prev");
    },
  }));
});
