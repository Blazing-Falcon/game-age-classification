// Annotate page: one game at a time. Holds the tags of each screenshot, the age-group call, and
// the active-time clock, and sends them with the form. Keyboard shortcuts cover every control.
function readSession(key) {
  try {
    return window.sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeSession(key, value) {
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    // Private windows may refuse storage; the switch then lasts for this page only.
  }
}

const REVEAL_KEY = "annotate.revealFlagged";

document.addEventListener("alpine:init", () => {
  Alpine.data("annotator", () => {
    const data = JSON.parse(document.getElementById("annotate-data").textContent);
    const aspectByKey = Object.fromEntries(data.aspects.map((aspect) => [aspect.key, aspect]));
    const aspectById = Object.fromEntries(data.aspects.map((aspect) => [aspect.id, aspect]));

    return {
      images: data.images.map((image) => ({ ...image, hires: null })),
      tags: data.tags, // screenshot ID → aspect ID → level ID
      call: data.call || "",
      uncertain: Boolean(data.uncertain),
      recognized: Boolean(data.recognized),
      notes: data.notes || "",
      editing: data.editing,
      flagged: data.flagged,
      index: 0,
      // Saved images were already checked one by one; new ones (a new game, or screenshots
      // downloaded after the game was annotated) must each be seen before saving.
      seen: data.images.map((image) => image.saved),
      revealed: data.images.map(() => false),
      revealAll: false,
      activeMs: 0,
      lastTick: 0,
      visible: true,
      dirty: false,
      submitting: false,

      init() {
        this.revealAll = this.flagged && readSession(REVEAL_KEY) === "1";
        this.$watch("revealAll", (on) => {
          writeSession(REVEAL_KEY, on ? "1" : "0");
          this.markSeen();
        });
        for (const field of ["call", "uncertain", "recognized", "notes"]) {
          this.$watch(field, () => (this.dirty = true));
        }
        this.markSeen();
        this.loadFullResolution();
        this.lastTick = performance.now();
        this.visible = document.visibilityState === "visible";
        setInterval(() => this.tick(), 1000);
        document.addEventListener("visibilitychange", () => this.tick());
      },

      get current() {
        return this.images[this.index];
      },

      get clock() {
        const seconds = Math.floor(this.activeMs / 1000);
        return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
      },

      get canSave() {
        return Boolean(this.call) && this.seen.every(Boolean);
      },

      get saveHint() {
        const unseen = this.seen.filter((seen) => !seen).length;
        if (unseen) return `View the remaining ${unseen} screenshot${unseen > 1 ? "s" : ""} first.`;
        return "Choose an age group for the game.";
      },

      get seenText() {
        const seen = this.seen.filter(Boolean).length;
        return `${seen} of ${this.images.length} screenshots viewed`;
      },

      // Counts time only while the tab is visible.
      tick() {
        const now = performance.now();
        if (this.visible) this.activeMs += now - this.lastTick;
        this.lastTick = now;
        this.visible = document.visibilityState === "visible";
      },

      levelOf(aspectId, index = this.index) {
        return this.tags[this.images[index].id][aspectId];
      },

      set(aspectId, level) {
        this.tags[this.current.id][aspectId] = level;
        this.dirty = true;
      },

      toggle(aspectId) {
        const [off, on] = aspectById[aspectId].levels;
        this.set(aspectId, this.levelOf(aspectId) === off ? on : off);
      },

      cycle(aspect, step) {
        const levels = aspect.levels;
        const position = levels.indexOf(this.levelOf(aspect.id));
        this.set(aspect.id, levels[(position + step + levels.length) % levels.length]);
      },

      tagged(index) {
        const tags = this.tags[this.images[index].id];
        return data.aspects.some((aspect) => tags[aspect.id] !== aspect.levels[0]);
      },

      isBlurred(index) {
        return this.flagged && !this.revealAll && !this.revealed[index];
      },

      reveal(index) {
        this.revealed[index] = true;
        this.markSeen();
      },

      select(index) {
        if (index < 0 || index >= this.images.length) return;
        this.index = index;
        this.markSeen();
      },

      markSeen() {
        if (!this.isBlurred(this.index)) this.seen[this.index] = true;
      },

      setCall(group) {
        this.call = group;
      },

      // Local thumbnails show at once; Steam's full-resolution images replace them as they
      // arrive. If Steam fails, the thumbnails stay.
      loadFullResolution() {
        for (const image of this.images) {
          if (!image.full) continue;
          const loader = new Image();
          loader.onload = () => (image.hires = image.full);
          loader.src = image.full;
        }
      },

      openGuide() {
        if (!this.$refs.guide.open) this.$refs.guide.showModal();
      },

      closeGuide() {
        if (this.$refs.guide.open) this.$refs.guide.close();
      },

      save() {
        if (!this.canSave) return;
        this.submitting = true;
        this.$refs.form.requestSubmit();
      },

      confirmSkip(event) {
        if (this.dirty && !window.confirm("Skip this game? Its tags are not saved.")) {
          event.preventDefault();
          return;
        }
        this.submitting = true;
      },

      guardUnsaved(event) {
        if (this.dirty && !this.submitting) {
          event.preventDefault();
          event.returnValue = "";
        }
      },

      onKey(event) {
        if (event.altKey || event.ctrlKey || event.metaKey) return;
        if (this.$refs.guide.open) {
          if (event.key === "?") {
            event.preventDefault();
            this.closeGuide();
          }
          return; // Escape closes the dialog natively
        }
        if (event.target.closest("textarea, input[type='text'], select")) {
          if (event.key === "Escape") event.target.blur();
          return;
        }
        const key = event.key;
        let handled = true;
        if (key === "?") this.openGuide();
        else if (/^[0-9]$/.test(key)) this.select(key === "0" ? 9 : Number(key) - 1);
        else if (key === "ArrowRight") this.select(this.index + 1);
        else if (key === "ArrowLeft") this.select(this.index - 1);
        else if (key === "Enter") this.save();
        else {
          const letter = key.toLowerCase();
          if (data.callKeys[letter]) this.setCall(data.callKeys[letter]);
          else if (letter === "u") this.uncertain = !this.uncertain;
          else if (letter === "i") this.recognized = !this.recognized;
          else if (aspectByKey[letter]) this.cycle(aspectByKey[letter], event.shiftKey ? -1 : 1);
          else handled = false;
        }
        if (handled) event.preventDefault();
      },
    };
  });
});
