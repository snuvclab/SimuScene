// ============================================================
// Lazy-loading carousel + on-scroll video loader.
//
// Videos must use  data-src  (NOT src) and  preload="none"  so the browser
// downloads NOTHING up front. We attach the real src only when a clip is
// actually about to be shown:
//   - inside a .carousel : only the current slide (and a 1-slide prefetch ahead)
//   - elsewhere on page  : when it scrolls into view (IntersectionObserver)
// This keeps the page from pulling every video at once.
// ============================================================

// Attach src from data-src (once), kicking off the download for this media only.
// Works for both <video> and <img>. Skips elements hidden by CSS (e.g. the
// "(our bg)" columns on narrow screens) so we never download what isn't shown.
function loadMedia(el) {
  if (!el.dataset.src || el.getAttribute("src")) return;
  if (el.offsetParent === null) return; // display:none -> don't fetch
  el.setAttribute("src", el.dataset.src);
  if (el.tagName === "VIDEO") el.load();
}
function loadMediaIn(el) {
  el.querySelectorAll("[data-src]").forEach(loadMedia);
}

// ---- Carousels (each manages its own slides independently) ----
document.querySelectorAll(".carousel").forEach((carousel) => {
  const slides = carousel.querySelector(".slides");
  if (!slides) return;

  const slideEls = Array.from(slides.children);
  const count = slideEls.length;
  const counter = carousel.querySelector(".slide-counter");
  let current = 0;

  const update = () => {
    slides.style.transform = `translateX(${current * -100}%)`;
    if (counter) counter.textContent = `${current + 1} / ${count}`;

    slideEls.forEach((slide, i) => {
      if (i === current) {
        loadMediaIn(slide); // load the visible slide's media (videos + imgs)
      }
      slide.querySelectorAll("video").forEach((v) => {
        if (i === current) {
          v.play().catch(() => {});
        } else {
          v.pause();
        }
      });
    });

    // Prefetch the next slide so the swipe feels instant (but don't autoplay it).
    const next = slideEls[(current + 1) % count];
    if (next && next !== slideEls[current]) loadMediaIn(next);
  };

  const go = (dir) => {
    if (count === 0) return;
    current = (current + dir + count) % count; // wrap-around
    update();
  };

  carousel.querySelector(".prev-slide")?.addEventListener("click", () => go(-1));
  carousel.querySelector(".next-slide")?.addEventListener("click", () => go(1));
  carousel.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") go(-1);
    if (e.key === "ArrowRight") go(1);
  });

  // "Show all baselines" toggle: reveal the auto-hidden (our bg) columns, then
  // load them in the current slide (they were skipped while display:none).
  const ourbgToggle = carousel.querySelector(".ourbg-toggle");
  if (ourbgToggle) {
    ourbgToggle.addEventListener("click", () => {
      const on = carousel.classList.toggle("show-ourbg");
      ourbgToggle.textContent = on
        ? "Hide extra baselines"
        : "Show all baselines (w/ our bg)";
      update(); // current slide now includes the revealed columns -> load + play
    });
  }

  update();
});

// ---- Tabs (e.g. Applications): show one panel at a time ----
document.querySelectorAll(".tabs").forEach((tabs) => {
  const btns = Array.from(tabs.querySelectorAll(".tab-btn"));
  const panels = Array.from(tabs.querySelectorAll(".tab-panel"));

  const activate = (id) => {
    btns.forEach((b) => b.classList.toggle("active", b.dataset.tab === id));
    panels.forEach((p) => {
      const on = p.dataset.tab === id;
      p.classList.toggle("active", on);
      if (on) {
        loadMediaIn(p); // panel is now visible -> load its media
        p.querySelectorAll("video").forEach((v) => v.play().catch(() => {}));
      } else {
        p.querySelectorAll("video").forEach((v) => v.pause());
      }
    });
  };

  btns.forEach((b) => b.addEventListener("click", () => activate(b.dataset.tab)));
});

// ---- Non-carousel media: load when scrolled into view ----
const onScreenMedia = Array.from(
  document.querySelectorAll("[data-src]")
).filter((el) => !el.closest(".carousel"));

if ("IntersectionObserver" in window) {
  const io = new IntersectionObserver(
    (entries, obs) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const el = entry.target;
        loadMedia(el);
        if (el.tagName === "VIDEO") el.play().catch(() => {});
        obs.unobserve(el); // load once
      });
    },
    { rootMargin: "200px 0px" } // start a little before it enters the viewport
  );
  onScreenMedia.forEach((el) => io.observe(el));
} else {
  // Old browsers: just load them.
  onScreenMedia.forEach(loadMedia);
}
