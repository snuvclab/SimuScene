// ============================================================
// Infinite (seamless) slot carousel + lazy media loading.
//
// - Pressing next at the last slide keeps moving RIGHT into the first slide
//   (and prev keeps moving LEFT) via cloned edge slides — no backward jump.
// - Videos use  data-src + preload="none"  so only the visible slide (and its
//   immediate neighbours) download.
// - All videos play at 2x speed.
// ============================================================

// Play a video at 2x.
function playVideo(v) {
  try { v.playbackRate = 2; } catch (e) {}
  v.play().catch(() => {});
}

// Attach src from data-src (once). Skips hidden elements (e.g. our-bg columns).
function loadMedia(el) {
  if (!el.dataset.src || el.getAttribute("src")) return;
  if (el.offsetParent === null) return; // display:none -> don't fetch
  el.setAttribute("src", el.dataset.src);
  if (el.tagName === "VIDEO") el.load();
}
function loadMediaIn(el) {
  el.querySelectorAll("[data-src]").forEach(loadMedia);
}

// ---- Carousels ----
document.querySelectorAll(".carousel").forEach((carousel) => {
  const track = carousel.querySelector(".slides");
  if (!track) return;

  const reals = Array.from(track.children);
  const N = reals.length;
  if (N === 0) return;

  // Clone the edges so the strip can wrap seamlessly in either direction.
  const firstClone = reals[0].cloneNode(true);
  const lastClone = reals[N - 1].cloneNode(true);
  firstClone.classList.add("clone");
  lastClone.classList.add("clone");
  track.appendChild(firstClone);
  track.insertBefore(lastClone, track.firstChild);

  const slides = Array.from(track.children); // [lastClone, r0 .. r(N-1), firstClone]
  let dom = 1; // index of the first real slide
  let animating = false;

  const place = (animate) => {
    track.style.transition = animate ? "transform 0.45s ease-in-out" : "none";
    track.style.transform = `translateX(${-dom * 100}%)`;
  };

  const refresh = () => {
    slides.forEach((sl, i) => {
      if (i === dom) loadMediaIn(sl);
      sl.querySelectorAll("video").forEach((v) => {
        if (i === dom) playVideo(v);
        else v.pause();
      });
    });
    // Prefetch neighbours so the swipe is instant.
    if (slides[dom + 1]) loadMediaIn(slides[dom + 1]);
    if (slides[dom - 1]) loadMediaIn(slides[dom - 1]);
  };

  place(false);
  void track.offsetWidth; // reflow
  refresh();

  const go = (dir) => {
    if (animating) return;
    animating = true;
    dom += dir;
    place(true);
    refresh();
  };

  track.addEventListener("transitionend", (e) => {
    if (e.propertyName !== "transform") return;
    animating = false;
    if (dom === N + 1) {
      // moved past the end onto the first-clone -> snap to the real first
      dom = 1;
      place(false);
      void track.offsetWidth;
      refresh();
    } else if (dom === 0) {
      // moved before the start onto the last-clone -> snap to the real last
      dom = N;
      place(false);
      void track.offsetWidth;
      refresh();
    }
  });

  carousel.querySelector(".prev-slide")?.addEventListener("click", () => go(-1));
  carousel.querySelector(".next-slide")?.addEventListener("click", () => go(1));
  carousel.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") go(-1);
    if (e.key === "ArrowRight") go(1);
  });

  // "Show all baselines" toggle: reveal auto-hidden (our bg) columns, then load them.
  const ourbgToggle = carousel.querySelector(".ourbg-toggle");
  if (ourbgToggle) {
    ourbgToggle.addEventListener("click", () => {
      const on = carousel.classList.toggle("show-ourbg");
      ourbgToggle.textContent = on
        ? "Hide extra baselines"
        : "Show all baselines (w/ our bg)";
      refresh();
    });
  }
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
        loadMediaIn(p);
        p.querySelectorAll("video").forEach(playVideo);
      } else {
        p.querySelectorAll("video").forEach((v) => v.pause());
      }
    });
  };

  btns.forEach((b) => b.addEventListener("click", () => activate(b.dataset.tab)));
});

// ---- Non-carousel media: load + play when scrolled into view ----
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
        if (el.tagName === "VIDEO") playVideo(el);
        obs.unobserve(el);
      });
    },
    { rootMargin: "200px 0px" }
  );
  onScreenMedia.forEach((el) => io.observe(el));
} else {
  onScreenMedia.forEach(loadMedia);
}
