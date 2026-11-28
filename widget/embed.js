/* Widget « Nouvelles pages du wiki XD » – intégration en une ligne.
   Usage :
     <div data-wikixd-widget data-max="10"></div>
     <script src="https://gabrielplassat.github.io/wikixd/widget/embed.js" async></script>
   Attributs facultatifs : data-max, data-compact="1", data-titre="0",
   data-theme="light|dark|auto", data-transparent="1"                      */
(function () {
  var base = (document.currentScript && document.currentScript.src.replace(/embed\.js.*$/, "")) ||
             "https://gabrielplassat.github.io/wikixd/widget/";
  var frames = [];
  document.querySelectorAll("[data-wikixd-widget]").forEach(function (el) {
    if (el.dataset.wikixdReady) return;
    el.dataset.wikixdReady = "1";
    var p = new URLSearchParams();
    ["max", "compact", "titre", "theme", "transparent"].forEach(function (k) {
      if (el.dataset[k] != null) p.set(k, el.dataset[k]);
    });
    var f = document.createElement("iframe");
    f.src = base + "index.html" + (p.toString() ? "?" + p : "");
    f.title = "Nouvelles pages du wiki XD";
    f.loading = "lazy";
    f.style.cssText = "width:100%;border:0;display:block;height:" + (el.dataset.height || "420") + "px";
    el.appendChild(f);
    frames.push(f);
  });
  window.addEventListener("message", function (e) {
    if (!e.data || typeof e.data.wikixdWidgetHeight !== "number") return;
    frames.forEach(function (f) {
      if (f.contentWindow === e.source) f.style.height = e.data.wikixdWidgetHeight + "px";
    });
  });
})();
