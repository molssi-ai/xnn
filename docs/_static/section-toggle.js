/* Collapsible sections.
 *
 * On a page tagged with ".. rst-class:: xnn-collapse-sections" (the models
 * page), each top-level section title, and each section title one level below
 * it, gets a toggle button that opens and closes the text under it. A single
 * section tagged with ".. rst-class:: xnn-collapse" gets one too. Sections
 * start closed. A link to a section, or to anything inside it, opens that
 * section and the ones around it, and the browser's find-in-page opens a
 * closed section when it finds a match there. Without JavaScript every
 * section stays open.
 */
(function () {
  "use strict";

  var entries = [];

  function isOpen(entry) {
    return entry.button.getAttribute("aria-expanded") === "true";
  }

  function setOpen(entry, open) {
    entry.button.setAttribute("aria-expanded", open ? "true" : "false");
    entry.button.setAttribute("title", open ? "Hide this section" : "Show this section");
    if (open) {
      entry.body.removeAttribute("hidden");
    } else {
      // "until-found" keeps the text searchable where browsers support it;
      // elsewhere it acts as a plain hidden attribute.
      entry.body.hidden = "until-found";
    }
  }

  function build(section, index) {
    var heading = section.querySelector(":scope > h2, :scope > h3, :scope > h4");
    if (!heading) {
      return null;
    }

    var body = document.createElement("div");
    body.className = "xnn-section-body";
    body.id = (section.id || "xnn-section-" + index) + "-body";
    while (heading.nextSibling) {
      body.appendChild(heading.nextSibling);
    }
    section.appendChild(body);

    var button = document.createElement("button");
    button.type = "button";
    button.className = "xnn-section-toggle";
    button.setAttribute("aria-controls", body.id);
    heading.insertBefore(button, heading.firstChild);
    heading.classList.add("xnn-toggle-title");

    var entry = { section: section, body: body, button: button };
    button.addEventListener("click", function (event) {
      event.stopPropagation();
      setOpen(entry, !isOpen(entry));
    });
    // The whole title toggles too, except its permalink.
    heading.addEventListener("click", function (event) {
      if (!event.target.closest("a")) {
        setOpen(entry, !isOpen(entry));
      }
    });
    body.addEventListener("beforematch", function () {
      setOpen(entry, true);
    });
    setOpen(entry, false);
    return entry;
  }

  function openFor(id) {
    var target = id && document.getElementById(id);
    if (!target) {
      return false;
    }
    var opened = false;
    entries.forEach(function (entry) {
      if (entry.section.contains(target) && !isOpen(entry)) {
        setOpen(entry, true);
        opened = true;
      }
    });
    return opened;
  }

  function hashId(hash) {
    try {
      return decodeURIComponent(hash.slice(1));
    } catch (e) {
      return hash.slice(1);
    }
  }

  function init() {
    var sections = [];
    document.querySelectorAll("section.xnn-collapse-sections").forEach(function (page) {
      page.querySelectorAll(":scope > section, :scope > section > section").forEach(function (section) {
        sections.push(section);
      });
    });
    document.querySelectorAll("section.xnn-collapse").forEach(function (section) {
      if (sections.indexOf(section) < 0) {
        sections.push(section);
      }
    });
    sections.forEach(function (section, index) {
      var entry = build(section, index);
      if (entry) {
        entries.push(entry);
      }
    });
    if (!entries.length) {
      return;
    }

    // Open the target before the browser scrolls to it (table of contents,
    // cross references, permalinks).
    document.addEventListener(
      "click",
      function (event) {
        var link = event.target.closest && event.target.closest("a[href]");
        if (!link || !link.hash ||
            link.href.split("#")[0] !== window.location.href.split("#")[0]) {
          return;
        }
        openFor(hashId(link.hash));
      },
      true
    );
    window.addEventListener("hashchange", function () {
      var id = hashId(window.location.hash);
      if (openFor(id)) {
        document.getElementById(id).scrollIntoView();
      }
    });

    // A page opened with a link into a section.
    var id = hashId(window.location.hash);
    if (openFor(id)) {
      document.getElementById(id).scrollIntoView();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
