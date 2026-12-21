/*
 * Numina site layout: a table of contents on the right of each single page, and a
 * fixed footer that stays outside the scrolling content pane.
 *
 * - Runs on Doxygen pages: the main page, the module pages and the related pages. A page
 *   is recognised by its div.contents holding a div.textblock and no member
 *   declarations (.memitem, .memberdecls, .groupheader). Class and file pages are left alone.
 * - Collects the h2 and h3 headings of the page text, and moves the text into a
 *   two-column grid with the table of contents on the right. The table is hidden below
 *   900 px. The link of the section in view is highlighted while scrolling.
 * - Doxygen sizes #doc-content and #side-nav to the window minus the header and the
 *   nav path. The fixed footer is subtracted here too, so that nothing sits under it.
 *
 * Every step is optional: without this script the pages still render, with the footer
 * at the end of the page.
 */
(function () {
  'use strict';

  function slugify(text) {
    return text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'section';
  }

  function headingId(h, index) {
    var anchor = h.querySelector('a.anchor[id]');
    if (anchor) { return anchor.id; }
    if (h.id) { return h.id; }
    h.id = 'numina-' + slugify(h.textContent) + '-' + index;
    return h.id;
  }

  function buildToc() {
    var page = document.querySelector('div.contents');
    if (!page || page.querySelector('.memitem, .memberdecls, .groupheader')) { return; }
    var text = page.querySelector('div.textblock');
    if (!text) { return; }

    var heads = Array.prototype.slice.call(text.querySelectorAll('h1, h2, h3'));
    if (heads.length < 2) { return; }

    var list = document.createElement('ul');
    var links = [];
    heads.forEach(function (h, i) {
      var id = headingId(h, i);
      var li = document.createElement('li');
      if (h.tagName === 'H3') { li.className = 'numina-toc-sub'; }
      if (h.tagName === 'H1') { li.className = 'numina-toc-top'; }
      var a = document.createElement('a');
      a.href = '#' + id;
      a.textContent = h.textContent.replace(/\s+/g, ' ').trim();
      li.appendChild(a);
      list.appendChild(li);
      links.push({ heading: h, link: a });
    });

    var nav = document.createElement('nav');
    nav.className = 'numina-toc';
    nav.setAttribute('aria-label', 'On this page');
    var title = document.createElement('p');
    title.textContent = 'On this page';
    nav.appendChild(title);
    nav.appendChild(list);

    var grid = document.createElement('div');
    grid.className = 'numina-grid';
    var main = document.createElement('div');
    main.className = 'numina-main';
    text.parentNode.insertBefore(grid, text);
    main.appendChild(text);
    grid.appendChild(main);
    grid.appendChild(nav);

    var content = document.getElementById('doc-content');
    function highlight() {
      var limit = 120;
      var current = null;
      links.forEach(function (item) {
        var top = item.heading.getBoundingClientRect().top;
        if (top - limit <= 0) { current = item; }
      });
      links.forEach(function (item) {
        item.link.classList.toggle('is-active', item === current);
      });
    }
    (content || window).addEventListener('scroll', highlight, { passive: true });
    highlight();
  }

  function fitLayout() {
    var footer = document.querySelector('footer.numina-footer');
    var footerH = footer ? footer.offsetHeight : 0;
    document.documentElement.style.setProperty('--numina-footer-h', footerH + 'px');

    var top = document.getElementById('top');
    var topH = top ? top.offsetHeight : 0;
    var available = window.innerHeight - topH - footerH;
    if (available < 120) { available = 120; }

    var content = document.getElementById('doc-content');
    if (content) { content.style.height = available + 'px'; }
    var side = document.getElementById('side-nav');
    if (side) { side.style.height = available + 'px'; }
    var tree = document.getElementById('nav-tree');
    if (tree) { tree.style.height = (available - 32) + 'px'; }
  }

  /*
   * The logo in the title bar links to the home page of the documentation. Doxygen
   * writes it as a plain image, so it is wrapped here. The site is flat (every page
   * sits next to index.html), so a relative link is correct both on GitHub Pages and
   * when the files are opened locally.
   */
  function linkLogo() {
    var logo = document.querySelector('#projectlogo');
    if (!logo || logo.querySelector('a')) { return; }
    var img = logo.querySelector('img');
    if (!img) { return; }
    var link = document.createElement('a');
    link.href = 'index.html';
    link.title = 'Numina documentation: home page';
    img.parentNode.insertBefore(link, img);
    link.appendChild(img);
  }

  // Doxygen 1.9 has no PROJECT_ICON tag, so the favicon is attached here. The file is
  // copied next to the pages through HTML_EXTRA_FILES. Skipped when a page already has one.
  function addFavicon() {
    if (document.querySelector('link[rel~="icon"]')) { return; }
    var icon = document.createElement('link');
    icon.rel = 'icon';
    icon.type = 'image/png';
    icon.href = 'numina-favicon.png';
    document.head.appendChild(icon);
  }

  function start() {
    addFavicon();
    linkLogo();
    buildToc();
    fitLayout();
    window.addEventListener('resize', fitLayout);
    // Doxygen sets its own sizes after load; apply ours again once it has finished.
    window.setTimeout(fitLayout, 300);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
