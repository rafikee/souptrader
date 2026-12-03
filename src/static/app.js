// Three small things: selects marked data-submit send their form on change,
// tables marked data-sort can be sorted, and the P&L chart. No library. The chart draws the running total the page was
// given, green above zero and red below, with a crosshair on hover or touch.
(function () {
  document.querySelectorAll('select[data-submit]').forEach(function (select) {
    select.addEventListener('change', function () { select.form.submit(); });
  });

  // Tables marked data-sort: click a column heading to sort by it, again to
  // reverse. On a phone, where most columns are folded into each row, a
  // "Sort by" menu above the table does the same and a tap opens a row.
  document.querySelectorAll('table[data-sort]').forEach(function (table) {
    var body = table.tBodies[0];
    var heads = Array.prototype.slice.call(table.tHead.rows[0].cells);
    var current = { index: -1, dir: 0 };
    heads.forEach(function (head, i) {
      var was = head.getAttribute('aria-sort');
      if (was === 'ascending' || was === 'descending') current = { index: i, dir: was === 'ascending' ? 1 : -1 };
    });

    function sortBy(index, dir) {
      var text = heads[index].dataset.type === 'text';
      var rows = Array.prototype.slice.call(body.rows);
      rows.sort(function (a, b) {
        var x = a.cells[index].dataset.v, y = b.cells[index].dataset.v;
        var noX = x === undefined || x === '', noY = y === undefined || y === '';
        if (noX || noY) return noX - noY;            // blanks always last
        return dir * (text ? x.localeCompare(y) : parseFloat(x) - parseFloat(y));
      });
      rows.forEach(function (row) { body.appendChild(row); });
      heads.forEach(function (head, i) {
        if (head.dataset.type) head.setAttribute('aria-sort', i === index ? (dir > 0 ? 'ascending' : 'descending') : 'none');
      });
      current = { index: index, dir: dir };
      menu.value = String(index);
    }
    function firstDirection(index) { return heads[index].dataset.type === 'text' ? 1 : -1; }

    var bar = document.createElement('label');
    bar.className = 'sortbar';
    bar.appendChild(document.createTextNode('Sort by '));
    var menu = document.createElement('select');
    heads.forEach(function (head, i) {
      if (!head.dataset.type) return;
      var option = document.createElement('option');
      option.value = String(i);
      option.textContent = head.dataset.label || head.textContent.trim();
      menu.appendChild(option);
      head.tabIndex = 0;
      head.setAttribute('role', 'columnheader button');
      function go() { sortBy(i, current.index === i ? -current.dir : firstDirection(i)); }
      head.addEventListener('click', go);
      head.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); go(); }
      });
    });
    bar.appendChild(menu);
    menu.value = String(current.index);
    menu.addEventListener('change', function () { var i = Number(menu.value); sortBy(i, firstDirection(i)); });
    table.parentNode.insertBefore(bar, table);

    body.addEventListener('click', function (event) {
      if (event.target.closest('a')) return;
      var row = event.target.closest('tr');
      if (row) row.classList.toggle('open');
    });
  });

  var box = document.getElementById('chart');
  var source = document.getElementById('chart-data');
  if (!box || !source) return;
  var points = JSON.parse(source.textContent);
  if (points.length < 2) return;

  var NS = 'http://www.w3.org/2000/svg';
  var GAIN = '#0aa672', LOSS = '#e5364f', INK = '#1b2437', GRID = '#e6e9ef';

  function el(name, attrs, parent) {
    var node = document.createElementNS(NS, name);
    for (var key in attrs) node.setAttribute(key, attrs[key]);
    if (parent) parent.appendChild(node);
    return node;
  }

  function money(value, signed) {
    var sign = value < 0 ? '-' : (signed && value > 0 ? '+' : '');
    return sign + '$' + Math.abs(value).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function short(value) {
    var size = Math.abs(value);
    if (size >= 1000) return (value / 1000).toLocaleString('en-US', { maximumFractionDigits: 1 }) + 'K';
    return String(Math.round(value));
  }

  // Round steps for the horizontal lines: 1, 2 or 5 times a power of ten.
  function step(span) {
    var rough = span / 3, power = Math.pow(10, Math.floor(Math.log10(rough))), unit = rough / power;
    return (unit < 1.5 ? 1 : unit < 3.5 ? 2 : unit < 7.5 ? 5 : 10) * power;
  }

  var tip = document.createElement('div');
  tip.className = 'tip';
  tip.hidden = true;

  function draw() {
    var width = box.clientWidth, height = box.clientHeight;
    var left = 10, right = 46, top = 16, bottom = 26;
    var values = points.map(function (p) { return p.total; });
    var low = Math.min(0, Math.min.apply(null, values)), high = Math.max(0, Math.max.apply(null, values));
    if (high === low) high = low + 1;
    var gap = step(high - low);
    low = Math.floor(low / gap) * gap;
    high = Math.ceil(high / gap) * gap;

    function x(i) { return left + (width - left - right) * i / (points.length - 1); }
    function y(v) { return top + (height - top - bottom) * (high - v) / (high - low); }

    box.textContent = '';
    var svg = el('svg', { viewBox: '0 0 ' + width + ' ' + height, 'aria-hidden': 'true' }, box);

    for (var v = low; v <= high + gap / 2; v += gap) {
      var zero = Math.abs(v) < gap / 1000;
      el('line', { x1: left, x2: width - right, y1: y(v), y2: y(v), stroke: zero ? '#aab1bd' : GRID, 'stroke-width': 1 }, svg);
      el('text', { x: width - right + 6, y: y(v) + 4 }, svg).textContent = zero ? '0' : short(v);
    }

    var line = points.map(function (p, i) { return (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(p.total).toFixed(1); }).join('');
    var area = line + 'L' + x(points.length - 1).toFixed(1) + ' ' + y(0) + 'L' + x(0) + ' ' + y(0) + 'Z';
    var defs = el('defs', {}, svg);
    el('rect', { x: 0, y: 0, width: width, height: y(0) }, el('clipPath', { id: 'above' }, defs));
    el('rect', { x: 0, y: y(0), width: width, height: height - y(0) }, el('clipPath', { id: 'below' }, defs));
    [['above', GAIN], ['below', LOSS]].forEach(function (half) {
      var group = el('g', { 'clip-path': 'url(#' + half[0] + ')' }, svg);
      el('path', { d: area, fill: half[1], opacity: 0.12 }, group);
      el('path', { d: line, fill: 'none', stroke: half[1], 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, group);
    });

    // First, middle and last labels along the bottom.
    [[0, 'start'], [Math.floor((points.length - 1) / 2), 'middle'], [points.length - 1, 'end']].forEach(function (mark, n, all) {
      if (n === 1 && points.length < 5) return;
      el('text', { x: x(mark[0]), y: height - 8, 'text-anchor': mark[1] }, svg).textContent = points[mark[0]].label;
    });

    var cross = el('line', { y1: top, y2: height - bottom, stroke: INK, 'stroke-width': 1, opacity: 0.35, visibility: 'hidden' }, svg);
    var dot = el('circle', { r: 4.5, stroke: '#fff', 'stroke-width': 2, visibility: 'hidden' }, svg);
    box.appendChild(tip);

    function show(event) {
      var bounds = box.getBoundingClientRect();
      var at = (event.clientX - bounds.left - left) / (width - left - right) * (points.length - 1);
      var i = Math.max(0, Math.min(points.length - 1, Math.round(at)));
      var p = points[i];
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
      dot.setAttribute('cx', x(i)); dot.setAttribute('cy', y(p.total));
      dot.setAttribute('fill', p.total < 0 ? LOSS : GAIN); dot.setAttribute('visibility', 'visible');
      tip.textContent = '';
      var head = document.createElement('span'); head.textContent = p.label; tip.appendChild(head);
      var total = document.createElement('b'); total.textContent = money(p.total, true); tip.appendChild(total);
      if (p.change !== null) {
        var change = document.createElement('span'); change.textContent = money(p.change, true) + ' that month'; tip.appendChild(change);
      }
      tip.hidden = false;
      var room = width - right - tip.offsetWidth;
      tip.style.left = Math.max(6, Math.min(room, x(i) < width / 2 ? x(i) + 12 : x(i) - tip.offsetWidth - 12)) + 'px';
    }
    function hide() {
      cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); tip.hidden = true;
    }
    box.onpointermove = show;
    box.onpointerdown = show;
    box.onpointerleave = hide;
  }

  draw();
  var pending;
  window.addEventListener('resize', function () { clearTimeout(pending); pending = setTimeout(draw, 100); });
})();
