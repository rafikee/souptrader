// Two small things: selects marked data-submit send their form on change, and
// the P&L chart. No library. The chart draws the running total the page was
// given, green above zero and red below, with a crosshair on hover or touch.
(function () {
  document.querySelectorAll('select[data-submit]').forEach(function (select) {
    select.addEventListener('change', function () { select.form.submit(); });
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
