/* ── State ────────────────────────────────────────────────────────────────── */
let DATA         = [];
let curProto     = 'Bitcoin';
let curMetric    = 'Total Blocos';
let curChartType = 'bar';
let curRadarMode = 'family';
let selAlgs      = new Set(['ExtraTrees','LightGBM','MLP','SVR']);

/* ── Helpers ─────────────────────────────────────────────────────────────── */
function dedup(rows) {
  const m = new Map();
  for (const r of rows) {
    const k = `${r.blockchain}|${r.target}|${r.algorithm}`;
    if (!m.has(k) || +r.r2_mean > +m.get(k).r2_mean) m.set(k, r);
  }
  return [...m.values()];
}

function get(bc, tgt, alg) {
  return DATA.find(r => r.blockchain === bc && r.target === tgt && r.algorithm === alg);
}

function fmt(v) {
  return v !== null && v !== undefined ? (+v).toFixed(4).replace('.', ',') : '—';
}

function avg(arr) { return arr.length ? arr.reduce((s, v) => s + v, 0) / arr.length : 0; }

/* ── Normalize compact FD rows to full format ────────────────────────────── */
function normalizeFD() {
  return FD.map(r => ({
    blockchain: r.bc,
    target:     r.tg,
    algorithm:  r.al,
    r2_mean:    r.r2,
    r2_std:     r.sd,
    mape_mean:  r.mp
  }));
}

/* ── Render all charts ───────────────────────────────────────────────────── */
function initCharts() {
  buildBestCards('Bitcoin',  'best-btc', BTC_METRICS);
  buildBestCards('Ethereum', 'best-eth', ETH_METRICS);
  buildHeatmap('Bitcoin',  'heatmap-btc', BTC_METRICS);
  buildHeatmap('Ethereum', 'heatmap-eth', ETH_METRICS);
  updateControls();
  buildChart();
}

/* ── Data loading: use fallback immediately, try CSV in background ───────── */
function loadData() {
  DATA = dedup(normalizeFD());
  initCharts();

  Papa.parse(CSV_URL, {
    download:true, header:true, skipEmptyLines:true,
    complete({ data }) {
      const fresh = dedup(data);
      if (fresh.length > 0) {
        DATA = fresh;
        initCharts();
      }
    },
    error() { /* fallback already rendered */ }
  });
}

/* ── Controls visibility ─────────────────────────────────────────────────── */
function updateControls() {
  const t = curChartType;

  document.getElementById('proto-tabs').style.display   = t === 'compare' ? 'none' : 'flex';
  document.getElementById('radar-row').style.display    = t === 'radar'   ? 'flex' : 'none';

  const showMetric = t === 'bar' || t === 'compare' || t === 'mape';
  document.getElementById('metric-label').style.display = showMetric ? 'block' : 'none';
  document.getElementById('metric-pills').style.display = showMetric ? 'flex'  : 'none';

  const showAlgs = t === 'radar' && curRadarMode === 'alg';
  document.getElementById('alg-label').style.display   = showAlgs ? 'block' : 'none';
  document.getElementById('alg-pills').style.display   = showAlgs ? 'flex'  : 'none';

  if (showMetric) buildMetricPills();
  if (showAlgs)   buildAlgPills();
}

/* ── Metric pills ─────────────────────────────────────────────────────────── */
function buildMetricPills() {
  const metrics = curChartType === 'compare' ? SHARED_METRICS :
                  (curProto === 'Bitcoin' ? BTC_METRICS : ETH_METRICS);
  if (!metrics.includes(curMetric)) curMetric = metrics[0];
  document.getElementById('metric-pills').innerHTML = metrics.map(m => `
    <button class="sel-pill${m === curMetric ? ' active' : ''}" onclick="setMetric('${m}')">${m}</button>
  `).join('');
}

/* ── Algorithm pills (multi-select) ──────────────────────────────────────── */
function buildAlgPills() {
  document.getElementById('alg-pills').innerHTML = ALG_ORDER.map(a => `
    <button class="sel-pill${selAlgs.has(a) ? ' active multi' : ''}"
            onclick="toggleAlg('${a}')"
            style="${selAlgs.has(a) ? `border-color:${ALG_COLORS[a]};background:${ALG_COLORS[a]};color:#fff` : ''}"
    >${ALG_LABEL[a]}</button>
  `).join('');
}

/* ── Switchers ────────────────────────────────────────────────────────────── */
function setProto(proto) {
  curProto = proto;
  if (curChartType !== 'compare') curMetric = (proto === 'Bitcoin' ? BTC_METRICS : ETH_METRICS)[0];
  document.getElementById('ptab-btc').classList.toggle('active', proto === 'Bitcoin');
  document.getElementById('ptab-eth').classList.toggle('active', proto === 'Ethereum');
  updateControls();
  buildChart();
}

function setMetric(metric) {
  curMetric = metric;
  document.querySelectorAll('#metric-pills .sel-pill').forEach(b => {
    b.classList.toggle('active', b.textContent.trim() === metric);
  });
  buildChart();
}

function setChartType(type) {
  curChartType = type;
  document.querySelectorAll('.ctype-pill').forEach(b => b.classList.toggle('active', b.dataset.type === type));
  updateControls();
  buildChart();
}

function setRadarMode(mode) {
  curRadarMode = mode;
  document.getElementById('radar-fam-btn').classList.toggle('active', mode === 'family');
  document.getElementById('radar-alg-btn').classList.toggle('active', mode === 'alg');
  updateControls();
  buildRadar();
}

function toggleAlg(alg) {
  if (selAlgs.has(alg)) { if (selAlgs.size > 1) selAlgs.delete(alg); }
  else selAlgs.add(alg);
  buildAlgPills();
  buildRadar();
}

/* ── Init ─────────────────────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', loadData);
