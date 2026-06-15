/* ── Heatmap ──────────────────────────────────────────────────────────────── */
function buildHeatmap(proto, id, metrics) {
  const algs = ALG_ORDER.filter(a => DATA.some(r => r.blockchain === proto && r.algorithm === a));
  const z    = algs.map(a => metrics.map(m => { const r = get(proto, m, a); return r ? +r.r2_mean : null; }));
  const text = z.map(row => row.map(v => v !== null ? fmt(v) : '—'));

  Plotly.newPlot(id, [{
    type:'heatmap', z, x:metrics, y:algs.map(a => ALG_LABEL[a]), text,
    texttemplate:'%{text}',
    colorscale:[[0,'#f8fafc'],[0.15,'#dbeafe'],[0.5,'#3b82f6'],[0.85,'#1d4ed8'],[1,'#1e3a8a']],
    zmin:0, zmax:1, showscale:true,
    colorbar:{ title:{ text:'R²', side:'right' }, thickness:14, len:.85 },
    hovertemplate:'<b>%{y}</b><br>%{x}<br>R² = %{text}<extra></extra>'
  }], {
    margin:{ l:118, r:70, t:16, b:70 },
    height: algs.length * 34 + 100,
    xaxis:{ tickfont:{ size:11 }, fixedrange:true },
    yaxis:{ tickfont:{ size:11 }, fixedrange:true },
    font:{ family:'Inter, sans-serif', size:11 },
    paper_bgcolor:'white', plot_bgcolor:'white'
  }, { responsive:true, displayModeBar:false });
}

/* ── Best cards (static from BEST constant) ───────────────────────────────── */
function buildBestCards(proto, id, metrics) {
  const b = BEST[proto];
  document.getElementById(id).innerHTML = metrics.map(m => `
    <div class="best-card">
      <div class="metric">${m}</div>
      <div class="alg">${b[m].alg}</div>
      <div class="r2 ${b[m].cls}">R² = ${b[m].r2}</div>
    </div>`).join('');
}

/* ── Chart dispatcher ─────────────────────────────────────────────────────── */
function buildChart() {
  document.getElementById('chart-cap-dyn').textContent = CHART_CAPS[curChartType];
  switch (curChartType) {
    case 'bar':     buildBarChart();    break;
    case 'scatter': buildScatter();     break;
    case 'radar':   buildRadar();       break;
    case 'compare': buildCompare();     break;
    case 'family':  buildFamilyChart(); break;
    case 'mape':    buildMapeRanking(); break;
  }
}

/* ── 1. Bar chart ─────────────────────────────────────────────────────────── */
function buildBarChart() {
  const rows = DATA.filter(r => r.blockchain === curProto && r.target === curMetric);
  const algs = ALG_ORDER.filter(a => rows.some(r => r.algorithm === a));
  Plotly.newPlot('chart-bar', [{
    type:'bar',
    x: algs.map(a => ALG_LABEL[a]),
    y: algs.map(a => { const r = rows.find(x => x.algorithm === a); return r ? +r.r2_mean : 0; }),
    error_y:{
      type:'data',
      array: algs.map(a => { const r = rows.find(x => x.algorithm === a); return r ? +r.r2_std : 0; }),
      visible:true, color:'#6b7280', thickness:1.5
    },
    marker:{ color: algs.map(a => ALG_COLORS[a] || FAMILY_COLOR[ALG_FAMILY[a]]) },
    hovertemplate:'<b>%{x}</b><br>R² = %{y:.4f} ± %{error_y.array:.4f}<extra></extra>'
  }], {
    margin:{ l:50, r:20, t:16, b:100 }, height:380,
    xaxis:{ tickfont:{ size:10 }, tickangle:-35, fixedrange:true },
    yaxis:{ title:'R²', range:[0,1.08], tickfont:{ size:11 }, fixedrange:true, gridcolor:'#f1f5f9' },
    font:{ family:'Inter, sans-serif', size:11 }, paper_bgcolor:'white', plot_bgcolor:'white'
  }, { responsive:true, displayModeBar:false });
}

/* ── 2. Scatter R² × MAPE ────────────────────────────────────────────────── */
function buildScatter() {
  const metrics = curProto === 'Bitcoin' ? BTC_METRICS : ETH_METRICS;
  const traces  = metrics.map(m => {
    const rows = DATA.filter(r => r.blockchain === curProto && r.target === m);
    return {
      type:'scatter', mode:'markers', name:m,
      x: rows.map(r => +r.mape_mean),
      y: rows.map(r => +r.r2_mean),
      text: rows.map(r => ALG_LABEL[r.algorithm] || r.algorithm),
      marker:{ size:11, color:METRIC_COLOR[m], opacity:.85, line:{ width:1.5, color:'white' } },
      hovertemplate:'<b>%{text}</b><br>Métrica: ' + m + '<br>R² = %{y:.4f}<br>MAPE = %{x:.2f}%<extra></extra>'
    };
  });
  Plotly.newPlot('chart-bar', traces, {
    margin:{ l:60, r:30, t:30, b:60 }, height:460,
    xaxis:{ title:'MAPE (%)', fixedrange:true, tickfont:{ size:11 }, gridcolor:'#f1f5f9', zeroline:false },
    yaxis:{ title:'R²', range:[-0.1,1.12], fixedrange:true, tickfont:{ size:11 }, gridcolor:'#f1f5f9' },
    legend:{ orientation:'h', y:-0.18, font:{ size:11 } },
    font:{ family:'Inter, sans-serif', size:11 }, paper_bgcolor:'white', plot_bgcolor:'white',
    shapes:[{ type:'rect', xref:'paper', yref:'paper', x0:0, y0:.72, x1:.22, y1:1, fillcolor:'rgba(5,150,105,.06)', line:{ width:0 } }],
    annotations:[{ xref:'paper', yref:'paper', x:.01, y:.99, xanchor:'left', yanchor:'top', text:'← ideal', font:{ size:10, color:'#059669' }, showarrow:false }]
  }, { responsive:true, displayModeBar:false });
}

/* ── 3. Radar ─────────────────────────────────────────────────────────────── */
function buildRadar() {
  const metrics = curProto === 'Bitcoin' ? BTC_METRICS : ETH_METRICS;
  let traces;

  if (curRadarMode === 'family') {
    const families = ['Ensemble','Neural','Kernel','Instância','Linear'];
    traces = families.map(fam => {
      const algs = FAMILY_ALGS[fam];
      const r = metrics.map(m => avg(algs.map(a => { const d = get(curProto, m, a); return d ? +d.r2_mean : 0; })));
      return {
        type:'scatterpolar', name:fam, fill:'toself', opacity:.2,
        r:[...r,r[0]], theta:[...metrics,metrics[0]],
        line:{ color:FAMILY_COLOR[fam], width:2.5 },
        marker:{ color:FAMILY_COLOR[fam], size:6 },
        hovertemplate:'<b>%{fullData.name}</b><br>%{theta}: R² = %{r:.4f}<extra></extra>'
      };
    });
  } else {
    const algs = ALG_ORDER.filter(a => selAlgs.has(a));
    traces = algs.map(a => {
      const r = metrics.map(m => { const d = get(curProto, m, a); return d ? +d.r2_mean : 0; });
      return {
        type:'scatterpolar', name:ALG_LABEL[a], fill:'toself', opacity:.15,
        r:[...r,r[0]], theta:[...metrics,metrics[0]],
        line:{ color:ALG_COLORS[a], width:2.5 },
        marker:{ color:ALG_COLORS[a], size:6 },
        hovertemplate:'<b>%{fullData.name}</b><br>%{theta}: R² = %{r:.4f}<extra></extra>'
      };
    });
    if (!traces.length) traces = [{ type:'scatterpolar', r:[0], theta:['—'], name:'Nenhum selecionado' }];
  }

  Plotly.newPlot('chart-bar', traces, {
    polar:{
      radialaxis:{ visible:true, range:[0,1], tickfont:{ size:10 }, gridcolor:'#e5e7eb', tickvals:[.25,.5,.75,1] },
      angularaxis:{ tickfont:{ size:12 } }
    },
    margin:{ l:50, r:50, t:30, b:60 }, height:460,
    legend:{ orientation:'h', y:-0.12, font:{ size:11 } },
    font:{ family:'Inter, sans-serif', size:11 }, paper_bgcolor:'white'
  }, { responsive:true, displayModeBar:false });
}

/* ── 4. BTC × ETH ─────────────────────────────────────────────────────────── */
function buildCompare() {
  const metric = SHARED_METRICS.includes(curMetric) ? curMetric : 'Total Blocos';
  const algs   = ALG_ORDER.filter(a => DATA.some(r => r.algorithm === a));
  Plotly.newPlot('chart-bar', [
    {
      type:'bar', name:'₿ Bitcoin', x:algs.map(a => ALG_LABEL[a]),
      y: algs.map(a => { const r = get('Bitcoin', metric, a); return r ? +r.r2_mean : 0; }),
      marker:{ color:'#f59e0b' },
      hovertemplate:'<b>%{x}</b><br>Bitcoin · ' + metric + '<br>R² = %{y:.4f}<extra></extra>'
    },
    {
      type:'bar', name:'Ξ Ethereum', x:algs.map(a => ALG_LABEL[a]),
      y: algs.map(a => { const r = get('Ethereum', metric, a); return r ? +r.r2_mean : 0; }),
      marker:{ color:'#6366f1' },
      hovertemplate:'<b>%{x}</b><br>Ethereum · ' + metric + '<br>R² = %{y:.4f}<extra></extra>'
    }
  ], {
    barmode:'group',
    margin:{ l:50, r:20, t:40, b:100 }, height:420,
    xaxis:{ tickfont:{ size:10 }, tickangle:-35, fixedrange:true },
    yaxis:{ title:'R²', range:[0,1.08], fixedrange:true, tickfont:{ size:11 }, gridcolor:'#f1f5f9' },
    legend:{ orientation:'h', y:1.12, font:{ size:12 } },
    title:{ text:'Métrica: ' + metric, font:{ size:12, color:'#6b7280' }, x:.5 },
    font:{ family:'Inter, sans-serif', size:11 }, paper_bgcolor:'white', plot_bgcolor:'white'
  }, { responsive:true, displayModeBar:false });
}

/* ── 5. Por Família ───────────────────────────────────────────────────────── */
function buildFamilyChart() {
  const metrics    = curProto === 'Bitcoin' ? BTC_METRICS : ETH_METRICS;
  const useMetrics = curProto === 'Bitcoin' ? metrics.filter(m => m !== 'Stale Rate') : metrics;
  const families   = ['Ensemble','Neural','Kernel','Instância','Linear'];
  const traces = families.map(fam => ({
    type:'bar', name:fam, x:useMetrics,
    y: useMetrics.map(m => avg(FAMILY_ALGS[fam].map(a => { const d = get(curProto, m, a); return d ? +d.r2_mean : 0; }))),
    marker:{ color:FAMILY_COLOR[fam] },
    hovertemplate:'<b>%{x}</b><br>' + fam + '<br>R² médio = %{y:.4f}<extra></extra>'
  }));
  Plotly.newPlot('chart-bar', traces, {
    barmode:'group',
    margin:{ l:50, r:20, t:20, b:80 }, height:400,
    xaxis:{ tickfont:{ size:11 }, fixedrange:true },
    yaxis:{ title:'R² médio', range:[0,1.08], fixedrange:true, tickfont:{ size:11 }, gridcolor:'#f1f5f9' },
    legend:{ orientation:'h', y:1.1, font:{ size:12 } },
    font:{ family:'Inter, sans-serif', size:11 }, paper_bgcolor:'white', plot_bgcolor:'white'
  }, { responsive:true, displayModeBar:false });
}

/* ── 6. Ranking MAPE ──────────────────────────────────────────────────────── */
function buildMapeRanking() {
  const rows = DATA.filter(r => r.blockchain === curProto && r.target === curMetric);
  const algs = ALG_ORDER.filter(a => rows.some(r => r.algorithm === a));
  const sorted = [...algs].sort((a, b) => {
    const ra = rows.find(x => x.algorithm === a), rb = rows.find(x => x.algorithm === b);
    return (ra ? +ra.mape_mean : 999) - (rb ? +rb.mape_mean : 999);
  });
  Plotly.newPlot('chart-bar', [{
    type:'bar', orientation:'h',
    y: sorted.map(a => ALG_LABEL[a]),
    x: sorted.map(a => { const r = rows.find(x => x.algorithm === a); return r ? +r.mape_mean : 0; }),
    marker:{ color: sorted.map(a => ALG_COLORS[a] || FAMILY_COLOR[ALG_FAMILY[a]]) },
    hovertemplate:'<b>%{y}</b><br>MAPE = %{x:.2f}%<extra></extra>'
  }], {
    margin:{ l:130, r:40, t:16, b:50 }, height:380,
    xaxis:{ title:'MAPE (%)', fixedrange:true, tickfont:{ size:11 }, gridcolor:'#f1f5f9' },
    yaxis:{ tickfont:{ size:11 }, fixedrange:true, autorange:'reversed' },
    font:{ family:'Inter, sans-serif', size:11 }, paper_bgcolor:'white', plot_bgcolor:'white'
  }, { responsive:true, displayModeBar:false });
}
