// ═══════════════════════════════════════════════════════════
// Config
// ═══════════════════════════════════════════════════════════
const API_BASE = localStorage.getItem('voc_api_base') || 'http://localhost:8000';
const ASPECTS = ['卫生', '服务', '位置', '设施', '餐饮', '性价比', '噪音', '停车'];
const ASPECT_COLORS = {
  '卫生': '#e74c3c', '服务': '#4a6cf7', '位置': '#27ae60', '设施': '#f39c12',
  '餐饮': '#e67e22', '性价比': '#8e44ad', '噪音': '#1abc9c', '停车': '#2c3e50'
};

let currentAspect = '卫生';
let currentHotelId = '';
let chartInstance = null;
let anomaliesData = [];

// ═══════════════════════════════════════════════════════════
// Init
// ═══════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
  buildAspectList();
  checkApiHealth();
  loadHotels();
  loadDashboard();
  window.addEventListener('resize', () => chartInstance?.resize());
});

document.getElementById('hotelSelect').addEventListener('change', (e) => {
  currentHotelId = e.target.value;
  loadDashboard();
});

document.getElementById('hotelSearch').addEventListener('input', debounce(function() {
  loadHotels(this.value);
}, 300));

// ═══════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════
async function apiGet(path) {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`API ${res.status}`);
  return res.json();
}

function debounce(fn, ms) {
  let timer;
  return function(...args) { clearTimeout(timer); timer = setTimeout(() => fn.apply(this, args), ms); };
}

function escHtml(s) {
  if (!s) return '';
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ═══════════════════════════════════════════════════════════
// Health check
// ═══════════════════════════════════════════════════════════
async function checkApiHealth() {
  const el = document.getElementById('apiStatus');
  try {
    await apiGet('/health');
    el.textContent = 'API 在线';
    el.className = 'api-status ok';
  } catch {
    el.textContent = 'API 离线';
    el.className = 'api-status err';
  }
}

// ═══════════════════════════════════════════════════════════
// Hotel list
// ═══════════════════════════════════════════════════════════
async function loadHotels(search) {
  const sel = document.getElementById('hotelSelect');
  try {
    const params = new URLSearchParams();
    if (search) params.set('hotel_name', search);
    const data = await apiGet(`/hotels?${params}`);
    const hotels = data.hotels || [];
    sel.innerHTML = '<option value="">全部酒店</option>' +
      hotels.map(h => `<option value="${h.hotel_id}" ${h.hotel_id === currentHotelId ? 'selected' : ''}>${escHtml(h.hotel_name)}</option>`).join('');
  } catch { /* keep existing options */ }
}

// ═══════════════════════════════════════════════════════════
// Aspect list
// ═══════════════════════════════════════════════════════════
function buildAspectList() {
  const container = document.getElementById('aspectList');
  container.innerHTML = ASPECTS.map(a => {
    const color = ASPECT_COLORS[a];
    return `<button class="aspect-btn${a === currentAspect ? ' active' : ''}" data-aspect="${a}" onclick="selectAspect('${a}')">
      <span class="aspect-dot" style="background:${color}"></span>${a}
    </button>`;
  }).join('');
}

function selectAspect(aspect) {
  currentAspect = aspect;
  document.querySelectorAll('.aspect-btn').forEach(b => b.classList.toggle('active', b.dataset.aspect === aspect));
  loadDashboard();
}

// ═══════════════════════════════════════════════════════════
// Load dashboard data
// ═══════════════════════════════════════════════════════════
async function loadDashboard() {
  await Promise.all([loadTimeseries(), loadAnomalies()]);
}

async function loadTimeseries() {
  const params = new URLSearchParams({ aspect: currentAspect, granularity: 'month' });
  if (currentHotelId) params.set('hotel_id', currentHotelId);

  try {
    const data = await apiGet(`/aspects/timeseries?${params}`);
    const series = data.series || [];
    renderChart(series);
    updateStats(series);
    document.getElementById('chartSource').textContent = `共 ${series.length} 个时间点`;
    document.getElementById('chartTitle').textContent = `${currentAspect}情感趋势`;
  } catch (e) {
    console.error('Timeseries load error:', e);
    renderChart([]);
  }
}

async function loadAnomalies() {
  const params = new URLSearchParams({ top_n: '20' });
  if (currentHotelId) params.set('scope', currentHotelId);
  else params.set('scope', 'all');

  try {
    const data = await apiGet(`/anomalies?${params}`);
    anomaliesData = data.anomalies || [];
    renderAnomalies(anomaliesData);
  } catch (e) {
    console.error('Anomalies load error:', e);
    document.getElementById('anomalyBody').innerHTML =
      '<tr><td colspan="7"><div class="empty-state"><p>异常数据加载失败</p></div></td></tr>';
  }
}

// ═══════════════════════════════════════════════════════════
// Stats
// ═══════════════════════════════════════════════════════════
function updateStats(series) {
  if (!series.length) {
    document.getElementById('statsRow').innerHTML =
      ASPECTS.slice(0, 4).map(a => `<div class="stat-card"><div class="stat-value">--</div><div class="stat-label">${a}情感</div></div>`).join('');
    return;
  }
  const latest = series[series.length - 1];
  const prev = series.length > 1 ? series[series.length - 2] : null;
  const change = prev && prev.avg_sentiment != null ? (latest.avg_sentiment - prev.avg_sentiment) : 0;
  const changeClass = change > 0.01 ? 'up' : change < -0.01 ? 'down' : '';

  document.getElementById('statsRow').innerHTML = `
    <div class="stat-card">
      <div class="stat-value">${latest.review_count || 0}</div>
      <div class="stat-label">${currentAspect}评论数</div>
    </div>
    <div class="stat-card">
      <div class="stat-value">${(latest.avg_sentiment || 0).toFixed(2)}</div>
      <div class="stat-label">${currentAspect}情感均值</div>
      <div class="stat-change ${changeClass}">${change >= 0 ? '+' : ''}${change.toFixed(2)} vs 上月</div>
    </div>
    <div class="stat-card">
      <div class="stat-value">${anomaliesData.length}</div>
      <div class="stat-label">活跃异常事件</div>
    </div>
    <div class="stat-card">
      <div class="stat-value">${series.length}</div>
      <div class="stat-label">数据月份</div>
    </div>`;
}

// ═══════════════════════════════════════════════════════════
// Timeseries Chart (ECharts)
// ═══════════════════════════════════════════════════════════
function renderChart(series) {
  const container = document.getElementById('timeseriesChart');
  if (!chartInstance) {
    chartInstance = echarts.init(container);
  }

  const color = ASPECT_COLORS[currentAspect] || '#4a6cf7';
  const months = series.map(s => s.month || s.date || '');
  const sentiments = series.map(s => s.avg_sentiment ?? 0);
  const counts = series.map(s => s.review_count ?? 0);

  const option = {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross', crossStyle: { color: '#999' } },
      formatter: function(params) {
        const idx = params[0]?.dataIndex;
        if (idx == null) return '';
        return `<b>${months[idx]}</b><br/>
          ${params[0]?.marker || ''} 情感均值: ${sentiments[idx].toFixed(3)}<br/>
          <span style="color:#636e72">评论数: ${counts[idx]}</span>`;
      }
    },
    legend: {
      data: ['情感均值', '评论数'],
      bottom: 0,
      textStyle: { fontSize: 12 }
    },
    grid: { left: 50, right: 50, top: 20, bottom: 40 },
    xAxis: {
      type: 'category', data: months,
      axisLine: { lineStyle: { color: '#e0e3e8' } },
      axisLabel: { color: '#636e72', fontSize: 11, rotate: months.length > 12 ? 45 : 0 }
    },
    yAxis: [
      {
        type: 'value', name: '情感(-1~1)',
        min: -1, max: 1,
        axisLabel: { fontSize: 11 },
        splitLine: { lineStyle: { color: '#f0f0f0' } }
      },
      {
        type: 'value', name: '评论数',
        axisLabel: { fontSize: 11 },
        splitLine: { show: false }
      }
    ],
    series: [
      {
        name: '情感均值', type: 'line', data: sentiments,
        smooth: true,
        lineStyle: { color, width: 2.5 },
        itemStyle: { color },
        areaStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: color + '40' },
            { offset: 1, color: color + '05' }
          ])
        },
        markLine: {
          silent: true,
          data: [{ yAxis: 0, lineStyle: { color: '#b2bec3', type: 'dashed' } }],
          label: { formatter: '中性' }
        }
      },
      {
        name: '评论数', type: 'bar', data: counts,
        yAxisIndex: 1,
        itemStyle: { color: '#dfe6e9', borderRadius: [2, 2, 0, 0] },
        barMaxWidth: 20
      }
    ]
  };

  if (!series.length) {
    option.xAxis.data = [];
    option.series[0].data = [];
    option.series[1].data = [];
  }

  chartInstance.setOption(option, true);
}

// ═══════════════════════════════════════════════════════════
// Anomalies Table
// ═══════════════════════════════════════════════════════════
function renderAnomalies(anomalies) {
  const tbody = document.getElementById('anomalyBody');
  if (!anomalies.length) {
    tbody.innerHTML = '<tr><td colspan="7"><div class="empty-state"><p>暂无异常事件</p></div></td></tr>';
    return;
  }
  tbody.innerHTML = anomalies.map((a, i) => `
    <tr onclick="analyzeAnomaly(${i})" title="点击触发根因分析">
      <td><b>${escHtml(a.hotel_name || a.hotel_id)}</b></td>
      <td>${escHtml(a.aspect)}</td>
      <td>${escHtml(a.date)}</td>
      <td><span class="drop-badge">▼ ${(a.score_drop ?? 0).toFixed(1)}</span></td>
      <td>${(a.z_score ?? 0).toFixed(2)}</td>
      <td>${a.review_count ?? 0}</td>
      <td class="sample-cell">
        ${(a.sample_comments || []).length
          ? `<span class="sample-toggle" onclick="event.stopPropagation();toggleSamples(event, ${i})">${a.sample_comments.length}条样例 ▾</span>
             <div class="sample-popup" id="samples-${i}"><ul>${a.sample_comments.map(c => `<li>${escHtml(c)}</li>`).join('')}</ul></div>`
          : '—'}
      </td>
    </tr>
  `).join('');
}

function toggleSamples(e, i) {
  const popup = document.getElementById('samples-' + i);
  if (!popup) return;
  document.querySelectorAll('.sample-popup.show').forEach(p => { if (p !== popup) p.classList.remove('show'); });
  popup.classList.toggle('show');
  const rect = e.target.getBoundingClientRect();
  popup.style.left = rect.left + 'px';
  popup.style.top = (rect.bottom + 4) + 'px';
}

// Close sample popups on outside click
document.addEventListener('click', (e) => {
  if (!e.target.closest('.sample-toggle')) {
    document.querySelectorAll('.sample-popup.show').forEach(p => p.classList.remove('show'));
  }
});

// ═══════════════════════════════════════════════════════════
// Root Cause Analysis (slide-in panel)
// ═══════════════════════════════════════════════════════════
function analyzeAnomaly(index) {
  const a = anomaliesData[index];
  if (!a) return;

  const query = `${a.hotel_name || '该酒店'}的${a.aspect}方面在${a.date}出现了显著下降（情感跌幅${(a.score_drop || 0).toFixed(1)}），请分析${a.aspect}问题的根本原因和具体表现，以及建议的改进措施`;

  openPanel(query);
}

function runCustomAnalysis() {
  const sel = document.getElementById('hotelSelect');
  const hotelName = sel.selectedOptions[0]?.text || '全部酒店';
  const prefix = sel.value ? `${hotelName}的` : '';
  const query = `${prefix}${currentAspect}方面当前的主要问题是什么？有哪些具体的用户反馈和改进建议？`;
  openPanel(query);
}

function openPanel(query) {
  document.getElementById('mainLayout').classList.add('panel-open');
  document.getElementById('panelQuery').textContent = query;
  document.getElementById('panelConclusions').innerHTML = '';
  document.getElementById('panelStatus').innerHTML =
    '<span class="spinner"></span> 正在调用 Agent 分析…';
  streamAnalysis(query);
}

function closePanel() {
  document.getElementById('mainLayout').classList.remove('panel-open');
  if (window._abortController) {
    window._abortController.abort();
    window._abortController = null;
  }
}

async function streamAnalysis(query) {
  if (window._abortController) window._abortController.abort();
  const controller = new AbortController();
  window._abortController = controller;

  const statusEl = document.getElementById('panelStatus');
  const conclusionsEl = document.getElementById('panelConclusions');
  const events = [];
  statusEl.innerHTML = '';

  try {
    const res = await fetch(`${API_BASE}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        conversation_id: 'dashboard-' + Date.now()
      }),
      signal: controller.signal,
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // SSE events separated by double newlines
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop();

      for (const part of parts) {
        const dataLine = part.split(/\r?\n/).find(l => l.startsWith('data:'));
        if (!dataLine) continue;
        const line = dataLine.slice(5).trim();
        if (!line) continue;

        let evt;
        try { evt = JSON.parse(line); } catch { continue; }

        events.push(evt);
        updateStatusBadges(statusEl, events);
      }
    }

    // Handle remaining buffer
    if (buffer.trim()) {
      const dataLine = buffer.split(/\r?\n/).find(l => l.startsWith('data:'));
      if (dataLine) {
        const line = dataLine.slice(5).trim();
        if (line) {
          try { events.push(JSON.parse(line)); } catch { /* ignore */ }
        }
      }
    }

    const finalEvt = events.find(e => e.type === 'final');
    if (finalEvt && finalEvt.report) {
      renderReport(finalEvt.report, conclusionsEl);
    } else {
      conclusionsEl.innerHTML = '<div class="empty-state"><p>分析未返回有效结果</p></div>';
    }
  } catch (e) {
    if (e.name === 'AbortError') return;
    statusEl.innerHTML = `<span style="color:var(--danger)">分析失败: ${escHtml(e.message)}</span>`;
  }
}

function updateStatusBadges(el, events) {
  const labelMap = {
    routing: '路由', plan: '规划', worker_start: 'Worker',
    worker_result: '完成', final: '报告', error: '错误'
  };
  const badges = events.map(e => {
    const cls = ['routing', 'plan', 'worker_start', 'worker_result', 'final', 'error'].includes(e.type) ? e.type : '';
    const label = labelMap[e.type] || e.type;
    return `<span class="sse-event ${cls}">${label}</span>`;
  });
  el.innerHTML = badges.join(' ') || '<span class="spinner"></span> 分析中…';
}

function renderReport(report, el) {
  if (!report || !report.conclusions) {
    el.innerHTML = '<div class="empty-state"><p>无分析结论</p></div>';
    return;
  }

  let html = `<p class="panel-summary">${escHtml(report.summary || '')}</p>`;

  html += report.conclusions.map(c => `
    <div class="conclusion-item${c.abstained ? ' abstained' : ''}">
      <div class="conc-text">${escHtml(c.text)}</div>
      <div class="conc-conf">
        置信度: <span style="color:${c.confidence > 0.7 ? 'var(--success)' : c.confidence > 0.4 ? 'var(--warning)' : 'var(--danger)'}">${(c.confidence * 100).toFixed(0)}%</span>
        ${c.abstained ? ` <span style="color:var(--warning)">⚠ 证据不足: ${escHtml(c.abstain_reason || '')}</span>` : ''}
      </div>
      ${(c.evidence || []).length ? `<div class="evidence-list">${c.evidence.map(ev => `
        <div class="evidence-item">
          <div class="ev-quote">"${escHtml(ev.quote || '')}"</div>
          <div class="ev-meta">
            ${ev.hotel_name || ''} | 评分:${ev.score ?? '?'} | ${ev.publish_date || ''}
            ${ev.review_id ? ` | <span class="ev-id">${escHtml(ev.review_id)}</span>` : ''}
          </div>
        </div>`).join('')}</div>` : ''}
    </div>
  `).join('');

  el.innerHTML = html;
}
