const API = 'http://localhost:8000';

// 当前会话 ID（每次刷新重新生成）
let conversationId = crypto.randomUUID();
// 历史记录：[{ id, query }]，localStorage 持久化
const STORAGE_KEY = 'voc_sessions';
const sessions = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');

// ── DOM helpers ──────────────────────────────────────────────────────────────

const outputArea  = document.getElementById('outputArea');
const queryInput  = document.getElementById('queryInput');
const sendBtn     = document.getElementById('sendBtn');
const historyList = document.getElementById('historyList');

function setLoading(on) {
  sendBtn.disabled   = on;
  queryInput.disabled = on;
  sendBtn.textContent = on ? '分析中…' : '分析';
}

function clearOutput() {
  outputArea.innerHTML = '';
}

function appendCard(html) {
  const div = document.createElement('div');
  div.className = 'card';
  div.innerHTML = html;
  outputArea.appendChild(div);
  outputArea.scrollTop = outputArea.scrollHeight;
  return div;
}

// ── 自动调整 textarea 高度 ────────────────────────────────────────────────────

queryInput.addEventListener('input', () => {
  queryInput.style.height = 'auto';
  queryInput.style.height = Math.min(queryInput.scrollHeight, 120) + 'px';
});

queryInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) sendQuery();
  }
});

// ── 历史记录 ──────────────────────────────────────────────────────────────────

function addHistoryItem(id, query) {
  if (sessions.find(s => s.id === id)) return;
  sessions.unshift({ id, query });
  // 只保留最近 30 条
  if (sessions.length > 30) sessions.splice(30);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
  renderHistory();
}

function renderHistory() {
  if (sessions.length === 0) {
    historyList.innerHTML = '<div style="padding:10px 10px;color:var(--muted);font-size:12px;">暂无历史记录</div>';
    return;
  }
  historyList.innerHTML = sessions.map(s => `
    <div class="history-item ${s.id === conversationId ? 'active' : ''}"
         onclick="loadSession('${s.id}')"
         title="${s.query}">
      ${s.query.slice(0, 30)}${s.query.length > 30 ? '…' : ''}
    </div>
  `).join('');
}

async function loadSession(id) {
  if (id === conversationId) return;
  conversationId = id;
  renderHistory();
  clearOutput();

  const card = appendCard('<span style="color:var(--muted);font-size:13px;">加载历史中…</span>');
  try {
    const res = await fetch(`${API}/conversations/${id}`);
    const data = await res.json();
    card.remove();
    if (!data.turns || data.turns.length === 0) {
      appendCard('<span style="color:var(--muted);">暂无内容</span>');
      return;
    }
    for (const turn of data.turns) {
      if (turn.role === 'user') {
        appendCard(`<div class="tag tag-gray" style="margin-bottom:6px;">用户</div>
                    <div style="font-size:14px;">${escHtml(turn.content)}</div>`);
      } else {
        appendCard(`<div class="tag tag-blue" style="margin-bottom:8px;">报告</div>
                    <div class="report-summary">${escHtml(turn.content)}</div>`);
      }
    }
  } catch {
    card.innerHTML = '<span style="color:var(--danger);">加载失败</span>';
  }
}

// ── 主流程：发送 query，消费 SSE ──────────────────────────────────────────────

async function sendQuery() {
  const query = queryInput.value.trim();
  if (!query) return;

  // 如果不是当前新会话，新建一个
  if (sessions.find(s => s.id === conversationId)) {
    conversationId = crypto.randomUUID();
  }

  clearOutput();
  queryInput.value = '';
  queryInput.style.height = 'auto';
  setLoading(true);

  // 显示用户问题
  appendCard(`
    <div class="tag tag-gray" style="margin-bottom:6px;">问题</div>
    <div style="font-size:14px;">${escHtml(query)}</div>
  `);

  // 状态卡：进度指示
  const progressCard = appendCard(`
    <div id="statusLine" style="color:var(--muted);font-size:13px;">正在分析…</div>
    <div class="step-list" id="stepList" style="margin-top:10px;"></div>
  `);

  const stepList  = document.getElementById('stepList');
  const statusLine = document.getElementById('statusLine');

  // 任务映射 task_id → DOM 元素
  const taskMap = {};

  try {
    const response = await fetch(`${API}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, conversation_id: conversationId }),
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const reader  = response.body.getReader();
    const decoder = new TextDecoder();
    let   buffer  = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // SSE messages end with \n\n or \r\n\r\n depending on the server
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop(); // last chunk may be incomplete

      for (const part of parts) {
        // find the data: line inside the SSE block
        const dataLine = part.split(/\r?\n/).find(l => l.startsWith('data:'));
        if (!dataLine) continue;
        const line = dataLine.slice(5).trim();
        if (!line) continue;

        let event;
        try { event = JSON.parse(line); } catch { continue; }

        handleEvent(event, { statusLine, stepList, taskMap, progressCard, query });
      }
    }
  } catch (err) {
    progressCard.remove();
    appendCard(`<div class="tag tag-red" style="margin-bottom:6px;">错误</div>
                <div style="font-size:13px;color:var(--danger);">${escHtml(err.message)}</div>`);
  } finally {
    setLoading(false);
  }
}

// ── SSE 事件处理 ──────────────────────────────────────────────────────────────

function handleEvent(event, { statusLine, stepList, taskMap, progressCard, query }) {
  switch (event.type) {
    case 'routing': {
      statusLine.innerHTML = `
        <span class="tag tag-blue">意图识别</span>
        <span style="margin-left:8px;font-size:13px;color:var(--text);">${escHtml(event.intent)}</span>
        ${event.reason ? `<span style="color:var(--muted);font-size:12px;margin-left:6px;">— ${escHtml(event.reason)}</span>` : ''}
      `;
      break;
    }

    case 'plan': {
      stepList.innerHTML = '';
      for (const task of (event.tasks || [])) {
        const id   = task.task_id || task.id || task.worker;
        const name = task.worker || task.name || id;
        const el   = document.createElement('div');
        el.className = 'step-item';
        el.innerHTML = `
          <div class="step-dot" id="dot-${id}"></div>
          <span id="label-${id}">${escHtml(name)}</span>
        `;
        stepList.appendChild(el);
        taskMap[id] = id;
      }
      break;
    }

    case 'worker_start': {
      const dotEl = document.getElementById(`dot-${event.task_id}`);
      if (dotEl) dotEl.classList.add('running');
      break;
    }

    case 'worker_result': {
      const dotEl   = document.getElementById(`dot-${event.task_id}`);
      const labelEl = document.getElementById(`label-${event.task_id}`);
      if (dotEl) {
        dotEl.classList.remove('running');
        dotEl.classList.add(event.success ? 'done' : 'fail');
      }
      if (labelEl && event.summary) {
        labelEl.title = event.summary;
      }
      break;
    }

    case 'final': {
      progressCard.remove();
      renderReport(event.report, query);
      addHistoryItem(conversationId, query);
      renderHistory();
      break;
    }

    case 'error': {
      progressCard.remove();
      appendCard(`<div class="tag tag-red" style="margin-bottom:6px;">错误</div>
                  <div style="font-size:13px;color:var(--danger);">${escHtml(event.message)}</div>`);
      break;
    }
  }
  outputArea.scrollTop = outputArea.scrollHeight;
}

// ── 渲染报告 ──────────────────────────────────────────────────────────────────

function renderReport(report, query) {
  if (!report) return;

  // Summary
  const summaryCard = appendCard(`
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
      <div class="tag tag-blue">分析报告</div>
    </div>
    <div class="report-summary">${escHtml(report.summary || '')}</div>
  `);

  // Conclusions
  if (report.conclusions && report.conclusions.length > 0) {
    const conclusionsWrap = document.createElement('div');
    conclusionsWrap.style.cssText = 'display:flex;flex-direction:column;gap:8px;';

    for (const c of report.conclusions) {
      conclusionsWrap.appendChild(buildConclusion(c));
    }

    const conclusionsCard = document.createElement('div');
    conclusionsCard.innerHTML = `<div style="font-size:12px;font-weight:600;color:var(--muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:.05em;">支撑结论</div>`;
    conclusionsCard.appendChild(conclusionsWrap);
    outputArea.appendChild(conclusionsCard);
  }

  outputArea.scrollTop = outputArea.scrollHeight;
}

function buildConclusion(c) {
  const pct   = Math.round((c.confidence || 0) * 100);
  const color = pct >= 70 ? 'var(--success)' : pct >= 40 ? 'var(--warning)' : 'var(--danger)';

  const wrap = document.createElement('div');
  wrap.className = 'conclusion';

  const header = document.createElement('div');
  header.className = 'conclusion-header';
  header.innerHTML = `
    ${c.abstained
      ? '<span class="tag tag-red" style="margin-right:6px;">数据不足</span>'
      : '<span class="tag tag-green" style="margin-right:6px;">✓</span>'
    }
    <span class="conclusion-text">${escHtml(c.text)}</span>
    <div class="confidence-bar-wrap">
      <div class="confidence-bar">
        <div class="confidence-bar-fill" style="width:${pct}%;background:${color};"></div>
      </div>
      <div class="confidence-label">${pct}% 置信</div>
    </div>
    <span style="margin-left:8px;color:var(--muted);font-size:12px;">${(c.evidence || []).length} 条证据 ▾</span>
  `;

  const evidenceList = document.createElement('div');
  evidenceList.className = 'evidence-list';

  if (c.abstained && c.abstain_reason) {
    const reason = document.createElement('div');
    reason.className = 'evidence-item';
    reason.innerHTML = `<div style="color:var(--danger);font-size:12px;">⚠ ${escHtml(c.abstain_reason)}</div>`;
    evidenceList.appendChild(reason);
  }

  for (const ev of (c.evidence || [])) {
    const item = document.createElement('div');
    item.className = 'evidence-item';
    item.innerHTML = `
      <div class="evidence-quote">${escHtml(ev.quote)}</div>
      <div class="evidence-meta">
        ${ev.hotel_name ? `🏨 ${escHtml(ev.hotel_name)}` : ''}
        ${ev.publish_date ? ` · 📅 ${escHtml(ev.publish_date)}` : ''}
        ${ev.score != null ? ` · ⭐ ${ev.score}` : ''}
        <span style="margin-left:6px;color:var(--border);">ID: ${escHtml(ev.review_id)}</span>
      </div>
    `;
    evidenceList.appendChild(item);
  }

  // 点击展开 / 收起证据
  header.addEventListener('click', () => {
    evidenceList.classList.toggle('open');
    const arrow = header.querySelector('span:last-child');
    arrow.textContent = evidenceList.classList.contains('open')
      ? `${(c.evidence || []).length} 条证据 ▴`
      : `${(c.evidence || []).length} 条证据 ▾`;
  });

  wrap.appendChild(header);
  wrap.appendChild(evidenceList);
  return wrap;
}

// ── 工具 ──────────────────────────────────────────────────────────────────────

function escHtml(s) {
  if (s == null) return '';
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// 若 URL 带 query 参数则自动填入（从 dashboard 跳转时使用）
window.addEventListener('DOMContentLoaded', () => {
  const params = new URLSearchParams(location.search);
  const q = params.get('q');
  if (q) {
    queryInput.value = q;
    queryInput.style.height = 'auto';
    queryInput.style.height = Math.min(queryInput.scrollHeight, 120) + 'px';
    sendQuery();
  }
});
