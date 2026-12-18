import {secure,configure,setup} from './platform.js';
import {renderAnswer, copyText} from './markdown.js';

const $ = id => document.getElementById(id);
const state = {id: null, archived: false, busy: false, models: [], rows: [], panel: null, run: null, memories: [], pending: [], skills: []};
const stages = {decide:'判断下一步', plan:'拟定计划', execute:'执行工具', report:'整理结果',
  inventory:'核对附件版本和进度', draft:'阅读并提出候选', collect_sources:'按需查证公开来源', verify:'独立复查原始证据'};
const outcomes = {chat:'已回答', completed:'任务完成', reported:'已报告执行结果', partial:'部分完成', failed:'任务失败'};
const kinds = {preference:'偏好', project:'项目知识', experience:'任务经验', fact:'事实'};
const statuses = {active:'有效', archived:'已归档', inactive:'已停用'};
const permissionNames = {restricted:'受限', workspace:'工作区', 'full-access':'完全开放'};
const grants = new Map();
let permissionConfig = {modes:['restricted']}, pendingPermission = null, changingPermission = false;
const enc = encodeURIComponent;
const node = (tag, text = '', cls = '') => {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const button = (label, action, cls = 'text') => {
  const b = node('button', label, cls);
  b.type = 'button';
  b.onclick = action;
  return b;
};
const recentId = () => sessionStorage.getItem('studio-conversation');
const setError = text => { $('error').textContent = text || ''; $('error').hidden = !text; };
const model = () => state.models.find(item => item.id === $('model').value);
const isPaper = () => $('agent-mode').value === 'paper_review';
const latestUser = () => state.rows.findLast(row => row.role === 'user');
const json = data => ({headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
let modelProbe = 0, listLoad = 0, messageLoad = 0, memoryLoad = 0, jobTimer;

async function request(path, opts = {}, timeout = 8000) {
  try {
    return await fetch(path, {...secure(opts), ...(timeout ? {signal:AbortSignal.timeout(timeout)} : {})});
  } catch (error) {
    throw new Error(error.name === 'TimeoutError' ? '工作台连接超时。'
      : '无法连接 FastAPI。请确认服务正在运行，并从服务网址打开页面。');
  }
}

async function api(path, opts) {
  const response = await request(path, opts);
  let data;
  try { data = await response.json(); }
  catch { throw new Error(`FastAPI 返回了无法识别的响应（HTTP ${response.status}）。`); }
  if (!response.ok) {
    const error = new Error(typeof data.detail === 'string' ? data.detail : `请求失败（HTTP ${response.status}）。`);
    error.status = response.status;
    throw error;
  }
  return data;
}

const grantFor = () => grants.get(state.id);
const grantEndpoint = id => '/api/conversations/' + enc(id) + '/permission';

function renderPermission() {
  const paper = isPaper();
  const grant = paper ? null : grantFor();
  const mode = grant?.effective || 'restricted';
  $('permission-mode').value = mode;
  $('permission-mode').disabled = paper || state.busy || state.loading || state.archived || changingPermission;
  for (const option of $('permission-mode').options)
    option.disabled = !permissionConfig.modes.includes(option.value);
  $('permission-revoke').hidden = !grant;
  $('permission-revoke').disabled = changingPermission;
  $('workdir').hidden = mode !== 'full-access';
  const canVerify = mode === 'full-access' || (mode === 'workspace' && permissionConfig.workspace_commands_configured);
  $('loop-version').disabled = paper || state.busy || state.loading;
  $('agent-mode').disabled = state.busy || state.loading;
  $('paper-web-label').hidden = !paper;
  $('paper-actions').hidden = !paper;
  $('compact').hidden = paper || !model()?.includes_saved_context || !state.id ||
    (!$('classification-label').hidden && !!$('classification-task').value.trim());
  $('compact').disabled = state.busy || state.loading;
  if ($('compact').hidden) setCompact(false);
  $('paper-unit').hidden = $('paper-action').value !== 'recheck';
  for (const id of ['paper-action','paper-unit','paper-deep']) $(id).disabled = state.busy;
  $('paper-web-query').disabled = state.busy || state.loading;
  $('skill-select').disabled = paper || state.busy;
  $('mcp-button').disabled = paper || state.busy;
  $('classification-label').hidden = paper || !['v2', 'v2.1'].includes($('loop-version').value)
    || $('permission-mode').value !== 'restricted';
  $('classification-task').disabled = state.busy || state.loading;
  $('rule-memory-fields').hidden = paper || $('loop-version').value !== 'v2.1';
  for (const id of ['rule-memory-task', 'rule-memory-subject']) {
    $(id).disabled = state.busy || state.loading;
  }
  $('check-file-label').hidden = !canVerify || !$('project-verification').checked || $('loop-version').value === 'v1';
  $('project-verification-label').hidden = !canVerify;
  $('project-verification').disabled = !canVerify || state.busy || state.loading || state.archived;
  const runningMode = state.busy && state.run?.permission?.effective;
  $('permission-status').textContent = runningMode
    ? '本轮生效：' + permissionNames[runningMode]
    : ['当前可用：' + permissionNames[mode], grant?.workdir,
      mode === 'workspace' && !permissionConfig.workspace_commands_configured ? '项目命令未配置' : '',
      mode === 'restricted' && permissionConfig.modes.length === 1
        ? (permissionConfig.local_confirmation_unavailable
          ? '本次访问未通过本机同源检查'
          : '服务端仅启用受限模式')
        : ''
    ].filter(Boolean).join(' · ');
}

async function revokeGrant() {
  const id = state.id;
  const grant = grantFor();
  if (!grant || changingPermission) return;
  changingPermission = true;
  modeNote();
  try {
    await api(grantEndpoint(id), {method:'DELETE', headers:{'X-Agent-Permission-Token':grant.permission_token}});
    grants.delete(id);
    if (state.run?.stage) state.run.permission = {requested:grant.effective, effective:'restricted'};
    $('workdir').value = '';
  } catch (e) {
    if (e.status === 403) {
      grants.delete(id);
      $('workdir').value = '';
    }
    setError('撤销未确认：' + e.message);
  } finally {
    changingPermission = false;
    modeNote();
    renderPanel();
  }
}

function connection(mode, label, detail = label) {
  $('connection').dataset.state = mode;
  $('connection-text').textContent = label;
  $('connection').title = detail + ' 点击重新检测。';
  $('connection').setAttribute('aria-label', detail + ' 重新检测');
}

async function check() {
  const target = model();
  const ticket = ++modelProbe;
  if (!target) return connection('error', '未选择模型');
  if (!target.configured) return connection('error', '未配置', target.detail);
  connection('checking', '正在检测');
  try {
    const status = await api('/api/models/' + enc(target.id) + '/status');
    if (ticket === modelProbe) connection(status.state, status.state === 'ready' ? '接口可用' : '不可用', status.detail);
  } catch (error) {
    if (ticket === modelProbe) connection('error', '检测失败', error.message);
  }
}

function modeNote() {
  const item = model();
  $('mode-note').textContent = item?.configured
    ? [item.model, item.thinking && item.thinking !== 'none' ? '推理 · ' + item.thinking : '',
      isPaper() ? '上传 TeX、PDF 或插图，发送审校要求。续查时发送「继续」。'
        : item.includes_saved_context === false ? '不发送已存历史和记忆' : '',
      state.archived ? '归档会话只读' : ''].filter(Boolean).join(' · ')
    : item?.detail || '选择模型后开始对话';
  $('enqueue').disabled = state.busy || state.loading || state.archived || !item?.configured;
  $('send').disabled = state.busy || state.loading || state.navigationError || state.archived
    || changingPermission || !item?.configured;
  renderPermission();
}

function setModel(id) {
  $('model').value = state.models.some(item => item.id === id) ? id : state.defaultModel;
  modeNote();
  void check();
}

function drawer(show) {
  $('shell').classList.toggle('menu-open', show);
  $('menu').setAttribute('aria-expanded', String(show));
  $('scrim').hidden = !show;
}

function panel(which, toggle = false) {
  state.panel = toggle && state.panel === which ? null : which;
  $('inspector').hidden = !state.panel;
  $('run-tab').setAttribute('aria-expanded', String(state.panel === 'run'));
  $('memory-tab').setAttribute('aria-expanded', String(state.panel === 'memory'));
  $('run-panel').hidden = state.panel !== 'run';
  $('memory-panel').hidden = state.panel !== 'memory';
  $('panel-title').textContent = state.panel === 'memory' ? '记忆' : '运行详情';
  renderPanel();
  if (state.panel === 'memory') void loadMemories();
}

function nearEnd() {
  const tl = $('timeline');
  return tl.scrollHeight - tl.scrollTop - tl.clientHeight < 95;
}
function bottom() { $('timeline').scrollTop = $('timeline').scrollHeight; }

function message(row) {
  $('welcome').hidden = true;
  const wrapper = node('article', '', 'message ' + row.role);
  const header = node('div', row.role === 'user' ? '你' : row.run?.model || 'Agent', 'msg-head');
  if (row.role === 'assistant') {
    const img = node('img');
    img.src = '/assets/studio.svg?v=2'; img.alt = '';
    header.prepend(img);
  }
  const body = node('div', '', 'body');
  if (row.role === 'assistant') renderAnswer(body, row.content);
  else body.textContent = row.content;
  const actions = node('div', '', 'msg-actions');
  const copy = button('复制', () => copyText(row.content, copy));
  actions.append(copy);
  if (row.run) {
    actions.append(button('查看运行', () => {
      if (state.busy) return;
      state.run = row.run; panel('run'); pollMemory(state.run);
    }));
  }
  if (row === state.rows.at(-1) && row.run?.paper_review) {
    const review = row.run.paper_review;
    if (review.next_unit < review.total_units) {
      const next = button('继续下一批', () => {
        $('agent-mode').value = 'paper_review';
        if (state.pending.length) return setError('请先移除待发送附件，避免切换审校文件。');
        $('paper-action').value = 'auto';
        return send('继续');
      });
      next.disabled = state.busy || state.archived;
      actions.append(next);
    }
  } else if (row === state.rows.at(-1) && latestUser()) {
    const retry = button('重新生成', () => {
      if (state.busy || state.archived) return;
      if ((!row.run || row.run.receipts?.length) && !confirm('重新生成会再次运行原请求，工具可能重复执行。继续？')) return;
      const last = latestUser();
      void send(last.content, last.id);
    });
    retry.disabled = state.busy || state.archived;
    actions.append(retry);
  }
  wrapper.append(header, body, actions);
  $('messages').append(wrapper);
}

function renderMessages() {
  $('messages').replaceChildren();
  $('welcome').hidden = Boolean(state.rows.length || state.busy);
  for (const row of state.rows) message(row);
}

async function loadMessages(id) {
  const ticket = ++messageLoad;
  state.loading = true;
  state.navigationError = false;
  state.rows = [];
  state.run = null;
  setCompact(false);
  renderMessages();
  renderPanel();
  modeNote();
  try {
    const rows = id ? await api('/api/conversations/' + enc(id) + '/messages') : [];
    if (ticket !== messageLoad) return;
    state.rows = rows;
    state.run = rows.findLast(row => row.run)?.run || null;
    renderMessages();
    renderPanel();
    bottom();
    pollMemory(state.run);
  } catch (e) {
    if (ticket === messageLoad) state.navigationError = true;
    throw e;
  } finally {
    if (ticket === messageLoad) { state.loading = false; modeNote(); }
  }
}

async function open(row = null, switchModel = true) {
  if (state.busy || changingPermission) return;
  if (state.id !== (row?.id || null)) $('workdir').value = '';
  state.id = row?.id || null;
  $('check-file').value = '';
  if (state.id && !state.archived) sessionStorage.setItem('studio-conversation', state.id);
  else sessionStorage.removeItem('studio-conversation');
  if (switchModel) setModel(row?.model_id || state.defaultModel);
  else modeNote();
  drawer(false);
  setError('');
  renderList();
  await loadMessages(state.id);
}

async function changeConversation(row, change) {
  await api('/api/conversations/' + enc(row.id), {method:'PATCH', ...json(change)});
  if (change.archived) grants.delete(row.id);
  if (row.id === state.id && 'archived' in change) await open();
  await loadList();
}

async function openSource(id) {
  if (state.busy) return;
  const [recent, archived] = await Promise.all([
    api('/api/conversations'), api('/api/conversations?archived=true'),
  ]);
  const row = recent.find(item => item.id === id) || archived.find(item => item.id === id);
  if (!row) throw new Error('找不到这条记忆的来源会话。');
  state.archived = archived.some(item => item.id === id);
  state.conversations = state.archived ? archived : recent;
  await open(row);
}

function renderList() {
  $('list-label').textContent = state.archived ? '归档会话' : '最近会话';
  $('archives').textContent = state.archived ? '返回' : '归档';
  const nav = $('conversations');
  nav.replaceChildren();
  if (!state.conversations?.length) nav.append(node('p', '暂无会话', 'muted'));
  for (const row of state.conversations || []) {
    const entry = node('div', '', 'conversation' + (row.id === state.id ? ' active' : ''));
    const show = button(row.title, () => open(row).catch(e => setError(e.message)), 'open');
    show.title = row.title;
    if (row.id === state.id) show.setAttribute('aria-current', 'page');
    const rename = button('✎', () => {
      const name = prompt('会话名称', row.title);
      if (name?.trim()) changeConversation(row, {title:name.trim()}).catch(e => setError(e.message));
    }, 'more');
    rename.title = '重命名会话'; rename.setAttribute('aria-label', '重命名会话');
    const archive = button(state.archived ? '↶' : '↓', () => {
      changeConversation(row, {archived:!state.archived}).catch(e => setError(e.message));
    }, 'more');
    archive.title = state.archived ? '恢复会话' : '归档会话'; archive.setAttribute('aria-label', archive.title);
    for (const control of [show, rename, archive]) control.disabled = state.busy;
    entry.append(show, rename, archive);
    nav.append(entry);
  }
}

async function loadList() {
  const ticket = ++listLoad;
  const rows = await api('/api/conversations?archived=' + state.archived);
  if (ticket !== listLoad) return;
  state.conversations = rows;
  renderList();
}

function details(label, value) {
  const el = node('details');
  el.append(node('summary', label), node('pre', value));
  return el;
}

function renderPaperFacts(review, host) {
  const index = review.fact_index || [];
  if (!index.length) return;
  const facts = index.reduce((n, row) => n + row.facts.length, 0);
  const candidates = review.consistency || [];
  const details = node('details');
  details.append(node('summary', `全文事实 ${facts} 条 · 跨单元疑点 ${candidates.length} 条`),
    node('p', `事实覆盖 ${review.fact_coverage ?? index.length}/${review.total_units} 单元 · 复用 ${review.facts_reused || 0} · 新解析 ${review.facts_scanned || 0} · 复用审校批次 ${review.review_batches_reused || 0}`));
  for (const item of candidates) {
    const label = {confirmed:'已核实', rejected:'排除', uncertain:'待核'}[item.status];
    details.append(node('strong', label + ' · ' + item.name), node('p', item.reason));
    for (const source of item.evidence) details.append(node('p', source.location + (source.section ? ' · '+source.section : '')), node('blockquote',source.quote));
  }
  const sources = node('details');
  sources.append(node('summary','原始事实及证据索引'));
  // Populate the potentially long list only on demand.
  sources.addEventListener('toggle', () => {
    if (!sources.open || sources.dataset.loaded) return;
    sources.dataset.loaded = '1';
    for (const row of index) {
      if (!row.facts.length) continue;
      sources.append(node('strong',row.location + (row.section ? ' · '+row.section : '')));
      for (const fact of row.facts) sources.append(node('p',fact.kind+' · '+fact.name+' · '+fact.value+' '+fact.unit),node('blockquote',fact.quote));
    }
  });
  details.append(sources);
  host.append(details);
}

function renderPanel() {
  if (!state.panel) return;
  const r = state.run;
  if (state.panel === 'run') {
    const host = $('run-panel');
    host.replaceChildren();
    if (!r) { host.append(node('p', '运行一次任务后，这里会显示计划、工具回执和完成状态。', 'muted')); return; }
    const top = node('div', '', 'card');
    top.append(node('span', r.stage ? stages[r.stage] || '运行中' : outcomes[r.outcome] || '已结束',
      'chip ' + (r.outcome === 'failed' ? 'problem' : '')));
    if (r.context_usage) {
      const u = r.context_usage;
      const percent = Math.round(100*u.tokens/u.window);
      const card = node('section','','context-meter');
      const bar = node('progress');
      bar.max = u.window;
      bar.value = u.tokens;
      card.append(node('strong','上下文估算 · '+percent+'%'), bar,
        node('p',u.tokens+' / '+u.window+' tokens · 输出预留 '+u.reserve+' · '+u.counter,'meta'));
      if (u.reported !== undefined) card.append(node('p','模型端实际输入 '+u.reported+' tokens','meta'));
      if (u.total) {
        const saved = Math.round(100*(1-u.history_tokens / Math.max(u.original,1)));
        card.append(node('p','历史 '+u.total+' 条 · 原文 '+u.recent_count+' · 摘录 '+u.summary_count+
          ' · 本轮未带入 '+Math.max(0,u.total-u.recent_count-u.summary_count)+' 条','meta'));
        if (saved>0) card.append(node('p','历史输入量减少约 '+saved+'%（含未带入部分）','meta'));
      }
      if (u.over_budget) card.append(node('p','估算已超预算，当前请求和必要证据仍保留。','problem'));
      const view = node('pre');
      view.hidden = true;
      const toggle = button('查看上次模型请求（已脱敏）', async () => {
        if (!view.hidden) {view.hidden=true;toggle.textContent='查看上次模型请求（已脱敏）';return;}
        try {
          const data = await api('/api/context/'+enc(r.assistant_id),{cache:'no-store'});
          view.textContent=JSON.stringify(data,null,2);
        } catch(e) {view.textContent=e.message;}
        view.hidden=false;
        toggle.textContent='收起请求';
      });
      card.append(toggle,view);
      top.append(card);
    }
    if (r.model) top.append(node('span', r.model, 'meta'));
    if (r.permission) top.append(node('p', '本轮生效权限：' + permissionNames[r.permission.effective]));
    if (r.reason) top.append(node('p', r.reason));
    if (r.timings?.length) {
      const path = node('details');
      path.open = state.busy;
      path.append(node('summary', '执行路径 · ' + (r.timings.reduce((n,t)=>n+t.ms,0)/1000).toFixed(2) + ' 秒'));
      const flow = node('div');
      for (const [i,t] of r.timings.entries()) {
        if (i) flow.append(document.createTextNode(' → '));
        flow.append(node('span', (stages[t.node] || t.node) + ' ' + t.ms + 'ms', 'chip'));
      }
      path.append(flow);
      top.append(path);
    }
    if (r.paper_review) {
      const review = r.paper_review;
      const ledger = review.ledger || review.findings || [];
      const summary = node('details');
      summary.append(node('summary', '累计问题与复查结果（' + ledger.length + '）'));
      for (const item of ledger) {
        const label = {confirmed:'成立',optional:'建议',uncertain:'待核',rejected:'排除'}[item.status];
        summary.append(node('p', label + ' · 单元 ' + item.unit + ' · ' + item.location),
          node('p', item.claim + ' ' + item.reason + ' ' + item.suggestion),
          node('blockquote', item.quote));
      }
      top.append(summary);
      renderPaperFacts(review, top);
      top.append(node('p', `论文审校进度 ${review.next_unit}/${review.total_units} · 待看图 ${review.pending_visual.length}`));
    } else if (r.loop_version) top.append(node('span', r.loop_version.toUpperCase(), 'meta'));
    if (r.classification) top.append(node('span',
      r.classification.route === 'example_memory' ? '样例记忆' : '模型分类', 'meta'));
    if (r.rule_memory) {
      const ruleStatus = {supported:'规则已支持', unsupported:'证据不足',
        conflict:'规则结论冲突', no_candidate:'样例未命中'};
      top.append(node('span', ruleStatus[r.rule_memory.status], 'meta'));
      if (r.rule_memory.in_model_context) top.append(node('p', r.rule_memory.hint));
    }
    const checkStatus = {pending:'待验收', passed:'已通过', failed:'未通过', needs_retest:'待复测'};
    for (const item of r.acceptance || []) {
      const receipt = item.receipt ? ' · 回执 #' + item.receipt : '';
      top.append(node('p', item.label + ' · ' + checkStatus[item.status] + receipt));
    }
    if (r.trace?.some(entry => entry.stage === 'review')) top.append(node('p', '本轮调用了只读复核员。'));
    host.append(top);
    const plan = r.task_plan || [];
    if (plan.length) {
      host.append(node('h3', `计划 · ${r.completed || 0}/${plan.length}`));
      const list = node('ol');
      plan.forEach((objective, i) => list.append(node('li', (i < (r.completed || 0) ? '✓ ' : '') + objective)));
      host.append(list);
    }
    const receipts = r.receipts || [];
    if (receipts.length) host.append(node('h3', '真实工具回执'));
    for (const receipt of receipts) {
      const card = node('article', '', 'card');
      card.append(node('strong', receipt.tool), node('p', receipt.evidence ? '取得有效执行证据'
        : ({ok:'工具返回成功，但没有有效证据', rejected:'操作未通过校验', failed:'工具执行失败',
          error:'工具环境异常'}[receipt.status] || receipt.status),
        receipt.evidence ? 'success' : 'problem'));
      const parameters = Object.entries(receipt.parameters || {}).map(([k,v]) => k + ': ' + v).join(' · ');
      if (parameters) card.append(node('p', parameters, 'meta'));
      if (receipt.error) card.append(node('p', receipt.error));
      if (receipt.stderr) card.append(details('查看错误', receipt.stderr));
      if (receipt.stdout || receipt.links?.length) card.append(details(
        receipt.output_quality === 'partial' ? '查看部分输出（仅供诊断）' : '查看输出', receipt.stdout ||
        receipt.links.map(x => [x.title, x.url, x.snippet].filter(Boolean).join('\n')).join('\n\n')));
      host.append(card);
    }
    const attempts = (r.trace || []).flatMap(t => t.attempts || []);
    if (attempts.length) {
      const tokens = attempts.filter(t => Number.isInteger(t.usage?.total_tokens));
      host.append(node('p', `模型请求 ${attempts.length} 次 · ${(attempts.reduce((n,x)=>n+x.elapsed_ms,0)/1000).toFixed(1)} 秒` +
        (tokens.length ? ` · ${tokens.reduce((n,x)=>n+x.usage.total_tokens,0)} Token` : ''), 'muted'));
    }
  } else {
    const host = $('turn-memory');
    host.replaceChildren(node('h3', '本轮上下文'));
    const used = r?.used_memories || [];
    if (!used.length) host.append(node('p', '本轮没有已注入的长期记忆。', 'muted'));
    for (const item of used) {
      const card = node('div', '', 'card');
      card.append(node('span', kinds[item.kind] || item.kind || '记忆', 'chip'), node('p', item.content));
      host.append(card);
    }
    if (r?.memory_write && !['disabled','skipped'].includes(r.memory_write)) {
      host.append(node('h3', '本轮新增或更新'));
      const job = r.job;
      const display = job?.status === 'done' ? (job.written ? `已写入或更新 ${job.written} 条。` : '没有新记忆。')
        : job?.status === 'needs_review' ? '纠正无法可靠匹配，请在记忆库中核对。'
        : job?.status === 'failed' || r.memory_write === 'failed' ? '后台写入失败。' : '后台提取中。';
      host.append(node('p', display, 'muted'));
      const added = state.memories.filter(item => item.source_message_id === r.turn_id);
      for (const item of added) host.append(node('div', item.content, 'card'));
    }
  }
}

function pollMemory(run) {
  clearTimeout(jobTimer);
  if (run?.memory_write !== 'queued') return;
  let remaining = 45;
  const refresh = async () => {
    try {
      run.job = await api('/api/memory-jobs/' + enc(run.turn_id));
      if (state.run === run) renderPanel();
      if (['queued','running'].includes(run.job.status) && --remaining > 0) jobTimer = setTimeout(refresh, 1800);
      else if (state.panel === 'memory') void loadMemories();
    } catch {
      if (--remaining > 0) jobTimer = setTimeout(refresh, 3000);
    }
  };
  jobTimer = setTimeout(refresh, 600);
}

function renderMemories() {
  const host = $('memory-list');
  host.replaceChildren();
  const q = $('memory-search').value.trim().toLowerCase();
  const status = $('memory-filter').value, kind = $('memory-kind').value;
  const filtered = state.memories.filter(m => (!status || m.status === status) && (!kind || m.kind === kind) &&
    [m.content, kinds[m.kind], m.kind, m.scope, m.provenance].some(v => v?.toLowerCase().includes(q)));
  if (!filtered.length) host.append(node('p', '没有匹配的记忆。', 'muted'));
  for (const m of filtered) {
    const card = node('article', '', 'card');
    card.append(node('span', kinds[m.kind] || m.kind, 'chip'), node('span', statuses[m.status] || m.status, 'meta'),
      node('p', m.content), node('div', [m.scope, {manual:'人工', user_quote:'用户原话', tool_receipt:'工具回执'}[m.provenance],
        m.updated_at ? new Date(m.updated_at).toLocaleDateString() : ''].filter(Boolean).join(' · '), 'meta'));
    if (m.source_conversation) {
      card.append(button('打开来源会话', () => openSource(m.source_conversation).catch(e => setError(e.message))));
    }
    const endpoint = '/api/memories/' + enc(m.id);
    const change = async (action, content) => {
      try {
        if (!action) await api(endpoint, {method:'PATCH', ...json({content})});
        else if (action === 'delete') await api(endpoint, {method:'DELETE'});
        else await api(endpoint + '/' + action, {method:'POST'});
        await loadMemories();
      } catch (e) { setError(e.message); }
    };
    if (m.status === 'active') {
      card.append(button('纠正', () => {
        const text = prompt('纠正这条记忆', m.content);
        if (text?.trim()) void change(null, text.trim());
      }), button('归档', () => change('archive')), button('停用', () => {
        if (confirm('停用后，这条记忆将不再用于召回。继续？')) void change('delete');
      }));
    } else if (m.status === 'archived') card.append(button('恢复', () => change('restore')));
    const history = node('details');
    history.append(node('summary', '变更历史'));
    history.ontoggle = async () => {
      if (!history.open || history.childElementCount > 1) return;
      try {
        const entries = await api(endpoint + '/history');
        history.append(node('pre', entries.map(x => [x.created_at,x.reason,x.old_content,x.new_content].filter(Boolean).join(' · ')).join('\n') || '暂无记录'));
      } catch (e) { setError(e.message); }
    };
    card.append(history);
    host.append(card);
  }
}

async function loadMemories() {
  const ticket = ++memoryLoad;
  try {
    const rows = await api('/api/memories');
    if (ticket !== memoryLoad) return;
    state.memories = rows;
    const kind = $('memory-kind'), selection = kind.value;
    kind.replaceChildren(new Option('全部类型', ''));
    for (const id of new Set(rows.map(m => m.kind))) kind.add(new Option(kinds[id] || id, id));
    kind.value = [...kind.options].some(x => x.value === selection) ? selection : '';
    renderPanel();
    renderMemories();
  } catch (e) { setError('记忆库：' + e.message); }
}

async function events(response, receive, pulse) {
  if (!response.ok || !(response.headers.get('content-type') || '').includes('text/event-stream')) {
    throw new Error(`FastAPI 未返回运行事件（HTTP ${response.status}）。`);
  }
  let partial = '';
  const stream = response.body.pipeThrough(new TextDecoderStream());
  for await (const chunk of stream) {
    pulse();
    partial += chunk;
    let boundary;
    while ((boundary = partial.indexOf('\n\n')) >= 0) {
      const packet = partial.slice(0, boundary).split('\n');
      partial = partial.slice(boundary + 2);
      const type = packet.find(x => x.startsWith('event: '))?.slice(7);
      const data = packet.find(x => x.startsWith('data: '))?.slice(6);
      if (type && data) receive(type, JSON.parse(data));
    }
  }
}

function setBusy(value) {
  state.busy = value;
  for (const id of ['model','new','archives','input','workdir','attach','mcp-button','skill-select']) $(id).disabled = value;
  $('send').textContent = value ? '运行中…' : '发送 ↑';
  modeNote();
  renderList();
}

async function send(query, retryId) {
  if (!query.trim() || state.busy || state.loading || state.navigationError || state.archived
      || changingPermission || !model()?.configured) return;
  const selected = model().id;
  const conversation = state.id;
  const paper = isPaper();
  const grant = paper ? null : grantFor();
  const permissionMode = grant?.effective || 'restricted';
  const workdir = permissionMode === 'full-access' ? $('workdir').value.trim() : '';
  const status = node('div', '正在连接 Agent…', 'pending');
  setError('');
  setBusy(true);
  state.run = {model:model().model, stage:'decide', receipts:[], task_plan:[], used_memories:[]};
  if (!retryId) state.rows.push({role:'user', content:query});
  renderMessages();
  $('messages').append(status);
  bottom();
  renderPanel();
  if (!retryId) $('input').value = '';
  let final = null, started = false, failure = null;
  const controller = new AbortController();
  let watchdog;
  function arm() {
    clearTimeout(watchdog);
    watchdog = setTimeout(() => controller.abort(), 36000);
  }
  try {
    arm();
    const skillName = paper ? '' : $('skill-select').value;
    const verify = permissionMode !== 'restricted' && $('project-verification').checked;
    const version = paper ? '' : $('loop-version').value;
    const checkFile = verify && version !== 'v1' && $('check-file').files[0];
    const checks = checkFile ? JSON.parse(await checkFile.text()) : [];
    let ruleMemory = null;
    if (!retryId && version === 'v2.1') {
      const task = $('rule-memory-task').value.trim();
      const subject = $('rule-memory-subject').value.trim();
      if (task || subject) ruleMemory = {task, subject};
    }
    const options = json({conversation_id:conversation, model_id:selected, permission_mode:permissionMode,
      agent_mode: retryId && !paper ? null : $('agent-mode').value,
      compact_context: !paper && !retryId && !$('compact').hidden &&
        $('compact').getAttribute('aria-pressed') === 'true' &&
        ($('classification-label').hidden || !$('classification-task').value.trim()),
      paper_action: paper ? $('paper-action').value : 'auto',
      paper_unit: paper && $('paper-action').value === 'recheck' ? Number($('paper-unit').value) : null,
      paper_deep: paper && $('paper-deep').checked,
      paper_web_query: paper ? $('paper-web-query').value.trim() : '',
      message:query, retry_message_id:retryId || null, workdir:workdir || null,
      rule_memory: ruleMemory,
      classification_task: !retryId && !$('classification-label').hidden
        ? $('classification-task').value.trim() || null : null,
      require_project_verification: verify, loop_version: version || null, acceptance_checks: checks,
      attachment_ids: retryId ? [] : state.pending.map(item => item.id),
      skill_names: skillName ? [skillName] : []});
    if (grant) options.headers['X-Agent-Permission-Token'] = grant.permission_token;
    const response = await request('/api/chat/stream',
      {method:'POST', signal:controller.signal, ...options}, 0);
    await events(response, (type, data) => {
      arm();
      if (type === 'start') {
        started = true;
        state.id = data.conversation_id;
        sessionStorage.setItem('studio-conversation', state.id);
        const user = latestUser();
        if (user && !retryId) user.id = data.turn_id;
        state.run.permission = data.permission;
        renderPermission();
      } else if (type === 'progress') {
        state.run.stage = data.stage;
        if (data.timing && !data.timingRepeated) (state.run.timings ||= []).push(data.timing);
        if (data.plan) state.run.task_plan = data.plan;
        if (data.receipt) state.run.receipts.push(data.receipt);
        if (data.completed !== undefined) state.run.completed = data.completed;
        if (data.memories) state.run.used_memories = data.memories;
      } else if (type === 'done') {
        final = data;
      } else if (type === 'failure') failure = data.detail;
      status.textContent = (stages[state.run.stage] || '运行中') + '…';
      renderPanel();
    }, arm);
    if (!final) throw new Error(failure || '连接中断，未收到结束回执；请先检查会话记录。');
    const follow = nearEnd();
    state.run = final;
    setCompact(false);
    state.rows.push({role:'assistant', content:final.answer, run:final});
    if (!retryId) state.pending = [];
    renderAttachments();
    pollMemory(final);
    setBusy(false);
    renderMessages();
    if (follow) bottom();
    renderPanel();
    void loadList().catch(e => setError(e.message));
    if (final.paper_review) {
      const review = final.paper_review;
      const more = review.next_unit < review.total_units && review.next_unit > review.start_unit;
      if (!more || retryId || $('paper-action').value === 'recheck') $('paper-auto').checked = false;
      $('paper-action').value = 'auto';
      renderPermission();
      if ($('paper-auto').checked && isPaper()) {
        clearTimeout(watchdog);
        return send('继续');
      }
    }
  } catch (e) {
    $('paper-auto').checked = false;
    if (!started && !retryId) {
      state.rows.pop();
      $('input').value = query;
    }
    setBusy(false);
    renderMessages();
    setError(controller.signal.aborted ? '运行事件超时。请先检查会话是否已有回执，避免重复执行。' : e.message);
    if (started) void loadList().catch(() => {});
  } finally {
    clearTimeout(watchdog);
    $('input').focus();
  }
}

$('project-verification').onchange = renderPermission;
$('loop-version').onchange = renderPermission;
$('paper-action').onchange = renderPermission;
$('agent-mode').onchange = () => {
  $('paper-auto').checked = false;
  modeNote();
};
$('permission-mode').onchange = () => {
  const requested = $('permission-mode').value;
  renderPermission();
  if (requested === 'restricted') { void revokeGrant(); return; }
  if (!permissionConfig.modes.includes(requested)) return;
  pendingPermission = {mode:requested, id:state.id};
  const workspace = requested === 'workspace';
  $('permission-title').textContent = '授权' + permissionNames[requested];
  $('permission-description').textContent = workspace
    ? '允许访问指定目录。项目命令需要服务端配置的隔离容器。'
    : '允许使用服务账户的系统权限访问本地文件和执行命令。';
  $('permission-root-label').hidden = !workspace;
  $('permission-root').required = workspace;
  $('permission-root').value = grantFor()?.workdir || permissionConfig.workspace_default || '';
  $('permission-admin-label').hidden = Boolean(permissionConfig.local_confirmation);
  $('permission-admin').required = !permissionConfig.local_confirmation;
  $('permission-error').hidden = true;
  $('permission-dialog').showModal();
};
$('permission-revoke').onclick = () => void revokeGrant();
$('permission-cancel').onclick = () => $('permission-dialog').close();
$('permission-dialog').oncancel = e => { if (changingPermission) e.preventDefault(); };
$('permission-dialog').onclose = () => {
  $('permission-admin').value = '';
  pendingPermission = null;
  renderPermission();
};
$('permission-form').onsubmit = async e => {
  e.preventDefault();
  if (!pendingPermission || changingPermission) return;
  const {mode, id} = pendingPermission;
  const options = json({mode, workdir:mode === 'workspace' ? $('permission-root').value.trim() : null});
  if (permissionConfig.local_confirmation) options.headers['X-Agent-Permission-Local'] = 'confirm';
  else options.headers['X-Agent-Permission-Admin'] = $('permission-admin').value;
  $('permission-admin').value = '';
  changingPermission = true;
  $('permission-confirm').disabled = $('permission-cancel').disabled = true;
  $('permission-error').hidden = true;
  modeNote();
  try {
    const grant = await api(id ? grantEndpoint(id) : '/api/conversations/permission',
      {method:id ? 'PUT' : 'POST', ...options});
    grants.set(grant.conversation_id, grant);
    state.id = grant.conversation_id;
    sessionStorage.setItem('studio-conversation', state.id);
    $('workdir').value = '';
    $('permission-dialog').close();
    setError('');
    void loadList().catch(err => setError(err.message));
  } catch (err) {
    $('permission-error').textContent = err.message;
    $('permission-error').hidden = false;
    ($(permissionConfig.local_confirmation ? (mode === 'workspace' ? 'permission-root' : 'permission-confirm')
      : 'permission-admin')).focus();
  } finally {
    changingPermission = false;
    $('permission-confirm').disabled = $('permission-cancel').disabled = false;
    modeNote();
  }
};

$('connection').onclick = () => { void check(); const detail = $('connection').title; if (detail && $('connection').dataset.state === 'error') setError(detail); };
$('model').onchange = async () => {
  const choice = model();
  setError('');
  modeNote(); void check();
  if (state.id && choice?.configured) {
    const id = state.id;
    try {
      await api('/api/conversations/' + enc(id), {method:'PATCH', ...json({model_id:choice.id})});
      const row = state.conversations?.find(x => x.id === id);
      if (row) row.model_id = choice.id;
    } catch (e) { if (state.id === id) setError('模型选择未能保存：' + e.message); }
  }
};
$('new').onclick = async () => {
  if (state.archived) { state.archived = false; await loadList().catch(e => setError(e.message)); }
  await open(null, false);
  $('input').focus();
};
$('archives').onclick = async () => {
  state.archived = !state.archived;
  await open().catch(e => setError(e.message));
  await loadList().catch(e => setError(e.message));
};
$('run-tab').onclick = () => panel('run', true);
$('memory-tab').onclick = () => panel('memory', true);
$('close-panel').onclick = () => panel(null);
$('menu').onclick = () => drawer(!$('shell').classList.contains('menu-open'));
$('scrim').onclick = () => drawer(false);
$('refresh-memory').onclick = loadMemories;
for (const id of ['memory-search','memory-filter','memory-kind']) $(id).addEventListener('input', renderMemories);
for (const idea of document.querySelectorAll('[data-prompt]')) idea.onclick = () => {
  $('input').value = idea.dataset.prompt; $('input').focus();
};
function setCompact(on) {
  $('compact').setAttribute('aria-pressed',String(on));
  $('compact').textContent=on?'下次发送时压缩 ✓':'压缩上下文';
}
$('compact').onclick = () => setCompact($('compact').getAttribute('aria-pressed')!=='true');
$('classification-task').addEventListener('input',renderPermission);
$('composer').onsubmit = e => { e.preventDefault(); void send($('input').value.trim()); };
$('input').onkeydown = e => {
  if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229 && !e.shiftKey) {
    e.preventDefault();
    $('composer').requestSubmit();
  }
};
document.addEventListener('keydown', e => { if (e.key === 'Escape') { drawer(false); panel(null); } });
const setTheme = theme => { document.documentElement.dataset.theme = theme; localStorage.setItem('studio-theme', theme); };
setTheme(localStorage.getItem('studio-theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
$('theme').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

/* ---------- 附件、技能与 MCP ---------- */
const humanSize = n => n >= 1048576 ? (n / 1048576).toFixed(1) + ' MB'
  : n >= 1024 ? Math.round(n / 1024) + ' KB' : n + ' B';

function renderAttachments() {
  const list = $('attachment-list');
  list.replaceChildren();
  for (const item of state.pending) {
    const chip = node('span', '', 'attachment');
    chip.append(node('b', item.name), node('small', humanSize(item.size)));
    const drop = button('×', () => {
      state.pending = state.pending.filter(row => row.id !== item.id);
      renderAttachments();
      void api('/api/files/' + enc(item.id), {method:'DELETE'}).catch(() => {});
    });
    drop.setAttribute('aria-label', '移除 ' + item.name);
    chip.append(drop);
    list.append(chip);
  }
  $('attach-status').textContent = state.pending.length ? `已附加 ${state.pending.length} 个文件` : '';
}

async function uploadFiles(files) {
  const room = Math.max(0, 5 - state.pending.length);
  for (const file of [...files].slice(0, room || 0)) {
    const form = new FormData();
    form.append('file', file);
    if (state.id) form.append('conversation_id', state.id);
    $('attach-status').textContent = '上传 ' + file.name + '…';
    try {
      const response = await request('/api/files', {method:'POST', body:form}, 120000);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || `上传失败（HTTP ${response.status}）`);
      state.pending.push(data);
    } catch (e) {
      setError('附件：' + e.message);
    }
  }
  if (!room) setError('附件：每轮最多 5 个文件。');
  renderAttachments();
}

async function loadSkills() {
  try {
    const rows = await api('/api/skills', {cache:'no-store'});
    state.skills = rows;
    const select = $('skill-select');
    select.replaceChildren(new Option('不使用技能', ''),
      ...rows.map(row => new Option(row.name, row.name)));
    select.disabled = !rows.length;
    select.title = rows.length ? rows.map(row => row.name + (row.description ? '：' + row.description : '')).join('\n')
      : '还没有技能，可用 POST /api/skills 或在 skills/ 目录添加 SKILL.md';
  } catch (e) { setError('技能列表：' + e.message); }
}

function mcpError(text) {
  $('mcp-error').textContent = text || '';
  $('mcp-error').hidden = !text;
}

function mcpTransportFields() {
  const http = $('mcp-transport').value === 'http';
  $('mcp-command-label').hidden = http;
  $('mcp-args-label').hidden = http;
  $('mcp-url-label').hidden = !http;
}

async function loadMcp() {
  const list = $('mcp-list');
  list.replaceChildren(node('div', '读取中…', 'muted'));
  try {
    const rows = await api('/api/mcp', {cache:'no-store'});
    list.replaceChildren();
    if (!rows.length) { list.append(node('div', '尚未添加连接', 'muted')); return; }
    for (const row of rows) {
      const line = node('div', '', 'mcp-row');
      line.append(node('b', row.name + (row.enabled ? '' : '（停用）')));
      line.append(node('code', row.transport === 'http' ? row.url : [row.command, ...row.args].join(' ')));
      const status = node('span', '');
      const check = button('检测', async () => {
        status.textContent = '检测中…';
        status.className = '';
        try {
          const result = await api('/api/mcp/' + enc(row.name) + '/probe', {method:'POST'}, 45000);
          status.textContent = result.ok ? `${result.tools.length} 个工具` : '不可用';
          status.className = result.ok ? 'ok' : 'bad';
          if (!result.ok) mcpError(result.error || '连接失败');
        } catch (e) { status.textContent = '不可用'; status.className = 'bad'; mcpError(e.message); }
      });
      const remove = button('删除', async () => {
        try { await api('/api/mcp/' + enc(row.name), {method:'DELETE'}); await loadMcp(); }
        catch (e) { mcpError(e.message); }
      });
      line.append(status, check, remove);
      list.append(line);
    }
  } catch (e) { mcpError(e.message); }
}

$('attach').onclick = () => $('file-input').click();
$('file-input').onchange = e => {
  const files = [...e.target.files || []];
  e.target.value = '';
  if (files.length) void uploadFiles(files);
};
$('composer').addEventListener('dragover', e => { e.preventDefault(); });
$('composer').addEventListener('drop', e => {
  e.preventDefault();
  const files = [...e.dataTransfer?.files || []];
  if (files.length && !state.busy) void uploadFiles(files);
});
$('mcp-button').onclick = () => {
  mcpError('');
  mcpTransportFields();
  $('mcp-dialog').showModal();
  void loadMcp();
};
$('mcp-close').onclick = () => $('mcp-dialog').close();
$('mcp-transport').onchange = mcpTransportFields;
$('mcp-form').onsubmit = async e => {
  e.preventDefault();
  mcpError('');
  const transport = $('mcp-transport').value;
  const payload = {
    name: $('mcp-name').value.trim(),
    transport,
    command: transport === 'stdio' ? $('mcp-command').value.trim() : '',
    args: transport === 'stdio' ? $('mcp-args').value.trim().split(/\s+/).filter(Boolean) : [],
    url: transport === 'http' ? $('mcp-url').value.trim() : '',
  };
  try {
    await api('/api/mcp', {method:'POST', ...json(payload)}, 20000);
    $('mcp-name').value = $('mcp-command').value = $('mcp-args').value = $('mcp-url').value = '';
    await loadMcp();
  } catch (err) { mcpError(err.message); }
};

async function init() {
  try {
    if (!await setup(api,json)) return;
    const config = await api('/api/models', {cache:'no-store'});
    state.models = config.models;
    for(const m of state.models.filter(m=>m.configured)) $('role-model').append(new Option(m.label,m.id));
    if (config.permission) permissionConfig = config.permission;
    state.defaultModel = config.default;
    $('model').replaceChildren(...state.models.map(m => new Option(m.label + (m.configured ? '' : ' · 未配置'), m.id)));
    setModel(state.defaultModel);
  } catch (e) {
    connection('error', '服务不可用', e.message);
    $('send').disabled = true;
    setError(e.message);
    return;
  }
  try {
    await loadList();
    const row = state.conversations.find(c => c.id === recentId());
    if (row) await open(row);
  } catch (e) { setError('会话历史：' + e.message); }
  renderAttachments();
  void loadSkills();
}
void init();

for (const handle of document.querySelectorAll('.splitter')) {
  const panel = handle.parentElement;
  const left = panel.id === 'sidebar';
  const direction = left ? 1 : -1;
  const min = left ? 160 : 240;
  const key = panel.id + '-width';
  let origin;
  function resize(width, save = false) {
    const max = Math.max(min, Math.floor(innerWidth * (left ? 0.32 : 0.36)));
    const value = Math.round(Math.max(min, Math.min(width, max)));
    document.documentElement.style.setProperty('--' + key, value + 'px');
    handle.setAttribute('aria-valuemin', min);
    handle.setAttribute('aria-valuemax', max);
    handle.setAttribute('aria-valuenow', value);
    if (save) localStorage.setItem(key, value);
  }
  function restore() { resize(Number(localStorage.getItem(key)) || (left ? 228 : 332)); }
  restore();
  window.addEventListener('resize', restore);
  handle.onpointerdown = event => {
    if (event.button !== 0) return;
    event.preventDefault();
    origin = {x:event.clientX, width:panel.getBoundingClientRect().width};
    handle.setPointerCapture(event.pointerId);
    handle.classList.add('dragging');
  };
  handle.onpointermove = event => {
    if (origin) resize(origin.width + direction * (event.clientX - origin.x));
  };
  handle.onpointerup = () => { if (origin) resize(panel.getBoundingClientRect().width, true); };
  handle.onlostpointercapture = () => { origin = null; handle.classList.remove('dragging'); };
  handle.onkeydown = event => {
    if (!['ArrowLeft','ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    resize(panel.getBoundingClientRect().width + direction * (event.key === 'ArrowRight' ? 16 : -16), true);
  };
}

const jobsDialog = $('jobs-dialog');
let jobsTimer, jobsSequence = 0;
async function refreshJobs() {
  const sequence = ++jobsSequence;
  clearTimeout(jobsTimer);
  try {
    const rows = await api('/api/jobs');
    if (!jobsDialog.open || sequence !== jobsSequence) return;
    const list = $('jobs-list');
    list.replaceChildren();
    if (!rows.length) list.append(node('p','尚无后台任务。可在输入框旁选择“后台运行”。'));
    const labels = {queued:'排队中', running:'运行中', paused:'已暂停', failed:'需要处理',
                    completed:'已完成', partial:'部分完成', cancelled:'已取消'};
    for (const row of rows) {
      const card = node('section','','card');
      card.append(node('p','调用 '+row.calls+'/'+(row.max_calls??500)+' · 远程 '+row.cloud+'/'+(row.max_cloud_calls??0)+' · 预留 Token '+row.tokens+'/'+(row.token_budget??10000000)));
      const title = (row.mode === 'paper_review' ? '论文审校' : '通用任务') + ' · ' + row.id.slice(0,8);
      card.append(node('strong',title),node('span', labels[row.status],'chip'),
        node('p', [row.model, stages[row.stage] || row.stage, row.total ? row.progress+'/'+row.total : '',
                   row.error].filter(Boolean).join(' · ')));
      const control = (label, op) => card.append(button(label, async () => {
        try {
          await api('/api/jobs/'+row.id+'/'+op,{method:'POST'});
          await refreshJobs();
        } catch (e) { $('jobs-result').textContent = e.message; }
      },'tool-chip'));
      if (['running','queued'].includes(row.status)) control('暂停','pause');
      if (['paused','failed'].includes(row.status)) control('恢复','resume');
      if (['running','queued','paused','failed'].includes(row.status)) control('取消','cancel');
      if (row.batch) card.append(button('查看结果', async () => {
        const out = $('jobs-result');
        try {
          const result = await api('/api/jobs/'+row.id);
          out.replaceChildren(node('h3',title),node('p',result.paper_review ?
            result.answer.replaceAll('**','') : result.answer));
          for(const h of result.handoffs || []) out.append(node('strong',h.role+' · '+h.model),node('p',h.answer));
          for (const r of result.paper_review?.ledger || []) {
            const label = {confirmed:'成立',optional:'建议',uncertain:'待核',rejected:'排除'}[r.status];
            out.append(node('strong',label+' · '+r.location),node('p',r.claim+' '+r.reason+' '+r.suggestion),
                       node('blockquote',r.quote),node('p',r.url || ''));
          }
          if (result.paper_review) renderPaperFacts(result.paper_review, out);
          out.scrollIntoView({block:'start'});
        } catch (e) { out.textContent = e.message; }
      },'tool-chip'));
      list.append(card);
    }
    if (rows.some(r=>['running','queued'].includes(r.status))) jobsTimer=setTimeout(refreshJobs,2000);
  } catch (e) { $('jobs-list').textContent=e.message; }
}
function showJobs() {
  $('jobs-result').replaceChildren();
  jobsDialog.showModal();
  void refreshJobs();
}
$('jobs-tab').onclick = showJobs;
$('jobs-close').onclick = () => jobsDialog.close();
jobsDialog.onclose = () => clearTimeout(jobsTimer);
$('enqueue').onclick = async () => {
  const paper = isPaper(), message = $('input').value.trim();
  setCompact(false);
  if (!message) return setError('请填写后台任务要求。');
  if (paper && ($('paper-action').value !== 'auto' || !state.pending.length))
    return setError('请选新附件审校并上传资料。已有后台任务可在任务中心恢复。');
  if (!paper && ((grantFor()?.effective || 'restricted') !== 'restricted' || $('skill-select').value ||
      (!$('classification-label').hidden && $('classification-task').value.trim()) ||
      (!$('rule-memory-fields').hidden && ($('rule-memory-task').value.trim() || $('rule-memory-subject').value.trim()))))
    return setError('后台只接受受限任务，请关闭工作区授权、技能或分类规则。');
  const payload = {message, conversation_id:state.id, model_id:model().id, agent_mode:$('agent-mode').value,
    attachment_ids:state.pending.map(row=>row.id), loop_version:paper ? null : $('loop-version').value || null,
    paper_deep:paper && $('paper-deep').checked, paper_web_query:paper ? $('paper-web-query').value.trim() : ''};
  setBusy(true);
  try {
    if(!configure(payload)) return;
    const res = await request('/api/jobs',{method:'POST',...json(payload)},0);
    if (!res.ok) throw new Error((await res.json()).detail || '任务提交失败');
    $('input').value = '';
    $('paper-auto').checked = false;
    state.pending = [];
    renderAttachments();
    setError('');
    showJobs();
  } catch (e) { setError(e.message); }
  finally { setBusy(false); }
};
