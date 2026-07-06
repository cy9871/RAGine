/* ================================================================
   RAGine Admin — Application Logic (refactored)
   所有模板移到JS里，#app 只做空壳，彻底避免白屏/裸模板闪现。
   ================================================================ */

// ── helpers ─────────────────────────────────────────────────
function scoreClass(v) {
  if (!v || v === 0) return 'bad';
  if (v >= 0.667) return 'good';
  if (v >= 0.333) return 'ok';
  return 'bad';
}
function fmtPct(v) { return (v * 100).toFixed(0); }
function fmtMs(ms) {
  if (!ms) return '0ms';
  return ms < 1000 ? Math.round(ms) + 'ms' : (ms / 1000).toFixed(1) + 's';
}

// 安全 fetch：统一 r.ok 检查
async function safeFetch(url, options) {
  const r = await fetch(url, options);
  if (!r.ok) {
    let msg = 'HTTP ' + r.status;
    try { const j = await r.json(); msg = j.detail || j.message || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r;
}

// ── API ─────────────────────────────────────────────────────
const API = '';

// ── 模板：Header ────────────────────────────────────────────
const TPL_HEADER = `
<header class="header">
  <div class="header-left">
    <h1>RAGine 管理端</h1>
    <span class="sub">知识库维护 · 文档管理</span>
  </div>
  <a class="nav-link" href="/">💬 使用端</a>
</header>`;

// ── 模板：左侧面板（上传 + 文档列表）────────────────────────
const TPL_SIDEBAR = `
<aside class="panel">
  <div class="panel-section">
    <h3>📄 上传文档</h3>
    <div class="upload-zone"
        :class="[{ dragover: dragOver }, uploading ? 'disabled' : '']"
        @click="!uploading && $refs.fileInput.click()"
        @dragover.prevent="uploading || (dragOver=true)"
        @dragleave="dragOver=false"
        @drop.prevent="!uploading && handleDrop($event)">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
      <div class="label">点击上传或拖拽文件</div>
      <div class="hint">.txt .md .py .csv .json .yaml .log</div>
      <input ref="fileInput" type="file" accept=".txt,.md,.py,.csv,.json,.log,.yaml,.yml" @change="handleUpload" multiple />
    </div>
    <div :class="['upload-status', uploading ? 'progress' : (uploadError ? 'err' : 'ok')]">
      <span v-if="uploading" class="spinner"></span>
      <span>{{ uploadMsg || ' ' }}</span>
      <span v-if="uploading" class="elapsed">{{ uploadElapsed }}</span>
    </div>
  </div>

  <div class="doc-list">
    <div class="count" v-if="docs.length">共 {{ docs.length }} 个文档 · {{ totalChunks }} 个分块</div>
    <template v-if="docs.length">
      <div class="doc-item" v-for="doc in docs" :key="doc.doc_id">
        <span class="name" :title="doc.name">{{ doc.name }}</span>
        <span class="meta">{{ doc.chunks }} 块</span>
        <span class="del" @click="confirmDelete(doc)" title="删除">×</span>
      </div>
    </template>
    <div class="empty-docs" v-else>
      <p>还没有文档</p>
      <p style="font-size:12px;margin-top:4px;">上传文档后即可在使用端提问</p>
    </div>
  </div>
</aside>`;

// ── 模板：Tab 概览 ──────────────────────────────────────────
const TPL_TAB_OVERVIEW = `
<template v-if="tab==='overview'">
  <div class="stat-grid">
    <div class="stat-card"><div class="label">文档数</div><div class="value">{{ docs.length }}<span class="unit">个</span></div></div>
    <div class="stat-card"><div class="label">总分块数</div><div class="value">{{ totalChunks }}<span class="unit">块</span></div></div>
    <div class="stat-card"><div class="label">查询次数</div><div class="value">{{ metricsQueries }}<span class="unit">次</span></div></div>
    <div class="stat-card"><div class="label">平均耗时</div><div class="value">{{ avgTime }}<span class="unit">s</span></div></div>
  </div>
  <div class="report-area">
    <pre v-if="statsText">{{ statsText }}</pre>
    <div class="report-empty" v-else>点击「刷新」查看管线数据</div>
  </div>
</template>`;

// ── 模板：Tab 追踪 ──────────────────────────────────────────
const TPL_TAB_TRACE = `
<template v-if="tab==='trace'">
  <div class="trace-toolbar">
    <select v-model="selectedTraceIdx" @change="selectTrace" class="trace-select">
      <option value="-1" disabled>— 选择追溯 —</option>
      <option v-for="(t,i) in traces" :key="i" :value="i">{{ t.question.substring(0, 40) }} ({{ t.timestamp?.substring(11,19) || '?' }})</option>
    </select>
    <span class="trace-count">{{ traces.length }} 条记录</span>
  </div>

  <div class="report-area" v-if="traceDetail">
    <div class="trace-bar">
      <div class="trace-seg seg-ret"   :style="{flex: traceDetail.retrieve_ms||1}">检索 {{ fmtMs(traceDetail.retrieve_ms) }}</div>
      <div class="trace-seg seg-rerank" :style="{flex: traceDetail.rerank_ms||1}">Rerank {{ fmtMs(traceDetail.rerank_ms) }}</div>
      <div class="trace-seg seg-gen"    :style="{flex: traceDetail.generate_ms||1}">生成 {{ fmtMs(traceDetail.generate_ms) }}</div>
    </div>

    <div class="trace-section">
      <h4>🔵 语义检索 (Semantic)</h4>
      <div v-if="traceDetail.semantic" class="trace-grid">
        <div class="trace-col" v-for="(col, key) in [
          {k:'content_hits', label:'content', w:'w=0.5'} ,
          {k:'question_hits', label:'questions', w:'w=0.3'},
          {k:'keyword_hits', label:'keywords', w:'w=0.2'}
        ]" :key="key.k">
          <div class="trace-col-title">{{ col.label }}</div>
          <div class="trace-chunk" v-for="h in traceDetail.semantic[col.k]" :key="h.chunk_id">
            <div class="tc-score" :style="{opacity: h.similarity.toFixed(2)}">相似度 {{ h.similarity.toFixed(3) }}</div>
            <div class="tc-preview">{{ h.content_preview }}</div>
            <div class="tc-meta">{{ h.doc_name }}</div>
          </div>
        </div>
      </div>
      <div v-else class="trace-empty">无语义检索数据</div>
    </div>

    <div class="trace-section">
      <h4>🟡 精确检索 (Keyword — {{ traceDetail.keyword?.backend || '?' }})</h4>
      <template v-if="traceDetail.keyword?.hits?.length">
        <div class="trace-grid">
          <div class="trace-col kw-col">
            <div class="trace-chunk" v-for="h in traceDetail.keyword.hits" :key="h.chunk_id">
              <div class="tc-score">
                <span v-if="h.es_score!=null">ES {{ h.es_score.toFixed(3) }}</span>
              </div>
              <div class="tc-preview">{{ h.content_preview }}</div>
              <div class="tc-meta">{{ h.doc_name }}</div>
            </div>
          </div>
        </div>
      </template>
      <div v-else class="trace-empty">无精确检索数据</div>
    </div>

    <div class="trace-section">
      <h4>🟢 融合排序 (Fusion) — Top 10</h4>
      <div v-if="traceDetail.fusion?.length" class="fusion-table">
        <div class="ft-row ft-head"><span>#</span><span>向量分</span><span>关键词分</span><span>融合分</span><span>文档</span><span>内容</span></div>
        <div class="ft-row" v-for="h in traceDetail.fusion.slice(0,10)" :key="h.chunk_id">
          <span>{{ h.rank }}</span>
          <span class="ft-num">{{ h.vector_score.toFixed(4) }}</span>
          <span class="ft-num">{{ h.keyword_score.toFixed(4) }}</span>
          <span class="ft-num ft-fused">{{ h.fused_score.toFixed(4) }}</span>
          <span class="ft-doc">{{ h.doc_name }}</span>
          <span class="ft-preview">{{ h.content_preview.substring(0,80) }}...</span>
        </div>
      </div>
      <div v-else class="trace-empty">无融合数据</div>
    </div>

    <div class="trace-section">
      <h4>🟣 重排序 (Rerank) — Top {{ traceDetail.rerank_top5?.length || 0 }}</h4>
      <div v-if="traceDetail.rerank_top5?.length" class="fusion-table">
        <div class="ft-row ft-head"><span>#</span><span>排序前</span><span>排序后</span><span>变化</span><span>文档</span><span>内容</span></div>
        <div class="ft-row" v-for="h in traceDetail.rerank_top5" :key="h.chunk_id">
          <span>{{ h.rank }}</span>
          <span class="ft-num">{{ h.score_before.toFixed(4) }}</span>
          <span class="ft-num ft-fused">{{ h.score_after.toFixed(4) }}</span>
          <span :class="['ft-num', (h.score_after-h.score_before)>0?'ft-up':'ft-down']">{{ (h.score_after-h.score_before>0?'+':'')+(h.score_after-h.score_before).toFixed(4) }}</span>
          <span class="ft-doc">{{ h.doc_name }}</span>
          <span class="ft-preview">{{ h.content_preview.substring(0,80) }}...</span>
        </div>
      </div>
      <div v-else class="trace-empty">无重排序数据</div>
    </div>

    <div class="trace-section">
      <h4>🟠 生成回答 (Generation) — 引用 {{ traceDetail.generation?.total_cited || 0 }}/{{ traceDetail.generation?.total_context_chunks || 0 }} 块</h4>
      <pre class="trace-answer">{{ traceDetail.generation?.answer }}</pre>
      <div v-if="traceDetail.generation?.citations?.length" class="trace-citations">
        <div class="trace-cite" v-for="c in traceDetail.generation.citations" :key="c.chunk_id">
          <div class="tc-source">📎 {{ c.doc_name }} (chunk {{ c.position }})</div>
          <div class="tc-excerpt">{{ c.excerpt.substring(0,150) }}...</div>
        </div>
      </div>
    </div>
  </div>

  <div class="report-empty" v-else>选择一条追溯记录查看全链路详情</div>
</template>`;

// ── 模板：Tab 评估 ──────────────────────────────────────────
const TPL_TAB_EVAL = `
<template v-if="tab==='eval'">
  <div class="stats-header">
    <h2>📋 评估报告</h2>
    <div style="display:flex; align-items:center; gap:12px;">
      <select v-model="selectedReportId" @change="selectReport"
              style="background:#21262d;color:#c9d1d9;border:1px solid #30363d;
                     border-radius:6px;padding:4px 8px;font-size:12px;">
        <option value="latest">🔄 最新报告</option>
        <option v-for="r in sortedReports" :key="r.id" :value="r.id">
          {{ r.date }} | P@3={{ r.summary_snapshot && r.summary_snapshot['L1_P@3'] || '?' }} MRR={{ r.summary_snapshot && r.summary_snapshot['L1_MRR'] || '?' }} ({{ r.num_queries }}条)
        </option>
      </select>
      <span class="trace-count">{{ evalQueries }} 条查询</span>
      <button class="btn primary" :disabled="evalRunning" @click="runEval">{{ evalRunning ? '⏳ 运行中...' : '▶ 运行评估' }}</button>
    </div>
  </div>

  <div v-if="evalRunning" class="eval-run-status">{{ evalLog }}</div>

  <template v-if="evalData">
    <h3 style="margin:12px 24px 8px;font-size:13px;color:#8b949e">查询列表 · 点击详情查看全链路数据</h3>
    <div class="eval-table-wrapper">
    <table class="eval-table">
      <thead><tr><th>#</th><th>查询</th><th>文档</th><th style="width:80px"></th></tr></thead>
      <tbody>
        <tr v-for="q in evalData.per_query" :key="q.qid">
          <td style="width:40px">{{ q.qid }}</td>
          <td :title="q.query" style="max-width:400px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{{ q.query }}</td>
          <td style="font-size:11px;color:#8b949e;max-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{{ (q.source_doc||'').replace('.md','') }}</td>
          <td><button class="btn" style="font-size:11px;padding:3px 8px;" @click="showDetailModal(q)">详情</button></td>
        </tr>
      </tbody>
    </table>
    </div>
  </template>
  <div class="eval-empty" v-else-if="!evalRunning">尚未运行评估。点击「运行评估」执行三级评估。</div>

  <div class="eval-detail-overlay" v-if="detailModal" @click.self="detailModal=null">
    <div class="eval-detail-modal">
      <div class="eval-detail-modal-hd">
        <div>
          <span style="color:#f0883e;font-weight:700;">#{{ detailModal.qid }}</span>
          <span style="color:#c9d1d9;margin-left:8px;">{{ detailModal.query }}</span>
          <span style="color:#8b949e;font-size:11px;margin-left:8px;">{{ (detailModal.source_doc||'').replace('.md','') }}</span>
        </div>
        <span class="close" @click="detailModal=null" style="font-size:24px;">×</span>
      </div>
      <div class="eval-detail-modal-body">
        <eval-detail-full :detail="detailModal.details || {}"></eval-detail-full>
      </div>
    </div>
  </div>
</template>`;

// ── 模板：删除确认 ──────────────────────────────────────────
const TPL_DELETE_MODAL = `
<div class="modal-overlay" v-if="deleteTarget" @click.self="deleteTarget=null">
  <div class="modal">
    <span class="close" @click="deleteTarget=null">×</span>
    <h2>确认删除</h2>
    <p>确定要删除文档 <strong>{{ deleteTarget.name }}</strong> 吗？<br/>该操作不可撤销。</p>
    <div class="actions">
      <button class="btn" @click="deleteTarget=null">取消</button>
      <button class="btn" style="background:#da3633;border-color:#da3633;color:#fff;" @click="doDelete">确认删除</button>
    </div>
  </div>
</div>`;

// ── 模板：EvalDetailFull 组件 ───────────────────────────────
const TPL_EVAL_DETAIL_FULL = `
<div class="eval-full">
  <div class="eval-full-section">
    <div class="efs-header">🔵 语义检索 <span class="efs-sub">三路向量召回 (content×0.5 + questions×0.3 + keywords×0.2)</span></div>
    <div v-if="detail.semantic" class="efs-grid3">
      <div v-for="col in ['content_hits','question_hits','keyword_hits']" :key="col" class="efs-col">
        <div class="efs-col-label">{{ {content_hits:'📝 content', question_hits:'❓ questions', keyword_hits:'🏷 keywords'}[col] }}</div>
        <div v-for="h in (detail.semantic[col]||[]).slice(0,10)" :key="h.chunk_id" class="efs-hit">
          <span class="efs-score">{{ h.similarity.toFixed(3) }}</span>
          <span class="efs-text">{{ h.doc_name }} · {{ h.content_preview }}</span>
        </div>
        <div v-if="!(detail.semantic[col]||[]).length" class="efs-empty">— 无结果 —</div>
      </div>
    </div>
    <div v-else class="efs-empty">无语义检索数据</div>
  </div>

  <div class="eval-full-section">
    <div class="efs-header">🟡 精确检索 <span class="efs-sub">{{ detail.keyword?.backend || 'ES' }} BM25 关键词匹配</span></div>
    <table v-if="detail.keyword?.hits?.length" class="efs-table">
      <thead><tr><th style="width:70px">ES 分数</th><th style="width:100px">文档</th><th>内容预览</th></tr></thead>
      <tbody>
        <tr v-for="h in detail.keyword.hits.slice(0,20)" :key="h.chunk_id">
          <td class="efs-num">{{ h.es_score.toFixed(4) }}</td>
          <td class="efs-doc">{{ h.doc_name }}</td>
          <td class="efs-preview">{{ h.content_preview }}</td>
        </tr>
      </tbody>
    </table>
    <div v-else class="efs-empty">无精确检索数据</div>
  </div>

  <div class="eval-full-section">
    <div class="efs-header">🟢 混合融合 <span class="efs-sub">向量×0.6 + 关键词×0.4 → Top 10</span></div>
    <table v-if="detail.fusion?.length" class="efs-table">
      <thead><tr><th>#</th><th>向量分</th><th>关键词分</th><th class="efs-fused">融合分</th><th>文档</th><th>内容预览</th></tr></thead>
      <tbody>
        <tr v-for="h in detail.fusion" :key="h.chunk_id">
          <td>{{ h.rank }}</td>
          <td class="efs-num">{{ h.vector_score.toFixed(4) }}</td>
          <td class="efs-num">{{ h.keyword_score.toFixed(4) }}</td>
          <td class="efs-num efs-fused">{{ h.fused_score.toFixed(4) }}</td>
          <td class="efs-doc">{{ h.doc_name }}</td>
          <td class="efs-preview">{{ h.content_preview }}</td>
        </tr>
      </tbody>
    </table>
    <div v-else class="efs-empty">无融合数据</div>
  </div>

  <div class="eval-full-section">
    <div class="efs-header">🟣 重排序 <span class="efs-sub">CrossEncoder 逐对打分 → Top 5</span></div>
    <table v-if="detail.rerank?.length" class="efs-table">
      <thead><tr><th>#</th><th>融合排序时位置</th><th>重排序后位置</th><th>变化</th><th>文档</th><th>内容预览</th></tr></thead>
      <tbody>
        <tr v-for="h in detail.rerank" :key="h.chunk_id">
          <td>{{ h.rank }}</td>
          <td class="efs-num">{{ h.score_before.toFixed(4) }}</td>
          <td class="efs-num efs-fused">{{ h.score_after.toFixed(4) }}</td>
          <td :class="['efs-num', (h.score_after-h.score_before)>0?'efs-up':'efs-down']">{{ (h.score_after-h.score_before>0?'+':'')+(h.score_after-h.score_before).toFixed(4) }}</td>
          <td class="efs-doc">{{ h.doc_name }}</td>
          <td class="efs-preview">{{ h.content_preview }}</td>
        </tr>
      </tbody>
    </table>
    <div v-else class="efs-empty">无重排序数据</div>
  </div>

  <div class="eval-full-section">
    <div class="efs-header">🟠 大模型生成 <span class="efs-sub">LLM 基于 Top 5 上下文生成回答</span></div>
    <div v-if="detail.generation" class="efs-gen">
      <div class="efs-gen-meta">
        <span class="efs-tag">置信度 {{ (detail.generation.confidence*100).toFixed(0) }}%</span>
        <span class="efs-tag">引用 {{ detail.generation.total_cited || 0 }} 块</span>
      </div>
      <div class="efs-answer" v-if="detail.generation.answer">{{ detail.generation.answer }}</div>
      <div class="efs-empty" v-else>— 无回答内容 —</div>
      <div v-if="detail.generation.citations?.length" class="efs-cites">
        <div class="efs-cites-title">📎 引用来源：</div>
        <div v-for="c in detail.generation.citations" :key="c.chunk_id" class="efs-cite">
          <span class="efs-cite-doc">{{ c.doc_name }}</span>
          <span class="efs-cite-excerpt">{{ c.excerpt }}</span>
        </div>
      </div>
    </div>
    <div v-else class="efs-empty">无生成数据</div>
  </div>
</div>`;

// ── composable: document management ─────────────────────────
function useDocs(API) {
  const docs = Vue.ref([]);
  const dragOver = Vue.ref(false);
  const uploading = Vue.ref(false);
  const uploadMsg = Vue.ref('');
  const uploadError = Vue.ref(false);
  const uploadStartTime = Vue.ref(null);
  const uploadNow = Vue.ref(null);
  let elapsedTimer = null;

  const totalChunks = Vue.computed(() =>
    docs.value.reduce((s, d) => s + (d.chunks || 0), 0)
  );

  const uploadElapsed = Vue.computed(() => {
    const start = uploadStartTime.value;
    const now = uploadNow.value;
    if (!start) return '';
    const s = Math.floor(((now || Date.now()) - start) / 1000);
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return m > 0 ? `${m}:${String(sec).padStart(2, '0')}` : `${sec}s`;
  });

  function startElapsedTimer() {
    uploadNow.value = Date.now();
    elapsedTimer = setInterval(() => { uploadNow.value = Date.now(); }, 1000);
  }
  function stopElapsedTimer() {
    if (elapsedTimer) { clearInterval(elapsedTimer); elapsedTimer = null; }
  }

  async function loadDocs() {
    try {
      const r = await safeFetch(API + '/api/documents');
      const j = await r.json();
      docs.value = j.documents || [];
    } catch (e) {
      console.warn('[loadDocs]', e);
      docs.value = [];
    }
  }

  async function handleUpload(e) {
    const files = e.target.files || e.dataTransfer?.files;
    if (!files?.length || uploading.value) return;
    for (const f of files) {
      uploading.value = true;
      uploadStartTime.value = Date.now();
      uploadNow.value = Date.now();
      startElapsedTimer();
      uploadMsg.value = `正在处理 ${f.name}`;
      uploadError.value = false;
      try {
        const form = new FormData();
        form.append('file', f);
        const r = await safeFetch(API + '/api/ingest/file', { method: 'POST', body: form });
        const j = await r.json();
        const elapsed = ((Date.now() - uploadStartTime.value) / 1000).toFixed(1);
        uploadMsg.value = `✅ ${j.filename}（${j.chunks} 块, ${j.size_chars} 字符, ${elapsed}s）`;
        await loadDocs();
      } catch (err) {
        uploadMsg.value = `❌ ${f.name}: ${err.message}`;
        uploadError.value = true;
      }
      stopElapsedTimer();
      uploading.value = false;
      await new Promise(r => setTimeout(r, 500));
    }
  }

  function handleDrop(e) {
    dragOver.value = false;
    handleUpload(e);
  }

  return {
    docs, dragOver, uploading, uploadMsg, uploadError, uploadElapsed,
    totalChunks, loadDocs, handleUpload, handleDrop,
    stopElapsedTimer,
  };
}

// ── composable: delete modal ────────────────────────────────
function useDeleteModal(API, loadDocs) {
  const deleteTarget = Vue.ref(null);

  function confirmDelete(doc) { deleteTarget.value = doc; }

  async function doDelete() {
    const doc = deleteTarget.value;
    if (!doc) return;
    try {
      await safeFetch(API + `/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: 'DELETE' });
      deleteTarget.value = null;
      await loadDocs();
    } catch (e) {
      console.warn('[doDelete]', e);
    }
  }

  return { deleteTarget, confirmDelete, doDelete };
}

// ── Tab: Overview ───────────────────────────────────────────
function useTabOverview(API) {
  const statsText = Vue.ref('');
  const metricsQueries = Vue.ref(0);
  const avgTime = Vue.ref('-');
  const overviewQueries = Vue.ref(0);

  async function fetchStats() {
    try {
      const r = await safeFetch(API + '/api/stats');
      const j = await r.json();
      overviewQueries.value = j.num_queries || 0;
      statsText.value = j.report || JSON.stringify(j.metrics || {}, null, 2);
      metricsQueries.value = j.metrics?.total_queries || 0;
      if (j.metrics?.avg_time_ms) {
        avgTime.value = (j.metrics.avg_time_ms / 1000).toFixed(1);
      }
    } catch (e) {
      console.warn('[fetchStats]', e);
      statsText.value = '获取报告失败: ' + e.message;
    }
  }

  return { statsText, metricsQueries, avgTime, overviewQueries, fetchStats };
}

// ── Tab: Trace ──────────────────────────────────────────────
function useTabTrace(API) {
  const traces = Vue.ref([]);
  const selectedTraceIdx = Vue.ref(-1);
  const traceDetail = Vue.ref(null);

  async function loadTraces() {
    try {
      const r = await safeFetch(API + '/api/traces?limit=50');
      const j = await r.json();
      traces.value = (j.traces || []).reverse();
    } catch (e) {
      console.warn('[loadTraces]', e);
      traces.value = [];
    }
  }

  function selectTrace() {
    const idx = parseInt(selectedTraceIdx.value);
    if (idx >= 0 && idx < traces.value.length) {
      traceDetail.value = traces.value[idx];
    } else {
      traceDetail.value = null;
    }
  }

  return { traces, selectedTraceIdx, traceDetail, loadTraces, selectTrace };
}

// ── Tab: Eval ───────────────────────────────────────────────
function useTabEval(API) {
  const evalData = Vue.ref(null);
  const evalRunning = Vue.ref(false);
  const evalLog = Vue.ref('');
  const evalQueries = Vue.ref(0);
  const detailModal = Vue.ref(null);
  const reportList = Vue.ref([]);
  const selectedReportId = Vue.ref('latest');
  const loadingReports = Vue.ref(false);

  function showDetailModal(q) {
    detailModal.value = q;
  }

  async function loadReportList() {
    loadingReports.value = true;
    try {
      const r = await safeFetch(API + '/api/eval/reports');
      const j = await r.json();
      reportList.value = j.reports || [];
    } catch (e) {
      console.warn('[loadReportList]', e);
      reportList.value = [];
    } finally {
      loadingReports.value = false;
    }
  }

  const sortedReports = Vue.computed(() => {
    return [...reportList.value];
  });

  async function selectReport() {
    const id = selectedReportId.value;
    if (id === 'latest') {
      await loadEval();
      return;
    }
    try {
      const r = await safeFetch(API + '/api/eval/report/' + encodeURIComponent(id));
      const j = await r.json();
      if (j.status !== 'no_report' && j.summary?.retrieval) {
        evalData.value = j;
        evalQueries.value = j.meta?.num_queries || j.num_queries || 0;
        evalLog.value = '';
      }
    } catch (e) {
      console.warn('[selectReport]', e);
    }
  }

  async function runEval() {
    evalRunning.value = true;
    evalLog.value = 'Starting eval...';
    try {
      const r = await safeFetch(API + '/api/eval/run', { method: 'POST' });
      const j = await r.json();
      if (j.status === 'ok' && j.report) {
        evalData.value = j.report;
        evalQueries.value = j.report.meta?.num_queries || j.report.num_queries || 0;
        evalLog.value = '✅ 评估完成 (' + (j.report.meta?.num_queries || j.report.num_queries) + ' queries)';
        selectedReportId.value = 'latest';
        await loadReportList();
      } else {
        evalLog.value = '❌ ' + (j.message || j.stderr || JSON.stringify(j).substring(0, 200));
      }
    } catch (e) {
      evalLog.value = '❌ ' + e.message;
      console.warn('[runEval]', e);
    } finally {
      evalRunning.value = false;
    }
  }

  async function loadEval() {
    try {
      const r = await safeFetch(API + '/api/eval/report');
      const j = await r.json();
      if (j.status !== 'no_report' && j.summary?.retrieval) {
        evalData.value = j;
        evalQueries.value = j.meta?.num_queries || j.num_queries || 0;
      }
    } catch (e) {
      console.warn('[loadEval]', e);
    }
  }

  return { evalData, evalRunning, evalLog, evalQueries, detailModal, showDetailModal,
           runEval, loadEval, loadReportList, reportList, selectedReportId, selectReport,
           sortedReports, loadingReports };
}

// ═══════════════════════════════════════════════════════════
// App bootstrap
// ═══════════════════════════════════════════════════════════

const app = Vue.createApp({
  setup() {
    const docModule = useDocs(API);
    const deleteModule = useDeleteModal(API, docModule.loadDocs);
    const overview = useTabOverview(API);
    const trace = useTabTrace(API);
    const evalMod = useTabEval(API);
    const tab = Vue.ref('overview');

    function refresh() {
      if (tab.value === 'overview') return overview.fetchStats();
      if (tab.value === 'eval') {
        evalMod.loadEval();
        evalMod.loadReportList();
      }
      if (tab.value === 'trace')    return trace.loadTraces();
    }

    Vue.onMounted(async () => {
      // 移除加载占位
      const loading = document.getElementById('app-loading');
      if (loading) loading.remove();
      await docModule.loadDocs();
      await evalMod.loadEval();
      await evalMod.loadReportList();
    });

    Vue.onUnmounted(() => {
      docModule.stopElapsedTimer();
    });

    return {
      ...docModule,
      ...deleteModule,
      ...overview,
      ...trace,
      ...evalMod,
      scoreClass, fmtPct, fmtMs,
      tab, refresh,
    };
  },
  // 所有模板在JS里，#app 保持空壳
  template: `
${TPL_HEADER}
<div class="main">
${TPL_SIDEBAR}
  <div class="right-panel">
    <div class="stats-header">
      <div class="tab-bar">
        <button :class="['tab', tab==='overview'?'active':'']" @click="tab='overview'">📊 概览</button>
        <button :class="['tab', tab==='trace'?'active':'']" @click="tab='trace'">🔍 全链路追踪</button>
        <button :class="['tab', tab==='eval'?'active':'']" @click="tab='eval'">📋 评估报告</button>
      </div>
      <button class="btn primary" @click="refresh">刷新</button>
    </div>
${TPL_TAB_OVERVIEW}
${TPL_TAB_TRACE}
${TPL_TAB_EVAL}
  </div>
</div>
${TPL_DELETE_MODAL}
  `,
});

// 注册组件（必须在 mount 之前）
app.component('eval-detail-full', {
  template: TPL_EVAL_DETAIL_FULL,
  props: { detail: { type: Object, default: () => ({}) } },
});

app.mount('#app');

// ── 全局错误兜底 ──
window.addEventListener('error', (e) => {
  console.error('[Global Error]', e.error || e.message);
  var loading = document.getElementById('app-loading');
  if (loading) loading.style.display = 'none';
  var err = document.getElementById('app-error');
  if (err) err.style.display = 'flex';
});
window.addEventListener('unhandledrejection', (e) => {
  console.error('[Unhandled Rejection]', e.reason);
});
