<script setup>
import { ref, computed, onMounted } from 'vue'
import { analyze, getHealth, getRun, getRuns, getSystems } from './api'
import { candidateReviewText, declarationText, outcomeMeta, reliabilityMeta, reliabilityText, sourceText } from './format'
import StepTimeline from './components/StepTimeline.vue'
import AnalysisStatePanel from './components/AnalysisStatePanel.vue'
import RunHistory from './components/RunHistory.vue'

const task = ref('')
const datasetKind = ref('sample')
const csvText = ref('')
const fileName = ref('')
const status = ref('idle') // idle | running | done | error
const errorMessage = ref('')
const result = ref(null)
const health = ref(null)
const systems = ref([]) // the baselines the backend offers (GET /api/systems)
const systemName = ref('')
const runs = ref([]) // summaries of saved runs (GET /api/runs)
const savedRun = ref(null) // set while the page shows a saved run instead of a live one
const selectedSystem = computed(() => systems.value.find((s) => s.name === systemName.value) ?? null)

onMounted(async () => {
  try {
    health.value = await getHealth()
  } catch (e) {
    health.value = { status: 'unreachable', llm_provider: '?' }
  }
  try {
    const listing = await getSystems()
    systems.value = listing.systems
    systemName.value = listing.default
  } catch (e) {
    errorMessage.value = `Could not load the system list: ${e.message || e}`
  }
  await loadRuns()
})

async function loadRuns() {
  try {
    runs.value = (await getRuns()) ?? []
  } catch (e) {
    runs.value = [] // the history is an extra: a live run still works without it
  }
}

async function openRun(runId) {
  errorMessage.value = ''
  try {
    const saved = await getRun(runId)
    result.value = saved.response
    savedRun.value = saved.summary
    status.value = 'done'
  } catch (e) {
    errorMessage.value = e.message || String(e)
  }
}

function onFileChange(event) {
  const file = event.target.files?.[0]
  if (!file) return
  fileName.value = file.name
  const reader = new FileReader()
  reader.onload = () => {
    csvText.value = String(reader.result || '')
  }
  reader.readAsText(file)
}

async function runAnalysis() {
  errorMessage.value = ''
  result.value = null
  savedRun.value = null
  status.value = 'running'
  try {
    const dataset =
      datasetKind.value === 'sample' ? { kind: 'sample' } : { kind: 'csv_text', csv_text: csvText.value }
    result.value = await analyze({ task: task.value, dataset, system: systemName.value })
    status.value = 'done'
    await loadRuns()
  } catch (e) {
    errorMessage.value = e.message || String(e)
    status.value = 'error'
  }
}

// Everything below is read straight from the backend's response
// (trajectory / answer / analysis_state / cost); nothing is derived from
// anything but that data.
const trajectory = computed(() => result.value?.trajectory ?? [])
const answer = computed(() => result.value?.answer ?? null)

const verifiedLabel = computed(() => {
  if (!answer.value) return null
  return outcomeMeta(answer.value.outcome, answer.value.verified)
})

const runSummary = computed(() => {
  const counts = result.value?.analysis_state?.counts
  if (!counts) return ''
  const parts = [`${counts.steps} decisions`, `${counts.tool_calls} tool calls`, `${counts.revisions} revisions`]
  const llm = result.value.cost?.llm
  if (llm?.calls) parts.push(`${llm.calls} LLM calls`)
  if (llm?.prompt_tokens) parts.push(`${llm.prompt_tokens + llm.completion_tokens} tokens`)
  return parts.join(' · ')
})
</script>

<template>
  <h1>Adaptive Data Analysis Agent</h1>
  <p class="subtitle">Dynamic tool selection · result verification · adaptive revision</p>

  <div class="panel">
    <div class="field">
      <label for="task">Task</label>
      <textarea
        id="task"
        v-model="task"
        placeholder="e.g. Is there a significant difference in sales between Electronics and Grocery departments?"
      ></textarea>
    </div>

    <div class="field">
      <label for="system">System</label>
      <select id="system" v-model="systemName" :disabled="!systems.length">
        <option v-for="s in systems" :key="s.name" :value="s.name">{{ s.label }}</option>
      </select>
      <div v-if="selectedSystem" class="status-line">{{ selectedSystem.description }}</div>
    </div>

    <div class="field">
      <label>Dataset</label>
      <div class="radio-row">
        <label><input type="radio" value="sample" v-model="datasetKind" /> Bundled sample dataset</label>
        <label><input type="radio" value="csv_text" v-model="datasetKind" /> Upload CSV</label>
      </div>
      <input v-if="datasetKind === 'csv_text'" type="file" accept=".csv,text/csv" @change="onFileChange" />
      <div v-if="datasetKind === 'csv_text' && fileName" class="status-line">
        Loaded: {{ fileName }} ({{ Math.max(0, csvText.split('\n').length - 1) }} lines)
      </div>
    </div>

    <button :disabled="status === 'running' || !task.trim()" @click="runAnalysis">
      {{ status === 'running' ? 'Running…' : 'Start Analysis' }}
    </button>

    <div class="status-line">
      Agent status: <b>{{ status }}</b>
      · Backend: <b>{{ health ? health.status : 'checking…' }}</b>
      · LLM provider: <b>{{ health ? health.llm_provider : '…' }}</b>
    </div>
  </div>

  <div v-if="errorMessage" class="error-banner">{{ errorMessage }}</div>

  <div v-if="result">
    <div class="panel task-card">
      <h2>Task</h2>
      <p class="task-text">{{ result.task }}</p>
      <p v-if="result.system_label" class="system-line">System: {{ result.system_label }}</p>
      <p v-if="savedRun" class="saved-run-line">Saved run {{ savedRun.run_id }} — not a new run.</p>
      <p v-if="runSummary" class="run-summary">{{ runSummary }}</p>
    </div>

    <StepTimeline :steps="trajectory" />

    <div v-if="answer" class="panel answer-card">
      <div class="answer-head">
        <h2>Answer</h2>
        <span v-if="verifiedLabel" :class="['badge', verifiedLabel.cls]">{{ verifiedLabel.text }}</span>
        <span v-if="answer.n_rejected" class="badge warn">{{ answer.n_rejected }} held or rejected before this</span>
        <span v-if="reliabilityMeta(answer.reliability)" :class="['badge', 'reliability-badge', reliabilityMeta(answer.reliability).cls]">
          {{ reliabilityMeta(answer.reliability).text }}
        </span>
      </div>
      <p class="answer-text">{{ answer.text || '(no final answer produced)' }}</p>
      <p v-if="sourceText(answer.provenance)" class="note source-line">{{ sourceText(answer.provenance) }}</p>
      <p v-if="declarationText(answer.declaration)" :class="['note', 'declaration-line', `declaration-${answer.declaration.status}`]">
        {{ declarationText(answer.declaration) }}
      </p>
      <p v-if="reliabilityText(answer.reliability)" class="note reliability-line">{{ reliabilityText(answer.reliability) }}</p>
      <p v-if="candidateReviewText(answer.candidate_review)" class="note reviewer-line">{{ candidateReviewText(answer.candidate_review) }}</p>
      <p v-if="result.unresolved_questions?.length" class="note">
        Open questions noted during the run: {{ result.unresolved_questions.join('; ') }}
      </p>
    </div>

    <AnalysisStatePanel :state="result.analysis_state" />
  </div>

  <RunHistory :runs="runs" :active-run-id="savedRun?.run_id ?? result?.run_id ?? ''" @open="openRun" @refresh="loadRuns" />
</template>
