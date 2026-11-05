<script setup>
import { ref } from 'vue'
import { declarationBadge, outcomeMeta, sourceBadge, toolLabel, truncate } from '../format'

// Saved runs (GET /api/runs): one row per run, built only from the summary the
// backend stored with it (evaluation/run_store.py). A row says which tools ran,
// which checks failed, what started each revision and what the agent did next.
const props = defineProps({
  runs: { type: Array, default: () => [] },
  activeRunId: { type: String, default: '' },
  defaultOpen: { type: Boolean, default: false },
})
defineEmits(['open', 'refresh'])

const open = ref(props.defaultOpen)

const TRIGGERS = {
  execution_error: 'tool error',
  result_check: 'result check',
  answer_check: 'answer check',
}
const RESPONSES = {
  same_call_repeated: 'repeated the same call',
  same_tool_new_arguments: 'same tool, new arguments',
  different_tool: 'different tool',
  continued_analysis: 'continued the analysis',
  gave_answer: 'gave an answer',
  run_ended: 'run ended',
}

function when(run) {
  return (run.saved_at || '').replace('T', ' ').slice(0, 19)
}

function failureText(failure) {
  return `step ${failure.step}: ${failure.failed_checks.join(', ')} (${TRIGGERS[failure.trigger] || failure.trigger})`
}

function revisionText(revision) {
  const next = revision.next_tool ? ` → ${toolLabel(revision.next_tool)}` : ''
  return `step ${revision.step}: ${TRIGGERS[revision.trigger] || 'unknown trigger'} → ${RESPONSES[revision.response] || revision.response}${next}`
}

function verifiedBadge(run) {
  const meta = outcomeMeta(run.final_answer?.outcome, run.final_answer?.verified)
  return { text: meta.short, cls: meta.cls === 'neutral' ? '' : meta.cls }
}

function correctBadge(run) {
  if (!run.scored) return null
  if (run.final_answer_correct === true) return { text: 'correct', cls: 'ok' }
  if (run.final_answer_correct === false) return { text: 'incorrect', cls: 'fail' }
  return { text: 'not auto-scored', cls: '' }
}
</script>

<template>
  <section class="panel history-panel">
    <button
      type="button"
      class="history-header"
      :aria-expanded="open ? 'true' : 'false'"
      aria-controls="run-history-body"
      @click="open = !open"
    >
      <span class="chevron" aria-hidden="true">{{ open ? '▼' : '▶' }}</span>
      <h2>Run History</h2>
      <span class="state-hint">{{ runs.length }} saved run{{ runs.length === 1 ? '' : 's' }}</span>
    </button>

    <div v-if="open" id="run-history-body" class="state-body run-history">
      <p class="note">
        Every run is saved (web runs and experiment runs). A revision is verification-driven only when its trigger is a
        result check or an answer check; a tool error is a retry after a crash.
        <button type="button" class="link-button" @click="$emit('refresh')">Refresh</button>
      </p>
      <p v-if="!runs.length" class="empty">No runs have been saved yet.</p>

      <table v-else class="run-table">
        <thead>
          <tr>
            <th>Run</th>
            <th>Tools</th>
            <th>Failed checks</th>
            <th>Revisions</th>
            <th>Answer</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="run in runs" :key="run.run_id" :class="{ active: run.run_id === activeRunId }">
            <td>
              <button type="button" class="link-button" @click="$emit('open', run.run_id)">
                {{ run.task_id || 'ad hoc' }} · {{ run.system_label }}
              </button>
              <div class="run-meta">{{ when(run) }} · {{ run.source }}</div>
              <div class="run-meta" :title="run.task">{{ truncate(run.task, 90) }}</div>
            </td>
            <td>
              <span v-if="!run.steps.length" class="run-meta">none</span>
              <ol v-else class="run-steps">
                <li v-for="step in run.steps" :key="step.step">
                  {{ toolLabel(step.tool) }}
                  <span v-if="step.status !== 'success'" class="badge fail">error</span>
                  <span v-else-if="step.verification === 'failed'" class="badge fail">check failed</span>
                  <span v-else-if="step.verification === 'unstable'" class="badge warn">unstable</span>
                  <span v-else-if="step.verification === 'unable_to_check'" class="badge">not checked</span>
                </li>
              </ol>
            </td>
            <td>
              <span v-if="!run.verification_failures.length" class="run-meta">none</span>
              <div v-for="(failure, i) in run.verification_failures" :key="i" :title="failure.reason">
                {{ failureText(failure) }}
              </div>
            </td>
            <td>
              <span v-if="!run.revisions.length" class="run-meta">none</span>
              <div v-for="(revision, i) in run.revisions" :key="i" :title="revision.reason">
                {{ revisionText(revision) }}
              </div>
              <span v-if="run.verification_driven_revision" class="badge revision">verification-driven</span>
            </td>
            <td>
              <span :class="['badge', verifiedBadge(run).cls]">{{ verifiedBadge(run).text }}</span>
              <span v-if="correctBadge(run)" :class="['badge', correctBadge(run).cls]">{{ correctBadge(run).text }}</span>
              <span v-if="run.recovered" class="badge ok">recovered</span>
              <div v-if="sourceBadge(run.final_answer?.source)" class="run-meta run-source">
                {{ sourceBadge(run.final_answer?.source) }}
              </div>
              <div v-if="declarationBadge(run.final_answer?.declaration)" class="run-meta run-declaration">
                {{ declarationBadge(run.final_answer?.declaration) }}
              </div>
              <div v-if="run.counts.answers_rejected" class="run-meta">
                {{ run.counts.answers_rejected }} answer(s) rejected first
              </div>
              <div v-if="run.final_answer?.origin === 'max_steps'" class="run-meta">step limit reached</div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
