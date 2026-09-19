<script setup>
import { computed, ref } from 'vue'
import { toolLabel, truncate } from '../format'

// The agent's working memory at the end of the run. Distinct from the step
// timeline: the timeline records what the agent DID; this is what its
// decisions were made FROM. The LLM keeps no state between calls -- before
// every decision the backend renders this object into the prompt.
const props = defineProps({
  state: { type: Object, default: null },
  defaultOpen: { type: Boolean, default: false },
})

const open = ref(props.defaultOpen)

const findings = computed(() => props.state?.data_quality_findings ?? [])
const completed = computed(() => props.state?.completed_actions ?? [])
const failed = computed(() => props.state?.failed_actions ?? [])
const revisions = computed(() => props.state?.revision_history ?? [])
const verification = computed(() => props.state?.verification_status ?? null)
const unresolved = computed(() => props.state?.unresolved_questions ?? [])
const dataset = computed(() => props.state?.dataset ?? {})

function actionOutcome(a) {
  if (a.status === 'error') return 'tool error'
  return a.verification ? `verification ${a.verification}` : 'not verified'
}
</script>

<template>
  <section class="panel state-panel">
    <button
      type="button"
      class="state-header"
      :aria-expanded="open ? 'true' : 'false'"
      aria-controls="analysis-state-body"
      @click="open = !open"
    >
      <span class="chevron" aria-hidden="true">{{ open ? '▼' : '▶' }}</span>
      <h2>Analysis State</h2>
      <span class="state-hint">the agent's working memory</span>
    </button>

    <div v-if="open" id="analysis-state-body" class="state-body">
      <p v-if="!state" class="empty">No analysis state is available for this run.</p>

      <template v-else>
        <p class="note">
          This is what each decision was made from: the backend renders it into the model's prompt before every
          step, because the model itself remembers nothing between calls. It is separate from the step trajectory above.
        </p>

        <section>
          <h4>Original task</h4>
          <p>{{ state.original_task }}</p>
        </section>
        <section>
          <h4>Current objective</h4>
          <p>{{ state.current_objective || '—' }}</p>
        </section>
        <section v-if="state.expected_output">
          <h4>Expected output</h4>
          <p>{{ state.expected_output }}</p>
        </section>
        <section>
          <h4>Current subtask</h4>
          <p>{{ state.current_subtask || '—' }}</p>
        </section>

        <section>
          <h4>Data quality findings ({{ findings.length }})</h4>
          <ul v-if="findings.length" class="findings">
            <li v-for="(f, i) in findings" :key="i">
              <span class="tag">{{ f.kind }}</span>
              <span v-if="f.column" class="col">{{ f.column }}</span>
              {{ f.description }}
              <span class="source">(step {{ f.step }}, {{ f.source }})</span>
            </li>
          </ul>
          <p v-else class="note">None established.</p>
        </section>

        <section>
          <h4>Completed actions ({{ completed.length }})</h4>
          <ol v-if="completed.length" class="actions">
            <li v-for="a in completed" :key="a.step">
              <b>Step {{ a.step }} · {{ toolLabel(a.tool) }}</b> — {{ actionOutcome(a) }}
              <div v-if="a.subtask" class="sub">Purpose: {{ a.subtask }}</div>
              <div class="sub result">{{ truncate((a.result_view || '').split('\n')[0], 200) }}</div>
              <div v-if="a.interpretation" class="sub">Interpretation: {{ a.interpretation }}</div>
            </li>
          </ol>
          <p v-else class="note">None.</p>
        </section>

        <section>
          <h4>Failed actions ({{ failed.length }})</h4>
          <ul v-if="failed.length" class="actions">
            <li v-for="a in failed" :key="a.step">
              <b>Step {{ a.step }} · {{ toolLabel(a.tool) }}</b> — {{ actionOutcome(a) }}
              <div v-if="a.verification_reason" class="sub">{{ a.verification_reason }}</div>
              <div v-else-if="a.status === 'error'" class="sub">{{ truncate(a.result_view, 200) }}</div>
            </li>
          </ul>
          <p v-else class="note">None.</p>
        </section>

        <section v-if="verification">
          <h4>Verification status</h4>
          <p>
            Last step check: <b>{{ verification.last_step_check }}</b> · step checks: {{ verification.n_step_checks }} ·
            rejected final answers: {{ verification.rejected_final_answers }}
          </p>
          <ul v-if="verification.open_failures?.length" class="actions">
            <li v-for="f in verification.open_failures" :key="f.step">
              Open failure at step {{ f.step }} ({{ f.method }}): {{ f.reason }}
            </li>
          </ul>
          <p v-else class="note">No open verification failures.</p>
        </section>

        <section>
          <h4>Revision history ({{ revisions.length }})</h4>
          <ul v-if="revisions.length" class="actions">
            <li v-for="(r, i) in revisions" :key="i">
              <b>Step {{ r.step }} · {{ r.action }}</b> (retry: {{ r.should_retry ? 'yes' : 'no' }}) — {{ r.trigger_reason }}
            </li>
          </ul>
          <p v-else class="note">No revisions.</p>
        </section>

        <section v-if="unresolved.length">
          <h4>Unresolved questions</h4>
          <ul>
            <li v-for="(q, i) in unresolved" :key="i">{{ q }}</li>
          </ul>
        </section>

        <section v-if="Object.keys(dataset).length">
          <h4>Dataset</h4>
          <p>
            {{ dataset.n_rows }} rows × {{ dataset.n_columns }} columns
            <span v-if="dataset.columns"> — {{ Object.keys(dataset.columns).join(', ') }}</span>
          </p>
        </section>
      </template>
    </div>
  </section>
</template>
