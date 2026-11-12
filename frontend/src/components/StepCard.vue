<script setup>
import { computed, ref } from 'vue'
import { artifactUrl } from '../api'
import { copyText } from '../clipboard'
import { argumentText, declarationText, fmtScore, outcomeMeta, sourceText, stepIcon, stepStatusMeta, stepSummary, toolLabel } from '../format'

const props = defineProps({
  step: { type: Object, required: true },
  expanded: { type: Boolean, default: false },
})
const emit = defineEmits(['toggle'])

const isUnderstanding = computed(() => props.step.step_type === 'task_understanding')
const isFinal = computed(() => props.step.step_type === 'final_answer')
const meta = computed(() => stepStatusMeta(props.step))
const summary = computed(() => stepSummary(props.step))
const icon = computed(() => stepIcon(props.step))
const bodyId = computed(() => `body-${props.step.step_id}`)
const label = computed(() => (isUnderstanding.value ? 'Task' : `Step ${props.step.step_index}`))

const selection = computed(() => props.step.selection)
const candidates = computed(() => selection.value?.candidates ?? [])
const argumentEntries = computed(() => Object.entries(props.step.arguments ?? {}))
const observation = computed(() => props.step.observation)
const stateUpdate = computed(() => props.step.state_update)
const newFindings = computed(() => stateUpdate.value?.new_findings ?? [])
const understanding = computed(() => props.step.understanding)
const answer = computed(() => props.step.answer)
// Round 4: answer checks are recorded but never reject, so their failures are not shown as a red rejection.
const recordedOnly = computed(() => props.step.verification?.scope === 'final' && props.step.verification?.blocking === false)
// For an answer held once (round 4): the facts or the reviewer's choice it was shown, from the backend's reason text.
const heldFacts = computed(() => {
  const a = answer.value
  if (!a || a.accepted || !['review', 'candidate_review'].includes(a.origin)) return ''
  const reason = (a.verification_reason || '').replace(/^held once(?: for review)?:\s*/, '')
  return reason ? `Shown to the agent: ${reason}` : ''
})

// Copies the step's whole record (what the backend returned for it), not only what is expanded on screen.
const copyState = ref('idle')
const copyLabel = computed(() => ({ idle: 'Copy', copied: 'Copied ✓', failed: 'Copy failed' })[copyState.value])
async function copyRecord() {
  copyState.value = (await copyText(JSON.stringify(props.step, null, 2))) ? 'copied' : 'failed'
  setTimeout(() => (copyState.value = 'idle'), 1500)
}
</script>

<template>
  <article :class="['step-card', `type-${step.step_type}`, `status-${meta.cls}`]">
    <div class="step-header-row">
      <button
        type="button"
        class="step-header"
        :aria-expanded="expanded ? 'true' : 'false'"
        :aria-controls="bodyId"
        @click="emit('toggle')"
      >
        <span class="chevron" aria-hidden="true">{{ expanded ? '▼' : '▶' }}</span>
        <span class="step-index">{{ label }}</span>
        <span class="step-icon" aria-hidden="true">{{ icon }}</span>
        <span class="step-title">{{ step.title }}</span>
        <span v-if="step.selection?.initiated_by === 'system'" class="badge neutral system-step">⚙ Run by the system</span>
        <span v-if="step.revision" class="badge revision">↻ Revision</span>
        <span :class="['badge', meta.cls]">{{ meta.symbol }} {{ meta.label }}</span>
      </button>
      <button
        type="button"
        :class="['copy-button', copyState]"
        :aria-label="`Copy the record of ${label}`"
        title="Copy this step's full record (JSON)"
        @click="copyRecord"
      >
        {{ copyLabel }}
      </button>
    </div>

    <p v-if="summary.goal" class="step-summary">{{ summary.goal }}</p>
    <p v-if="summary.result" class="step-summary result">{{ summary.result }}</p>

    <div v-if="expanded" :id="bodyId" class="step-body">
      <!-- Task understanding -->
      <template v-if="isUnderstanding && understanding">
        <section>
          <h4>Task</h4>
          <p>{{ understanding.task }}</p>
        </section>
        <section v-if="understanding.llm_used">
          <h4>Understood objective</h4>
          <p>{{ understanding.objective }}</p>
        </section>
        <section v-else>
          <h4>Mode</h4>
          <p>The task was used as given; the task-understanding step was not run.</p>
        </section>
        <section v-if="understanding.expected_output">
          <h4>Expected output</h4>
          <p>{{ understanding.expected_output }}</p>
        </section>
        <section v-if="understanding.candidate_operations?.length">
          <h4>Operations that may be needed (hints, not a plan)</h4>
          <ul>
            <li v-for="op in understanding.candidate_operations" :key="op">{{ op }}</li>
          </ul>
        </section>
        <section v-if="understanding.ambiguities?.length">
          <h4>Ambiguities noted</h4>
          <ul>
            <li v-for="a in understanding.ambiguities" :key="a">{{ a }}</li>
          </ul>
        </section>
        <section v-if="understanding.fallback">
          <h4>Fallback</h4>
          <p>The model's output could not be used ({{ understanding.fallback_reason }}); the raw task was used.</p>
        </section>
      </template>

      <!-- A tool action -->
      <template v-if="step.step_type === 'tool_action'">
        <section v-if="step.subtask">
          <h4>Objective</h4>
          <p>{{ step.subtask }}</p>
        </section>

        <section v-if="selection">
          <h4>Selected tool</h4>
          <p class="selected-tool">{{ icon }} {{ toolLabel(selection.selected_tool) }}</p>
          <h4>Decision</h4>
          <p>{{ selection.reason || '—' }}</p>
          <div class="metrics">
            <span class="metric">Relevance <b>{{ fmtScore(selection.relevance) }}</b></span>
            <span class="metric">Expected reliability <b>{{ fmtScore(selection.expected_reliability) }}</b></span>
            <span class="metric">Estimated cost <b>{{ fmtScore(selection.estimated_cost) }}</b></span>
            <span class="metric">Confidence <b>{{ fmtScore(selection.confidence) }}</b></span>
          </div>
        </section>

        <section v-if="candidates.length" class="candidates">
          <h4>Candidate tools</h4>
          <table>
            <thead>
              <tr>
                <th>Tool</th>
                <th>Relevance</th>
                <th>Reliability</th>
                <th>Cost</th>
                <th>Rationale</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="c in candidates" :key="c.tool" :class="{ chosen: c.tool === selection.selected_tool }">
                <td>{{ toolLabel(c.tool) }}<span v-if="c.tool === selection.selected_tool" class="chosen-mark"> ← selected</span></td>
                <td>{{ fmtScore(c.relevance) }}</td>
                <td>{{ fmtScore(c.expected_reliability) }} <span class="prior">(prior {{ fmtScore(c.prior_expected_reliability) }})</span></td>
                <td>{{ fmtScore(c.estimated_cost) }} <span class="prior">(prior {{ fmtScore(c.prior_estimated_cost) }})</span></td>
                <td>{{ c.rationale || '—' }}</td>
              </tr>
            </tbody>
          </table>
          <p class="note">Reliability and cost are the model's own estimates; the priors are fixed per-tool values it was shown. Neither picks the tool.</p>
        </section>
        <section v-else-if="selection">
          <p class="note">No candidate evaluation was recorded for this step.</p>
        </section>

        <section v-if="argumentEntries.length">
          <h4>Arguments</h4>
          <div v-for="[key, value] in argumentEntries" :key="key" class="argument">
            <span class="arg-name">{{ key }}</span>
            <pre>{{ argumentText(value) }}</pre>
          </div>
        </section>

        <section v-if="observation" class="observation">
          <h4>Observation</h4>
          <p class="obs-meta">
            {{ observation.status }}<span v-if="observation.latency_ms !== null && observation.latency_ms !== undefined">
              · {{ Math.round(observation.latency_ms) }} ms</span>
          </p>
          <pre v-if="observation.view">{{ observation.view }}</pre>
          <p v-if="observation.error" class="error-text">Error: {{ observation.error }}</p>
          <div v-if="observation.artifacts?.length" class="artifacts">
            <img v-for="url in observation.artifacts" :key="url" :src="artifactUrl(url)" :alt="`Plot produced by step ${step.step_index}`" />
          </div>
          <div v-if="observation.interpretation" class="interpretation">
            <b>Agent's reading of this result:</b> {{ observation.interpretation }}
          </div>
        </section>

        <section v-if="stateUpdate" class="state-update">
          <h4>State update</h4>
          <ul v-if="newFindings.length" class="findings">
            <li v-for="(f, i) in newFindings" :key="i">
              <span class="tag">{{ f.kind }}</span>
              <span v-if="f.column" class="col">{{ f.column }}</span>
              {{ f.description }}
              <span class="source">({{ f.source }})</span>
            </li>
          </ul>
          <p v-else class="note">No new data-quality findings.</p>
          <p v-if="stateUpdate.action_recorded" class="note">
            Recorded as a completed action: {{ toolLabel(stateUpdate.action_recorded.tool) }} → {{ stateUpdate.action_recorded.status }}<span
              v-if="stateUpdate.action_recorded.verification"
            >, verification {{ stateUpdate.action_recorded.verification }}</span>.
          </p>
          <p v-if="stateUpdate.intermediate_result_key" class="note">
            Result stored as intermediate result <code>{{ stateUpdate.intermediate_result_key }}</code>.
          </p>
        </section>
      </template>

      <!-- A final answer -->
      <template v-if="isFinal">
        <section v-if="answer">
          <h4>{{ answer.accepted ? 'Answer' : 'Proposed answer (not returned)' }}</h4>
          <p class="answer-text">{{ answer.text }}</p>
          <p v-if="sourceText(answer.provenance)" class="note source-line">{{ sourceText(answer.provenance) }}</p>
          <p v-if="declarationText(answer.declaration)" :class="['note', 'declaration-line', `declaration-${answer.declaration.status}`]">
            {{ declarationText(answer.declaration) }}
          </p>
          <p v-if="answer.note" class="note">{{ answer.note }}</p>
          <p v-if="heldFacts" class="note held-facts">{{ heldFacts }}</p>
        </section>
        <section v-if="selection?.reason">
          <h4>Why the agent answered now</h4>
          <p>{{ selection.reason }}</p>
        </section>
        <section v-if="newFindings.length" class="state-update">
          <h4>State update</h4>
          <ul class="findings">
            <li v-for="(f, i) in newFindings" :key="i">
              <span class="tag">{{ f.kind }}</span> {{ f.description }} <span class="source">({{ f.source }})</span>
            </li>
          </ul>
        </section>
      </template>

      <!-- Verification and revision (tool actions and final answers) -->
      <section
        v-if="step.verification"
        :class="['verification', recordedOnly ? 'neutral' : outcomeMeta(step.verification.outcome, step.verification.passed).section]"
      >
        <h4>Verification ({{ step.verification.scope === 'final' ? 'final answer' : 'this step' }}{{ recordedOnly ? ', recorded only' : '' }})</h4>
        <p v-if="recordedOnly" class="note recorded-only">In this system answer checks are recorded for evaluation and never reject the answer; the result below did not stop it.</p>
        <p>
          <b>{{ step.verification.status }}</b> · {{ step.verification.method }} — {{ step.verification.reason }}
          <span v-if="step.verification.confidence !== null && step.verification.confidence !== undefined">
            · confidence {{ fmtScore(step.verification.confidence) }}
          </span>
        </p>
      </section>
      <section v-else-if="!isUnderstanding && (step.observation || answer)" class="note-section">
        <h4>Verification</h4>
        <p class="note">{{ selection?.initiated_by === 'system' ? 'This step is itself a check run by the system; no guardrail runs on it.' : 'Not run for this step (verification disabled).' }}</p>
      </section>

      <section v-if="step.revision" class="revision">
        <h4>Revision</h4>
        <p>
          <b>{{ step.revision.action }}</b> (retry: {{ step.revision.should_retry ? 'yes' : 'no' }}) — {{ step.revision.trigger_reason }}
        </p>
      </section>

      <section>
        <h4>Status</h4>
        <p :class="['status-line', meta.cls]">{{ meta.symbol }} {{ meta.label }}</p>
      </section>

      <details v-if="step.events?.length" class="events">
        <summary>Internal events ({{ step.events.length }})</summary>
        <ol>
          <li v-for="(e, i) in step.events" :key="i"><span class="tag">{{ e.kind }}</span> {{ e.label }}</li>
        </ol>
      </details>
    </div>
  </article>
</template>
