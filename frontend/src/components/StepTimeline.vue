<script setup>
import { computed, ref } from 'vue'
import StepCard from './StepCard.vue'

// The agent's execution trajectory: one card per step, exactly as the
// backend recorded them (agent/trajectory.py). Cards start collapsed.
const props = defineProps({
  steps: { type: Array, default: () => [] },
})

const expandedIds = ref(new Set())

const hasSteps = computed(() => props.steps.length > 0)
const allExpanded = computed(() => hasSteps.value && props.steps.every((s) => expandedIds.value.has(s.step_id)))

function isExpanded(id) {
  return expandedIds.value.has(id)
}

function toggle(id) {
  const next = new Set(expandedIds.value)
  if (next.has(id)) next.delete(id)
  else next.add(id)
  expandedIds.value = next
}

function setAll(open) {
  expandedIds.value = open ? new Set(props.steps.map((s) => s.step_id)) : new Set()
}
</script>

<template>
  <section class="timeline" aria-label="Agent trajectory">
    <div class="timeline-head">
      <h2>Agent Trajectory</h2>
      <button v-if="hasSteps" type="button" class="link-button" @click="setAll(!allExpanded)">
        {{ allExpanded ? 'Collapse all' : 'Expand all' }}
      </button>
    </div>

    <p v-if="!hasSteps" class="empty">No steps were recorded for this run.</p>

    <ol v-else class="timeline-list">
      <li v-for="step in steps" :key="step.step_id">
        <StepCard :step="step" :expanded="isExpanded(step.step_id)" @toggle="toggle(step.step_id)" />
      </li>
    </ol>
  </section>
</template>
