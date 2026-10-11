import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import RunHistory from './RunHistory.vue'

// One run summary in the shape evaluation/run_store.py::summarize_run writes.
const RUN = {
  run_id: '20261006-073214-T17-full_system-0f3dfe',
  saved_at: '2026-10-06T07:32:14.000000+00:00',
  source: 'ui',
  system: 'full_system',
  system_label: 'B4 · Proposed adaptive agent',
  task_id: 'T17',
  task: 'Is the difference significant?',
  steps: [
    { step: 1, tool: 'data_inspection', status: 'success', verification: 'passed', failed_checks: [] },
    { step: 2, tool: 'python_analysis', status: 'success', verification: 'failed', failed_checks: ['duplicate_sensitivity'] },
    { step: 3, tool: 'python_analysis', status: 'success', verification: 'passed', failed_checks: [] },
  ],
  verification_failures: [
    { step: 2, trigger: 'result_check', failed_checks: ['duplicate_sensitivity'], reason: 'result changes' },
  ],
  revisions: [
    {
      step: 2,
      trigger: 'result_check',
      failed_checks: ['duplicate_sensitivity'],
      reason: 'result changes',
      response: 'same_tool_new_arguments',
      next_tool: 'python_analysis',
    },
  ],
  counts: { answers_rejected: 0 },
  verification_driven_revision: true,
  final_answer: { verified: true, origin: 'selector' },
  scored: true,
  final_answer_correct: true,
  recovered: false,
}

describe('RunHistory', () => {
  it('is collapsed until opened and says how many runs are saved', async () => {
    const wrapper = mount(RunHistory, { props: { runs: [RUN] } })
    expect(wrapper.text()).toContain('1 saved run')
    expect(wrapper.find('.run-table').exists()).toBe(false)
    await wrapper.get('.history-header').trigger('click')
    expect(wrapper.find('.run-table').exists()).toBe(true)
  })

  it('shows what failed, what triggered the revision and what the agent did next', () => {
    const text = mount(RunHistory, { props: { runs: [RUN], defaultOpen: true } }).text()
    expect(text).toContain('T17 · B4 · Proposed adaptive agent')
    expect(text).toContain('step 2: duplicate_sensitivity (result check)')
    expect(text).toContain('step 2: result check → same tool, new arguments → Python Analysis')
    expect(text).toContain('verification-driven')
    expect(text).toContain('correct')
  })

  it('emits the run id when a run is opened', async () => {
    const wrapper = mount(RunHistory, { props: { runs: [RUN], defaultOpen: true } })
    await wrapper.get('.run-table .link-button').trigger('click')
    expect(wrapper.emitted('open')[0]).toEqual([RUN.run_id])
  })

  it('says so when nothing has been saved', () => {
    const text = mount(RunHistory, { props: { runs: [], defaultOpen: true } }).text()
    expect(text).toContain('No runs have been saved yet.')
  })
})
