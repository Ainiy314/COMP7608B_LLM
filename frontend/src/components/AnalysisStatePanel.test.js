import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import AnalysisStatePanel from './AnalysisStatePanel.vue'
import recovery from '../__fixtures__/trajectory_recovery.json'
import plot from '../__fixtures__/trajectory_plot.json'

const state = recovery.analysis_state
const header = (wrapper) => wrapper.get('button.state-header')

describe('AnalysisStatePanel', () => {
  it('starts collapsed, showing only its title', () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state } })
    expect(wrapper.text()).toContain('Analysis State')
    expect(wrapper.find('.state-body').exists()).toBe(false)
    expect(header(wrapper).attributes('aria-expanded')).toBe('false')
  })

  it('expands and collapses when the header is clicked', async () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state } })
    await header(wrapper).trigger('click')
    expect(wrapper.find('.state-body').exists()).toBe(true)
    expect(header(wrapper).attributes('aria-expanded')).toBe('true')

    await header(wrapper).trigger('click')
    expect(wrapper.find('.state-body').exists()).toBe(false)
  })

  it('can start open', () => {
    expect(mount(AnalysisStatePanel, { props: { state, defaultOpen: true } }).find('.state-body').exists()).toBe(true)
  })

  it("explains that it is the agent's working memory, separate from the trajectory", async () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state } })
    await header(wrapper).trigger('click')
    expect(wrapper.text()).toContain("the agent's working memory")
    expect(wrapper.text()).toContain('remembers nothing between calls')
    expect(wrapper.text()).toContain('separate from the step trajectory')
  })

  it('shows objective, subtask and data-quality findings', () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state, defaultOpen: true } })
    expect(wrapper.text()).toContain('Original task')
    expect(wrapper.text()).toContain(state.original_task)
    expect(wrapper.text()).toContain('Current objective')
    expect(wrapper.text()).toContain('Current subtask')
    expect(wrapper.text()).toContain(state.current_subtask)
    expect(wrapper.text()).toContain(`Data quality findings (${state.data_quality_findings.length})`)
    const tags = wrapper.findAll('.findings .tag').map((t) => t.text())
    expect(tags).toEqual(expect.arrayContaining(['duplicates', 'non_numeric_text', 'duplicates_affect_result']))
  })

  it('lists completed and failed actions separately', () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state, defaultOpen: true } })
    expect(wrapper.text()).toContain('Completed actions (4)')
    expect(wrapper.text()).toContain('Failed actions (2)')

    const failedSection = wrapper.findAll('section').find((s) => s.text().startsWith('Failed actions'))
    expect(failedSection.text()).toContain('Statistical Analysis')
    expect(failedSection.text()).toContain('tool error')
    expect(failedSection.text()).toContain('Python Analysis')
    expect(failedSection.text()).toContain('verification FAIL')
    expect(failedSection.text()).toContain('exact duplicate rows are removed')
  })

  it('shows the verification status and the revision history', () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state, defaultOpen: true } })
    expect(wrapper.text()).toContain('Verification status')
    expect(wrapper.text()).toContain('Last step check: PASS')
    expect(wrapper.text()).toContain('No open verification failures')
    expect(wrapper.text()).toContain('Revision history (2)')
    expect(wrapper.text()).toContain('retry_with_corrected_arguments')
    expect(wrapper.text()).toContain('recompute_with_data_cleaning')
  })

  it('shows open failures when a step check is still failing', () => {
    const open = {
      ...state,
      verification_status: {
        ...state.verification_status,
        last_step_check: 'FAIL',
        open_failures: [{ step: 3, method: 'duplicate_sensitivity', reason: 'result changes without duplicates' }],
      },
    }
    const wrapper = mount(AnalysisStatePanel, { props: { state: open, defaultOpen: true } })
    expect(wrapper.text()).toContain('Open failure at step 3 (duplicate_sensitivity)')
  })

  it('shows the dataset', () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state, defaultOpen: true } })
    expect(wrapper.text()).toContain('235 rows × 8 columns')
    expect(wrapper.text()).toContain('order_id')
  })

  it('handles a run with no failures or revisions', () => {
    const clean = plot.analysis_state
    const wrapper = mount(AnalysisStatePanel, { props: { state: clean, defaultOpen: true } })
    expect(wrapper.text()).toContain('Failed actions (0)')
    expect(wrapper.text()).toContain('No revisions.')
  })

  it('handles empty lists without breaking', () => {
    const bare = {
      original_task: 't',
      current_objective: '',
      current_subtask: '',
      data_quality_findings: [],
      completed_actions: [],
      failed_actions: [],
      revision_history: [],
      verification_status: null,
      unresolved_questions: [],
      dataset: {},
    }
    const wrapper = mount(AnalysisStatePanel, { props: { state: bare, defaultOpen: true } })
    expect(wrapper.text()).toContain('None established.')
    expect(wrapper.text()).toContain('Completed actions (0)')
    expect(wrapper.text()).toContain('No revisions.')
  })

  it('handles a missing state', async () => {
    const wrapper = mount(AnalysisStatePanel, { props: { state: null } })
    await header(wrapper).trigger('click')
    expect(wrapper.text()).toContain('No analysis state is available')
  })
})
