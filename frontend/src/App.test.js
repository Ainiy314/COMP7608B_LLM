import { beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import recovery from './__fixtures__/trajectory_recovery.json'
import rejected from './__fixtures__/trajectory_rejected_answer.json'

// The network boundary is replaced; every response is a real backend
// AnalyzeResponse (tests/support/frontend_fixture.py), never data written for the UI.
vi.mock('./api', () => ({
  analyze: vi.fn(),
  getHealth: vi.fn(),
  getRun: vi.fn(),
  getRuns: vi.fn(),
  getSystems: vi.fn(),
  artifactUrl: (path) => `http://backend${path}`,
}))

import { analyze, getHealth, getRuns, getSystems } from './api'
import App from './App.vue'

// The four baselines, as GET /api/systems returns them (labels/descriptions from configs/experiment.json).
const SYSTEMS = {
  default: 'full_system',
  systems: [
    { name: 'no_tools', label: 'B1 · LLM without tools', description: 'No tools.', kind: 'no_tools' },
    { name: 'fixed_no_verification', label: 'B2 · Fixed tool-use agent', description: 'Fixed order.', kind: 'agent' },
    { name: 'dynamic_no_verification', label: 'B3 · Dynamic, no verification', description: 'No checks.', kind: 'agent' },
    { name: 'full_system', label: 'B4 · Proposed adaptive agent', description: 'Everything on.', kind: 'agent' },
  ],
}

async function run(wrapper, task = 'Is the difference significant?') {
  await wrapper.get('textarea').setValue(task)
  await wrapper.get('button:not(.step-header)').trigger('click')
  await flushPromises()
}

beforeEach(() => {
  vi.resetAllMocks()
  getHealth.mockResolvedValue({ status: 'ok', llm_provider: 'deepseek' })
  getSystems.mockResolvedValue(SYSTEMS)
  getRuns.mockResolvedValue([])
})

describe('App', () => {
  it('renders nothing of a run before one is started', async () => {
    const wrapper = mount(App)
    await flushPromises()
    expect(wrapper.find('.timeline').exists()).toBe(false)
    expect(wrapper.text()).toContain('Backend: ok')
    expect(wrapper.get('button:not(.step-header)').attributes('disabled')).toBeDefined() // no task yet
  })

  it('sends the task, dataset and the default system to the backend', async () => {
    analyze.mockResolvedValue(recovery)
    const wrapper = mount(App)
    await run(wrapper, 'my task')
    expect(analyze).toHaveBeenCalledWith({ task: 'my task', dataset: { kind: 'sample' }, system: 'full_system' })
  })

  it('offers the four baselines and runs the one the user picks', async () => {
    analyze.mockResolvedValue(recovery)
    const wrapper = mount(App)
    await flushPromises()

    const options = wrapper.findAll('#system option').map((o) => o.text())
    expect(options).toEqual(SYSTEMS.systems.map((s) => s.label))
    expect(wrapper.get('#system').element.value).toBe('full_system')
    expect(wrapper.text()).toContain('Everything on.')

    await wrapper.get('#system').setValue('no_tools')
    await run(wrapper, 'my task')
    expect(analyze).toHaveBeenCalledWith({ task: 'my task', dataset: { kind: 'sample' }, system: 'no_tools' })
  })

  it('shows which system produced the run', async () => {
    analyze.mockResolvedValue({ ...recovery, system: 'full_system', system_label: 'B4 · Proposed adaptive agent' })
    const wrapper = mount(App)
    await run(wrapper)
    expect(wrapper.get('.task-card').text()).toContain('System: B4 · Proposed adaptive agent')
  })

  it('shows Task, then the agent trajectory, the answer, and a collapsed Analysis State', async () => {
    analyze.mockResolvedValue(recovery)
    const wrapper = mount(App)
    await run(wrapper)

    expect(wrapper.get('.task-card').text()).toContain(recovery.task)
    expect(wrapper.text()).toContain('Agent Trajectory')
    expect(wrapper.findAll('.timeline-list .step-card')).toHaveLength(recovery.trajectory.length)
    expect(wrapper.get('.answer-card').text()).toContain(recovery.answer.text)
    expect(wrapper.get('.answer-card').text()).toContain('✓ Checks passed')
    expect(wrapper.get('.answer-card .source-line').text()).toContain('verified against the step output')
    expect(wrapper.get('.answer-card .source-line').text()).toContain('declared by the model')
    expect(wrapper.get('.state-panel').text()).toContain('Analysis State')
    expect(wrapper.find('.state-body').exists()).toBe(false)

    // page order: task, trajectory, answer, analysis state
    const html = wrapper.html()
    const positions = ['task-card', 'aria-label="Agent trajectory"', 'answer-card', 'state-panel'].map((marker) => html.indexOf(marker))
    expect(positions.every((p) => p >= 0)).toBe(true)
    expect(positions).toEqual([...positions].sort((a, b) => a - b))
  })

  it('summarises the run from the backend counts and cost', async () => {
    analyze.mockResolvedValue(recovery)
    const wrapper = mount(App)
    await run(wrapper)
    const counts = recovery.analysis_state.counts
    expect(wrapper.get('.run-summary').text()).toContain(`${counts.tool_calls} tool calls`)
    expect(wrapper.get('.run-summary').text()).toContain(`${counts.revisions} revisions`)
  })

  it('expands a step and the analysis state from the page', async () => {
    analyze.mockResolvedValue(recovery)
    const wrapper = mount(App)
    await run(wrapper)

    await wrapper.findAll('button.step-header')[2].trigger('click')
    expect(wrapper.get('.step-body').text()).toContain('could not convert string to float')

    await wrapper.get('button.state-header').trigger('click')
    expect(wrapper.get('.state-body').text()).toContain('Data quality findings')
    await wrapper.get('button.state-header').trigger('click')
    expect(wrapper.find('.state-body').exists()).toBe(false)
  })

  it('shows a rejected answer step and how many answers were rejected before the accepted one', async () => {
    analyze.mockResolvedValue(rejected)
    const wrapper = mount(App)
    await run(wrapper)
    expect(wrapper.text()).toContain('✗ Answer rejected')
    expect(wrapper.get('.answer-card').text()).toContain('1 held or rejected before this')
    expect(wrapper.get('.answer-card').text()).toContain('Total sales are 2054.2.')
  })

  it('handles a response with an empty trajectory and no analysis state', async () => {
    analyze.mockResolvedValue({ ...recovery, trajectory: [], analysis_state: null, answer: { ...recovery.answer, text: null, verified: null, outcome: 'unchecked' } })
    const wrapper = mount(App)
    await run(wrapper)

    expect(wrapper.text()).toContain('No steps were recorded for this run.')
    expect(wrapper.get('.answer-card').text()).toContain('(no final answer produced)')
    expect(wrapper.get('.answer-card').text()).toContain('Not checked')
    await wrapper.get('button.state-header').trigger('click')
    expect(wrapper.text()).toContain('No analysis state is available')
  })

  it('shows the backend error and no trajectory when the request fails', async () => {
    analyze.mockRejectedValue(new Error('analysis failed: boom'))
    const wrapper = mount(App)
    await run(wrapper)

    expect(wrapper.get('.error-banner').text()).toContain('analysis failed: boom')
    expect(wrapper.find('.timeline').exists()).toBe(false)
    expect(wrapper.text()).toContain('Agent status: error')
  })

  it('reports an unreachable backend', async () => {
    getHealth.mockRejectedValue(new Error('down'))
    const wrapper = mount(App)
    await flushPromises()
    expect(wrapper.text()).toContain('Backend: unreachable')
  })

  it('clears the previous run when a new one starts', async () => {
    analyze.mockResolvedValueOnce(recovery)
    const wrapper = mount(App)
    await run(wrapper)
    expect(wrapper.find('.timeline').exists()).toBe(true)

    let finish
    analyze.mockReturnValueOnce(new Promise((resolve) => (finish = resolve)))
    await wrapper.get('button:not(.step-header)').trigger('click')
    expect(wrapper.find('.timeline').exists()).toBe(false)
    expect(wrapper.text()).toContain('Running…')

    finish(rejected)
    await flushPromises()
    expect(wrapper.findAll('.timeline-list .step-card')).toHaveLength(rejected.trajectory.length)
  })
})
