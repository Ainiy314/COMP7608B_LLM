import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import StepTimeline from './StepTimeline.vue'
import recovery from '../__fixtures__/trajectory_recovery.json'
import plot from '../__fixtures__/trajectory_plot.json'
import rejected from '../__fixtures__/trajectory_rejected_answer.json'

const headers = (wrapper) => wrapper.findAll('button.step-header')

describe('StepTimeline', () => {
  it('renders one card per backend step, in order, with the right titles', () => {
    const wrapper = mount(StepTimeline, { props: { steps: recovery.trajectory } })
    const titles = wrapper.findAll('.step-title').map((t) => t.text())
    expect(titles).toEqual([
      'Task Understanding',
      'Data Inspection',
      'Statistical Analysis',
      'Python Analysis',
      'Python Analysis',
      'Final Answer',
    ])
    expect(wrapper.findAll('.step-index').map((t) => t.text())).toEqual(['Task', 'Step 1', 'Step 2', 'Step 3', 'Step 4', 'Step 5'])
  })

  it('shows only the steps the agent actually took (no fixed four-tool pipeline)', () => {
    const wrapper = mount(StepTimeline, { props: { steps: plot.trajectory } })
    const titles = wrapper.findAll('.step-title').map((t) => t.text())
    expect(titles).toEqual(['Task Understanding', 'Data Inspection', 'Visualization', 'Final Answer'])
    expect(titles).not.toContain('Statistical Analysis')
    expect(titles).not.toContain('Python Analysis')
  })

  it('shows each step status, including failures and verification failures', () => {
    const wrapper = mount(StepTimeline, { props: { steps: recovery.trajectory } })
    const badges = wrapper.findAll('.step-header .badge:not(.revision)').map((b) => b.text())
    expect(badges).toEqual([
      '✓ Completed',
      '✓ Completed',
      '✗ Tool error',
      '⚠ Verification failed',
      '✓ Completed',
      '✓ Completed',
    ])
  })

  it('starts fully collapsed', () => {
    const wrapper = mount(StepTimeline, { props: { steps: recovery.trajectory } })
    expect(wrapper.findAll('.step-body')).toHaveLength(0)
    expect(headers(wrapper).every((h) => h.attributes('aria-expanded') === 'false')).toBe(true)
  })

  it('expands a step on click and collapses it on a second click', async () => {
    const wrapper = mount(StepTimeline, { props: { steps: recovery.trajectory } })
    const python = headers(wrapper)[4]

    await python.trigger('click')
    expect(wrapper.findAll('.step-body')).toHaveLength(1)
    expect(python.attributes('aria-expanded')).toBe('true')
    expect(wrapper.get('.step-body').text()).toContain('Selected tool')
    expect(wrapper.get('.step-body').text()).toContain('drop_duplicates')

    await python.trigger('click')
    expect(wrapper.findAll('.step-body')).toHaveLength(0)
    expect(python.attributes('aria-expanded')).toBe('false')
  })

  it('expands steps independently of each other', async () => {
    const wrapper = mount(StepTimeline, { props: { steps: recovery.trajectory } })
    await headers(wrapper)[1].trigger('click')
    await headers(wrapper)[2].trigger('click')
    expect(wrapper.findAll('.step-body')).toHaveLength(2)

    await headers(wrapper)[1].trigger('click')
    expect(wrapper.findAll('.step-body')).toHaveLength(1)
    expect(wrapper.get('.step-body').text()).toContain('could not convert string to float') // step 2 (the failed tool) stays open
  })

  it('expands and collapses everything at once', async () => {
    const wrapper = mount(StepTimeline, { props: { steps: rejected.trajectory } })
    const toggleAll = wrapper.get('button.link-button')
    expect(toggleAll.text()).toBe('Expand all')

    await toggleAll.trigger('click')
    expect(wrapper.findAll('.step-body')).toHaveLength(rejected.trajectory.length)
    expect(toggleAll.text()).toBe('Collapse all')

    await toggleAll.trigger('click')
    expect(wrapper.findAll('.step-body')).toHaveLength(0)
  })

  it('handles an empty trajectory', () => {
    const wrapper = mount(StepTimeline, { props: { steps: [] } })
    expect(wrapper.text()).toContain('No steps were recorded')
    expect(wrapper.findAll('.step-card')).toHaveLength(0)
    expect(wrapper.find('button.link-button').exists()).toBe(false)
  })

  it('handles a missing steps prop', () => {
    expect(mount(StepTimeline).text()).toContain('No steps were recorded')
  })

  it('renders a rejected final answer as its own step between the agent actions', () => {
    const wrapper = mount(StepTimeline, { props: { steps: rejected.trajectory } })
    const rows = wrapper.findAll('.step-card').map((c) => [c.find('.step-title').text(), c.find('.badge:not(.revision)').text()])
    expect(rows).toEqual([
      ['Task Understanding', '✓ Completed'],
      ['Data Inspection', '✓ Completed'],
      ['Final Answer', '✗ Answer rejected'],
      ['Python Analysis', '✓ Completed'],
      ['Final Answer', '✓ Completed'],
    ])
  })
})
