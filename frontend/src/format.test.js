import { describe, expect, it } from 'vitest'
import recovery from './__fixtures__/trajectory_recovery.json'
import { argumentText, fmtScore, statusMeta, stepIcon, stepSummary, toolLabel, truncate } from './format'

const steps = recovery.trajectory

describe('format helpers', () => {
  it('labels the four semantic tools and falls back gracefully', () => {
    expect(toolLabel('data_inspection')).toBe('Data Inspection')
    expect(toolLabel('python_analysis')).toBe('Python Analysis')
    expect(toolLabel('statistical_analysis')).toBe('Statistical Analysis')
    expect(toolLabel('visualization')).toBe('Visualization')
    expect(toolLabel('some_new_tool')).toBe('Some New Tool')
    expect(toolLabel(null)).toBe('—')
  })

  it('picks an icon per tool and per step type', () => {
    expect(stepIcon({ step_type: 'tool_action', tool_name: 'data_inspection' })).toBe('🔍')
    expect(stepIcon({ step_type: 'tool_action', tool_name: 'python_analysis' })).toBe('🛠')
    expect(stepIcon({ step_type: 'tool_action', tool_name: 'statistical_analysis' })).toBe('📊')
    expect(stepIcon({ step_type: 'tool_action', tool_name: 'visualization' })).toBe('📈')
    expect(stepIcon({ step_type: 'final_answer' })).toBe('✓')
  })

  it('maps every backend status to a label and style, and does not hide unknown ones', () => {
    expect(statusMeta('completed')).toMatchObject({ label: 'Completed', cls: 'ok' })
    expect(statusMeta('failed')).toMatchObject({ label: 'Tool error', cls: 'fail' })
    expect(statusMeta('verification_failed')).toMatchObject({ cls: 'warn' })
    expect(statusMeta('rejected')).toMatchObject({ cls: 'fail' })
    expect(statusMeta('accepted_with_warning')).toMatchObject({ cls: 'warn' })
    expect(statusMeta('brand_new')).toMatchObject({ label: 'brand_new', cls: 'neutral' })
  })

  it('shows a missing score as a dash, never as zero', () => {
    expect(fmtScore(0.9)).toBe('0.90')
    expect(fmtScore(0)).toBe('0.00')
    expect(fmtScore(null)).toBe('—')
    expect(fmtScore(undefined)).toBe('—')
  })

  it('truncates long text with an ellipsis', () => {
    expect(truncate('short', 10)).toBe('short')
    expect(truncate('x'.repeat(50), 10)).toHaveLength(10)
    expect(truncate('x'.repeat(50), 10).endsWith('…')).toBe(true)
  })

  it('formats arguments: strings verbatim, other values as JSON', () => {
    expect(argumentText('a = 1\nb = 2')).toBe('a = 1\nb = 2')
    expect(argumentText(['x', 'y'])).toBe('[\n  "x",\n  "y"\n]')
  })
})

describe('stepSummary (collapsed one-liners come from real step fields)', () => {
  it('summarises a tool step with its goal and its result', () => {
    const inspection = steps.find((s) => s.tool_name === 'data_inspection')
    const s = stepSummary(inspection)
    expect(s.goal).toBe(inspection.subtask)
    expect(s.result).toBe(inspection.observation.summary.slice(0, 140))
  })

  it('shows the error for a failed step', () => {
    const failed = steps.find((s) => s.status === 'failed')
    expect(stepSummary(failed).result).toMatch(/^Error: could not convert string to float/)
  })

  it('shows the answer for a final step', () => {
    const final = steps.at(-1)
    expect(stepSummary(final).goal).toBe(final.answer.text)
  })

  it('says when the task was used as given', () => {
    const s = stepSummary({ step_type: 'task_understanding', understanding: { llm_used: false, objective: 'x', expected_output: '' } })
    expect(s.goal).toMatch(/used as given/)
  })

  it('has nothing to say for a step without goal or observation', () => {
    expect(stepSummary({ step_type: 'tool_action' })).toEqual({ goal: '', result: '' })
  })
})
