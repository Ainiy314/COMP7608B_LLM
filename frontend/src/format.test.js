import { describe, expect, it } from 'vitest'
import recovery from './__fixtures__/trajectory_recovery.json'
import { argumentText, declarationBadge, declarationText, fmtScore, outcomeMeta, sourceBadge, sourceText, statusMeta, stepIcon, stepSummary, toolLabel, truncate } from './format'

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

describe('where an answer comes from', () => {
  const base = { declared_source_steps: [3], verified_source_steps: [3], inferred_source_steps: [] }

  it('keeps the declaration of the model, the verified source and a guess apart', () => {
    expect(sourceText({ ...base, status: 'verified' })).toBe(
      'Source: step 3 (verified against the step output; declared by the model: step 3)',
    )
    const undeclared = { declared_source_steps: null, verified_source_steps: [], inferred_source_steps: [2, 4], status: 'undetermined' }
    expect(sourceText(undeclared)).toBe(
      'Source undetermined (no source declared by the model; number matching suggests step 2, step 4 — a guess, not a verified source)',
    )
    expect(sourceText({ ...base, verified_source_steps: [], status: 'rejected' })).toBe('Source rejected (declared by the model: step 3)')
    expect(sourceText({ ...base, status: 'unstable' })).toContain('rests on an unstable result')
    expect(sourceText({ ...base, verified_source_steps: [], status: 'not_checked' })).toBe('Source not checked (declared by the model: step 3)')
  })

  it('does not call a verified source undetermined just because one check could not be done', () => {
    const text = sourceText({ ...base, status: 'verified_incomplete' })
    expect(text).toContain('Source: step 3 (verified against the step output')
    expect(text).toContain('part of the answer could not be checked')
    expect(text).not.toContain('undetermined')
  })

  it('has a short form for the run history', () => {
    expect(sourceBadge({ status: 'verified', declared: [3], verified: [3], inferred: [] })).toBe('source: step 3')
    expect(sourceBadge({ status: 'verified_incomplete', declared: [3], verified: [3], inferred: [] })).toBe('source: step 3 (not fully checked)')
    expect(sourceBadge({ status: 'undetermined', declared: null, verified: [], inferred: [2] })).toBe('source undetermined, none declared')
    expect(sourceBadge({ status: 'undetermined', declared: [2], verified: [], inferred: [] })).toBe('source undetermined')
    expect(sourceBadge({ status: 'not_recorded', declared: null, verified: [], inferred: [] })).toBe('')
    expect(sourceBadge(undefined)).toBe('')
  })

  it('shows nothing for a run saved before sources were recorded', () => {
    expect(sourceText(undefined)).toBe('')
    expect(sourceText({})).toBe('')
    expect(sourceText({ declared_source_steps: null, status: 'not_checked' })).toBe('')
  })

  it('never shows an unchecked or undetermined answer as a pass', () => {
    expect(outcomeMeta('unable_to_check').text).toBe('Not checked')
    expect(outcomeMeta('unstable').text).not.toContain('passed')
    expect(outcomeMeta(undefined, null).text).toBe('Not checked')
  })
})

describe('analysis declaration (a status of its own, apart from the check outcome)', () => {
  it('words each status without calling any of them a pass or a proof', () => {
    expect(declarationText({ status: 'consistent' })).toBe(
      'Analysis declaration: consistent with the recorded tool call (this does not show the answer is correct)',
    )
    expect(declarationText({ status: 'unverifiable', reasons: ['free code'] })).toBe(
      'Analysis declaration: recorded, could not be verified against the run record',
    )
    expect(declarationText({ status: 'missing' })).toBe('Analysis declaration: none given')
    expect(declarationText({ status: 'not_checked' })).toBe('Analysis declaration: recorded, not checked')
    for (const status of ['consistent', 'unverifiable', 'missing', 'not_checked']) {
      expect(declarationText({ status })).not.toMatch(/passed|verified answer|proved/i)
    }
  })

  it('gives the reasons of a contradiction', () => {
    expect(declarationText({ status: 'contradicted', reasons: ['method: declared pearsonr, but the source step ran ttest_ind'] })).toBe(
      'Analysis declaration: contradicts the run record: method: declared pearsonr, but the source step ran ttest_ind',
    )
  })

  it('shows nothing for a run saved before declarations existed', () => {
    expect(declarationText(undefined)).toBe('')
    expect(declarationText({})).toBe('')
    expect(declarationBadge(undefined)).toBe('')
    expect(declarationBadge({ status: 'not_recorded', declared: null })).toBe('')
  })

  it('has a short form for the run history', () => {
    expect(declarationBadge({ status: 'consistent' })).toBe('declaration: consistent')
    expect(declarationBadge({ status: 'unverifiable' })).toBe('declaration: not verifiable')
    expect(declarationBadge({ status: 'missing' })).toBe('declaration: none')
    expect(declarationBadge({ status: 'contradicted' })).toBe('declaration: contradicted')
  })
})

// ---- round 4: held answers, system-initiated steps, reliability flag, reviewer
import { candidateReviewText, reliabilityMeta, reliabilityText, stepStatusMeta, toolLabel as label4 } from './format'

describe('round 4 display helpers', () => {
  it('labels the verification tool', () => {
    expect(label4('verification')).toBe('Verification')
  })

  it('shows a held answer as held, not as rejected', () => {
    const held = { step_type: 'final_answer', status: 'rejected', answer: { accepted: false, origin: 'review' } }
    expect(stepStatusMeta(held).label).toBe('Held for review')
    const rejected = { step_type: 'final_answer', status: 'rejected', answer: { accepted: false, origin: 'selector' } }
    expect(stepStatusMeta(rejected).label).toBe('Answer rejected')
  })

  it('describes the reliability flag and its facts without claiming correctness', () => {
    const reliability = {
      flag: 'unverified_choice',
      for_review: true,
      facts: { unverified: [{ column: 'cnt', kind: 'outliers' }], sensitive: [], disagreements: [] },
    }
    expect(reliabilityMeta(reliability).cls).toBe('warn')
    expect(reliabilityText(reliability)).toBe('Worth a human check: cnt: outliers not examined')
    expect(reliabilityMeta(null)).toBeNull()
    expect(reliabilityText({ flag: 'no_findings', facts: { unverified: [], sensitive: [], disagreements: [] } })).toBe('')
  })

  it("reports the reviewer's choice and whether the agent followed it", () => {
    const review = { status: 'ok', choice: 'alternative', treatment: 'exclude_outliers(cnt)', reason: '99999 is impossible', final_analyst_choice: 'original' }
    expect(candidateReviewText(review)).toBe(
      'Independent reviewer chose the result after exclude_outliers(cnt): 99999 is impossible The agent kept the other result.',
    )
    expect(candidateReviewText({ status: 'error' })).toBe('')
  })
})
