import { afterEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import StepCard from './StepCard.vue'
import recovery from '../__fixtures__/trajectory_recovery.json'
import plot from '../__fixtures__/trajectory_plot.json'
import rejected from '../__fixtures__/trajectory_rejected_answer.json'

// All steps below come from real backend responses (see tests/support/frontend_fixture.py).
const byIndex = (payload, index) => payload.trajectory.find((s) => s.step_index === index)
const understanding = byIndex(recovery, 0)
const inspection = byIndex(recovery, 1)
const failedTool = byIndex(recovery, 2) // statistical_analysis: tool error
const verificationFailed = byIndex(recovery, 3) // python_analysis: result failed verification
const recovered = byIndex(recovery, 4)
const finalAnswer = byIndex(recovery, 5)

function open(step) {
  return mount(StepCard, { props: { step, expanded: true } })
}

describe('StepCard header (collapsed)', () => {
  it('shows step number, tool, status, and a one-line summary, but no details', () => {
    const wrapper = mount(StepCard, { props: { step: inspection, expanded: false } })
    expect(wrapper.text()).toContain('Step 1')
    expect(wrapper.text()).toContain('Data Inspection')
    expect(wrapper.text()).toContain('Completed')
    expect(wrapper.text()).toContain(inspection.subtask)
    expect(wrapper.find('.step-body').exists()).toBe(false)
    expect(wrapper.get('button.step-header').attributes('aria-expanded')).toBe('false')
  })

  it('emits toggle when the header is clicked', async () => {
    const wrapper = mount(StepCard, { props: { step: inspection } })
    await wrapper.get('button.step-header').trigger('click')
    expect(wrapper.emitted('toggle')).toHaveLength(1)
  })

  it('shows a revision badge on a step that triggered a revision', () => {
    expect(mount(StepCard, { props: { step: failedTool } }).text()).toContain('Revision')
    expect(mount(StepCard, { props: { step: inspection } }).text()).not.toContain('Revision')
  })
})

describe('StepCard copy button', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('copies the whole record of the step, expanded or not, without toggling the card', async () => {
    const writeText = vi.fn().mockResolvedValue()
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    const wrapper = mount(StepCard, { props: { step: inspection, expanded: false } })

    await wrapper.get('button.copy-button').trigger('click')
    await flushPromises()

    expect(writeText).toHaveBeenCalledTimes(1)
    expect(JSON.parse(writeText.mock.calls[0][0])).toEqual(inspection)
    expect(wrapper.emitted('toggle')).toBeUndefined()
    expect(wrapper.get('button.copy-button').text()).toBe('Copied ✓')
  })

  it('names the step it copies and says so when copying fails', async () => {
    vi.stubGlobal('navigator', { clipboard: { writeText: vi.fn().mockRejectedValue(new Error('denied')) } })
    const wrapper = mount(StepCard, { props: { step: finalAnswer } })
    const button = wrapper.get('button.copy-button')
    expect(button.text()).toBe('Copy')
    expect(button.attributes('aria-label')).toBe(`Copy the record of Step ${finalAnswer.step_index}`)

    await button.trigger('click')
    await flushPromises()
    expect(button.text()).toBe('Copy failed')
  })
})

describe('StepCard details (expanded)', () => {
  it('shows the decision: objective, selected tool, why, and the metrics', () => {
    const text = open(inspection).text()
    expect(text).toContain('Objective')
    expect(text).toContain(inspection.subtask)
    expect(text).toContain('Selected tool')
    expect(text).toContain('Data Inspection')
    expect(text).toContain(inspection.selection.reason)
    expect(text).toContain('Confidence')
    expect(text).toContain('0.85')
  })

  it("lists every candidate tool with the model's scores and the static priors", () => {
    const wrapper = open(byIndex(plot, 2)) // visualization chosen
    const rows = wrapper.findAll('.candidates tbody tr')
    expect(rows).toHaveLength(4)
    const chosen = wrapper.get('tr.chosen')
    expect(chosen.text()).toContain('Visualization')
    expect(chosen.text()).toContain('← selected')
    expect(chosen.text()).toContain('0.95')
    expect(wrapper.text()).toContain('prior')
    expect(rows.map((r) => r.text()).join(' ')).toContain('not needed at this point')
  })

  it('shows arguments, with code kept as readable text', () => {
    const wrapper = open(recovered)
    expect(wrapper.text()).toContain('Arguments')
    expect(wrapper.get('.argument .arg-name').text()).toBe('code')
    expect(wrapper.get('.argument pre').text()).toContain('drop_duplicates')
    expect(wrapper.get('.argument pre').text()).toContain('\n') // multi-line code is not collapsed to one line
  })

  it('shows the observation the model read, with status and latency', () => {
    const wrapper = open(inspection)
    expect(wrapper.text()).toContain('Observation')
    expect(wrapper.text()).toContain('exact duplicate rows: 12')
    expect(wrapper.text()).toContain('ms')
  })

  it('shows how the observation changed the analysis state', () => {
    const wrapper = open(inspection)
    expect(wrapper.text()).toContain('State update')
    const tags = wrapper.findAll('.findings .tag').map((t) => t.text())
    expect(tags).toEqual(expect.arrayContaining(['duplicates', 'non_numeric_text', 'outliers']))
    expect(wrapper.text()).toContain('step_1_data_inspection')
    expect(wrapper.text()).toContain('Recorded as a completed action')
  })

  it("shows the agent's own reading of a result", () => {
    const withReading = byIndex(plot, 2)
    expect(withReading.observation.interpretation).toBeTruthy()
    expect(open(byIndex(plot, 1)).text()).toContain("Agent's reading of this result")
  })

  it('shows a plot produced by a visualization step', () => {
    const wrapper = open(byIndex(plot, 2))
    const img = wrapper.get('.artifacts img')
    expect(img.attributes('src')).toMatch(/\/artifacts\/histogram_[0-9a-f]+\.png$/)
  })

  it('shows the completed status and lists the internal events', () => {
    const wrapper = open(inspection)
    expect(wrapper.get('.status-line').text()).toContain('Completed')
    const events = wrapper.get('details.events')
    expect(events.text()).toContain('tool_selection')
    expect(events.text()).toContain('selected data_inspection')
    expect(events.findAll('li')).toHaveLength(inspection.events.length)
  })
})

describe('StepCard error, verification failure and revision', () => {
  it('renders a failed tool step with its real error', () => {
    const wrapper = open(failedTool)
    expect(wrapper.classes()).toContain('status-fail')
    expect(wrapper.text()).toContain('Tool error')
    expect(wrapper.get('.error-text').text()).toContain('could not convert string to float')
    expect(wrapper.get('.observation pre').text()).toContain('ERROR:')
  })

  it('shows the failed verification and the revision it caused', () => {
    const wrapper = open(failedTool)
    expect(wrapper.get('section.verification').classes()).toContain('fail')
    expect(wrapper.get('section.verification').text()).toContain('FAIL')
    expect(wrapper.get('section.verification').text()).toContain('execution_status')
    expect(wrapper.get('section.revision').text()).toContain('retry_with_corrected_arguments')
    expect(wrapper.get('section.revision').text()).toContain('retry: yes')
  })

  it('renders the other check outcomes each in their own way', () => {
    const withOutcome = (status, outcome, label) =>
      open({ ...verificationFailed, status, verification: { ...verificationFailed.verification, outcome, status: label, passed: false } })

    const failed = withOutcome('verification_failed', 'failure', 'FAIL')
    expect(failed.text()).toContain('Verification failed')
    expect(failed.get('section.verification').classes()).toContain('fail')

    const notChecked = withOutcome('not_checked', 'unable_to_check', 'UNABLE_TO_CHECK')
    expect(notChecked.text()).toContain('Not checked')
    expect(notChecked.get('section.verification').classes()).toContain('neutral')

    // A run saved before outcomes existed only has the two-valued flag.
    const legacy = open({ ...verificationFailed, verification: { ...verificationFailed.verification, outcome: undefined, passed: false } })
    expect(legacy.get('section.verification').classes()).toContain('fail')
  })

  it('renders a step whose result is unstable differently from a tool error and from a failed check', () => {
    const wrapper = open(verificationFailed)
    expect(wrapper.classes()).toContain('status-warn')
    expect(wrapper.text()).toContain('Unstable result')
    expect(wrapper.get('section.verification').classes()).toContain('warn')
    expect(wrapper.get('section.verification').text()).toContain('UNSTABLE')
    expect(wrapper.find('.error-text').exists()).toBe(false) // the tool did not error
    expect(wrapper.get('section.verification').text()).toContain('duplicate_sensitivity')
    expect(wrapper.get('section.revision').text()).toContain('recompute_with_data_cleaning')
    expect(wrapper.findAll('.findings .tag').map((t) => t.text())).toContain('duplicates_affect_result')
  })

  it('shows a passing verification on the step that recovered', () => {
    const wrapper = open(recovered)
    expect(wrapper.get('section.verification').classes()).toContain('pass')
    expect(wrapper.find('section.revision').exists()).toBe(false)
  })
})

describe('StepCard final answer', () => {
  it('shows the answer and its verification', () => {
    const wrapper = open(finalAnswer)
    expect(wrapper.text()).toContain('Step 5')
    expect(wrapper.text()).toContain('Final Answer')
    expect(wrapper.text()).toContain(finalAnswer.answer.text)
    expect(wrapper.get('section.verification').text()).toContain('final answer')
    expect(wrapper.get('section.verification').text()).toContain('PASS')
    expect(wrapper.find('.candidates').exists()).toBe(false) // no tool was chosen
    expect(wrapper.find('.argument').exists()).toBe(false)
  })

  it('marks a rejected answer as not returned, with the revision that followed', () => {
    const wrapper = open(byIndex(rejected, 2))
    expect(wrapper.classes()).toContain('status-fail')
    expect(wrapper.text()).toContain('Answer rejected')
    expect(wrapper.text()).toContain('Proposed answer (not returned)')
    expect(wrapper.text()).toContain('Total sales are 9,999.')
    expect(wrapper.get('section.verification').classes()).toContain('fail')
    expect(wrapper.get('section.revision').text()).toMatch(/gather_supporting_evidence|recompute_unsupported_values/)
  })

  it('shows the accepted answer after a rejection as a normal answer', () => {
    const wrapper = open(byIndex(rejected, 4))
    expect(wrapper.text()).toContain('Answer')
    expect(wrapper.text()).not.toContain('not returned')
    expect(wrapper.text()).toContain('Total sales are 2054.2.')
  })

  it('warns when the answer came from the step budget running out', () => {
    const step = {
      ...finalAnswer,
      status: 'accepted_with_warning',
      answer: { ...finalAnswer.answer, origin: 'max_steps', verified: null, note: 'The step budget ran out; this is a best-effort answer and was not verified.' },
      verification: null,
    }
    const wrapper = open(step)
    expect(wrapper.text()).toContain('Accepted with warning')
    expect(wrapper.text()).toContain('best-effort answer')
  })
})

describe('StepCard task understanding', () => {
  it('is labelled Task, not a numbered step, and shows what was understood', () => {
    const wrapper = open(understanding)
    expect(wrapper.text()).toContain('Task Understanding')
    expect(wrapper.get('.step-index').text()).toBe('Task')
    expect(wrapper.text()).toContain('Understood objective')
    expect(wrapper.text()).toContain('Expected output')
    expect(wrapper.text()).not.toContain('hints, not a plan') // this run's understanding listed no operations: nothing is invented
  })

  it('lists the operations the model suggested, marked as hints', () => {
    const step = byIndex(plot, 0)
    expect(step.understanding.candidate_operations.length).toBeGreaterThan(0)
    const wrapper = open(step)
    expect(wrapper.text()).toContain('hints, not a plan')
    for (const op of step.understanding.candidate_operations) expect(wrapper.text()).toContain(op)
  })

  it('says so when task understanding was not run', () => {
    const step = { ...understanding, understanding: { ...understanding.understanding, llm_used: false } }
    expect(open(step).text()).toContain('used as given')
  })
})

describe('StepCard shows only what the backend provided', () => {
  it('reports a missing candidate evaluation instead of inventing one', () => {
    const step = { ...inspection, selection: { ...inspection.selection, candidates: [], confidence: null } }
    const wrapper = open(step)
    expect(wrapper.find('.candidates').exists()).toBe(false)
    expect(wrapper.text()).toContain('No candidate evaluation was recorded')
    expect(wrapper.text()).toMatch(/Confidence\s*—/)
  })

  it('omits sections whose data is absent', () => {
    const step = { ...inspection, subtask: '', arguments: {}, observation: null, state_update: null, verification: null, revision: null, events: [] }
    const wrapper = open(step)
    for (const heading of ['Objective', 'Arguments', 'Observation', 'State update', 'Revision']) {
      expect(wrapper.text()).not.toContain(heading)
    }
    expect(wrapper.find('details.events').exists()).toBe(false)
  })

  it('says verification did not run when the step has none', () => {
    const step = { ...recovered, verification: null }
    expect(open(step).text()).toContain('Not run for this step')
  })
})

// Round 4: a check the system ran at the pre-answer review, and an answer held once for that review.
describe('round 4 steps', () => {
  const systemCheck = {
    step_id: 'step-4', step_index: 4, step_type: 'tool_action', title: 'verification', status: 'completed',
    tool_name: 'verification',
    selection: { selected_tool: 'verification', reason: 'run by the system at the pre-answer review (not chosen by the agent)', initiated_by: 'system', candidates: [] },
    arguments: { mode: 'sensitivity', step: 2, treatment: 'exclude_outliers', column: 'cnt', initiated_by: 'review' },
    observation: { status: 'success', summary: 'exclude_outliers(cnt) removes 1 of 12 rows and changes the result of step 2', view: 'step 2 re-run ... CHANGED', artifacts: [] },
    events: [],
  }
  const heldAnswer = {
    step_id: 'step-3', step_index: 3, step_type: 'final_answer', title: 'Final Answer', status: 'rejected',
    answer: { text: 'FINAL_ANSWER: 16674.8', accepted: false, origin: 'review', note: 'Held once at the pre-answer review: the facts below were shown to the agent, which then decided.', provenance: {}, declaration: {} },
    events: [],
  }

  it('marks a step the system ran and names the verification tool', () => {
    const wrapper = mount(StepCard, { props: { step: systemCheck, expanded: true } })
    expect(wrapper.text()).toContain('Run by the system')
    expect(wrapper.text()).toContain('Verification')
  })

  it('shows a held answer as held, with its note', () => {
    const wrapper = mount(StepCard, { props: { step: heldAnswer, expanded: true } })
    expect(wrapper.text()).toContain('Held for review')
    expect(wrapper.text()).not.toContain('Answer rejected')
    expect(wrapper.text()).toContain('pre-answer review')
  })
})

describe('round 4 steps, details', () => {
  it('shows the facts a held answer was shown, and that a system step is itself a check', () => {
    const held = {
      step_id: 'step-2', step_index: 2, step_type: 'final_answer', title: 'Final Answer', status: 'rejected',
      answer: { text: 'FINAL_ANSWER: 55', accepted: false, origin: 'review', note: 'Held once at the pre-answer review.',
        verification_reason: "held once for review:   - verification step 3: the result of step 1 changes under exclude_outliers(cnt)", provenance: {}, declaration: {} },
      events: [],
    }
    const heldCard = mount(StepCard, { props: { step: held, expanded: true } })
    expect(heldCard.text()).toContain('Shown to the agent: - verification step 3: the result of step 1 changes under exclude_outliers(cnt)')
    const system = {
      step_id: 'step-3', step_index: 3, step_type: 'tool_action', title: 'Verification', status: 'completed', tool_name: 'verification',
      selection: { selected_tool: 'verification', reason: 'run by the system', initiated_by: 'system', candidates: [] },
      observation: { status: 'success', summary: 's', view: 'v', artifacts: [] }, events: [],
    }
    expect(mount(StepCard, { props: { step: system, expanded: true } }).text()).toContain('itself a check run by the system')
  })
})

describe('round 4 answer checks', () => {
  it('shows a recorded-only answer check as neutral, not as a red rejection', () => {
    const step = {
      step_id: 'step-5', step_index: 5, step_type: 'final_answer', title: 'Final Answer', status: 'accepted_with_warning',
      answer: { text: 'FINAL_ANSWER: 55', accepted: true, origin: 'selector', provenance: {}, declaration: {} },
      verification: { status: 'FAIL', outcome: 'failure', passed: false, method: 'answer_grounding', reason: 'r', scope: 'final', blocking: false },
      events: [],
    }
    const card = mount(StepCard, { props: { step, expanded: true } })
    const section = card.get('section.verification')
    expect(section.classes()).toContain('neutral')
    expect(section.classes()).not.toContain('fail')
    expect(card.text()).toContain('recorded only')
    const rejecting = mount(StepCard, { props: { step: { ...step, verification: { ...step.verification, blocking: true } }, expanded: true } })
    expect(rejecting.get('section.verification').classes()).toContain('fail')
  })
})
