// Display helpers for the step trajectory.
//
// Everything here only *formats* fields the backend sent (see
// agent/trajectory.py). Nothing invents a value: a step that has no candidate
// evaluation, no subtask or no verification simply shows none of them.

const TOOL_LABELS = {
  data_inspection: 'Data Inspection',
  python_analysis: 'Python Analysis',
  sql_analysis: 'SQL Analysis',
  statistical_analysis: 'Statistical Analysis',
  visualization: 'Visualization',
  verification: 'Verification',
}

const TOOL_ICONS = {
  data_inspection: '🔍',
  python_analysis: '🛠',
  sql_analysis: '🗄',
  statistical_analysis: '📊',
  visualization: '📈',
  verification: '🧪',
}

export function toolLabel(name) {
  if (!name) return '—'
  if (TOOL_LABELS[name]) return TOOL_LABELS[name]
  return name
    .split('_')
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : w))
    .join(' ')
}

export function stepIcon(step) {
  if (step.step_type === 'final_answer') return '✓'
  if (step.step_type === 'task_understanding') return '📝'
  return TOOL_ICONS[step.tool_name] || '🛠'
}

// status -> label, symbol and CSS class
const STATUS = {
  completed: { label: 'Completed', symbol: '✓', cls: 'ok' },
  failed: { label: 'Tool error', symbol: '✗', cls: 'fail' },
  verification_failed: { label: 'Verification failed', symbol: '⚠', cls: 'warn' },
  unstable: { label: 'Unstable result', symbol: '⚠', cls: 'warn' },
  not_checked: { label: 'Not checked', symbol: '•', cls: 'neutral' },
  rejected: { label: 'Answer rejected', symbol: '✗', cls: 'fail' },
  accepted_with_warning: { label: 'Accepted with warning', symbol: '⚠', cls: 'warn' },
}

export function statusMeta(status) {
  return STATUS[status] || { label: String(status), symbol: '•', cls: 'neutral' }
}

// A final answer held once (round 4) is not a rejection: the agent was shown facts and decided again.
const HELD = {
  review: { label: 'Held for review', symbol: '⏸', cls: 'warn' },
  candidate_review: { label: 'Held: reviewer chose the other result', symbol: '⏸', cls: 'warn' },
}

export function stepStatusMeta(step) {
  const origin = step?.answer?.origin
  if (step?.step_type === 'final_answer' && step.answer && !step.answer.accepted && HELD[origin]) return HELD[origin]
  return statusMeta(step?.status)
}

// The answer's reliability flag (agent/coverage.py). It says whether the data problems the answer's
// computation touched were examined -- not whether the answer is right.
const RELIABILITY = {
  verified: { text: 'Data issues examined', cls: 'ok' },
  no_findings: { text: 'No data issues found', cls: 'ok' },
  sensitive: { text: '⚑ Depends on a data-handling choice', cls: 'warn' },
  unverified_choice: { text: '⚑ Data issues not examined', cls: 'warn' },
  disagreement: { text: '⚑ Recomputation disagreed', cls: 'warn' },
  source_unknown: { text: '⚑ Source of the answer unknown', cls: 'warn' },
}

export function reliabilityMeta(reliability) {
  if (!reliability || !reliability.flag) return null
  return RELIABILITY[reliability.flag] || { text: reliability.flag, cls: 'neutral' }
}

export function reliabilityText(reliability) {
  const facts = reliability?.facts
  if (!facts) return ''
  const parts = []
  for (const u of facts.unverified || []) parts.push(`${u.column}: ${u.kind} not examined`)
  for (const s of facts.sensitive || []) parts.push(`step ${s.step} changes under ${s.treatment}`)
  for (const d of facts.disagreements || []) parts.push(`${d.second_tool} disagrees with step ${d.step}`)
  if (!parts.length) return ''
  return (reliability.for_review ? 'Worth a human check: ' : '') + parts.join('; ')
}

export function candidateReviewText(review) {
  if (!review || review.status !== 'ok') return ''
  const chosen = review.choice === 'alternative' ? `the result after ${review.treatment}` : 'the result on all rows'
  const final = review.final_analyst_choice
  const followed = final ? (final === review.choice ? ' The agent followed it.' : ' The agent kept the other result.') : ''
  return `Independent reviewer chose ${chosen}: ${review.reason}${followed}`
}

// The outcome of a check (agent/state.py OUTCOME_*) -> display text and CSS class.
// "Checks passed" is deliberate: passing the checks is not the same as being correct.
const OUTCOMES = {
  pass: { text: '✓ Checks passed', short: 'checks passed', cls: 'ok', section: 'pass' },
  pass_disclosed: { text: '✓ Checks passed (sensitivity disclosed)', short: 'passed, disclosed', cls: 'ok', section: 'pass' },
  unstable: { text: '⚠ Unstable result', short: 'unstable', cls: 'warn', section: 'warn' },
  failure: { text: '⚠ Checks failed', short: 'checks failed', cls: 'warn', section: 'fail' },
  unable_to_check: { text: 'Not checked', short: 'not checked', cls: 'neutral', section: 'neutral' },
  unchecked: { text: 'Not checked', short: 'not checked', cls: 'neutral', section: 'neutral' },
}

// Runs saved before outcomes existed only carry the two-valued flag.
export function outcomeMeta(outcome, legacyFlag) {
  if (outcome && OUTCOMES[outcome]) return OUTCOMES[outcome]
  if (legacyFlag === true) return OUTCOMES.pass
  if (legacyFlag === false) return OUTCOMES.failure
  return OUTCOMES.unchecked
}

// Where an answer comes from (agent/provenance.py), as one line of text. Three things are
// kept apart: what the model declared, what the system verified against the steps' output,
// and what the system only guessed by number matching. Runs saved before provenance
// existed have no record and show nothing.
const stepList = (steps) => (steps || []).map((s) => `step ${s}`).join(', ')

export function sourceText(provenance) {
  if (!provenance || !provenance.status) return ''
  const declared = provenance.declared_source_steps
  const declaredText = declared?.length ? `declared by the model: ${stepList(declared)}` : 'no source declared by the model'
  if (provenance.status === 'verified') {
    return `Source: ${stepList(provenance.verified_source_steps)} (verified against the step output; ${declaredText})`
  }
  if (provenance.status === 'verified_incomplete') {
    return `Source: ${stepList(provenance.verified_source_steps)} (verified against the step output; ${declaredText}) — but part of the answer could not be checked`
  }
  if (provenance.status === 'undetermined') {
    const inferred = provenance.inferred_source_steps
    const guess = inferred?.length ? `; number matching suggests ${stepList(inferred)} — a guess, not a verified source` : ''
    return `Source undetermined (${declaredText}${guess})`
  }
  if (provenance.status === 'rejected') return `Source rejected (${declaredText})`
  if (provenance.status === 'unstable') {
    return `Source: ${stepList(provenance.verified_source_steps)} — rests on an unstable result (${declaredText})`
  }
  return declared?.length ? `Source not checked (${declaredText})` : ''
}

// What the model declared about how the answer was computed (agent/declaration.py), as one
// line. This is a status of its own, shown apart from the check outcome: "consistent" says the
// declaration agrees with the recorded tool call, not that the answer is right, and
// "could not be verified" / "none given" are neither a pass nor a failure. Runs saved before
// declarations existed have no record and show nothing.
export function declarationText(declaration) {
  if (!declaration || !declaration.status) return ''
  const reasons = declaration.reasons?.length ? `: ${declaration.reasons.join('; ')}` : ''
  switch (declaration.status) {
    case 'consistent':
      return 'Analysis declaration: consistent with the recorded tool call (this does not show the answer is correct)'
    case 'unverifiable':
      return 'Analysis declaration: recorded, could not be verified against the run record'
    case 'missing':
      return 'Analysis declaration: none given'
    case 'contradicted':
      return `Analysis declaration: contradicts the run record${reasons}`
    case 'not_checked':
      return 'Analysis declaration: recorded, not checked'
    default:
      return ''
  }
}

// The short form of the declaration status for the run history
// (evaluation/run_store.py `final_answer.declaration`).
export function declarationBadge(declaration) {
  const labels = {
    consistent: 'declaration: consistent',
    unverifiable: 'declaration: not verifiable',
    missing: 'declaration: none',
    contradicted: 'declaration: contradicted',
    not_checked: 'declaration: not checked',
  }
  return labels[declaration?.status] ?? ''
}

// The short form used in the run history (evaluation/run_store.py `final_answer.source`).
export function sourceBadge(source) {
  if (!source || !source.status || source.status === 'not_recorded' || source.status === 'not_checked') return ''
  const declared = source.declared?.length ? '' : ', none declared'
  if (source.status === 'verified') return `source: ${stepList(source.verified)}`
  if (source.status === 'verified_incomplete') return `source: ${stepList(source.verified)} (not fully checked)`
  if (source.status === 'undetermined') return `source undetermined${declared}`
  if (source.status === 'rejected') return 'source rejected'
  if (source.status === 'unstable') return `source: ${stepList(source.verified)} (unstable)`
  return ''
}

// 0.9 -> "0.90"; missing values stay a dash rather than becoming 0.
export function fmtScore(value) {
  return value === null || value === undefined || Number.isNaN(Number(value)) ? '—' : Number(value).toFixed(2)
}

export function truncate(text, limit = 160) {
  const s = String(text ?? '')
  return s.length <= limit ? s : `${s.slice(0, limit - 1).trimEnd()}…`
}

// A step's one-line goal and, when it has run, one-line result: the collapsed
// summary. Built only from fields the backend provided.
export function stepSummary(step) {
  if (step.step_type === 'task_understanding') {
    const u = step.understanding
    if (!u) return { goal: '', result: '' }
    return {
      goal: u.llm_used ? truncate(u.objective) : 'Task used as given (task understanding not run)',
      result: u.expected_output ? `Expected output: ${u.expected_output}` : '',
    }
  }
  if (step.step_type === 'final_answer') {
    return { goal: truncate(step.answer?.text ?? '(no answer text)'), result: '' }
  }
  const goal = step.subtask || step.selection?.reason || ''
  let result = ''
  if (step.error) result = `Error: ${truncate(step.error, 140)}`
  else if (step.observation?.summary) result = truncate(step.observation.summary, 140)
  return { goal: truncate(goal), result }
}

// A tool argument as display text: strings verbatim (code keeps its line
// breaks), everything else as JSON.
export function argumentText(value) {
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2)
}
