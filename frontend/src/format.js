// Display helpers for the step trajectory.
//
// Everything here only *formats* fields the backend sent (see
// agent/trajectory.py). Nothing invents a value: a step that has no candidate
// evaluation, no subtask or no verification simply shows none of them.

const TOOL_LABELS = {
  data_inspection: 'Data Inspection',
  python_analysis: 'Python Analysis',
  statistical_analysis: 'Statistical Analysis',
  visualization: 'Visualization',
}

const TOOL_ICONS = {
  data_inspection: '🔍',
  python_analysis: '🛠',
  statistical_analysis: '📊',
  visualization: '📈',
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
  rejected: { label: 'Answer rejected', symbol: '✗', cls: 'fail' },
  accepted_with_warning: { label: 'Accepted with warning', symbol: '⚠', cls: 'warn' },
}

export function statusMeta(status) {
  return STATUS[status] || { label: String(status), symbol: '•', cls: 'neutral' }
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
