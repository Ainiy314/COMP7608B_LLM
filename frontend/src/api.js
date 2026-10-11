const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

async function request(path, options) {
  const res = await fetch(`${API_BASE}${path}`, options)
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    throw new Error(body?.detail || `Request to ${path} failed with status ${res.status}`)
  }
  return body
}

export function artifactUrl(path) {
  return `${API_BASE}${path}`
}

export function getHealth() {
  return request('/api/health')
}

export function getSystems() {
  return request('/api/systems')
}

export function analyze(payload) {
  return request('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

// Summaries of every saved run, newest first.
export function getRuns() {
  return request('/api/runs')
}

// One saved run: { summary, response } where response is what /api/analyze returned.
export function getRun(runId) {
  return request(`/api/runs/${encodeURIComponent(runId)}`)
}
