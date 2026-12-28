import { useEffect, useState } from 'react'
import { Block } from './components.jsx'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

// Runs one synthetic benchmark case on the server (real model calls, about a minute).
export function RunCase() {
  const [cases, setCases] = useState([])
  const [caseId, setCaseId] = useState('C10')
  const [strategy, setStrategy] = useState('O-D')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch(`${API_URL}/api/cases`).then((r) => r.json()).then(setCases).catch(() => setError('Couldn’t load the cases.'))
  }, [])

  async function run() {
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      const response = await fetch(`${API_URL}/api/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ case_id: caseId, strategy }),
      })
      const body = await response.json()
      if (!response.ok) throw new Error(body.detail ?? `HTTP ${response.status}`)
      setResult(body)
    } catch (failure) {
      setError(failure.message)
    }
    setBusy(false)
  }

  return (
    <Block title="Run the agent">
      <p>
        <label>Case{' '}
          <select value={caseId} onChange={(e) => setCaseId(e.target.value)} disabled={busy}>
            {cases.map((c) => <option key={c.case_id} value={c.case_id}>{c.case_id}</option>)}
          </select>
        </label>{' '}
        <label>Strategy{' '}
          <select value={strategy} onChange={(e) => setStrategy(e.target.value)} disabled={busy}>
            {['O-A', 'O-B', 'O-C', 'O-D'].map((s) => <option key={s}>{s}</option>)}
          </select>
        </label>{' '}
        <button type="button" onClick={run} disabled={busy || !cases.length}>{busy ? 'Running…' : 'Run'}</button>
      </p>
      <p className="muted">{cases.find((c) => c.case_id === caseId)?.goal}</p>
      {error && <p className="bad" role="alert">{error}</p>}
      {result && (
        <>
          <p>
            <strong className={result.passed ? undefined : 'bad'}>
              Official checker: {result.passed ? 'PASS' : 'FAIL'}
            </strong>
            {!result.passed && ` (${result.error ?? result.failed_checks.join(', ')})`}
          </p>
          <pre>{JSON.stringify(result, null, 2)}</pre>
        </>
      )}
    </Block>
  )
}
