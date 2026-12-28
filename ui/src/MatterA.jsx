import { useEffect, useState } from 'react'
import { Block } from './components.jsx'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'
const TITLES = {
  brief: 'Plan and preliminary brief', unfamiliar: 'Unfamiliar request', replan_before: 'Brief before the new documents',
  replan: 'Replanned after new documents', clarify: 'Ambiguous request', client: 'Request from the client representative',
}

// The saved Task 1 demonstration on the Matter A records.
export function MatterA({ actorId }) {
  const [data, setData] = useState(null)
  useEffect(() => {
    setData(null)
    fetch(`${API_URL}/api/matter-a?actor_id=${actorId}`).then((r) => r.json()).then(setData).catch(() => setData(null))
  }, [actorId])

  return (
    <Block title="Matter A demonstration (saved runs)">
      {!data?.runs?.length ? <p className="muted">{data?.message ?? 'Loading…'}</p> : data.runs.map((run) => (
        <details key={`${run.run}-${run.strategy}`}>
          <summary>{TITLES[run.run] ?? run.run} — {run.strategy}, self-reported {run.outcome}
            {run.required_items_found && `, ${run.required_items_found} expected items found`}</summary>
          <p className="muted">Asked by {run.actor}: {run.request}</p>
          <p>Model {run.model} · {run.model_calls} model calls · {run.tool_calls} tool calls
            · selection quality {run.selection_quality ?? 'n/a'} · planning errors {run.planning_errors}
            · repeated calls {run.repeated_calls} · {run.seconds}s</p>
          {run.plan.length > 0 && (
            <ol>{run.plan.map((s) => (
              <li key={s.id}>{s.description} <span className="muted">{s.tool ?? 'reasoning'}
                {s.depends_on?.length ? `, after ${s.depends_on.join(', ')}` : ''} · {s.status}</span></li>
            ))}</ol>
          )}
          <p style={{ whiteSpace: 'pre-wrap' }}>{run.brief}</p>
          {run.questions.length > 0 && <ul>{run.questions.map((q) => <li key={q}>{q}</li>)}</ul>}
        </details>
      ))}
    </Block>
  )
}
