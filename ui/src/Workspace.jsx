import { useCallback, useEffect, useState } from 'react'
import { Block } from './components.jsx'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

// Step through the story events, approve a proposal and execute it, on a separate sandbox workspace.
export function Workspace({ actorId }) {
  const [view, setView] = useState(null)
  const [message, setMessage] = useState(null)
  const [busy, setBusy] = useState(false)
  const [modelTurns, setModelTurns] = useState(false)
  const [remindAt, setRemindAt] = useState('2026-04-22T10:00:00+05:30')

  const call = useCallback(async (operation, body = {}) => {
    setBusy(true)
    setMessage(null)
    try {
      const response = await fetch(
        operation ? `${API_URL}/api/workspace/${operation}` : `${API_URL}/api/workspace?actor_id=${actorId}`,
        operation
          ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ actor_id: actorId, ...body }) }
          : undefined,
      )
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail ?? `HTTP ${response.status}`)
      setView(data)
      if (data.result) setMessage({ text: `${operation}: ${JSON.stringify(data.result)}` })
    } catch (error) {
      setMessage({ bad: true, text: error.message })
      // A refusal changes nothing the user can see; reload so the view stays current.
      if (operation) fetch(`${API_URL}/api/workspace?actor_id=${actorId}`).then((r) => r.json()).then(setView)
    }
    setBusy(false)
  }, [actorId])

  useEffect(() => { setView(null); call('') }, [call])

  if (!view) return <Block title="Interactive workspace"><p className="muted">{message?.text ?? 'Loading…'}</p></Block>
  const pending = view.proposals.filter((p) => p.status === 'needs_approval')
  const approved = [...new Map(view.approvals.map((a) => [a.intent_id, a])).values()]

  return (
    <Block title="Interactive workspace">
      <p className="muted">
        Events applied: {view.processed} of {view.total_events}
        {view.next_event && ` · next: ${view.next_event.event_id} ${view.next_event.type} ${view.next_event.request_id ?? ''}`}
        {view.clock && ` · scenario time ${view.clock}`}
      </p>
      <p>
        <button type="button" disabled={busy || !view.may_replay || !view.next_event}
          onClick={() => call('step', { model_turns: modelTurns })}>Replay next event</button>{' '}
        <button type="button" disabled={busy || !view.may_replay} onClick={() => call('reset')}>Start again</button>{' '}
        <label><input type="checkbox" checked={modelTurns} onChange={(e) => setModelTurns(e.target.checked)} />{' '}
          use the model for requests and change reviews (needs API quota)</label>
      </p>
      {!view.may_replay && <p className="caption">This user cannot replay, approve or execute matter A actions.</p>}
      <p>
        <label>Propose a hearing reminder at{' '}
          <input value={remindAt} size={28} onChange={(e) => setRemindAt(e.target.value)} />
        </label>{' '}
        <button type="button" disabled={busy || !view.may_replay} onClick={() => call('propose', { remind_at: remindAt })}>Propose</button>
      </p>
      {message && <p className={message.bad ? 'bad' : undefined} role="status">{message.text}</p>}

      <h3>Awaiting approval</h3>
      {pending.length ? pending.map((p) => (
        <p key={p.action_id}>
          <code>{p.action_id}</code> {p.payload?.remind_at ?? p.operation} ({(p.source_versions ?? []).map((s) => `${s.document_id}:${s.version}`).join(', ')}){' '}
          <button type="button" disabled={busy || !view.may_approve} onClick={() => call('approve', { action_id: p.action_id })}>Approve {p.action_id}</button>{' '}
          <button type="button" disabled={busy || !view.may_approve} onClick={() => call('cancel', { action_id: p.action_id })}>Cancel {p.action_id}</button>
        </p>
      )) : <p className="muted">Nothing waiting.</p>}

      <h3>Approved</h3>
      {approved.length ? approved.map((a) => (
        <p key={a.action_id}>
          <code>{a.action_id}</code> {a.payload?.remind_at}{view.committed.some((c) => c.action_id === a.action_id) && ' · saved'}{' '}
          <button type="button" disabled={busy || !view.may_execute} onClick={() => call('execute', { action_id: a.action_id })}>Execute {a.action_id}</button>
        </p>
      )) : <p className="muted">No approvals yet.</p>}

      <h3>Priority order</h3>
      {view.priorities.length ? (
        <ol>
          {view.priorities.map((i) => (
            <li key={i.id}><strong>{i.title}</strong> — {i.next_step}, owner {i.owner ?? 'unassigned'}
              <div className="muted">{i.reason}</div></li>
          ))}
        </ol>
      ) : <p className="muted">No pending work visible to this user.</p>}
      <p className="caption">Saved actions: {view.committed.map((c) => c.action_id).join(', ') || 'none'} · calendar entries: {view.calendar.length}</p>
    </Block>
  )
}
