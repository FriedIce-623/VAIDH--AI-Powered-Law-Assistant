import { useEffect, useState } from 'react'
import { useApi, useApiStatus } from './api.js'
import { Block, Notice } from './components.jsx'
import { sections } from './sections.js'
import { Evaluation, Investigation, MatterIntelligence, Memory, Orchestration } from './views.jsx'

const VIEWS = {
  orchestration: Orchestration,
  memory: Memory,
  investigation: Investigation,
  'matter-intelligence': MatterIntelligence,
  evaluation: Evaluation,
}

// The scenario people in story/characters.json. The backend enforces what each may see.
const ACTORS = [
  ['nisha', 'Nisha, lead lawyer'],
  ['kavya', 'Kavya, review lawyer'],
  ['arjun', 'Arjun, researcher'],
  ['dev', 'Dev, case coordinator'],
  ['meera', 'Meera, client representative'],
  ['farah', 'Farah, matter B lawyer'],
]

const STATUS_LABELS = { checking: 'Checking API', connected: 'API connected', offline: 'API offline' }

function currentSection() {
  const id = window.location.hash.replace(/^#\/?/, '')
  return sections.find((section) => section.id === id) ?? sections[0]
}

function useSection() {
  const [section, setSection] = useState(currentSection)
  useEffect(() => {
    const update = () => setSection(currentSection())
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])
  return section
}

function Sidebar({ activeId }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <strong>VAIDH</strong>
        <span>Agentic AI Legal Matter Intelligence</span>
      </div>
      <nav aria-label="Dashboard sections">
        {sections.map(({ id, title }) => (
          <a key={id} href={`#/${id}`} aria-current={id === activeId ? 'page' : undefined}>
            {title}
          </a>
        ))}
      </nav>
    </aside>
  )
}

function Header({ title, status, actorId, onActorChange }) {
  return (
    <header className="header">
      <h1>{title}</h1>
      <div className="controls">
        <label>
          Viewing as
          <select value={actorId} onChange={(event) => onActorChange(event.target.value)}>
            {ACTORS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        <p className={`status ${status}`} role="status">{STATUS_LABELS[status]}</p>
      </div>
    </header>
  )
}

function Results({ section, actorId, apiStatus }) {
  const { data, error, loading, reload } = useApi(section.endpoint, section.needsActor ? actorId : undefined)
  const View = VIEWS[section.id]

  // Recover without a click once the backend comes back.
  useEffect(() => {
    if (error && apiStatus === 'connected') reload()
    // Only a change of API status should trigger this, or a failing endpoint would loop.
  }, [apiStatus])

  if (loading) return <Block title="Results"><p className="loading" role="status">Loading saved results…</p></Block>
  if (error) {
    return (
      <Block title="Results">
        <div className="error" role="alert">
          <p><strong>Couldn’t load this section</strong></p>
          <p>{error}</p>
          <button type="button" onClick={reload}>Try again</button>
        </div>
      </Block>
    )
  }
  return (
    <>
      {data.warnings.length > 0 && <Notice><strong>Some saved files were skipped.</strong> {data.warnings.join('. ')}.</Notice>}
      <View data={data} />
    </>
  )
}

function Section({ section, actorId, apiStatus }) {
  return (
    <main>
      <div>
        <p className="summary">{section.summary}</p>
        {!section.needsActor && <p className="caption">Benchmark data is the same for every user.</p>}
      </div>

      <Block title={section.comparing}>
        <dl className="strategies">
          {section.strategies.map(([code, name, description]) => (
            <div key={code}>
              <dt>{name}<span>{code}</span></dt>
              <dd>{description}</dd>
            </div>
          ))}
        </dl>
      </Block>

      {/* Remount per user and section so no selection or data carries over. */}
      <Results key={`${section.id}-${section.needsActor ? actorId : ''}`}
        section={section} actorId={actorId} apiStatus={apiStatus} />
    </main>
  )
}

export default function App() {
  const section = useSection()
  const status = useApiStatus()
  const [actorId, setActorId] = useState(ACTORS[0][0])

  useEffect(() => {
    document.title = `${section.title} · VAIDH`
    window.scrollTo(0, 0)
  }, [section])

  return (
    <div className="layout">
      <Sidebar activeId={section.id} />
      <div className="content">
        <Header title={section.title} status={status} actorId={actorId} onActorChange={setActorId} />
        <Section section={section} actorId={actorId} apiStatus={status} />
      </div>
    </div>
  )
}
