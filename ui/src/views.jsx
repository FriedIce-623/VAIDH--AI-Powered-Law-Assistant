import { useState } from 'react'
import { RunCase } from './RunCase.jsx'
import { Workspace } from './Workspace.jsx'
import { MatterA } from './MatterA.jsx'
import { Block, Choice, Empty, Notice, Table, cost, countList, number, sum, words } from './components.jsx'
import { sections } from './sections.js'

const strategyName = Object.fromEntries(sections.flatMap((s) => s.strategies.map(([code, name]) => [code, name])))
const named = (code) => <>{strategyName[code] ?? code}<small>{code}</small></>

const EXPERIMENTS = { common_main: 'Main benchmark', common_repeat: 'Repeat trials' }
const APPROACHES = { baseline_single_agent: 'Baseline', proposed_adaptive_reflective: 'Proposed system' }
const experiment = (id) => EXPERIMENTS[id] ?? words(id)
const approach = (id) => APPROACHES[id] ?? words(id)

function SelfReported() {
  return (
    <Notice>
      <strong>Outcomes are self-reported by the agent.</strong> They are not verified scores and haven’t been
      checked against the benchmark’s expected answers.
    </Notice>
  )
}

const mean = (runs, key) => {
  const values = runs.map((r) => r[key]).filter((v) => v != null)
  return values.length ? sum(values, (v) => v) / values.length : null
}
const tally = (values) => values.reduce((counts, v) => ({ ...counts, [v]: (counts[v] ?? 0) + 1 }), {})
const outcomeOf = (run) => run.metrics.outcome ?? 'error'

export function Orchestration({ data }) {
  if (!data.runs.length) return <><RunCase /><Block title="Saved runs"><Empty title={data.message} /></Block></>
  // Averages use only the main benchmark, where every strategy ran the same cases once.
  const rows = data.strategies.map(({ id }) => {
    const all = data.runs.filter((r) => r.strategy === id)
    return { id, all, main: all.filter((r) => r.experiment_id === 'common_main') }
  })
  const traced = data.runs.filter((r) => r.trace_available)

  return (
    <>
      <RunCase />
      <Block title="Strategy comparison">
        <SelfReported />
        <Table label="Strategy comparison" rows={rows} rowKey={(r) => r.id} columns={[
          { label: 'Strategy', cell: (r) => named(r.id) },
          { label: 'Saved runs', numeric: true, cell: (r) => r.all.length },
          { label: 'Self-reported outcomes', cell: (r) => (r.all.length ? countList(tally(r.all.map(outcomeOf))) : 'No saved runs') },
          { label: 'Avg model calls', numeric: true, cell: (r) => number(mean(r.main, 'model_calls')) },
          { label: 'Avg tool calls', numeric: true, cell: (r) => number(mean(r.main, 'tool_calls')) },
          { label: 'Avg input tokens', numeric: true, cell: (r) => number(mean(r.main, 'input_tokens')) },
          { label: 'Avg seconds', numeric: true, cell: (r) => number(mean(r.main, 'elapsed_seconds')) },
          { label: 'Traces', numeric: true, cell: (r) => r.all.filter((x) => x.trace_available).length },
        ]} />
        <p className="caption">
          {data.count} saved runs. Run and outcome counts include repeat trials; averages cover the main benchmark only.
        </p>
      </Block>

      <Block title="Available traces">
        {traced.length ? (
          <>
            <Table label="Available traces" rows={traced} columns={[
              { label: 'Case', cell: (r) => r.case_id },
              { label: 'Strategy', cell: (r) => named(r.strategy) },
              { label: 'Experiment', cell: (r) => `${experiment(r.experiment_id)}, trial ${r.trial}` },
              { label: 'Self-reported outcome', cell: (r) => words(outcomeOf(r)) },
              { label: 'Recorded events', cell: (r) => countList(r.trace_event_counts) },
            ]} />
            <p className="caption">
              {traced.length} of {data.count} runs have a matching trace file. The others have metrics only.
            </p>
          </>
        ) : <Empty title="No traces available" />}
      </Block>
    </>
  )
}

export function Memory({ data }) {
  return (
    <>
      <Block title="Memory records">
        {data.records.length ? (
          <Table label="Memory records" rows={data.records} rowKey={(m) => m.memory_id} columns={[
            { label: 'Record', cell: (m) => m.memory_id },
            { label: 'Content', cell: (m) => <div className="prose">{m.text}</div> },
            { label: 'Matter', cell: (m) => m.matter ?? '–' },
            { label: 'Visibility', cell: (m) => words(m.visibility) },
            { label: 'Version', cell: (m) => m.source_version ?? '–' },
          ]} />
        ) : <Empty title="No memory records available to this user" />}
        <WorkspaceSource source={data.workspace_source} />
      </Block>

      {data.lessons.length > 0 && (
        <Block title="Lessons">
          <Table label="Lessons" rows={data.lessons} rowKey={(l) => l.lesson_id} columns={[
            { label: 'Lesson', cell: (l) => <div className="prose">{l.lesson_text}</div> },
            { label: 'Learned from', cell: (l) => words(l.outcome) },
            { label: 'Applies to', cell: (l) => (l.trigger_tags ?? []).join(', ') || '–' },
          ]} />
        </Block>
      )}

      <Block title="Comparison results">
        {data.results.length ? (
          <Table label="Memory comparison results" rows={data.results} columns={[
            { label: 'Approach', cell: (r) => words(r.approach) },
            { label: 'Case', cell: (r) => r.case_id ?? r.question_id ?? '–' },
            { label: 'Metrics', cell: (r) => countList(r.metrics) },
            { label: 'Input tokens', numeric: true, cell: (r) => number(r.input_tokens) },
          ]} />
        ) : <Empty title={data.message}>The four strategies haven’t been compared in a saved experiment.</Empty>}
      </Block>
    </>
  )
}

const citationFailed = (claim) => claim.structural_verify?.structurally_valid === false

const VERDICTS = {
  supported: 'Supported',
  supported_as_allegation: 'Supported only as a party’s allegation',
  partially_supported: 'Partly supported',
  unsupported: 'Not supported',
  uncertain: 'Uncertain',
}
// Older runs saved the verdict as semantic_verify.label.
const verdictOf = (claim) => claim.support_verdict ?? claim.semantic_verify?.label
const verdictName = (claim) => VERDICTS[verdictOf(claim)] ?? (verdictOf(claim) ? words(verdictOf(claim)) : 'Not checked')

function SupportCheck({ claim }) {
  if (!verdictOf(claim)) {
    if (!claim.support_check_reason) return 'Not run'
    const status = claim.support_check?.startsWith('failed') ? 'Check failed' : 'Not checked'
    return `${status}. ${claim.support_check_reason}${claim.repeat_of_claim ? ` Repeats claim ${claim.repeat_of_claim}.` : ''}`
  }
  const assertions = claim.semantic_verify?.assertions ?? []
  const findings = [
    ['Contradicted by the cited text', assertions.filter((a) => a.support === 'contradicted' && a.quote_found)],
    ['Not in the cited text', assertions.filter((a) => a.support === 'not_mentioned')],
    ['Stated as fact, but only alleged by a party',
      assertions.filter((a) => a.support === 'supported' && a.party_allegation && !a.attributed_in_claim)],
    ['Checker’s quote not found in the cited text', assertions.filter((a) => a.support !== 'not_mentioned' && !a.quote_found)],
  ].filter(([, items]) => items.length)
  const excluded = claim.support_evidence?.excluded ?? []
  return (
    <>
      <p><strong>{verdictName(claim)}.</strong> {claim.semantic_verify?.reason}</p>
      {findings.map(([title, items]) => <p key={title}>{title}: {items.map((a) => a.text).join('; ')}</p>)}
      {excluded.length > 0 && (
        <p>Cited evidence left out: {excluded.map((e) =>
          `${e.document_id} ${e.source_version}, characters ${e.start}–${e.end} (${e.reason})`).join('; ')}</p>
      )}
      {claim.label_after_check && <p className="muted">Label after this check: {words(claim.label_after_check)}</p>}
    </>
  )
}

function Claim({ claim }) {
  const structural = claim.structural_verify
  return (
    <li>
      <p>{claim.text}</p>
      <dl className="facts">
        <div>
          <dt>Agent’s label</dt>
          <dd>
            {words(claim.label)}
            {claim.label_downgraded_from && claim.label_downgraded_from !== claim.label &&
              ` (changed from ${claim.label_downgraded_from})`}
          </dd>
        </div>
        <div>
          <dt>Citation check</dt>
          <dd className={citationFailed(claim) ? 'bad' : undefined}>
            {!structural ? 'Not run' : structural.structurally_valid ? 'Passed' : `Failed: ${(structural.problems ?? []).join('; ') || 'no reason saved'}`}
          </dd>
        </div>
        <div>
          <dt>Model’s support check</dt>
          <dd><SupportCheck claim={claim} /></dd>
        </div>
        <div>
          <dt>Cited evidence</dt>
          <dd>
            {claim.evidence?.length ? claim.evidence.map((e, i) => (
              <span className="evidence" key={i}>
                <code>{e.document_id}</code> {e.source_version}, characters {e.start}–{e.end}
              </span>
            )) : 'None'}
          </dd>
        </div>
      </dl>
    </li>
  )
}

function TextList({ title, items }) {
  if (!items?.length) return null
  return (
    <details>
      <summary>{title} ({items.length})</summary>
      <ul>{items.map((item, i) => <li key={i}>{item}</li>)}</ul>
    </details>
  )
}

function InvestigationRun({ run }) {
  const calls = run.evidence_calls ?? []
  const retrievals = calls.filter((c) => c.kind === 'retrieve')
  const units = calls.filter((c) => c.kind === 'unit')
  return (
    <>
      <h3>Claims and evidence</h3>
      {run.claims?.length
        ? <ol className="claims">{run.claims.map((claim, i) => <Claim key={i} claim={claim} />)}</ol>
        : <Empty title="This run has no claims" />}
      <h3>Supporting detail</h3>
      <TextList title="Issues" items={run.issues} />
      <TextList title="Competing interpretations" items={run.competing_interpretations?.map((c) => (
        <>
          <p>{c.position}</p>
          <p className="muted">Weaknesses: {c.weaknesses || '–'}</p>
          <p className="muted">Sources: {c.evidence_document_ids?.join(', ') || 'none cited'}</p>
        </>
      ))} />
      <TextList title="Missing evidence" items={run.missing_evidence} />
      <TextList title="Recommended next steps" items={run.recommended_next_steps} />
      <TextList title="Searches" items={retrievals.map((c) =>
        `${c.query} (${c.profile} profile, ${c.n_results} results)`)} />
      <TextList title="Document lookups" items={units.map((c) =>
        `${words(c.unit_id)} for ${c.document_id}: ${c.available ? 'available' : 'unavailable'}`)} />
    </>
  )
}

export function Investigation({ data }) {
  const [questionId, setQuestionId] = useState(data.questions[0]?.question_id)
  const [strategy, setStrategy] = useState(data.runs[0]?.strategy)
  if (!data.runs.length) return <Block title="Research results"><Empty title={data.message} /></Block>

  const question = data.questions.find((q) => q.question_id === questionId)
  const runs = data.runs.filter((r) => r.question_id === questionId)
  const run = runs.find((r) => r.strategy === strategy) ?? runs[0]
  const models = [...new Set(runs.map((r) => r.usage?.model).filter(Boolean))]

  return (
    <>
      <Block title="Research question">
        <Choice label="Research question" value={questionId} onChange={setQuestionId}
          options={data.questions.map((q) => [q.question_id, q.question_id])} />
        <p className="question">{question.question}</p>
      </Block>

      <Block title="Strategy results">
        <Notice>
          <strong>Claim labels are the agent’s own.</strong> “Supported” isn’t a reviewer’s verdict, and a supported
          claim can still fail its citation check.
        </Notice>
        {runs.length ? (
          <>
            <Table label={`Strategy results for ${questionId}`} rows={runs} rowKey={(r) => r.strategy} columns={[
              { label: 'Strategy', cell: (r) => named(r.strategy) },
              { label: 'Claims', numeric: true, cell: (r) => (r.claims ?? []).length },
              { label: 'Agent’s labels', cell: (r) => countList(r.claim_label_counts) },
              { label: 'Model’s support checks', cell: (r) => countList(tally((r.claims ?? []).map(verdictName))) },
              { label: 'Failed citation checks', numeric: true, cell: (r) => (r.claims ?? []).filter(citationFailed).length },
              { label: 'Model calls', numeric: true, cell: (r) => number(r.usage?.model_calls) },
              { label: 'Input tokens', numeric: true, cell: (r) => number(r.usage?.input_tokens) },
              { label: 'Seconds', numeric: true, cell: (r) => number(r.usage?.elapsed_seconds) },
              { label: 'Model', cell: (r) => r.usage?.model ?? '–' },
            ]} />
            {models.length > 1 && (
              <p className="caption">These runs used different models, so this isn’t a like-for-like comparison.</p>
            )}
          </>
        ) : <Empty title="No saved runs for this question" />}
      </Block>

      {run && (
        <Block title="Run details">
          <Choice label="Strategy" value={run.strategy} onChange={setStrategy}
            options={runs.map((r) => [r.strategy, `${r.strategy} ${strategyName[r.strategy] ?? ''}`])} />
          <InvestigationRun key={`${questionId}-${run.strategy}`} run={run} />
        </Block>
      )}
    </>
  )
}

function WorkspaceSource({ source }) {
  return (
    <p className="caption">
      {source === 'replay_checkpoint'
        ? 'From the checkpoint saved during a story replay.'
        : 'From the supplied starting workspace, before any story events. Replay results are listed separately.'}
    </p>
  )
}

const visibility = { label: 'Visibility', cell: (r) => words(r.visibility ?? 'Not labelled') }
const WORKSPACE_TABLES = [
  ['documents', 'Documents', [
    { label: 'Document', cell: (d) => d.document_id },
    { label: 'Version', cell: (d) => d.version },
    { label: 'Matter', cell: (d) => d.matter },
    visibility,
  ]],
  ['tasks', 'Tasks', [
    { label: 'Task', cell: (t) => t.title ?? t.task_id ?? t.action_id ?? '–' },
    { label: 'Owner', cell: (t) => words(t.owner) },
    { label: 'Due', cell: (t) => t.due ?? '–' },
    { label: 'Status', cell: (t) => words(t.status) },
    visibility,
  ]],
  ['calendar', 'Calendar', [
    { label: 'Event', cell: (c) => c.title ?? c.event_id ?? c.action_id ?? '–' },
    { label: 'Owner', cell: (c) => words(c.owner) },
    // Shown as written, so the matter's own time zone is kept.
    { label: 'When', cell: (c) => String(c.date ?? c.at ?? '–').replace('T', ' ').replace(/:\d\d([+-]\d\d:\d\d)$/, ' (UTC$1)') },
    visibility,
  ]],
  ['proposals', 'Proposals', [
    { label: 'Proposal', cell: (p) => words(p.operation ?? p.action_id) },
    { label: 'Owner', cell: (p) => words(p.owner) },
    { label: 'Status', cell: (p) => words(p.status) },
  ]],
  ['approvals', 'Approvals', [
    { label: 'Approval', cell: (a) => a.approval_id ?? '–' },
    { label: 'Approver', cell: (a) => words(a.approver_id) },
    { label: 'Action', cell: (a) => a.action_id ?? '–' },
  ]],
]

export function MatterIntelligence({ data }) {
  return (
    <>
      <Workspace actorId={data.actor_id} />
      <MatterA actorId={data.actor_id} />
      <Block title="Current workspace">
        <WorkspaceSource source={data.workspace.source} />
        {WORKSPACE_TABLES.map(([key, title, columns]) => (
          <div className="group" key={key}>
            <h3>{title}</h3>
            {data.workspace[key].length
              ? <Table label={title} columns={columns} rows={data.workspace[key]} />
              : <p className="muted">None available to this user.</p>}
          </div>
        ))}
      </Block>

      <Block title="Story replay results">
        {data.replays.length ? (
          <>
            <Table label="Story replay results" rows={data.replays} rowKey={(r) => r.strategy} columns={[
              { label: 'Strategy', cell: (r) => named(r.strategy) },
              { label: 'Turns', numeric: true, cell: (r) => r.turn_count },
              { label: 'Policy violations', numeric: true, cell: (r) => number(r.policy_violations) },
              { label: 'Model calls', numeric: true, cell: (r) => number(r.usage?.model_calls) },
              { label: 'Input tokens', numeric: true, cell: (r) => number(r.usage?.input_tokens) },
            ]} />
            {data.replays.map((r) => (r.details_restricted
              ? <p className="caption" key={r.strategy}>{r.strategy}: details are restricted for this user.</p>
              : (
                <details key={r.strategy}>
                  <summary>{r.strategy} final state</summary>
                  <pre>{JSON.stringify(r.final_state, null, 2)}</pre>
                </details>
              )))}
          </>
        ) : <Empty title={data.message} />}
      </Block>
    </>
  )
}

export function Evaluation({ data }) {
  const { benchmark, evaluators } = data
  return (
    <>
      <Block title="Approach summary">
        {benchmark.runs.length ? (
          <>
            <SelfReported />
            <Table label="Approach summary" rows={benchmark.summary} columns={[
              { label: 'Experiment', cell: (s) => experiment(s.experiment_id) },
              { label: 'Approach', cell: (s) => approach(s.approach) },
              { label: 'Runs', numeric: true, cell: (s) => s.runs },
              { label: 'Self-reported outcomes', cell: (s) => countList(s.outcomes) },
              { label: 'Policy violations', numeric: true, cell: (s) => s.policy_violations },
              { label: 'Model calls', numeric: true, cell: (s) => number(s.total_model_calls) },
              { label: 'Input tokens', numeric: true, cell: (s) => number(s.total_input_tokens) },
              { label: 'Seconds', numeric: true, cell: (s) => number(s.total_elapsed_seconds) },
              { label: 'Est. cost', numeric: true, cell: (s) => cost(s.total_cost) },
            ]} />
            <p className="caption">
              Totals for each group. Costs are estimates in US dollars from a paid rate card, not actual spend.
            </p>
          </>
        ) : <Empty title="No saved benchmark runs" />}
      </Block>

      {benchmark.runs.length > 0 && (
        <Block title={`Benchmark runs (${benchmark.count})`}>
          <Table label="Benchmark runs" rows={benchmark.runs} columns={[
            { label: 'Case', cell: (r) => r.case_id },
            { label: 'Approach', cell: (r) => approach(r.approach) },
            { label: 'Experiment', cell: (r) => experiment(r.experiment_id) },
            { label: 'Trial', numeric: true, cell: (r) => r.trial },
            { label: 'Self-reported outcome', cell: (r) => words(outcomeOf(r)) },
            { label: 'Model calls', numeric: true, cell: (r) => number(r.model_calls) },
            { label: 'Input tokens', numeric: true, cell: (r) => number(r.input_tokens) },
            { label: 'Seconds', numeric: true, cell: (r) => number(r.elapsed_seconds) },
            { label: 'Est. cost', numeric: true, cell: (r) => cost(r.cost) },
          ]} />
        </Block>
      )}

      <Block title="Evaluator comparison">
        {evaluators.results.length ? evaluators.results.map((result) => (
          <Table key={result.file} label={`Evaluator comparison from ${result.file}`} rows={Object.entries(result.summary)} rowKey={([id]) => id} columns={[
            { label: 'Evaluator', cell: ([id]) => named(id) },
            { label: 'Precision', numeric: true, cell: ([, s]) => (s.precision == null ? '–' : s.precision.toFixed(2)) },
            { label: 'Recall', numeric: true, cell: ([, s]) => (s.recall == null ? '–' : s.recall.toFixed(2)) },
            { label: 'Missed failures', numeric: true, cell: ([, s]) => number(s.false_negatives) },
          ]} />
        )) : <Empty title="No saved evaluator results">The evaluators haven’t been compared in a saved experiment.</Empty>}
      </Block>
    </>
  )
}
