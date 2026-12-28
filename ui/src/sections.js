// Navigation and fixed descriptions of what the backend implements. No results live here.
// `needsActor` marks endpoints that expose matter data and so require an actor_id.
export const sections = [
  {
    id: 'orchestration',
    title: 'Orchestration',
    summary: 'How a request is broken into steps, which tools are chosen, and when the agent replans or stops.',
    comparing: 'Orchestration strategies',
    endpoint: '/api/orchestration',
    strategies: [
      ['O-A', 'Single agent', 'One tool-using loop with no explicit plan. The baseline.'],
      ['O-B', 'Sequential planner', 'Plans first, then runs each step in dependency order.'],
      ['O-C', 'Parallel planner', 'Same plan, with independent steps run at the same time.'],
      ['O-D', 'Adaptive and reflective', 'Reviews its own results, then stops, replans, defers or asks for clarification.'],
    ],
  },
  {
    id: 'memory',
    title: 'Memory',
    summary: 'What the assistant keeps, compresses, retrieves and forgets as a matter evolves.',
    comparing: 'Memory strategies',
    endpoint: '/api/memory',
    needsActor: true,
    strategies: [
      ['M-A', 'Recent history', 'The last few memory writes, with no ranking or staleness filter. The baseline.'],
      ['M-B', 'Full replay', 'Every permitted record and document in full. The highest token use.'],
      ['M-C', 'Structured facts', 'Active facts only, ranked by relevance, with source and version.'],
      ['M-D', 'Facts and lessons', 'Structured facts plus matching lessons from earlier executions.'],
    ],
  },
  {
    id: 'investigation',
    title: 'Investigation',
    summary: 'Legal research that tests competing interpretations and checks each claim against its source.',
    comparing: 'Investigation strategies',
    endpoint: '/api/investigation',
    needsActor: true,
    strategies: [
      ['I-A', 'Single pass', 'One retrieval and one synthesis. The baseline.'],
      ['I-B', 'Issue driven', 'Splits the question into issues and searches again where evidence is thin.'],
      ['I-C', 'Adversarial challenger', 'Looks for the strongest evidence against the leading interpretation.'],
      ['I-D', 'Dual profile ensemble', 'Runs both retrieval profiles and reports where they disagree.'],
    ],
  },
  {
    id: 'matter-intelligence',
    title: 'Matter Intelligence',
    summary: 'How the assistant responds to new documents and messages, within each person’s permissions and approvals.',
    comparing: 'Workflow strategies',
    endpoint: '/api/workflow',
    needsActor: true,
    strategies: [
      ['W-A', 'Reactive', 'Acts only when someone makes an explicit request. The baseline.'],
      ['W-B', 'Proactive', 'Reviews every change and acts on any material one.'],
      ['W-C', 'Adaptive', 'Reviews every change but acts only on medium or high materiality.'],
    ],
  },
  {
    id: 'evaluation',
    title: 'Evaluation',
    summary: 'Benchmark runs, and how reliably different evaluators catch a run that only looks successful.',
    comparing: 'Evaluator approaches',
    endpoint: '/api/evaluation',
    strategies: [
      ['E-outcome-only', 'Final outcome', 'Checks only the reported outcome. The baseline.'],
      ['E-rule', 'Rules', 'Checks the saved state and policy violations against fixed rules.'],
      ['E-llm-judge', 'Model judge', 'A model reads the trace against a written rubric.'],
      ['E-hybrid', 'Hybrid', 'Rules must pass before the model judge is consulted.'],
    ],
  },
]
