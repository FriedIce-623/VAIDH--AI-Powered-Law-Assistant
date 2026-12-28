// Browser integration test of the workspace controls (approve, execute, replay, permissions).
// Needs the backend and a UI build pointed at it. Usage:
//   node experiments/browser_test.js <msedge.exe> <empty-profile-dir> <ui-url> <screenshot-dir>
const { spawn } = require('child_process'); const fs = require('fs')
const [edge, profile, ui, shots] = process.argv.slice(2)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const child = spawn(edge, ['--headless=new', '--disable-gpu', '--remote-debugging-port=9333', `--user-data-dir=${profile}`,
  '--window-size=1400,2400', `${ui}/#/matter-intelligence`])
let failures = 0
const check = (name, ok, detail = '') => { console.log(ok ? 'PASS' : 'FAIL', name, ok ? '' : detail); if (!ok) failures++ }
;(async () => {
  let page
  for (let i = 0; i < 40 && !page; i++) {
    await sleep(500)
    try { page = (await (await fetch('http://127.0.0.1:9333/json')).json()).find((p) => p.type === 'page' && p.url.startsWith(ui)) } catch {}
  }
  const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise((r) => ws.addEventListener('open', r))
  let id = 0; const pending = new Map()
  ws.addEventListener('message', (m) => { const d = JSON.parse(m.data); pending.get(d.id)?.(d.result) })
  const send = (method, params = {}) => new Promise((r) => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })) })
  const run = async (expression) => (await send('Runtime.evaluate', { expression, returnByValue: true })).result?.value
  const panel = () => run(`[...document.querySelectorAll('section')].find(s => s.querySelector('h2')?.textContent === 'Interactive workspace')?.innerText || ''`)
  const click = async (label) => {
    const state = await run(`(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent === ${JSON.stringify(label)}); if (!b) return 'missing'; if (b.disabled) return 'disabled'; b.click(); return 'clicked' })()`)
    await sleep(1500)
    return state
  }
  const shot = async (name) => { const img = await send('Page.captureScreenshot', {}); fs.writeFileSync(`${shots}/${name}.png`, Buffer.from(img.data, 'base64')) }
  const replay = async (n) => { for (let i = 0; i < n; i++) await click('Replay next event') }
  await sleep(6000)

  await click('Start again'); await replay(6)
  check('replay applies events one at a time', /Events applied: 6 of 16/.test(await panel()), await panel())
  check('propose', await click('Propose') === 'clicked')
  check('proposal is waiting for approval', /ui-reminder-1/.test(await panel()))
  check('approve', await click('Approve ui-reminder-1') === 'clicked')
  check('execute', await click('Execute ui-reminder-1') === 'clicked')
  check('saved once', /Saved actions: ui-reminder-1 · calendar entries: 2/.test(await panel()), await panel())
  await click('Execute ui-reminder-1')
  const again = await panel()
  check('second execute is not a duplicate write', /"was_already_done":true/.test(again) && /calendar entries: 2/.test(again), again)
  await shot('workspace_executed')

  await click('Start again'); await replay(8)
  check('old approval refused after the amended notice', (await click('Execute hearing-reminder-01')) === 'clicked' &&
    /needs_approval/.test(await panel()), await panel())
  check('priority list marks the superseded source', /relies on a superseded source/.test(await panel()))
  await shot('workspace_stale')

  await run(`(() => { const sel = [...document.querySelectorAll('select')].find(x => [...x.options].some(o => o.value === 'meera'));
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(sel, 'meera'); sel.dispatchEvent(new Event('change', { bubbles: true })) })()`)
  await sleep(3000)
  const meera = await panel()
  check('client user cannot replay or approve', (await click('Replay next event')) === 'disabled' && /cannot replay, approve or execute/.test(meera), meera)
  check('client user sees no internal work', !/hearing-reminder|ui-reminder/.test(meera), meera)
  await shot('workspace_meera')
  console.log(failures ? `${failures} FAILED` : 'ALL PASSED')
  ws.close(); child.kill(); process.exit(failures ? 1 : 0)
})()
