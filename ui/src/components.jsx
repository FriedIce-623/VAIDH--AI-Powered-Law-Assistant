const numberFormat = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 1 })

export const number = (value) => (value == null ? '–' : numberFormat.format(value))
export const cost = (value) => (value == null ? '–' : `$${value.toFixed(4)}`)
// 'needs_approval' -> 'Needs approval'
export const words = (value) => {
  const text = String(value ?? '–').replaceAll('_', ' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}
export const countList = (counts) =>
  Object.entries(counts ?? {}).map(([key, count]) => `${words(key)} ${count}`).join(', ') || '–'
export const sum = (items, pick) => items.reduce((total, item) => total + (pick(item) ?? 0), 0)

export function Block({ title, children }) {
  return (
    <section>
      <h2>{title}</h2>
      {children}
    </section>
  )
}

export function Empty({ title, children }) {
  return (
    <div className="empty">
      <p><strong>{title}</strong></p>
      {children && <p>{children}</p>}
    </div>
  )
}

export function Notice({ children }) {
  return <p className="notice">{children}</p>
}

// columns: [{ label, cell: (row) => node, numeric? }]
export function Table({ label, columns, rows, rowKey }) {
  return (
    <div className="table-wrap" role="region" aria-label={label} tabIndex={0}>
      <table>
        <thead>
          <tr>{columns.map((c) => <th key={c.label} scope="col" className={c.numeric ? 'num' : undefined}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={rowKey ? rowKey(row) : i}>
              {columns.map((c) => <td key={c.label} className={c.numeric ? 'num' : undefined}>{c.cell(row)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Choice({ label, options, value, onChange }) {
  return (
    <div className="choice" role="group" aria-label={label}>
      {options.map(([id, text]) => (
        <button key={id} type="button" aria-pressed={id === value} onClick={() => onChange(id)}>{text}</button>
      ))}
    </div>
  )
}
