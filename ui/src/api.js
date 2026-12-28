import { useCallback, useEffect, useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'
const HEALTH_INTERVAL_MS = 10_000
const HEALTH_TIMEOUT_MS = 4_000
const REQUEST_TIMEOUT_MS = 20_000

// Polls the backend's /health endpoint: 'checking' | 'connected' | 'offline'.
export function useApiStatus() {
  const [status, setStatus] = useState('checking')

  useEffect(() => {
    let active = true
    let timer

    async function check() {
      let next = 'offline'
      try {
        const response = await fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS) })
        if (response.ok && (await response.json()).status === 'ok') next = 'connected'
      } catch {
        // Unreachable, timed out or not our API: all shown as offline.
      }
      if (!active) return
      setStatus(next)
      timer = setTimeout(check, HEALTH_INTERVAL_MS)
    }

    check()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [])

  return status
}

async function getJson(url, signal) {
  let response
  try {
    response = await fetch(url, { signal })
  } catch (error) {
    throw new Error(error.name === 'TimeoutError'
      ? 'The API took too long to respond.'
      : 'Couldn’t reach the API. Check that the backend is running.')
  }
  if (!response.ok) throw new Error(`The API returned an error (HTTP ${response.status}).`)
  try {
    return await response.json()
  } catch {
    throw new Error('The API returned a response that couldn’t be read.')
  }
}

// GETs a read-only endpoint. Results are tied to their URL, so one user's data is never
// shown while another user's is loading.
export function useApi(path, actorId) {
  const url = API_URL + path + (actorId ? `?actor_id=${encodeURIComponent(actorId)}` : '')
  const [result, setResult] = useState(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)])
    const settle = (value) => { if (!controller.signal.aborted) setResult({ url, ...value }) }
    getJson(url, signal).then((data) => settle({ data }), (error) => settle({ error: error.message }))
    return () => controller.abort()
  }, [url, attempt])

  const reload = useCallback(() => {
    setResult(null)
    setAttempt((n) => n + 1)
  }, [])

  const current = result?.url === url ? result : null
  return { data: current?.data, error: current?.error, loading: !current, reload }
}
