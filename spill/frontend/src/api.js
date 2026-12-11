async function request(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) {
    const err = new Error((await res.json().catch(() => ({}))).detail || res.statusText)
    err.status = res.status
    throw err
  }
  return res.json()
}

export const get = (path) => request('GET', path)
export const post = (path, body) => request('POST', path, body ?? {})

/** Split a buffer into whole SSE events plus the unfinished tail. Data lines are JSON. */
export function parseSSE(buffer) {
  const parts = buffer.replace(/\r\n/g, '\n').split('\n\n')
  const rest = parts.pop()
  const events = []
  for (const block of parts) {
    let event = 'message'
    const data = []
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''))
    }
    if (data.length) events.push({ event, data: JSON.parse(data.join('\n')) })
  }
  return { events, rest }
}

/** POST and feed each SSE event to onEvent(event, data). Throws Error with .status on non-2xx. */
export async function streamPost(path, body, onEvent) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body ?? {}),
  })
  if (!res.ok) {
    const err = new Error((await res.json().catch(() => ({}))).detail || res.statusText)
    err.status = res.status
    throw err
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  for (;;) {
    const { done, value } = await reader.read()
    buf += decoder.decode(value, { stream: !done })
    const { events, rest } = parseSSE(buf)
    buf = rest
    for (const e of events) onEvent(e.event, e.data)
    if (done) break
  }
}
