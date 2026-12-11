import { test } from 'node:test'
import assert from 'node:assert/strict'
import { parseSSE } from '../src/api.js'

test('parses whole events and keeps the partial rest', () => {
  const { events, rest } = parseSSE('data: {"text":"A."}\n\nevent: done\ndata: {"beat":2}\n\ndata: {"te')
  assert.deepEqual(events, [{ event: 'message', data: { text: 'A.' } }, { event: 'done', data: { beat: 2 } }])
  assert.equal(rest, 'data: {"te')
})

test('handles CRLF', () => {
  const { events, rest } = parseSSE('data: {"text":"A."}\r\n\r\nevent: error\r\ndata: {"error":"x"}\r\n\r\n')
  assert.deepEqual(events, [{ event: 'message', data: { text: 'A.' } }, { event: 'error', data: { error: 'x' } }])
  assert.equal(rest, '')
})
