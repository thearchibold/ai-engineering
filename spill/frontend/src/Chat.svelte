<script>
  import { tick } from 'svelte'
  import { get, post, streamPost } from './api.js'
  let { book, onback, onexpired } = $props()

  let title = $state('')
  let chapter = $state(1)
  let chapters = $state(0)
  let toc = $state([])
  let msgs = $state([]) // {role: 'assistant'|'user', show}
  let chips = $state([])
  let endOfChapter = $state(false)
  let busy = $state(false)
  let waiting = $state(false) // spilling… until the first sentence
  let error = $state('')
  let picking = $state(false)
  let text = $state('')
  let log

  const scroll = async () => { await tick(); log?.scrollTo({ top: log.scrollHeight }) }

  function apply(d) {
    title = d.title; chapter = d.chapter; chapters = d.chapters; toc = d.toc
    endOfChapter = d.end_of_chapter
    msgs = d.history.map((m) => ({ role: m.role, show: m.show }))
    const last = d.history.at(-1)
    chips = last?.role === 'assistant' && last.actions ? last.actions : []
    scroll()
  }

  async function fail(e) {
    if (e.status === 401) return onexpired()
    if (e.status === 409) {
      // busy or end of chapter: re-read the real state so the buttons match
      try {
        const d = await get(`/api/books/${book.id}`)
        const was = endOfChapter
        apply(d)
        error = d.end_of_chapter && !was ? "That's the end of the chapter." : d.end_of_chapter ? '' : 'Still spilling the last bit, try again in a sec.'
      } catch (e2) { error = 'Something went wrong, try again.' }
      return
    }
    error = e.status === 422 ? 'Not a chapter I know.' : 'Something went wrong, try again.'
  }

  get(`/api/books/${book.id}`).then(apply).catch(fail)

  async function stream(path, body, said) {
    if (busy) return
    const prev = chips
    busy = true; waiting = true; error = ''; chips = []
    if (said) msgs.push({ role: 'user', show: said })
    const reply = { role: 'assistant', show: '' }
    msgs.push(reply)
    const mine = msgs[msgs.length - 1] // reactive proxy
    scroll()
    let err
    try {
      await streamPost(path, body, (event, d) => {
        if (event === 'message') {
          waiting = false
          mine.show += (mine.show ? ' ' : '') + d.text
          scroll()
        } else if (event === 'done') {
          endOfChapter = d.end_of_chapter
        } else if (event === 'error') {
          error = d.error
          mine.show = '' // nothing was saved for this reply, so don't keep the partial
        }
      })
    } catch (e) {
      err = e
    }
    if (!mine.show) { msgs.pop(); if (said) msgs.pop(); chips = prev; if (said && path.endsWith('/message')) text = said }
    busy = waiting = false
    if (err) await fail(err)
  }

  const go = (friend) => stream(`/api/books/${book.id}/go`, friend ? { friend } : {}, friend)
  const send = (e) => {
    e.preventDefault()
    const t = text.trim()
    if (!t) return
    text = ''
    if (chips.length) go(t) // answering an opener starts the first burst
    else stream(`/api/books/${book.id}/message`, { text: t }, t)
  }

  async function jump(n) {
    picking = false; error = ''
    try { apply(await post(`/api/books/${book.id}/chapter`, { n })) } catch (e) { fail(e) }
  }
</script>

<div class="chat">
  <header>
    <button class="link" onclick={onback} aria-label="Back to the library">◂ Back</button>
    <button class="prog" onclick={() => (picking = !picking)} aria-expanded={picking}>
      <strong>{title}</strong>
      <span>Ch {chapter} of {chapters}</span>
      <progress max={chapters} value={chapter}></progress>
    </button>
  </header>

  {#if picking}
    <ul class="picker">
      {#each toc as c (c.n)}
        <li><button class="link" onclick={() => jump(c.n)} aria-current={c.n === chapter}>{c.n}. {c.title}</button></li>
      {/each}
    </ul>
  {/if}

  <div class="log" bind:this={log} aria-live="polite">
    {#each msgs as m}
      <p class="bubble {m.role === 'user' ? 'friend' : 'partner'}">
        {#if m.show}{m.show}{:else}<span class="dots" role="status" aria-label="spilling"><i></i><i></i><i></i></span>{/if}
      </p>
    {/each}
  </div>

  <footer>
    {#if error}<p class="err" role="alert">{error}</p>{/if}
    <div class="chips">
      {#each chips as c}
        <button class="chip" disabled={busy} onclick={() => go(c === 'Go on ▸' ? undefined : c)}>{c}</button>
      {/each}
      {#if endOfChapter && chapter < chapters}
        <button class="primary" disabled={busy} onclick={() => jump(chapter + 1)}>Next chapter ▸</button>
      {:else if endOfChapter}
        <p class="whole">That's the whole book! 🫖</p>
        <button class="primary" onclick={onback}>Back to the library</button>
      {:else}
        <button class="primary" disabled={busy} onclick={() => go()}>Go on ▸</button>
      {/if}
    </div>
    <form onsubmit={send}>
      <input bind:value={text} maxlength="1000" placeholder="React or ask anything…" aria-label="Your message" disabled={busy} />
      <button class="primary" disabled={busy || !text.trim()}>Send</button>
    </form>
  </footer>
</div>

<style>
  .chat { display: flex; flex-direction: column; height: 100%; }
  header { display: flex; align-items: center; gap: 4px; padding: 8px; border-bottom: 2px solid var(--line); background: var(--card); }
  .prog { flex: 1; display: grid; grid-template-columns: 1fr auto; gap: 2px 8px; text-align: left; border: 0; background: none; color: var(--ink); border-radius: 12px; padding: 4px 8px; font-weight: 400; }
  .prog strong { font-family: var(--font); }
  .prog span { color: var(--muted); font-size: .9rem; }
  progress { grid-column: 1 / -1; width: 100%; height: 8px; accent-color: var(--pink); }
  .picker { list-style: none; margin: 0; padding: 8px; max-height: 40vh; overflow: auto; background: var(--card); border-bottom: 2px solid var(--line); }
  .picker button { width: 100%; text-align: left; color: var(--ink); }
  .picker [aria-current='true'] { color: var(--pink); }
  .log { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
  .bubble { margin: 0; padding: 10px 14px; max-width: 85%; border-radius: 20px; white-space: pre-wrap; overflow-wrap: anywhere; }
  .partner { background: var(--partner); border: 2px solid var(--line); border-bottom-left-radius: 6px; align-self: flex-start; }
  .friend { background: var(--friend); color: #fff; border-bottom-right-radius: 6px; align-self: flex-end; }
  footer { padding: 8px 12px 12px; background: var(--card); border-top: 2px solid var(--line); }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .whole { margin: 0; align-self: center; font-family: var(--font); }
  .chip { background: #fde7f0; color: #8f1d47; border-color: #8f1d47; }  /* 7.3:1 */
  form { display: flex; gap: 8px; }
  .dots { display: inline-flex; gap: 4px; align-items: center; height: 1.2em; }
  .dots i { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); animation: bob 1s infinite ease-in-out; }
  .dots i:nth-child(2) { animation-delay: .15s; }
  .dots i:nth-child(3) { animation-delay: .3s; }
  @keyframes bob { 0%, 60%, 100% { transform: translateY(0); opacity: .4; } 30% { transform: translateY(-5px); opacity: 1; } }
</style>
