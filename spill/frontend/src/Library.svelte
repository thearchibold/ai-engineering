<script>
  import { get, post } from './api.js'
  let { me, onopen, onexpired } = $props()
  let books = $state([])
  let requests = $state([])
  let title = $state('')
  let note = $state('')
  let msg = $state('')

  const fail = (e) => (e.status === 401 ? onexpired() : (msg = 'Something went wrong, try again.'))
  get('/api/books').then((b) => (books = b)).catch(fail)
  const loadRequests = () => me.admin && get('/api/requests').then((r) => (requests = r)).catch(fail)
  loadRequests()

  async function request(e) {
    e.preventDefault()
    msg = ''
    try {
      await post('/api/requests', { title, note })
      title = note = ''
      msg = 'Requested! 💌'
      loadRequests()
    } catch (err) { fail(err) }
  }
</script>

<main class="screen">
  <h1>📚 The Library</h1>
  <p class="hi">Hi {me.name}!</p>
  <ul class="books">
    {#each books as b (b.id)}
      <li>
        <button class="book" onclick={() => onopen(b)}>
          <span class="t">{b.title}<small>{b.author}</small></span>
          <span class="badge">{b.chapter > 1 ? `Ch ${b.chapter} ▸` : 'new'}</span>
        </button>
      </li>
    {:else}
      <li class="muted">No books yet.</li>
    {/each}
  </ul>

  <form onsubmit={request}>
    <h2>+ Request a book</h2>
    <label for="rt">Title</label>
    <input id="rt" bind:value={title} maxlength="200" required />
    <label for="rn">Note (optional)</label>
    <input id="rn" bind:value={note} maxlength="500" />
    {#if msg}<p class="err" role="status">{msg}</p>{/if}
    <p><button class="primary">Send request</button></p>
  </form>

  {#if me.admin}
    <h2>Requests</h2>
    <ul class="reqs">
      {#each requests as r}
        <li><b>{r.title}</b> from {r.name}{r.note ? ` — ${r.note}` : ''}</li>
      {:else}
        <li class="muted">None yet.</li>
      {/each}
    </ul>
  {/if}
</main>

<style>
  h1 { color: var(--pink); }
  .hi, .muted { color: var(--muted); }
  ul { list-style: none; padding: 0; margin: 16px 0; }
  .books li { margin-bottom: 10px; }
  .book { width: 100%; display: flex; justify-content: space-between; align-items: center; text-align: left; border-radius: 20px; border-color: var(--line); background: var(--card); color: var(--ink); padding: 12px 16px; min-height: 64px; }
  .t { font-family: var(--font); font-size: 1.15rem; display: flex; flex-direction: column; }
  small { font-family: var(--body); font-weight: 400; color: var(--muted); }
  .badge { background: var(--pink); color: var(--pink-ink); border-radius: 999px; padding: 4px 12px; white-space: nowrap; }
  form { background: var(--card); border-radius: 20px; padding: 4px 16px 8px; }
  h2 { margin-top: 16px; font-size: 1.2rem; }
  .reqs li { padding: 6px 0; border-bottom: 1px solid var(--line); }
</style>
