<script>
  import { get, post } from './api.js'
  let { onjoin } = $props()
  let code = $state('')
  let name = $state('')
  let error = $state('')
  let busy = $state(false)

  async function submit(e) {
    e.preventDefault()
    busy = true
    error = ''
    try {
      await post('/api/join', { code, name })
      onjoin(await get('/api/me'))
    } catch (err) {
      error = err.status === 403 ? 'Hmm, that code is wrong.' : err.status === 422 ? 'Pick a name: 1-30 characters, no colons.' : 'Could not join, try again.'
    } finally {
      busy = false
    }
  }
</script>

<form class="screen join" onsubmit={submit}>
  <h1>Spill 🫖</h1>
  <p class="tag">Your best friend is dying to tell you about this book.</p>
  <label for="code">Invite code</label>
  <input id="code" bind:value={code} autocomplete="off" autocapitalize="off" required />
  <label for="name">Your name</label>
  <input id="name" bind:value={name} autocomplete="nickname" maxlength="30" required />
  {#if error}<p class="err" role="alert">{error}</p>{/if}
  <p><button class="primary" disabled={busy}>Join</button></p>
</form>

<style>
  .join { padding-top: 14vh; }
  h1 { font-size: 3rem; color: var(--pink); }
  .tag { color: var(--muted); font-size: 1.1rem; }
</style>
