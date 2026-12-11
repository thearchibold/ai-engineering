<script>
  import { get } from './api.js'
  import Join from './Join.svelte'
  import Library from './Library.svelte'
  import Chat from './Chat.svelte'

  let me = $state(null)
  let ready = $state(false)
  let book = $state(null)

  get('/api/me').then((m) => (me = m)).catch(() => {}).finally(() => (ready = true))
</script>

{#if !ready}
  <p class="screen">…</p>
{:else if !me}
  <Join onjoin={(m) => (me = m)} />
{:else if book}
  <Chat {book} onback={() => (book = null)} onexpired={() => { me = null; book = null }} />
{:else}
  <Library {me} onopen={(b) => (book = b)} onexpired={() => (me = null)} />
{/if}
