/* Chat bubble for any website. One line before </body>:

     <script src="https://<agent server>/widget.js" data-tenant="<tenant>" defer></script>

   Optional: data-title="Chat with us", data-color="#0b1b31" (button and your messages),
   data-greeting="Hi! Ask us anything." The agent server is wherever this file came from.
   Everything lives in a shadow root, so the site's CSS and the widget's never mix. */
(() => {
  const me = document.currentScript || document.querySelector("script[data-tenant][src*='widget.js']");
  if (!me || window.__chatWidget) return;
  window.__chatWidget = true;
  const { tenant, title = "Chat with us", color = "#1f5fbf",
          greeting = "Hi! Ask us anything. Replies can take a little while." } = me.dataset;
  const server = new URL(me.src).origin;
  const key = "customer:" + tenant;  // one id per tenant, as in chat.html

  // Made on the first message, not on page load: visitors who never chat get nothing stored.
  const customer = () => {
    let id; try { id = localStorage.getItem(key); } catch {}
    if (!id) {
      id = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
      try { localStorage.setItem(key, id); } catch {}
    }
    return id;
  };

  const host = document.createElement("div");
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
<style>
  :host { all: initial; --c: ${CSS.supports("color", color) ? color : "#1f5fbf"}; }
  * { box-sizing: border-box; font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  .open { position: fixed; right: 20px; bottom: 20px; z-index: 2147483000; width: 56px; height: 56px;
          border: 0; border-radius: 50%; background: var(--c); color: #fff; cursor: pointer;
          box-shadow: 0 4px 16px rgba(0,0,0,.25); display: grid; place-items: center; }
  .panel { position: fixed; right: 20px; bottom: 88px; z-index: 2147483000; width: 360px; height: 520px;
           max-height: calc(100dvh - 108px); display: flex; flex-direction: column; background: #fff;
           color: #1c1f24; border-radius: 12px; overflow: hidden; box-shadow: 0 8px 32px rgba(0,0,0,.25); }
  .panel[hidden] { display: none; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 12px 16px;
           background: var(--c); color: #fff; font-weight: 600; }
  header button { background: none; border: 0; color: inherit; font-size: 22px; line-height: 1; cursor: pointer; padding: 4px; }
  .log { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; padding: 12px; background: #f6f7f9; }
  .msg { max-width: 85%; margin: 0; padding: 8px 12px; border-radius: 12px; background: #fff;
         border: 1px solid #dde1e6; white-space: pre-wrap; overflow-wrap: anywhere; }
  .me { align-self: flex-end; background: var(--c); color: #fff; border-color: var(--c); }
  .note { align-self: center; max-width: 100%; background: none; border: 0; color: #5d6470; font-size: 13px; text-align: center; }
  form { display: flex; gap: 8px; padding: 10px; border-top: 1px solid #dde1e6; }
  input { flex: 1; min-width: 0; padding: 10px 12px; color: inherit; background: #fff; border: 1px solid #dde1e6; border-radius: 8px; }
  form button { padding: 10px 14px; border: 0; border-radius: 8px; background: var(--c); color: #fff; cursor: pointer; }
  form button:disabled { opacity: .6; cursor: wait; }
  :focus-visible { outline: 2px solid var(--c); outline-offset: 2px; }
  @media (max-width: 480px) {
    .panel { inset: 0; width: auto; height: auto; max-height: none; border-radius: 0; }
  }
</style>
<button class="open" aria-expanded="false" aria-controls="panel">
  <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
       stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
</button>
<section class="panel" id="panel" role="dialog" hidden>
  <header><span></span><button class="close" aria-label="Close chat">×</button></header>
  <div class="log" role="log" aria-live="polite"><p class="msg note"></p></div>
  <form>
    <input aria-label="Your message" autocomplete="off" maxlength="2000" placeholder="Type your message…" required>
    <button>Send</button>
  </form>
</section>`;
  const $ = (s) => root.querySelector(s);
  const open = $(".open"), panel = $(".panel"), log = $(".log"), form = $("form"),
        text = $("input"), send = $("form button");
  // Set as text, never parsed as HTML.
  $("header span").textContent = title;
  open.setAttribute("aria-label", title); panel.setAttribute("aria-label", title);
  $(".note").textContent = greeting;

  const toggle = (show) => {
    panel.hidden = !show;
    open.setAttribute("aria-expanded", show);
    show ? text.focus() : open.focus();
  };
  open.onclick = () => toggle(panel.hidden);
  $(".close").onclick = () => toggle(false);
  panel.addEventListener("keydown", (e) => e.key === "Escape" && toggle(false));

  const add = (cls, words) => {
    const p = document.createElement("p"); p.className = "msg " + cls; p.textContent = words;
    log.appendChild(p); log.scrollTop = log.scrollHeight; return p;
  };
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = text.value.trim(); if (!message) return;
    add("me", message); text.value = ""; send.disabled = true;
    const waiting = add("note", "Typing…");
    try {
      const r = await fetch(`${server}/${tenant}/chat`, { method: "POST", body: JSON.stringify({ message }),
        headers: { "Content-Type": "application/json", "X-Customer": customer() } });
      const data = await r.json();
      waiting.remove();
      add(r.ok ? "" : "note", r.ok ? data.reply : data.error);
    } catch {
      waiting.remove(); add("note", "Couldn't reach the assistant. Please try again.");
    } finally { send.disabled = false; text.focus(); }
  });

  document.body.appendChild(host);
})();
