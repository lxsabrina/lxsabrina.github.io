(() => {
  'use strict';
  if (location.origin !== 'https://lxsabrina.github.io') return;
  const byId = id => document.getElementById(id);
  const monitor = byId('pv-monitor');
  const select = byId('pv-path');
  const format = n => n.toLocaleString('en-US');
  const show = (selector, value) => {
    document.querySelectorAll(selector).forEach(el => { el.textContent = value; });
  };
  const initial = new Map();
  function change(id, key, value) {
    if (!initial.has(key)) initial.set(key, value);
    const delta = value - initial.get(key);
    byId(id).textContent = (delta >= 0 ? '+' : '') + format(delta) + ' since first check';
  }

  let pending;
  async function load(path) {
    if (pending) pending.abort();
    const request = pending = new AbortController();
    const timeout = setTimeout(() => request.abort(), 8000);
    if (monitor) {
      byId('pv-refresh').disabled = true;
      byId('pv-status').textContent = 'Checking…';
    }
    try {
      const response = await fetch('https://bsz.saop.cc/api', {
        method: monitor ? 'GET' : 'POST',
        credentials: 'omit',
        referrerPolicy: 'no-referrer',
        cache: 'no-store',
        headers: { 'x-bsz-referer': location.origin + path },
        signal: request.signal
      });
      if (!response.ok) throw Error('Counter unavailable');
      const { success, data } = await response.json();
      if (pending !== request) return;
      if (!success || ![data.site_pv, data.page_pv].every(n => Number.isSafeInteger(n) && n >= 0)) {
        throw Error('Invalid count');
      }
      show('[data-site-pv]', format(data.site_pv));
      show('[data-page-pv]', format(data.page_pv));
      if (monitor) {
        change('site-change', 'site', data.site_pv);
        change('page-change', path, data.page_pv);
        byId('pv-status').textContent = 'Updated ' + new Date().toLocaleTimeString();
      }
    } catch {
      if (monitor && pending === request) {
        byId('pv-status').textContent = 'Update failed. Any displayed counts are from the last check.';
      }
    } finally {
      clearTimeout(timeout);
      if (pending === request) {
        pending = null;
        if (monitor) byId('pv-refresh').disabled = false;
      }
    }
  }

  if (monitor) {
    function choose() {
      select.value = location.hash.slice(1);
      if (!select.value) select.selectedIndex = 0;
      const link = byId('pv-link');
      link.href = link.textContent = select.value;
      show('[data-page-pv]', '—');
      byId('page-change').textContent = '';
      load(select.value);
    }
    select.onchange = () => { location.hash = select.value; };
    window.addEventListener('hashchange', choose);
    byId('pv-refresh').onclick = () => load(select.value);
    setInterval(() => { if (!document.hidden && !pending) load(select.value); }, 60000);
    choose();
  } else {
    const path = new URL(document.querySelector('link[rel="canonical"]').href).pathname;
    if (path === '/404.html' || location.pathname.replace(/index\.html$/, '') !== path) return;
    if (document.prerendering) {
      document.addEventListener('prerenderingchange', () => load(path), { once: true });
    } else {
      load(path);
    }
  }
})();
