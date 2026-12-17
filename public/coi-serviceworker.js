/*! coi-serviceworker for HK Traffic Vision — enables SharedArrayBuffer / multi-core WASM on static hosts like GitHub Pages */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => {
    self.skipWaiting()
  })

  self.addEventListener('activate', (event) => {
    event.waitUntil(self.clients.claim())
  })

  self.addEventListener('fetch', (event) => {
    const req = event.request
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') {
      return
    }
    const url = req.url || ''
    if (!url.startsWith('http://') && !url.startsWith('https://')) {
      return
    }

    event.respondWith(
      fetch(req)
        .then((response) => {
          if (!response || response.status === 0) {
            return response
          }
          const headers = new Headers(response.headers)
          headers.set('Cross-Origin-Embedder-Policy', 'credentialless')
          headers.set('Cross-Origin-Opener-Policy', 'same-origin')
          if (!headers.has('Cross-Origin-Resource-Policy')) {
            headers.set('Cross-Origin-Resource-Policy', 'cross-origin')
          }
          return new Response(response.body, {
            status: response.status,
            statusText: response.statusText,
            headers,
          })
        })
        .catch((err) => {
          console.warn('[coi-sw] fetch failed:', err)
          return fetch(req)
        }),
    )
  })
} else {
  ;(function () {
    const RELOAD_FLAG = 'hk_coi_reloaded_v1'
    if (window.crossOriginIsolated) {
      try {
        sessionStorage.removeItem(RELOAD_FLAG)
      } catch {
        // Ignore storage errors
      }
      return
    }
    if (!window.isSecureContext || !('serviceWorker' in navigator)) {
      return
    }

    const reloadOnce = () => {
      try {
        if (sessionStorage.getItem(RELOAD_FLAG)) return
        sessionStorage.setItem(RELOAD_FLAG, '1')
      } catch {
        // Proceed without storage guard
      }
      window.location.reload()
    }

    navigator.serviceWorker
      .register('./coi-serviceworker.js')
      .then((reg) => {
        if (reg.active && !navigator.serviceWorker.controller) {
          reloadOnce()
          return
        }
        reg.addEventListener('updatefound', () => {
          const nw = reg.installing
          if (!nw) return
          nw.addEventListener('statechange', () => {
            if (nw.state === 'activated' && !window.crossOriginIsolated) {
              reloadOnce()
            }
          })
        })
      })
      .catch((err) => {
        console.warn('[coi-sw] registration skipped:', err)
      })

    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (!window.crossOriginIsolated) {
        reloadOnce()
      }
    })
  })()
}
