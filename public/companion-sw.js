/**
 * Service Worker proxy for the Text Extract AI Companion app.
 *
 * Intercepts requests to /companion/* and proxies them to the local
 * Electron companion server on 127.0.0.1. This solves mixed-content
 * (HTTPS→HTTP) and CORS issues when the web app runs on a production domain.
 *
 * WebSocket connections cannot be proxied by service workers — the page
 * connects directly to ws://127.0.0.1:{port}/ws for real-time events.
 */

const DEFAULT_PORT = 32189;
const MAX_PORT = 32199;

let companionPort = DEFAULT_PORT;

// Listen for port configuration from the main thread
self.addEventListener('message', (event) => {
  if (event.data?.type === 'SET_COMPANION_PORT') {
    companionPort = event.data.port;
  }
});

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);

  if (!url.pathname.startsWith('/companion/')) {
    return; // Let default handler process it
  }

  const targetPath = url.pathname.replace('/companion', '');
  const targetUrl = `http://127.0.0.1:${companionPort}${targetPath}${url.search}`;

  event.respondWith(
    proxyToCompanion(event.request, targetUrl)
  );
});

async function proxyToCompanion(originalRequest, targetUrl) {
  try {
    const init = {
      method: originalRequest.method,
      headers: new Headers(originalRequest.headers),
    };

    // Forward body for non-GET requests
    if (originalRequest.method !== 'GET' && originalRequest.method !== 'HEAD') {
      init.body = await originalRequest.arrayBuffer();
    }

    const response = await fetch(targetUrl, init);

    // Clone the response with permissive CORS headers
    const headers = new Headers(response.headers);
    headers.set('Access-Control-Allow-Origin', '*');

    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  } catch {
    // Companion is not running or unreachable
    return new Response(
      JSON.stringify({ error: 'companion_unavailable' }),
      {
        status: 503,
        headers: { 'Content-Type': 'application/json' },
      }
    );
  }
}
