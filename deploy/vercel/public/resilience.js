/* Bounded retries for read-only diagnosis; never substitute a saved result. */
async function motorRequest(url, options = {}) {
  const transient = new Set([408, 429, 500, 502, 503, 504]);
  for (let attempt = 0; attempt < 3; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 25000);
    let response;
    try {
      response = await fetch(url, {...options, signal: controller.signal});
      // Include body download in the timeout and present hosting error pages clearly.
      const body = await response.text();
      let payload;
      try { payload = JSON.parse(body); }
      catch { throw new Error('The hosting service is temporarily unavailable. Please try again shortly.'); }
      if (transient.has(response.status)) {
        if (attempt === 2) throw new Error(response.status === 429
          ? 'The service is busy or has reached a hosting limit. Please try again later.'
          : 'The model service is temporarily unavailable. Please try again shortly.');
      } else {
        return {ok: response.ok, status: response.status, json: async () => payload};
      }
    } catch (error) {
      if (attempt === 2) {
        if (error.name === 'AbortError') throw new Error('The service took too long to respond. Please try again.');
        if (error instanceof TypeError) throw new Error('Cannot reach the service. Check your internet connection and try again.');
        throw error;
      }
    } finally { clearTimeout(timer); }
    const retryAfter = Number(response?.headers.get('Retry-After'));
    await new Promise(resolve => setTimeout(resolve, Number.isFinite(retryAfter) && retryAfter > 0
      ? Math.min(retryAfter * 1000, 5000) : 800 * (attempt + 1)));
  }
}
