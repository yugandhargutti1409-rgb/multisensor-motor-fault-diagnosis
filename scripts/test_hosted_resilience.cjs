const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = fs.readFileSync('deploy/vercel/public/resilience.js', 'utf8');
async function check(sequence, expectedCalls, expectedError) {
  let calls = 0;
  const context = vm.createContext({AbortController, Set, Error, TypeError, Number, Promise,
    setTimeout: (callback, ms) => { if (ms !== 25000) queueMicrotask(callback); return 1; },
    clearTimeout: () => {},
    fetch: async () => {
      const step = sequence[Math.min(calls++, sequence.length - 1)];
      if (step === 'network') throw new TypeError('network');
      if (step === 'timeout') {const e = new Error('timeout'); e.name = 'AbortError'; throw e;}
      return {ok: step.status < 400, status: step.status,
        headers: {get: () => null}, text: async () => step.body};
    }});
  vm.runInContext(source, context);
  const request = vm.runInContext('motorRequest', context);
  if (expectedError) await assert.rejects(request('/api/diagnose'), expectedError);
  else { const result = await request('/api/diagnose'); assert.equal(result.status, sequence.at(-1).status); }
  assert.equal(calls, expectedCalls);
}
(async () => {
  const good = {status:200,body:'{"ok":true}'};
  await check([{status:503,body:'{"error":"busy"}'},good],2);
  await check([{status:503,body:'<html>Unavailable</html>'},good],2);
  await check([{status:400,body:'{"error":"invalid input"}'}],1);
  await check(['network',good],2);
  await check(['network'],3,/Cannot reach/);
  await check(['timeout'],3,/too long/);
  await check([{status:429,body:'{}'}],3,/hosting limit/);
  console.log('7 hosted resilience checks passed');
})().catch(error => {console.error(error);process.exitCode=1;});
