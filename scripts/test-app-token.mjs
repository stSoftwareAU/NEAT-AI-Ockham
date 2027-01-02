// Exercise the pinned issuer's shipped bundle with fixture HTTP responses.
import assert from 'node:assert/strict';
import { generateKeyPairSync, webcrypto } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

async function issue(bundle, { statuses = [200], tokenStatuses = [201], client = 'fixture-client', key = true,
                               actor = 'maintainer', token = 'fixture-installation-token', pullRequests = false } = {}) {
  const privateKey = key ? generateKeyPairSync('rsa', {
    modulusLength: 2048, privateKeyEncoding: { type: 'pkcs8', format: 'pem' },
    publicKeyEncoding: { type: 'spki', format: 'pem' },
  }).privateKey : '';
  const requests = [];
  const logs = [];
  const delays = [];
  const processFixture = {
    env: {
      GITHUB_REPOSITORY: 'stSoftwareAU/NEAT-AI-Ockham',
      GITHUB_REPOSITORY_OWNER: 'stSoftwareAU',
      GITHUB_ACTOR: actor,
      'INPUT_CLIENT-ID': client,
      'INPUT_PRIVATE-KEY': privateKey,
      INPUT_REPOSITORIES: 'NEAT-AI-Ockham',
      'INPUT_PERMISSION-CONTENTS': 'write',
      ...(pullRequests ? { 'INPUT_PERMISSION-PULL-REQUESTS': 'write' } : {}),
      'INPUT_SKIP-TOKEN-REVOKE': 'false',
      'INPUT_GITHUB-API-URL': 'https://api.github.com',
      // An unrelated credential must never affect the issuer's result.
      GITHUB_TOKEN: 'ambient-fixture-token',
    },
    stdout: { write: line => logs.push(line) },
    stderr: { write: line => logs.push(line) },
    platform: 'linux', version: 'v24.24.0', versions: { node: '24.24.0' },
    cwd: () => '/fixture',
  };
  const context = {
    module: { exports: {} }, require: createRequire(import.meta.url), process: processFixture,
    Buffer, URL, URLSearchParams, TextEncoder, TextDecoder, AbortController, AbortSignal,
    performance, queueMicrotask, setImmediate, clearImmediate, atob, btoa,
    Request, Response, Headers, ReadableStream, TransformStream, Blob, FormData,
    Event, EventTarget, File, MessageEvent, MessageChannel, MessagePort, Error, TypeError,
    crypto: webcrypto,
    console: Object.fromEntries(['error', 'warn', 'info', 'debug', 'log'].map(
      method => [method, value => logs.push(String(value))],
    )),
    // Advance retry delays immediately; no real waits or network in this test.
    setTimeout: (callback, delay, ...args) => {
      delays.push(delay);
      queueMicrotask(() => callback(...args));
      return { unref() {} };
    },
    clearTimeout() {},
    fetch: async (url, options) => {
      const method = options?.method || 'GET';
      const path = new URL(url).pathname;
      requests.push({ method, path, body: options?.body && JSON.parse(options.body) });
      let status = 200;
      let body;
      if (method === 'GET' && path === '/repos/stSoftwareAU/NEAT-AI-Ockham/installation') {
        status = statuses[Math.min(requests.filter(r => r.method === 'GET').length - 1, statuses.length - 1)];
        if (status === 'network') throw new TypeError('fetch failed');
        body = status === 200 ? { id: 123, app_slug: 'fixture-app' } : { message: 'fixture issuance refused' };
      } else if (method === 'POST' && path === '/app/installations/123/access_tokens') {
        status = tokenStatuses[Math.min(requests.filter(r => r.method === 'POST').length - 1, tokenStatuses.length - 1)];
        body = status === 201 ? { token, expires_at: '2099-01-01T01:00:00Z' } : { message: 'fixture mint refused' };
      } else {
        throw new Error(`Unexpected fixture request: ${method} ${path}`);
      }
      return new Response(JSON.stringify(body), {
        status, headers: { 'content-type': 'application/json', 'x-github-request-id': 'fixture' },
      });
    },
  };
  context.global = context;
  runInNewContext(bundle, context, { filename: 'app-token.cjs', timeout: 5000 });
  await context.module.exports.default;
  assert.ok(!logs.join('').includes(privateKey || 'not-a-key'), 'private key leaked');
  assert.ok(!logs.join('').includes('ambient-fixture-token'), 'ambient token used');
  return { requests, logs: logs.join(''), delays, exitCode: processFixture.exitCode || 0 };
}

test('pinned issuer: scope, fresh issuance, bounded recovery and permanent failure', async t => {
  const bundle = readFileSync(process.argv[2], 'utf8');
  await t.test('contents-only and PR writer scopes; each invocation renews the credential', async () => {
    for (const pullRequests of [false, true]) {
      for (const token of ['fixture-first-token', 'fixture-renewed-token']) {
        const result = await issue(bundle, { token, pullRequests });
        assert.equal(result.exitCode, 0, result.logs);
        assert.deepEqual(result.requests, [
          { method: 'GET', path: '/repos/stSoftwareAU/NEAT-AI-Ockham/installation', body: undefined },
          { method: 'POST', path: '/app/installations/123/access_tokens', body: {
            repositories: ['NEAT-AI-Ockham'],
            permissions: { contents: 'write', ...(pullRequests ? { pull_requests: 'write' } : {}) },
          } },
        ]);
        assert.ok(result.logs.includes(`::set-output name=token::${token}`), result.logs);
      }
    }
  });
  await t.test('transient server and network errors recover', async () => {
    for (const status of [500, 'network']) {
      const result = await issue(bundle, { statuses: [status, 200] });
      assert.equal(result.exitCode, 0, result.logs);
      assert.equal(result.requests.filter(r => r.method === 'GET').length, 2);
      assert.equal(result.requests.at(-1).method, 'POST');
    }
  });
  await t.test('exhausted recovery is a visible failure, without fallback', async () => {
    const result = await issue(bundle, { statuses: [503] });
    assert.equal(result.exitCode, 1);
    assert.equal(result.requests.length, 4);
    assert.ok(result.logs.includes('fixture issuance refused'), result.logs);
    assert.ok(result.logs.includes('::error::'), result.logs);
    assert.ok(!result.logs.includes('::set-output name=token::'), result.logs);
  });
  await t.test('permanent failure does not retry or use an ambient login', async () => {
    const result = await issue(bundle, { statuses: [403] });
    assert.equal(result.exitCode, 1);
    assert.equal(result.requests.length, 1);
    assert.ok(result.logs.includes('fixture issuance refused'), result.logs);
    assert.ok(result.logs.includes('::error::'), result.logs);
  });
  await t.test('installation lookup succeeds before mint recovery or refusal', async () => {
    for (const [tokenStatuses, expectedExit, attempts] of [[[500, 201], 0, 2], [[503], 1, 4], [[403], 1, 1]]) {
      const result = await issue(bundle, { tokenStatuses });
      assert.equal(result.exitCode, expectedExit, result.logs);
      assert.equal(result.requests.filter(r => r.method === 'GET').length, attempts);
      assert.equal(result.requests.filter(r => r.method === 'POST').length, attempts);
      if (expectedExit) {
        assert.ok(result.logs.includes('fixture mint refused'), result.logs);
        assert.ok(result.logs.includes('::error::'), result.logs);
        assert.ok(!result.logs.includes('::set-output name=token::'), result.logs);
      }
    }
  });
  await t.test('missing configuration fails before HTTP', async () => {
    for (const actor of ['maintainer', 'dependabot[bot]']) {
      for (const options of [{ client: '' }, { key: false }]) {
        const result = await issue(bundle, { ...options, actor });
        assert.equal(result.exitCode, 1);
        assert.deepEqual(result.requests, []);
        assert.ok(result.logs.includes('must be set to a non-empty string'), result.logs);
      }
    }
  });
});
