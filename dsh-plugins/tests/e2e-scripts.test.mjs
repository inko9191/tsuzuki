// The dsh end-to-end scripts (readiness test 2026-10-23, R17): they stop with a clear message when the dsh runtime is
// missing, before writing anything, and keep their output out of the committed results/ unless asked.
import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const engine = fileURLToPath(new URL('../..', import.meta.url))

describe('dsh e2e scripts', () => {
  for (const [script, label] of [['run-memory.sh', 'memory_e2e'], ['run-working-memory.sh', 'working_memory_e2e']]) {
    it(`${script} fails loudly without the dsh runtime and writes under build/ by default`, () => {
      const path = fileURLToPath(new URL(`./dsh-e2e/${script}`, import.meta.url))
      const version = '0.0.0-not-installed'
      const run = spawnSync('bash', [path, version, '18999'], { encoding: 'utf8', env: { ...process.env, E2E_OUT_DIR: '' } })
      assert.equal(run.status, 2, run.stderr)
      assert.match(run.stderr, /dsh runtime 0\.0\.0-not-installed not found: .*build\/dsh-runtime\/0\.0\.0-not-installed/)
      assert.ok(!existsSync(`${engine}/results/dsh/${label}_${version}`))
      assert.ok(!existsSync(`${engine}/build/dsh-e2e/${label}_${version}`), 'nothing is written before the check')
      const text = readFileSync(path, 'utf8')
      assert.match(text, /out_dir="\$\{E2E_OUT_DIR:-\$engine\/build\/dsh-e2e\}"/)
      assert.doesNotMatch(text, /^out="\$engine\/results/m)
    })
  }
})

describe('desktop installer (2026-12 audit)', () => {
  // Runs only as far as its checks: DSH_HOME points nowhere, so even a URL that passes stops before anything is built,
  // backed up or written (at the running app, the missing app CLI, or the missing profile).
  const script = fileURLToPath(new URL('../scripts/install-desktop.sh', import.meta.url))
  const run = url => spawnSync('bash', [script, 'llamacpp', url], { encoding: 'utf8', env: { ...process.env, DSH_HOME: '/nonexistent-dsh-home' } })
  it('takes only an embedding URL on this machine, checked by URL parsing', { skip: process.platform === 'win32' && 'bash script for macOS' }, () => {
    for (const [url, why] of [['http://127.0.0.1:8291@example.com/v1', /user name or password/], ['http://evil.example:8291/v1', /not this machine/],
      ['http://127.0.0.1:8291/v1\nmalicious: true', /line break/], ['ftp://127.0.0.1/v1', /not http/], ['not a url', /not a URL/]]) {
      const r = run(url)
      assert.equal(r.status, 1, url)
      assert.match(r.stderr, /the embedding URL must be on this machine/, url)
      assert.match(r.stderr, why, url)
    }
    for (const url of ['http://127.0.0.1:8291/v1', 'http://localhost:8291/v1', 'http://[::1]:8291/v1']) {
      const r = run(url)
      assert.equal(r.status, 1, 'stopped by a later check')
      assert.doesNotMatch(r.stderr, /embedding URL/, url)
    }
    const text = readFileSync(script, 'utf8')
    assert.match(text, /baseUrl: \$\(yaml_quote "\$embed_url"\)/, 'the URL is written quoted')
    assert.match(text, /step npx -y pnpm@10\.26\.1 install --frozen-lockfile\nstep npx -y pnpm@10\.26\.1 run build/, 'dependencies before the build')
  })
})
