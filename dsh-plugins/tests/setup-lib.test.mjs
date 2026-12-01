// The parts of scripts/setup.mjs that can be tested on their own (scripts/setup-lib.mjs, scripts/setup-text.mjs).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdtempSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { autostartPlan, changesSince, displayWidth, fetchToPart, formatReport, hermesInstalls, labeled, language, listDevices, newer,
  parseAutostart, parseTarget, pollUntil, refreshPlugin, sanitize, stableNode, systemdArg, withNodeOnPath } from '../../scripts/setup-lib.mjs'
import { TEXT } from '../../scripts/setup-text.mjs'

test('setup text: English and Japanese have the same keys', () => {
  const shape = o => Object.entries(o).map(([k, v]) => v && typeof v === 'object' ? `${k}{${shape(v)}}` : `${k}:${typeof v}`).sort().join(',')
  assert.equal(shape(TEXT.ja), shape(TEXT.en))
  for (const lang of ['en', 'ja']) assert.match(TEXT[lang].help('9.9.9'), /9\.9\.9[\s\S]*--for chat\|mcp\|hermes\|app[\s\S]*--report/)
})

test('setup: the menu takes words or their first letters, never the old numbers', () => {
  assert.deepEqual(parseTarget('chat'), { target: 'chat' })
  assert.deepEqual(parseTarget(' MCP '), { target: 'mcp' })
  assert.deepEqual(parseTarget('h'), { target: 'hermes' })
  assert.deepEqual(parseTarget('a'), { target: 'app' })
  assert.deepEqual(parseTarget('2'), { error: 'number' })
  assert.deepEqual(parseTarget(''), { error: 'empty' })
  assert.deepEqual(parseTarget('chats'), { error: 'unknown' })
})

test('setup: language from --lang, else from the system', () => {
  assert.equal(language('ja', {}), 'ja')
  assert.equal(language(undefined, { LANG: 'ja_JP.UTF-8' }), 'ja')
  assert.equal(language('en', { LANG: 'ja_JP.UTF-8' }), 'en')
  assert.equal(language(undefined, { LANG: 'de_DE.UTF-8' }), 'en')
})

// Paths with spaces, an ampersand, quotes, $ and % must survive every format unchanged.
const odd = { node: '/Users/a b/.node $HOME/bin/node', serverJs: '/Users/a b/tsuzuki & co/lib/server.js', config: "/Users/a b/.tsu'zuki/config.json",
  log: '/Users/a b/100%/sidecar.log' }

test('autostart (macOS): a LaunchAgent with every argument XML-escaped, restarted only after a crash', () => {
  const plan = autostartPlan({ os: 'darwin', home: '/Users/a b', uid: 501, ...odd })
  assert.equal(plan.path, '/Users/a b/Library/LaunchAgents/io.github.inko9191.tsuzuki.plist')
  assert.match(plan.content, /<string>\/Users\/a b\/tsuzuki &amp; co\/lib\/server\.js<\/string>/)
  assert.match(plan.content, /<string>\/Users\/a b\/\.tsu&apos;zuki\/config\.json<\/string>/)
  assert.match(plan.content, /<key>KeepAlive<\/key><dict><key>SuccessfulExit<\/key><false\/><\/dict>/)
  assert.deepEqual(plan.on.at(-1), ['launchctl', ['bootstrap', 'gui/501', plan.path]])
  if (process.platform === 'darwin') {
    const file = join(mkdtempSync(join(tmpdir(), 'plist-')), 'x.plist')
    writeFileSync(file, plan.content)
    const lint = spawnSync('plutil', ['-lint', file], { encoding: 'utf8' })
    assert.equal(lint.status, 0, lint.stdout + lint.stderr)
    const args = JSON.parse(spawnSync('plutil', ['-extract', 'ProgramArguments', 'json', '-o', '-', file], { encoding: 'utf8' }).stdout)
    assert.deepEqual(args, [odd.node, odd.serverJs, '--config', odd.config, '--log', odd.log])
  }
})

test('autostart (Linux): a systemd user unit; quotes, backslashes, % and $ escaped', () => {
  const plan = autostartPlan({ os: 'linux', home: '/home/a b', xdgConfigHome: '', ...odd })
  assert.equal(plan.path, '/home/a b/.config/systemd/user/tsuzuki.service')
  assert.equal(systemdArg('a "b" \\ 100% $HOME'), '"a \\"b\\" \\\\ 100%% $$HOME"')
  const exec = /^ExecStart=(.*)$/m.exec(plan.content)[1]
  assert.equal(exec, [odd.node, odd.serverJs, '--config', odd.config, '--log', odd.log].map(systemdArg).join(' '))
  assert.match(plan.content, /^Restart=on-failure$/m)
  // Enabled, then restarted: a server already running (an older unit or version) is replaced too (2026-12 audit).
  assert.deepEqual(plan.on.slice(1), [['systemctl', ['--user', 'enable', 'tsuzuki.service']], ['systemctl', ['--user', 'restart', 'tsuzuki.service']]])
  // $XDG_CONFIG_HOME, where systemd looks for user units when it is set (a relative value is not valid there).
  assert.equal(autostartPlan({ os: 'linux', home: '/home/a', xdgConfigHome: '/data/cfg', ...odd }).path, '/data/cfg/systemd/user/tsuzuki.service')
  assert.equal(autostartPlan({ os: 'linux', home: '/home/a', xdgConfigHome: 'cfg', ...odd }).path, '/home/a/.config/systemd/user/tsuzuki.service')
})

test('autostart (Windows): a hidden start from the Startup folder', () => {
  const plan = autostartPlan({ os: 'win32', home: 'C:\\Users\\a b', appData: 'C:\\Users\\a b\\AppData\\Roaming',
    node: 'C:\\Program Files\\nodejs\\node.exe', serverJs: 'C:\\x y\\server.js', config: 'C:\\c\\config.json', log: 'C:\\c\\sidecar.log' })
  assert.match(plan.path, /AppData.Roaming.Microsoft.Windows.Start Menu.Programs.Startup.tsuzuki\.vbs$/)
  assert.equal(plan.encoding, 'utf16le', 'Windows Script Host reads UTF-16 with a BOM, not UTF-8')
  assert.ok(plan.content.includes('.Run """C:\\Program Files\\nodejs\\node.exe"" ""C:\\x y\\server.js"" ""--config"" ""C:\\c\\config.json"" ""--log"" ""C:\\c\\sidecar.log""", 0, False'),
    plan.content)
})

test('report: home folder and user name taken out, table cells escaped, failures reported', () => {
  assert.equal(sanitize('/home/kenji/x and kenji', '/home/kenji', 'kenji'), '~/x and <user>')
  // Windows: the folder in a stack trace's file URL and with forward slashes, the name in another case.
  const win = 'at file:///C:/Users/Taro/tsuzuki/x.js and C:/Users/Taro/y and C:\\Users\\Taro\\z by TARO'
  const cleaned = sanitize(win, 'C:\\Users\\Taro', 'Taro')
  assert.doesNotMatch(cleaned, /taro/i)
  assert.match(cleaned, /~\/tsuzuki\/x\.js and ~\/y and ~\\z by <user>$/)
  // A short Japanese name, also percent-encoded in a URL; a short ASCII name only inside paths.
  const ja = sanitize('/Users/平方/a file:///Users/%E5%B9%B3%E6%96%B9/b 平方さん', '/Users/平方', '平方')
  assert.doesNotMatch(ja, /平方|%E5%B9%B3/i)
  assert.match(ja, /^~\/a .*\/b <user>さん$/)
  assert.equal(sanitize('/srv/al/x and also al', '/home/al', 'al'), '/srv/<user>/x and also al')
  const text = formatReport({ version: '0.2.0 (abc1234)', llama: 'version: 6912\r\n | built with clang', setup: '--for app, quick',
    machine: { os: 'Ubuntu 24.04', cpu: 'Ryzen (16 threads)', memory: '32 GB', gpu: 'RTX 3060', node: 'v22.19.0' },
    steps: [{ what: 'memory server started', ok: true, seconds: 0.84 }, { what: 'facts', ok: false }], devices: ['using device CUDA0'],
    error: 'fact extraction did not work within 300 s.\nlog tail' })
  assert.match(text, /\| tsuzuki \| 0\.2\.0 \(abc1234\) \|/)
  assert.match(text, /\| llama\.cpp \| version: 6912 \\\| built with clang \|/)
  assert.match(text, /\| Result \| ✗ stopped: fact extraction did not work within 300 s\. \|/)
  assert.match(text, /- ✓ memory server started \(0\.8 s\)\n- ✗ facts/)
  assert.match(text, /```\nusing device CUDA0\n```/)
})

test('report: the devices llama-server lists', () => {
  assert.deepEqual(listDevices('ggml_cuda_init: found 1 CUDA devices\nAvailable devices:\n  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)\n  Vulkan0: x\n\n'),
    ['CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)', 'Vulkan0: x'])
  assert.deepEqual(listDevices('error: invalid argument: --list-devices'), [])
})

test('demo text: wrapped by display width, Japanese by characters, continuation under the text', () => {
  assert.equal(displayWidth('三味線 ab'), 9)
  const en = labeled('AI:', 'You are learning the shamisen, and your teacher is Ms. Sato. '.repeat(2), { width: 40 })
  for (const line of en.split('\n')) assert.ok(displayWidth(line) <= 40, line)
  assert.match(en, /^    AI: You are learning the shamisen,\n        and your teacher/)
  const ja = labeled('あなた:', '最近、三味線を習い始めたんだ。先生は佐藤さん。今度の発表会で弾く曲も決まった。', { width: 40 })
  const lines = ja.split('\n')
  assert.ok(lines.length > 1)
  // A comma or full stop may hang past the width rather than start the next line.
  for (const line of lines) assert.ok(displayWidth(line) <= 40 || (displayWidth(line) <= 42 && /[、。」）！？]$/.test(line)), line)
  assert.ok(lines[1].startsWith(' '.repeat(displayWidth('    あなた: '))))
  assert.ok(!/^\s*[、。]/.test(lines[1].trimStart().slice(0, 1)), 'no line starts with a comma or a full stop')
})

test('update: versions compared by number; the CHANGELOG sections after the installed one', () => {
  assert.equal(newer('0.10.0', '0.9.9'), true)
  assert.equal(newer('0.2.0', '0.2.0'), false)
  const log = '# Changelog\n\n## 0.3.0 (2026-12-01)\n- c\n\n## 0.2.0 (2026-10-28)\n- b\n\n## 0.1.0 (2026-10-25)\n- a\n'
  assert.deepEqual(changesSince(log, '0.1.0'), ['## 0.3.0 (2026-12-01)\n- c', '## 0.2.0 (2026-10-28)\n- b'])
  assert.deepEqual(changesSince(log, '0.3.0'), [])
})

test('one version everywhere: the package, the memory server, the Hermes plugin', async () => {
  const { readFileSync } = await import('node:fs')
  const pkg = JSON.parse(readFileSync(new URL('../packages/tsuzuki/package.json', import.meta.url), 'utf8')).version
  const { VERSION } = await import('../packages/tsuzuki/lib/server.js')
  const hermes = /^version: (\S+)$/m.exec(readFileSync(new URL('../../integrations/hermes/tsuzuki/plugin.yaml', import.meta.url), 'utf8'))[1]
  assert.deepEqual([VERSION, hermes], [pkg, pkg])
})

test('stable node: the PATH entry that is this node (not a versioned Homebrew Cellar path), else the given one', { skip: process.platform === 'win32' && 'symlinks need privileges on Windows' }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'node-path-'))
  symlinkSync(process.execPath, join(dir, 'node'))
  assert.equal(stableNode(process.execPath, `/nonexistent:${dir}`), join(dir, 'node'))
  assert.equal(stableNode(process.execPath, '/nonexistent'), process.execPath)
})

test('memory.mjs: says that Node is too old before it loads the built code (as setup.mjs does)', () => {
  const script = fileURLToPath(new URL('../../scripts/memory.mjs', import.meta.url))
  const dir = mkdtempSync(join(tmpdir(), 'node-version-'))
  // Node 20 as the script sees it: the check must stop it with the setup's message, not a syntax or module error.
  const old = join(dir, 'old-node.mjs')
  writeFileSync(old, "Object.defineProperty(process, 'versions', { value: { ...process.versions, node: '20.11.1' } })\n")
  const stopped = spawnSync(process.execPath, ['--import', pathToFileURL(old).href, script, '--lang', 'en', 'status'], { encoding: 'utf8' })
  assert.equal(stopped.status, 1)
  assert.match(stopped.stderr, /Node 20\.11\.1 is too old: tsuzuki needs Node 22 \(22\.19 or later\) or 24\+/)
  const ja = spawnSync(process.execPath, ['--import', pathToFileURL(old).href, script, '--lang=ja', 'status'], { encoding: 'utf8' })
  assert.match(ja.stderr, /Node 20\.11\.1 は古すぎます/)
  // This Node runs it.
  const help = spawnSync(process.execPath, [script, '--lang', 'en', 'help'], { encoding: 'utf8' })
  assert.equal(help.status, 0, help.stderr)
  assert.match(help.stdout, /^Usage: node scripts\/memory\.mjs/)
})

// -- 2026-12 audit: downloads, waiting, PATH, --autostart, --update and Hermes ---------------------------------------

import { createServer } from 'node:http'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, statSync } from 'node:fs'

/** A file server for one file, with Range support; `mode` changes how it misbehaves. */
async function fileServer(file, mode = { }) {
  const seen = []
  const server = createServer((req, res) => {
    const range = /^bytes=(\d+)-$/.exec(req.headers.range ?? '')
    seen.push(req.headers.range ?? null)
    if (mode.cut && !range) {  // part of the file, and a clean end (no length given: nothing tells the client it is short)
      res.writeHead(200)
      return res.end(file.subarray(0, mode.cut))
    }
    if (mode.drop && !range) {  // part of the file, then the connection breaks
      res.writeHead(200, { 'content-length': file.length })
      res.write(file.subarray(0, mode.drop))
      return setTimeout(() => res.destroy(), 50)
    }
    if (range && mode.status416) { res.writeHead(416); return res.end() }
    if (range) {
      const from = mode.wrongStart ?? Number(range[1])
      res.writeHead(206, { 'content-range': `bytes ${from}-${file.length - 1}/${mode.wrongTotal ?? file.length}`, 'content-length': file.length - from })
      return res.end(file.subarray(from))
    }
    res.writeHead(200, { 'content-length': file.length })
    res.end(file)
  })
  await new Promise(r => server.listen(0, '127.0.0.1', r))
  return { url: `http://127.0.0.1:${server.address().port}/model.gguf`, seen, close: () => new Promise(r => { server.closeAllConnections(); server.close(r) }) }
}

test('download: resumes a .part; keeps it when the connection closes early; a wrong range or 416 starts over', async () => {
  const file = Buffer.from(Array.from({ length: 300_000 }, (_, k) => k % 251))
  const digest = createHash('sha256').update(file).digest('hex')
  const dir = mkdtempSync(join(tmpdir(), 'download-'))
  const hash = path => createHash('sha256').update(readFileSync(path)).digest('hex')

  // An answer that ends after 100 000 bytes: the .part stays, and the error says it can go on.
  let s = await fileServer(file, { cut: 100_000 })
  const part = join(dir, 'a.part')
  try {
    await assert.rejects(fetchToPart({ url: s.url, part, size: file.length }), e => e.resumable === true && /closed after 100000 of 300000 bytes/.test(e.message))
    assert.equal(statSync(part).size, 100_000, 'kept for the next run (before: the short file failed the checksum and was deleted)')
  } finally {
    await s.close()
  }
  // A connection that breaks: what arrived is kept too.
  const broken = join(dir, 'broken.part')
  s = await fileServer(file, { drop: 120_000 })
  try {
    await assert.rejects(fetchToPart({ url: s.url, part: broken, size: file.length }), e => e.resumable === true)
    assert.equal(statSync(broken).size, 120_000)
  } finally {
    await s.close()
  }
  // The next run asks for the rest only.
  s = await fileServer(file)
  await fetchToPart({ url: s.url, part, size: file.length })
  assert.deepEqual(s.seen, ['bytes=100000-'])
  assert.equal(hash(part), digest)
  await s.close()

  // A 206 that does not start where the .part ends (or is of another file): from the beginning.
  for (const mode of [{ wrongStart: 0 }, { wrongTotal: 999 }, { status416: true }]) {
    writeFileSync(part, file.subarray(0, 50_000))
    s = await fileServer(file, mode)
    await fetchToPart({ url: s.url, part, size: file.length })
    assert.deepEqual(s.seen, ['bytes=50000-', null], JSON.stringify(mode))
    assert.equal(hash(part), digest, JSON.stringify(mode))
    await s.close()
  }

  // A file that cannot be written: an error at once (no hang waiting for "drain"), and nothing left open.
  s = await fileServer(file)
  await assert.rejects(fetchToPart({ url: s.url, part: join(dir, 'missing', 'b.part'), size: file.length }), /ENOENT/)
  // HTTP errors are not resumable and say their status.
  await s.close()
  const missing = createServer((req, res) => { res.writeHead(404); res.end() })
  await new Promise(r => missing.listen(0, '127.0.0.1', r))
  await assert.rejects(fetchToPart({ url: `http://127.0.0.1:${missing.address().port}/x`, part: join(dir, 'c.part'), size: 10 }),
    e => e.status === 404 && e.resumable === false)
  await new Promise(r => missing.close(r))
})

test('waiting: a process that exits is seen at once, not after every try', async () => {
  let k = 0
  assert.equal(await pollUntil(async () => ++k === 3, { tries: 5, intervalMs: 1 }), 'ok')
  assert.equal(await pollUntil(async () => { throw new Error('not up') }, { tries: 3, intervalMs: 1 }), 'timeout')
  const t = Date.now()
  assert.equal(await pollUntil(async () => false, { tries: 300, intervalMs: 1000, exited: () => Date.now() - t > 50 }), 'exited')
  assert.ok(Date.now() - t < 2000)
})

test('PATH: this node goes first, under the key the environment uses', () => {
  assert.equal(withNodeOnPath({ PATH: '/usr/bin' }, '/opt/node/bin/node', ':').PATH, '/opt/node/bin:/usr/bin')
  const win = withNodeOnPath({ Path: 'C:\\Windows' }, 'C:\\Program Files\\nodejs\\node.exe', ';')
  assert.deepEqual(win, { Path: 'C:\\Program Files\\nodejs;C:\\Windows' }, 'no second PATH key next to Path')
  assert.equal(withNodeOnPath({}, '/opt/node/bin/node', ':').PATH, '/opt/node/bin')
})

test('--autostart: on or off; anything else is an error, not "on"', () => {
  assert.equal(parseAutostart(undefined), 'on')
  assert.equal(parseAutostart('on'), 'on')
  assert.equal(parseAutostart('off'), 'off')
  for (const v of ['of', 'no', 'false', '']) assert.equal(parseAutostart(v), null, v)
  const setup = fileURLToPath(new URL('../../scripts/setup.mjs', import.meta.url))
  const r = spawnSync(process.execPath, [setup, '--lang', 'en', '--autostart=of'], { encoding: 'utf8' })
  assert.equal(r.status, 2)
  assert.match(r.stderr, /--autostart=of: give --autostart \(or --autostart=on\) or --autostart=off/)
  for (const lang of ['en', 'ja']) assert.doesNotMatch(TEXT[lang].autostartQ, /\[Y\/n\]/, 'confirm() adds [Y/n] itself')
})

test('--update: the Hermes profiles with tsuzuki, and their plugin copies brought up to date', () => {
  const home = mkdtempSync(join(tmpdir(), 'hermes-'))
  const plugin = dir => { mkdirSync(join(dir, 'plugins', 'tsuzuki'), { recursive: true }); writeFileSync(join(dir, 'plugins', 'tsuzuki', '__init__.py'), 'old\n') }
  plugin(home)
  mkdirSync(join(home, 'tsuzuki'))
  writeFileSync(join(home, 'tsuzuki', 'config.json'), '{}')
  plugin(join(home, 'profiles', 'work'))
  mkdirSync(join(home, 'profiles', 'empty'), { recursive: true })
  const found = hermesInstalls(home)
  assert.deepEqual(found.map(p => [p.name, Boolean(p.plugin), Boolean(p.config)]), [['default', true, true], ['work', true, false]])
  const source = fileURLToPath(new URL('../../integrations/hermes/tsuzuki', import.meta.url))
  const changed = refreshPlugin(source, found[1].plugin)
  assert.equal(changed.length, 2, '__init__.py and plugin.yaml')
  assert.ok(readFileSync(join(found[1].plugin, '__init__.py')).equals(readFileSync(join(source, '__init__.py'))))
  assert.deepEqual(refreshPlugin(source, found[1].plugin), [], 'nothing to do the second time')
  assert.ok(!existsSync(join(home, 'profiles', 'empty', 'plugins')))
})
