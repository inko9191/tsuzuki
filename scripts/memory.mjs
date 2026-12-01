#!/usr/bin/env node
// The memory from a terminal: status, recent, show, search, forget, export, and import from ChatGPT or Claude.
// Run with "help" for the commands. The code is dsh-plugins/packages/tsuzuki/lib/cli.js (built by the setup).
// This file checks the Node version first, in syntax that old Node versions can read (as setup.mjs does): on Node 12 to
// 22.18 the built code stopped at a syntax error or a missing module (node:sqlite) instead of saying that Node is too old.
import { existsSync } from 'node:fs'
import { TEXT } from './setup-text.mjs'

const [major, minor] = process.versions.node.split('.').map(Number)
const argv = process.argv.slice(2)

function language() {
  const given = argv.find(a => a.startsWith('--lang=')), at = argv.indexOf('--lang')
  const asked = given ? given.slice('--lang='.length) : at >= 0 ? argv[at + 1] : ''
  const env = process.env
  const system = env.LC_ALL || env.LC_MESSAGES || env.LANG || Intl.DateTimeFormat().resolvedOptions().locale || ''
  return asked === 'ja' || asked === 'en' ? asked : /^ja/i.test(system) ? 'ja' : 'en'
}

if (!(major >= 24 || (major === 22 && minor >= 19))) {
  const T = TEXT[language()]
  console.error(`\n✗ ${T.nodeOld(process.versions.node, T.nodeHow[process.platform] || T.nodeHow.linux)}`)
  process.exit(1)
}

const cli = new URL('../dsh-plugins/packages/tsuzuki/lib/cli.js', import.meta.url)
if (!existsSync(cli)) {
  process.stderr.write('The memory is not built yet. Run "node scripts/setup.mjs" first.\n')
  process.exit(1)
}
// Node calls its built-in SQLite experimental and says so on every run; that means nothing to someone reading memory.
process.removeAllListeners('warning')
process.on('warning', w => { if (w.name !== 'ExperimentalWarning') process.stderr.write(`${w.name}: ${w.message}\n`) })
import(cli.href).then(m => m.main()).catch(error => {
  console.error(error)
  process.exit(1)
})
