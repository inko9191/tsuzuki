// Reading conversations exported from ChatGPT and Claude (src/importers.ts), from the zip or from conversations.json.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { parseBackup, parseConversations, readExport, zipEntries } from '../lib/importers.js'
import { makeZip, chatgptExport, claudeExport } from './fixtures/exports.mjs'

test('ChatGPT: the branch on screen, without hidden messages, tool calls or tool output', () => {
  const [c, ...rest] = parseConversations(chatgptExport())
  assert.equal(rest.length, 0, 'a conversation without messages is left out')
  assert.equal(c.id, 'conv-1')
  assert.equal(c.source, 'chatgpt')
  assert.deepEqual(c.messages.map(m => [m.id, m.role, m.text]), [
    ['chatgpt:u1', 'user', 'I adopted a cat named Mochi.'],
    ['chatgpt:a1', 'assistant', 'Mochi is a lovely name!'],
    ['chatgpt:u2', 'user', 'What does she eat? Plot it.'],
    ['chatgpt:a2', 'assistant', 'Cats like Mochi eat tuna.'],
  ])
  assert.equal(c.messages[0].at, 1700000000000)
})

test('Claude: human and assistant messages, text from content parts when the text is empty', () => {
  const [c] = parseConversations(claudeExport())
  assert.equal(c.source, 'claude')
  assert.deepEqual(c.messages.map(m => [m.id, m.role, m.text, m.at]), [
    ['claude:m1', 'user', 'We are going to Hakodate in June.', Date.parse('2026-05-01T09:00:00Z')],
    ['claude:m2', 'assistant', 'Hakodate in June is nice.', Date.parse('2026-05-01T09:00:05Z')],
  ])
})

test('the zip as downloaded (deflated or stored) or the json file; other zips are refused clearly', () => {
  const dir = mkdtempSync(join(tmpdir(), 'import-'))
  const json = Buffer.from(JSON.stringify(chatgptExport()))
  for (const stored of [false, true]) {
    const path = join(dir, `export-${stored}.zip`)
    writeFileSync(path, makeZip({ 'chat.html': Buffer.from('<html>'), 'conversations.json': json }, stored))
    assert.equal(readExport(path)[0].messages.length, 4)
  }
  writeFileSync(join(dir, 'conversations.json'), JSON.stringify(claudeExport()))
  assert.equal(readExport(join(dir, 'conversations.json'))[0].source, 'claude')
  writeFileSync(join(dir, 'photos.zip'), makeZip({ 'a.jpg': Buffer.from('x') }))
  assert.throws(() => readExport(join(dir, 'photos.zip')), /no conversations\.json/)
  const big = makeZip({ 'conversations.json': json })
  big.writeUInt16LE(0xffff, big.length - 22 + 10)
  assert.throws(() => zipEntries(big, () => true), /zip64/)
  assert.throws(() => parseConversations({ not: 'a list' }), /list of conversations/)
})

test('zip: sizes are bounded and entries sharing their data refused (a crafted zip cannot inflate gigabytes)', () => {
  const big = Buffer.alloc(3 * 2 ** 20, 0x20)
  const zip = makeZip({ 'conversations.json': big })
  assert.throws(() => zipEntries(zip, () => true, { entry: 2 ** 20, total: 2 ** 30 }), /too large to import/)
  // The size field lies (says 10 bytes): inflating stops at the limit.
  const lying = Buffer.from(zip)
  const cd = lying.length - 22 - (46 + 'conversations.json'.length)
  lying.writeUInt32LE(10, cd + 24)
  assert.throws(() => zipEntries(lying, () => true, { entry: 2 ** 20, total: 2 ** 30 }), /within the size limit/)
  // Two directory entries pointing at the same local data.
  const one = makeZip({ 'conversations-1.json': Buffer.from('[]') })
  const entry = one.subarray(one.length - 22 - (46 + 'conversations-1.json'.length), one.length - 22)
  const twice = Buffer.concat([one.subarray(0, one.length - 22), entry, one.subarray(one.length - 22)])
  twice.writeUInt16LE(2, twice.length - 22 + 8); twice.writeUInt16LE(2, twice.length - 22 + 10)
  twice.writeUInt32LE(entry.length * 2, twice.length - 22 + 12)
  assert.throws(() => zipEntries(twice, () => true), /share their data/)
})

test('backup: the JSON Lines export reads back as conversations with their ids', () => {
  const lines = [{ session: 'chat-1', id: 'a', role: 'user', text: 'hi', at: 1 }, { session: 'chat-1', id: 'b', role: 'assistant', text: 'yo', at: 2 },
    { session: 'chatgpt-x', id: 'c', role: 'user', text: 'other', at: 3 }, { session: 'chat-1', id: 'd', role: 'tool', text: 'skip' }]
  const back = parseBackup(lines.map(l => JSON.stringify(l)).join('\n'))
  assert.deepEqual(back.map(c => [c.id, c.source, c.messages.map(m => m.id)]), [['chat-1', 'backup', ['a', 'b']], ['chatgpt-x', 'backup', ['c']]])
})

// -- 2026-12 audit: zip bounds checked before reading, the end record's comment, export edge cases ---------------------

/** A ByteSource over `buffer` that records the largest read (a crafted size must be refused before it is read). */
function spied(buffer, size = buffer.length) {
  const reads = []
  return { reads, src: { size, read(position, length) {
    reads.push(length)
    return Buffer.from(buffer.subarray(Math.max(0, position - (size - buffer.length)), Math.max(0, position - (size - buffer.length)) + length))
  } } }
}

/** Offset of the first central directory entry of a zip made by makeZip. */
const centralAt = zip => zip.readUInt32LE(zip.length - 22 + 16)

test('zip: the end record is the one whose comment length fits, not a signature inside the comment', () => {
  const zip = makeZip({ 'conversations.json': Buffer.from('[]') })
  // A comment that holds a fake end record pointing nowhere; the real record gives the comment's length.
  const fake = Buffer.alloc(22)
  fake.writeUInt32LE(0x06054b50, 0); fake.writeUInt16LE(1, 8); fake.writeUInt16LE(1, 10)
  fake.writeUInt32LE(46, 12); fake.writeUInt32LE(0x7fff0000, 16)
  const comment = Buffer.concat([Buffer.from('exported by a tool '), fake, Buffer.from(' end')])
  const withComment = Buffer.concat([zip, comment])
  withComment.writeUInt16LE(comment.length, zip.length - 22 + 20)
  assert.deepEqual([...zipEntries(withComment, () => true).keys()], ['conversations.json'])
})

test('zip: a central directory larger than 64 MiB is refused before it is read', () => {
  const end = Buffer.alloc(22)
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(1, 8); end.writeUInt16LE(1, 10)
  end.writeUInt32LE(65 * 2 ** 20, 12); end.writeUInt32LE(0, 16)
  const { reads, src } = spied(end, 2 ** 31)  // a 2 GB file whose last bytes are this record
  assert.throws(() => zipEntries(src, () => true), /central directory of 68157440 bytes/)
  assert.ok(Math.max(...reads) <= 22 + 0xffff, `read ${Math.max(...reads)} bytes`)
})

test('zip: stored and deflated sizes are checked against the limits and each other before the data is read', () => {
  const limits = { entry: 2 ** 20, total: 2 ** 30 }
  // Stored, but the directory says it unpacks to fewer bytes than it holds.
  const stored = makeZip({ 'conversations.json': Buffer.from('[{"a": 1}]') }, true)
  stored.writeUInt32LE(3, centralAt(stored) + 24)
  assert.throws(() => zipEntries(stored, () => true, limits), /stored as 10 bytes but listed as 3/)
  // Stored, and larger than an entry may be (both sizes agree): refused without reading 2 MB.
  const big = makeZip({ 'conversations.json': Buffer.alloc(2 * 2 ** 20, 0x20) }, true)
  const bigSpy = spied(big)
  assert.throws(() => zipEntries(bigSpy.src, () => true, limits), /too large to import/)
  assert.ok(Math.max(...bigSpy.reads) < 2 ** 20, `read ${Math.max(...bigSpy.reads)} bytes`)
  // Deflated, with a compressed size no deflate stream of an allowed size can have: refused before it is read.
  const huge = makeZip({ 'conversations.json': Buffer.from('[]') })
  huge.writeUInt32LE(0xfffffff0, centralAt(huge) + 20)
  const hugeSpy = spied(huge)
  assert.throws(() => zipEntries(hugeSpy.src, () => true, limits), /compressed bytes/)
  assert.ok(Math.max(...hugeSpy.reads) <= huge.length)
  // Deflated data that unpacks to more than the directory says (within the limits): not what it claims to be.
  const lying = makeZip({ 'conversations.json': Buffer.from('x'.repeat(100)) })
  lying.writeUInt32LE(50, centralAt(lying) + 24)
  assert.throws(() => zipEntries(lying, () => true, limits), /unpacks to 100 bytes, not 50/)
})

test('zip: two files of one name are refused (which one counts would be up to the tool)', () => {
  const zip = makeZip([['conversations.json', Buffer.from('[]')], ['conversations.json', Buffer.from('[{"x":1}]')]])
  assert.throws(() => zipEntries(zip, () => true), /conversations\.json is in it twice/)
  // Unwanted files may repeat a name (only what is read matters).
  const other = makeZip([['a.jpg', Buffer.from('x')], ['a.jpg', Buffer.from('y')], ['conversations.json', Buffer.from('[]')]])
  assert.deepEqual([...zipEntries(other, n => n.endsWith('.json')).keys()], ['conversations.json'])
})

test('ChatGPT: a reply with recipient null is kept; times are whole milliseconds', () => {
  const data = chatgptExport()
  data[0].mapping.a1.message.recipient = null
  data[0].create_time = 1700000000.1234567
  delete data[0].mapping.u1.message.create_time
  const [c] = parseConversations(data)
  assert.deepEqual(c.messages.map(m => m.id), ['chatgpt:u1', 'chatgpt:a1', 'chatgpt:u2', 'chatgpt:a2'], 'the reply with recipient null')
  assert.equal(c.messages[0].at, 1700000000123, 'the conversation time, rounded')
  assert.ok(c.messages.every(m => Number.isInteger(m.at)))
  // A tool call (named recipient) is still left out.
  assert.ok(!c.messages.some(m => m.text === 'plot()'))
})

test('backup: an empty file imports nothing (no SyntaxError); lines without a session are skipped', () => {
  const dir = mkdtempSync(join(tmpdir(), 'import-'))
  for (const [name, text] of [['empty.jsonl', ''], ['blank.jsonl', '\n  \n'], ['empty.json', '']]) {
    writeFileSync(join(dir, name), text)
    assert.deepEqual(readExport(join(dir, name)), [], name)
  }
  const lines = [{ session: '', id: 'x', role: 'user', text: 'no conversation' }, null, [1],
    { session: 'chat-1', id: 'a', role: 'user', text: 'kept' }]
  writeFileSync(join(dir, 'backup.jsonl'), lines.map(l => JSON.stringify(l)).join('\n') + '\n')
  assert.deepEqual(readExport(join(dir, 'backup.jsonl')).map(c => [c.id, c.messages.map(m => m.text)]), [['chat-1', ['kept']]])
})
