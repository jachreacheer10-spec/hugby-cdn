import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { pipeline, env } from '@xenova/transformers';

const ROOT = process.cwd();
const MODEL_ID = 'Xenova/multilingual-e5-small';
const SCALE = 1000;
const OUT_FILE = path.join(ROOT, 'embeddings.json');

env.allowLocalModels = false;
env.cacheDir = path.join(ROOT, '.transformers-cache');

function readJsonSafe(filePath) {
  try {
    if (!fs.existsSync(filePath)) return null;
    return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch (err) {
    console.warn(`[WARN] Failed to parse ${filePath}: ${err.message}`);
    return null;
  }
}

function makeKey(t, d, q, a) {
  return crypto.createHash('sha256').update(`${t}\0${d}\0${q}\0${a}`).digest('hex');
}

function collectItems() {
  const collected = [];
  const seenQ = new Set();

  const pushUnique = (t, d, q, a, passageText) => {
    const cleanQ = String(q || '').trim();
    const cleanA = String(a || '').trim();
    if (!cleanQ || !cleanA) return;
    const dedupKey = `${t}::${cleanQ.toLowerCase()}::${cleanA.slice(0, 80)}`;
    if (seenQ.has(dedupKey)) return;
    seenQ.add(dedupKey);
    collected.push({
      t,
      d: String(d || '').trim(),
      q: cleanQ,
      a: cleanA,
      passage: `passage: ${passageText}`
    });
  };

  // 1. موسوعة المعرفة (kb_data/*.json)
  const kbDir = path.join(ROOT, 'kb_data');
  if (fs.existsSync(kbDir)) {
    for (const file of fs.readdirSync(kbDir).sort()) {
      if (!file.endsWith('.json')) continue;
      const shard = readJsonSafe(path.join(kbDir, file));
      if (!shard || !Array.isArray(shard.items)) continue;
      const dom = shard.domain || file.replace(/\.json$/i, '');
      for (const it of shard.items) {
        const keywords = Array.isArray(it.k) ? it.k.filter(Boolean) : [];
        if (!keywords.length || !it.a) continue;
        const qStr = keywords.join(' | ');
        pushUnique('kb', dom, qStr, it.a, `${dom}. ${qStr}. ${it.a.slice(0, 260)}`);
      }
    }
  }

  // 2. دروس المعلم التفاعلي (teacher_data/*.json)
  const tDir = path.join(ROOT, 'teacher_data');
  if (fs.existsSync(tDir)) {
    for (const file of fs.readdirSync(tDir).sort()) {
      if (!file.endsWith('.json')) continue;
      const shard = readJsonSafe(path.join(tDir, file));
      if (!shard || !Array.isArray(shard.sequences)) continue;
      const domainLabel = `${shard.stage || ''} • ${shard.year || ''} • ${shard.subject || ''}`.replace(/^[\s•]+|[\s•]+$/g, '');
      for (const seq of shard.sequences) {
        for (const l of (seq.lessons || [])) {
          if (!l.titleAr) continue;
          const header = `🎓 **${l.titleAr}** (${l.year || shard.year || ''} — ${l.subject || shard.subject || ''})`;
          const body = [l.explainL1, l.explainL2].filter(Boolean).join('\n\n');
          const answer = body ? `${header}\n\n${body}` : header;
          const kwStr = Array.isArray(l.keywords) ? l.keywords.join(' ') : (l.keywords || '');
          pushUnique('tl', domainLabel, l.titleAr, answer, `${domainLabel}. ${l.titleAr} ${l.titleEn || ''} ${kwStr} ${(l.explainL1 || '').slice(0, 260)}`);
        }
      }
    }
  }

  // 3. الإجابات المعتمدة من التعلم الجماعي والقواعد في hugby_db.json
  const coreDb = readJsonSafe(path.join(ROOT, 'hugby_db.json'));
  if (coreDb) {
    if (Array.isArray(coreDb.globalLearned)) {
      for (const g of coreDb.globalLearned) {
        if (!g.question || !g.answer) continue;
        pushUnique('kb', 'التعلم الجماعي', g.question, g.answer, `${g.question}. ${String(g.answer).slice(0, 260)}`);
      }
    }
    if (Array.isArray(coreDb.grammar)) {
      for (const r of coreDb.grammar) {
        if (!r.titleAr && !r.titleEn) continue;
        const qStr = [r.titleAr, r.titleEn].filter(Boolean).join(' | ');
        const lines = [`📘 **${r.titleAr || r.titleEn}**` + (r.page ? ` (Page ${r.page})` : '')];
        if (r.formulaEn) lines.push('', 'Rule / Formula:', r.formulaEn);
        if (r.explainAr) lines.push('', r.explainAr);
        if (r.examplesEn) lines.push('', 'Examples:', r.examplesEn);
        const ans = lines.join('\n');
        pushUnique('kb', 'قواعد اللغة', qStr, ans, `${qStr}. ${r.formulaEn || ''} ${String(r.explainAr || '').slice(0, 220)}`);
      }
    }
  }

  return collected;
}

async function main() {
  const existing = readJsonSafe(OUT_FILE);
  const cacheMap = new Map();
  if (existing && existing.model === MODEL_ID && Array.isArray(existing.items)) {
    for (const it of existing.items) {
      if (Array.isArray(it.v) && it.v.length === 384) {
        cacheMap.set(makeKey(it.t, it.d, it.q, it.a), it.v);
      }
    }
  }

  const rawItems = collectItems();
  console.log(`[INFO] Collected ${rawItems.length} items (${cacheMap.size} cached vectors available).`);

  let reused = 0;
  let computed = 0;
  let extractor = null;
  const finalItems = [];

  for (const item of rawItems) {
    const key = makeKey(item.t, item.d, item.q, item.a);
    let vec = cacheMap.get(key);
    if (vec) {
      reused++;
    } else {
      if (!extractor) {
        console.log(`[INFO] Loading ${MODEL_ID} (quantized)...`);
        extractor = await pipeline('feature-extraction', MODEL_ID, { quantized: true });
      }
      const out = await extractor(item.passage, { pooling: 'mean', normalize: true });
      vec = Array.from(out.data, v => Math.round(v * SCALE));
      computed++;
    }
    finalItems.push({ t: item.t, d: item.d, q: item.q, a: item.a, v: vec });
  }

  const output = {
    version: new Date().toISOString(),
    model: MODEL_ID,
    scale: SCALE,
    count: finalItems.length,
    items: finalItems
  };

  fs.writeFileSync(OUT_FILE, JSON.stringify(output), 'utf8');
  console.log(`[DONE] Wrote embeddings.json: ${finalItems.length} items (reused=${reused}, computed=${computed}).`);
}

main().catch(err => {
  console.error('[ERROR]', err);
  process.exit(1);
});
