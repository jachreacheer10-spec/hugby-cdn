import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { pipeline, env } from '@xenova/transformers';

const ROOT = process.cwd();
const MODEL_ID = 'Xenova/multilingual-e5-small';
const SCALE = 1000;
const EMB_DIR = path.join(ROOT, 'emb_data');
const MANIFEST_FILE = path.join(ROOT, 'emb_manifest.json');
const LEGACY_OUT_FILE = path.join(ROOT, 'embeddings.json');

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

function shaShort(text) {
  return crypto.createHash('sha256').update(String(text || '')).digest('hex').slice(0, 8);
}

function stageShardMeta(stageName) {
  const map = {
    'الابتدائي': { id: 'stage_primary', label: 'الطور الابتدائي' },
    'المتوسط': { id: 'stage_middle', label: 'الطور المتوسط' },
    'الثانوي': { id: 'stage_high', label: 'الطور الثانوي' },
    'التحضيري': { id: 'stage_preschool', label: 'التحضيري' },
    'الجامعي': { id: 'stage_university', label: 'الطور الجامعي' },
    'البرمجة والذكاء الاصطناعي': { id: 'stage_tech_ai', label: 'البرمجة والذكاء الاصطناعي' }
  };
  if (map[stageName]) return map[stageName];
  return { id: 'stage_' + shaShort(stageName || 'extra'), label: stageName || 'مواد أخرى' };
}

function collectShards() {
  const shardGroups = new Map();
  const seenGlobal = new Set();

  const ensureGroup = (id, meta) => {
    if (!shardGroups.has(id)) {
      shardGroups.set(id, { ...meta, id, file: `emb_data/${id}.json`, items: [] });
    }
    return shardGroups.get(id);
  };

  const pushToGroup = (group, t, d, q, a, passageText) => {
    const cleanQ = String(q || '').trim();
    const cleanA = String(a || '').trim();
    if (!cleanQ || !cleanA) return;
    const dedupKey = `${t}::${cleanQ.toLowerCase()}::${cleanA.slice(0, 80)}`;
    if (seenGlobal.has(dedupKey)) return;
    seenGlobal.add(dedupKey);
    group.items.push({
      t,
      d: String(d || '').trim(),
      q: cleanQ,
      a: cleanA,
      passage: `passage: ${passageText}`
    });
  };

  // 1. شاردات الموسوعة (كل ملف من kb_data/*.json في شارد مستقل)
  const kbDir = path.join(ROOT, 'kb_data');
  if (fs.existsSync(kbDir)) {
    for (const file of fs.readdirSync(kbDir).sort()) {
      if (!file.endsWith('.json')) continue;
      const shard = readJsonSafe(path.join(kbDir, file));
      if (!shard || !Array.isArray(shard.items)) continue;
      const baseSlug = file.replace(/\.json$/i, '').replace(/[^a-z0-9_-]/gi, '_');
      const dom = shard.domain || baseSlug;
      const grp = ensureGroup(`kb_${baseSlug}`, { kind: 'kb', stage: '', label: dom });
      for (const it of shard.items) {
        const keywords = Array.isArray(it.k) ? it.k.filter(Boolean) : [];
        if (!keywords.length || !it.a) continue;
        const qStr = keywords.join(' | ');
        pushToGroup(grp, 'kb', dom, qStr, it.a, `${dom}. ${qStr}. ${it.a.slice(0, 260)}`);
      }
    }
  }

  // 2. شاردات دروس المعلم التفاعلي مقسّمة حسب الطور الدراسي
  const tDir = path.join(ROOT, 'teacher_data');
  if (fs.existsSync(tDir)) {
    for (const file of fs.readdirSync(tDir).sort()) {
      if (!file.endsWith('.json')) continue;
      const shard = readJsonSafe(path.join(tDir, file));
      if (!shard || !Array.isArray(shard.sequences)) continue;
      const stageName = shard.stage || 'أخرى';
      const meta = stageShardMeta(stageName);
      const grp = ensureGroup(meta.id, { kind: 'tl', stage: stageName, label: meta.label });
      const domainLabel = `${stageName} • ${shard.year || ''} • ${shard.subject || ''}`.replace(/^[\s•]+|[\s•]+$/g, '');
      for (const seq of shard.sequences) {
        for (const l of (seq.lessons || [])) {
          if (!l.titleAr) continue;
          const header = `🎓 **${l.titleAr}** (${l.year || shard.year || ''} — ${l.subject || shard.subject || ''})`;
          const body = [l.explainL1, l.explainL2].filter(Boolean).join('\n\n');
          const answer = body ? `${header}\n\n${body}` : header;
          const kwStr = Array.isArray(l.keywords) ? l.keywords.join(' ') : (l.keywords || '');
          pushToGroup(grp, 'tl', domainLabel, l.titleAr, answer, `${domainLabel}. ${l.titleAr} ${l.titleEn || ''} ${kwStr} ${(l.explainL1 || '').slice(0, 260)}`);
        }
      }
    }
  }

  // 3. شارد التعلم الجماعي والقواعد من hugby_db.json
  const coreDb = readJsonSafe(path.join(ROOT, 'hugby_db.json'));
  if (coreDb) {
    if (Array.isArray(coreDb.globalLearned) && coreDb.globalLearned.length) {
      const grp = ensureGroup('kb_learned', { kind: 'kb', stage: '', label: 'التعلم الجماعي' });
      for (const g of coreDb.globalLearned) {
        if (!g.question || !g.answer) continue;
        pushToGroup(grp, 'kb', 'التعلم الجماعي', g.question, g.answer, `${g.question}. ${String(g.answer).slice(0, 260)}`);
      }
    }
    if (Array.isArray(coreDb.grammar) && coreDb.grammar.length) {
      const grp = ensureGroup('kb_grammar', { kind: 'kb', stage: 'المتوسط', label: 'قواعد اللغة' });
      for (const r of coreDb.grammar) {
        if (!r.titleAr && !r.titleEn) continue;
        const qStr = [r.titleAr, r.titleEn].filter(Boolean).join(' | ');
        const lines = [`📘 **${r.titleAr || r.titleEn}**` + (r.page ? ` (Page ${r.page})` : '')];
        if (r.formulaEn) lines.push('', 'Rule / Formula:', r.formulaEn);
        if (r.explainAr) lines.push('', r.explainAr);
        if (r.examplesEn) lines.push('', 'Examples:', r.examplesEn);
        const ans = lines.join('\n');
        pushToGroup(grp, 'kb', 'قواعد اللغة', qStr, ans, `${qStr}. ${r.formulaEn || ''} ${String(r.explainAr || '').slice(0, 220)}`);
      }
    }
  }

  return Array.from(shardGroups.values()).filter(g => g.items.length > 0);
}

function loadExistingVectorCache() {
  const cacheMap = new Map();
  const addItems = (items) => {
    if (!Array.isArray(items)) return;
    for (const it of items) {
      if (Array.isArray(it.v) && it.v.length === 384) {
        cacheMap.set(makeKey(it.t, it.d, it.q, it.a), it.v);
      }
    }
  };
  const legacy = readJsonSafe(LEGACY_OUT_FILE);
  if (legacy && legacy.model === MODEL_ID) addItems(legacy.items);
  if (fs.existsSync(EMB_DIR)) {
    for (const f of fs.readdirSync(EMB_DIR)) {
      if (!f.endsWith('.json')) continue;
      const sh = readJsonSafe(path.join(EMB_DIR, f));
      if (sh && sh.model === MODEL_ID) addItems(sh.items);
    }
  }
  return cacheMap;
}

async function main() {
  const cacheMap = loadExistingVectorCache();
  const groups = collectShards();
  const totalCount = groups.reduce((acc, g) => acc + g.items.length, 0);
  console.log(`[INFO] Collected ${totalCount} items across ${groups.length} shards (${cacheMap.size} cached vectors available).`);

  if (!fs.existsSync(EMB_DIR)) fs.mkdirSync(EMB_DIR, { recursive: true });

  let reused = 0;
  let computed = 0;
  let extractor = null;
  const nowIso = new Date().toISOString();
  const manifestShards = [];
  const writtenFiles = new Set();

  for (const grp of groups) {
    const outItems = [];
    for (const item of grp.items) {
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
      outItems.push({ t: item.t, d: item.d, q: item.q, a: item.a, v: vec });
    }

    const contentHash = shaShort(JSON.stringify(outItems));
    const existingShard = readJsonSafe(path.join(ROOT, grp.file));
    const shardVersion = (existingShard && existingShard.hash === contentHash && existingShard.version) ? existingShard.version : nowIso;

    if (!existingShard || existingShard.hash !== contentHash) {
      const shardPayload = {
        version: shardVersion,
        hash: contentHash,
        model: MODEL_ID,
        scale: SCALE,
        id: grp.id,
        kind: grp.kind,
        stage: grp.stage,
        label: grp.label,
        count: outItems.length,
        items: outItems
      };
      fs.writeFileSync(path.join(ROOT, grp.file), JSON.stringify(shardPayload), 'utf8');
    }

    writtenFiles.add(path.basename(grp.file));
    manifestShards.push({
      id: grp.id,
      kind: grp.kind,
      stage: grp.stage,
      label: grp.label,
      file: grp.file,
      count: outItems.length,
      hash: contentHash
    });
  }

  // حذف أي ملف شارد قديم لم يعد موجوداً
  for (const f of fs.readdirSync(EMB_DIR)) {
    if (f.endsWith('.json') && !writtenFiles.has(f)) {
      fs.unlinkSync(path.join(EMB_DIR, f));
    }
  }

  const manifest = {
    version: nowIso,
    model: MODEL_ID,
    scale: SCALE,
    totalItems: totalCount,
    shards: manifestShards
  };
  fs.writeFileSync(MANIFEST_FILE, JSON.stringify(manifest), 'utf8');
  console.log(`[DONE] Built ${manifestShards.length} shards (${totalCount} items, reused=${reused}, computed=${computed}).`);
}

main().catch(err => {
  console.error('[ERROR]', err);
  process.exit(1);
});
