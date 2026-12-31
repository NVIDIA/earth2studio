import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { parseLatviaSnapshot, persistenceMetrics, LATVIA_EVENTS, SNAPSHOT_FILES } from '../latviaData.js';
const raw = Object.fromEntries(Object.keys(SNAPSHOT_FILES).map(name => [name, fs.readFileSync(new URL('../public/latvia/'+name,import.meta.url))]));
const input = Object.fromEntries(Object.entries(raw).map(([k, v])=>[k,JSON.parse(v)]));
test('four shipped public source files retain their exact hashes',()=> {
 for(const [name, digest] of Object.entries(SNAPSHOT_FILES)) assert.equal(createHash('sha256').update(raw[name]).digest('hex'),digest);
});
test('real snapshot resolves source station identities and preserves all 96 observations',()=>{
 const s=parseLatviaSnapshot(input);
 assert.equal(s.length,2);
 assert.deepEqual(s.map(x=>[x.id,x.name,x.lat,x.lon,x.rows.length]),[['HD073151','Jēkabpils',56.4978,25.8914,48],['HD073904','Pļaviņas',56.6164,25.7297,48]]);
 assert.equal(s[0].rows[0].timestamp,'2026-12-29T00:00:00');
 assert.equal(s[0].rows.at(-1).timestamp,'2026-12-30T23:00:00');
});
test('24h retrospective baseline matches independently computed figures',()=>{
 const [a,b]=parseLatviaSnapshot(input);
 const aa=persistenceMetrics(a.rows), bb=persistenceMetrics(b.rows);
 assert.equal(aa.initial,369); assert.equal(bb.initial,809); assert.equal(aa.n,24);
 assert.ok(Math.abs(aa.mae-1/3)<1e-10); assert.ok(Math.abs(aa.rmse-Math.sqrt(1/3))<1e-10);
 assert.ok(Math.abs(bb.mae-31.416666666666668)<1e-10);
 assert.ok(Math.abs(bb.rmse-35.46947044055399)<1e-10);
});
for(const [name, mutate] of Object.entries({
 missing:r=>r.pop(), duplicate:r=>r[1]=structuredClone(r[0]),
 null:r=>r[0].VALUE=null, wrongParameter:r=>r[0].ABBREVIATION='WTEMD',
 wrongStation:r=>r[0].STATION_ID='FAKE', outOfRange:r=>r[0].VALUE=3000
})){
 test('fails closed on '+name,()=>{
  const bad=structuredClone(input); mutate(bad['HD073151.json'].result.records);
  assert.throws(()=>parseLatviaSnapshot(bad));
 });
}
test('historical event catalog distinguishes three actual events from gauge exercise',()=>{
 assert.deepEqual(LATVIA_EVENTS.map(e=>e.id),['EMSR644','EMSR268','EMSR742']);
 assert.ok(LATVIA_EVENTS.every(e=>e.source.startsWith('https://mapping.emergency.copernicus.eu/')));
 assert.ok(LATVIA_EVENTS[0].timeline.some(r=>r.date.includes('2023-01-13')));
});
