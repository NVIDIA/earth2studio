// SPDX-License-Identifier: Apache-2.0
// Public, fixed LVĢMC snapshot; all measurements are separate from the simulated mission layers.
export const SNAPSHOT_FILES = Object.freeze({
  'stations.json': '62a1b658e7baeb08db4567e3619f52f5ee4e97d1c1a5d18d4299dd9a907aaa16',
  'parameters.json': '5eb49eb4b3fa17fa8529fdde5b78daea82b529d9f5aa1f6ecaff663bf6707ee1',
  'HD073151.json': '17351d63ad1ab23d9e2843aca9f93d0b8064d3dffe0ac47173b4256ea779901f',
  'HD073904.json': '9b0b889917460a78c2c37097c507beafcc34c9ceb2f4b592e850a78828ab129a'
});
const EXPECTED = [
  { id: 'HD073151', name: 'Jēkabpils', lat: 56.4978, lon: 25.8914 },
  { id: 'HD073904', name: 'Pļaviņas', lat: 56.6164, lon: 25.7297 }
];
export const LATVIA_EVENTS = [
  { id: 'EMSR644', title: 'Jēkabpils & Aizkraukle ice-jam flood', period: 'January 2023', type: 'Ice-jam / river flood', center: [56.5571,25.8105],
    source: 'https://mapping.emergency.copernicus.eu/activations/EMSR644/',
    attribution: 'Copernicus Emergency Management Service (© 2023 European Union), EMSR644',
    summary: 'An ice jam in the Pļaviņas reservoir on the Daugava raised river levels. Five official delineation products were listed.',
    timeline: [
      {date: '2023-01-11 13:53', label: 'Rapid Mapping activation'},
      {date: '2023-01-13 17:08:01', label: 'Delineation delivery'},
      {date: '2023-01-14 21:27:55', label: 'Monitoring 01 delivery'},
      {date: '2023-01-16 20:11:01', label: 'Monitoring 02 delivery'},
      {date: '2023-01-18 21:33:38', label: 'Monitoring 03 delivery'},
      {date: '2023-01-20 13:18:34', label: 'Monitoring 04 delivery'}
    ],
    boundary: 'Clock as displayed by the source; no time-zone conversion. These are product and activation records, not responder receipt or warning times. Historical gauge data for this event have not been obtained.'
  },
  { id: 'EMSR268', title: 'Lielupe & Daugava river flooding', period: 'February 2018', type: 'River flood', center: [56.67,24.6],
    source: 'https://mapping.emergency.copernicus.eu/news/copernicus-ems-monitors-the-impact-of-flooding-in-central-and-eastern-latvia/',
    attribution: 'Copernicus Emergency Management Service (© 2018 European Union), EMSR268',
    summary: 'River flooding affected central and eastern Latvia, including the Jelgava area. Ice jams, mild temperatures and groundwater contributed.',
    timeline: [
      {date:'2018-02-02',label:'Latvian State Fire and Rescue Service activated EMS'},
      {date:'2018-02-04',label:'COSMO-SkyMed and RADARSAT-2 images acquired; two delineation maps delivered that day'}
    ],
    boundary:'Day-level chronology only. No warning lead time, flood extent derived by this app, or verified responder receipt.'
  },
  { id: 'EMSR742', title: 'Summer storm and flooding near Riga', period: 'July 2024', type: 'Rainfall / wind storm', center: [56.95,24.1],
    source:'https://mapping.emergency.copernicus.eu/news/storm-in-latvia/',
    attribution:'Copernicus Emergency Management Service (© 2024 European Union), EMSR742',
    summary:'A storm brought heavy precipitation, rising water and infrastructure disruption. Copernicus reported 87–193 mm around Riga over the stated 24-hour interval.',
    timeline:[
      {date:'2024-07-28 09:00 – 2024-07-29 09:00',label:'Reported precipitation interval (87–193 mm near Riga)'},
      {date:'2024-07-29',label:'Copernicus situational report; rapid mapping requested'}
    ],
    boundary:'Rainfall figures are reported by Copernicus, not computed by this viewer. No independent ground or satellite analysis, warning time, or exact product receipt verified.'
  }
];
function records(inputs,name){
  const x=inputs[name];
  if(!x?.success || !Array.isArray(x.result?.records))throw new Error('Invalid source response: '+name);
  return x.result.records;
}
export function parseLatviaSnapshot(inputs){
  const stations=records(inputs,'stations.json'); const params=records(inputs,'parameters.json');
  const p=params.find(r=>r.ABBREVIATION==='LIMEN');
  if (!p || p.MEASUREMENT_UNIT!=='cm'||p.SCALE!==1||!Number.isFinite(p.LOWER_LIMIT)||!Number.isFinite(p.UPPER_LIMIT))throw new Error('Invalid water-level dictionary');
  return EXPECTED.map(e=>{
    const m=stations.find(x=>x.STATION_ID===e.id);
    if(!m || m.NAME!==e.name || m.GEOGR1!==e.lon || m.GEOGR2!==e.lat)throw new Error('Station identity mismatch');
    const rows=records(inputs,e.id+'.json').map(r=>{
      if(r.STATION_ID!==e.id||r.ABBREVIATION!=='LIMEN'||typeof r.DATETIME!=='string'||
         !/^\d{4}-\d{2}-\d{2}T\d{2}:00:00$/.test(r.DATETIME)||!Number.isFinite(r.VALUE)||r.VALUE<p.LOWER_LIMIT||r.VALUE>p.UPPER_LIMIT)throw new Error('Invalid observation '+e.id);
      // Use a fixed UTC parser only for interval arithmetic; never identify the source timezone as UTC.
      const tick=Date.parse(r.DATETIME+'Z');
      if(!Number.isFinite(tick)||new Date(tick).toISOString().slice(0,19)!==r.DATETIME)throw new Error('Invalid timestamp');
      return {timestamp:r.DATETIME, value:r.VALUE, tick};
    }).sort((a,b)=>a.tick-b.tick);
    if(rows.length!==48||rows.some((r,i)=>i>0&&r.tick-rows[i-1].tick!==3600000))throw new Error('Incomplete or duplicate hourly series');
    if(rows[0].timestamp!=='2026-12-29T00:00:00'||rows.at(-1).timestamp!=='2026-12-30T23:00:00')throw new Error('Unexpected snapshot window');
    return {...e,rows};
  });
}
export function persistenceMetrics(rows) {
  if(rows.length!==48)throw new Error('Expected 48 hourly readings');
  const initial=rows[23].value;
  const test=rows.slice(24);
  const errors=test.map(row=>initial-row.value);
  return {initial,n:errors.length,mae:errors.reduce((a,b)=>a+Math.abs(b),0)/errors.length,rmse:Math.sqrt(errors.reduce((a,b)=>a+b*b,0)/errors.length),min:Math.min(...rows.map(r=>r.value)),max:Math.max(...rows.map(r=>r.value))};
}
export async function loadLatviaSnapshot(){
  if(!globalThis.crypto?.subtle)throw new Error('Source checksum verification unavailable');
  const pairs=await Promise.all(Object.entries(SNAPSHOT_FILES).map(async ([name, expected])=>{
    const response=await fetch('/latvia/'+name,{cache:'force-cache'});
    if(!response.ok)throw new Error('Public evidence unavailable: '+name);
    const bytes=await response.arrayBuffer();
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
    if(digest!==expected)throw new Error('Source checksum mismatch: '+name);
    return [name,JSON.parse(new TextDecoder().decode(bytes))];
  }));
  return parseLatviaSnapshot(Object.fromEntries(pairs));
}
