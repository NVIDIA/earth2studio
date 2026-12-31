"""Reproduce the limited Latvian public-feed checks, using preserved original JSON.
No historical flood forecast, live warning, or independent sensor calibration.
Only Python standard library required.
"""
import json, math, hashlib, copy, csv
from datetime import datetime, timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(name):
    p=ROOT/name
    b=p.read_bytes()
    obj=json.loads(b)
    assert obj['success']
    return obj['result']['records'], hashlib.sha256(b).hexdigest()
stations, sh=read('stations.json')
params, ph=read('parameters.json')
stationmap={r['STATION_ID']:r for r in stations}
param=next(p for p in params if p['ABBREVIATION']=='LIMEN')
assert param['MEASUREMENT_UNIT']=='cm' and param['SCALE']==1
def validate(rows, station):
    ordered=sorted(rows,key=lambda r:r['DATETIME'])
    assert len(ordered)==48
    ts=[]
    for r in ordered:
        assert r['STATION_ID']==station and r['ABBREVIATION']=='LIMEN'
        t=datetime.fromisoformat(r['DATETIME'])
        assert t.tzinfo is None  # preserve source clock; do not infer zone
        value=r['VALUE']
        assert isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
        assert param['LOWER_LIMIT'] <= value <= param['UPPER_LIMIT']
        ts.append(t)
    assert len(set(ts))==48
    assert all(b-a==timedelta(hours=1) for a,b in zip(ts,ts[1:]))
    return ordered
def baseline(rows):
    # Freeze persistence value from the first half, then score the second half only.
    initial=rows[:24]; holdout=rows[24:]
    cutoff=initial[-1]['DATETIME']; forecast=initial[-1]['VALUE']
    assert all(r['DATETIME']>cutoff for r in holdout)
    errors=[forecast-r['VALUE'] for r in holdout]
    return {'cutoff_source_clock':cutoff,'frozen_value_cm':forecast,
            'n_training_hours':len(initial),'n_evaluation_hours':len(holdout),
            'mae_cm':sum(map(abs,errors))/len(errors),
            'rmse_cm':math.sqrt(sum(e*e for e in errors)/len(errors)),
            'bias_forecast_minus_record_cm':sum(errors)/len(errors),
            'holdout_min_cm':min(r['VALUE'] for r in holdout),
            'holdout_max_cm':max(r['VALUE'] for r in holdout)}
results=[]
with (ROOT/'normalized.csv').open('w',newline='',encoding='utf-8') as f:
    wr=csv.writer(f);wr.writerow(['station_id','station_name','source_datetime_unzoned','water_level_cm','role'])
    for station in ['HD073151','HD073904']:
        records,digest=read(station+'.json')
        rows=validate(records,station)
        controls={}
        for label,mutate in [('missing',lambda x:x.pop()),('duplicate', lambda x:x.__setitem__(1,copy.deepcopy(x[0]))),('null',lambda x:x[0].__setitem__('VALUE',None)),('wrong_parameter',lambda x:x[0].__setitem__('ABBREVIATION','WTEMD'))]:
            altered=copy.deepcopy(rows);mutate(altered)
            try: validate(altered,station)
            except AssertionError: controls[label]='rejected'
            else: raise RuntimeError('failed negative control '+label)
        ref=stationmap[station]
        r={'station':station,'name':ref['NAME'],'longitude':ref['GEOGR1'],'latitude':ref['GEOGR2'],'records':len(rows),
          'first_source_timestamp':rows[0]['DATETIME'],'last_source_timestamp':rows[-1]['DATETIME'],
          'min_cm':min(z['VALUE'] for z in rows),'max_cm':max(z['VALUE'] for z in rows),
          'duplicate_timestamps':0,'missing_values':0,'nonhourly_intervals':0,'out_of_dictionary_range':0,
          'sha256':digest,'retrospective_persistence':baseline(rows),'negative_controls':controls}
        results.append(r)
        for i,z in enumerate(rows): wr.writerow([station,ref['NAME'],z['DATETIME'],z['VALUE'],'initialization' if i<24 else 'evaluation'])
summary={'data_source':'LVĢMC, Latvian Open Data Portal, CC0-1.0; captured 30 Dec 2026','station_metadata_sha256':sh,'parameter_dictionary_sha256':ph,'source_clock':'DATETIME unzoned; no UTC/local basis assumed','parameter':param,'results':results,'qualification':'Retrospective 24-hour constant persistence illustrative baseline, not operational forecast or flood validation; source observations not independently calibrated.'}
(ROOT/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
