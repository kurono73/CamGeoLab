"""A bounded, unified activity log across workers and cached/local operations."""
from datetime import datetime,timezone
from pathlib import Path
import json,platform,time,traceback
import bpy


def record(main,event,details=None,raw=None):
    try:
        folder=Path(bpy.utils.extension_path_user(main.PACKAGE,path='logs',create=True))
        path=folder/'activity.log'
        if path.exists() and path.stat().st_size>5*1024*1024:path.replace(folder/'activity.previous.log')
        with path.open('a',encoding='utf-8') as log:
            log.write('\n['+datetime.now(timezone.utc).isoformat(timespec='seconds')+'] '+event+'\n')
            if details is not None:log.write(json.dumps(details,ensure_ascii=False,indent=2,default=str)+'\n')
            if raw:log.write('--- Worker output ---\n'+raw+'\n--- End worker output ---\n')
        main.preferences().last_log=str(path)
    except OSError:pass  # Logging must never stop a successful operation.


def begin(main,action,payload,command):
    record(main,'Started: '+action,dict(blender=bpy.app.version_string,platform=platform.platform(),
           command=list(map(str,command)),settings=payload))
    return time.monotonic()


def complete(main,job,code,path):
    path=Path(path)
    try:
        with path.open('rb') as handle:
            size=path.stat().st_size
            handle.seek(max(0,size-1024*1024))
            output=handle.read().decode('utf-8',errors='replace')
    except OSError:output=''
    started=job.get('started')
    record(main,'Worker finished: '+job['action'],dict(exit_code=code,
           elapsed_seconds=round(time.monotonic()-started,3) if started else None,
           process_log=str(path)),raw=output)


def result(main,action,data):
    summary={key:data[key] for key in ('ready','key','depth','texture','mesh','points','surfaces','width','height',
             'valid_pixels','device','warning','report','runtime','depth_sampling') if key in data}
    if 'results' in data:summary['result_frames']=[row.get('frame') for row in data['results']]
    if 'views' in data:summary['sample_frames']=[row['entry']['frame'] for row in data['views']]
    if 'fusion' in data:summary['fusion_report']=data['fusion'].get('report')
    record(main,'Result: '+action,summary)


def error(main,action,exc):
    record(main,'Failed: '+action,dict(error=str(exc),traceback=traceback.format_exc()))
