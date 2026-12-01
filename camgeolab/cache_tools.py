"""Cache accounting/clear UI. Filesystem work runs outside Blender's UI thread."""
from pathlib import Path
import importlib,json,threading
import bpy
from bpy.app.handlers import persistent
from bpy.types import Operator
from bpy.props import EnumProperty
from . import cache_storage,task_logging
from .translations import text as tr

_task=None
_latest=None
_refresh_requested=False


def main():return importlib.import_module(__package__)
def busy():return _task is not None and _task['clear']
def working():return _task is not None
def parent():return Path(bpy.path.abspath(main().preferences().runtime_path)).resolve().parent


def available():
    addon=main()
    return not working() and addon._job is None and not addon.scene_tools.busy()


def protected_inputs():
    paths=[];folders=[]
    for value in (*bpy.data.images,*bpy.data.movieclips):
        if not value.users or not value.filepath or getattr(value,'packed_file',None):continue
        path=Path(bpy.path.abspath(value.filepath,library=value.library)).resolve()
        paths.append(path)
        if value.source=='SEQUENCE':folders.append(path.parent)
    return paths,folders


def start(clear=False,scope='ALL'):
    global _task
    root=parent();protected,folders=protected_inputs();stop=threading.Event()
    state=dict(parent=root,clear=clear,scope=scope,stop=stop)
    def work():
        try:state['report']=cache_storage.inspect(root,scope,clear,protected,folders,stop)
        except Exception as exc:state['error']=str(exc)
    state['thread']=threading.Thread(target=work,daemon=True)
    _task=state;state['thread'].start()
    if not bpy.app.timers.is_registered(poll):bpy.app.timers.register(poll,first_interval=.1,persistent=True)
    main().redraw()


def poll():
    global _task,_latest
    if not _task:return None
    if _task['thread'].is_alive():return .2
    _latest=_task;_task=None
    if _latest['stop'].is_set():
        _latest.pop('report',None);_latest['error']='Cache update cancelled; refresh again'
    task_logging.record(main(),'Cache cleared' if _latest['clear'] else 'Cache measured',
                        {k:v for k,v in _latest.items() if k not in {'thread','stop'}})
    main().redraw()
    return None


def request_refresh():
    global _refresh_requested
    _refresh_requested=True
    if not bpy.app.timers.is_registered(auto_refresh):bpy.app.timers.register(auto_refresh,first_interval=.5)


def auto_refresh():
    global _refresh_requested
    if not _refresh_requested:return None
    if not available():return .5
    _refresh_requested=False;start()
    return None


@persistent
def cancel(_unused=None):
    global _task,_refresh_requested
    _refresh_requested=False
    if _task:
        _task['stop'].set();_task['thread'].join(timeout=.5)
        # Keep the task marked busy if the filesystem call is still completing.


def shutdown():
    global _task
    cancel()
    if bpy.app.timers.is_registered(poll):bpy.app.timers.unregister(poll)
    if bpy.app.timers.is_registered(auto_refresh):bpy.app.timers.unregister(auto_refresh)
    _task=None


def size(value):
    for unit in ('B','KiB','MiB','GiB','TiB'):
        if value<1024 or unit=='TiB':return f'{value:.1f} {unit}'
        value/=1024


class CAMGEOLAB_OT_cache_measure(Operator):
    bl_idname='camgeolab.cache_measure'
    bl_label='Refresh Cache Size'
    bl_description='Measure calibration, depth/fusion and mesh cache disk usage in the background'
    @classmethod
    def poll(cls,context):return available()
    def execute(self,context):start();return {'FINISHED'}


class CAMGEOLAB_OT_cache_clear(Operator):
    bl_idname='camgeolab.cache_clear'
    bl_label='Clear Cache'
    bl_description='Delete generated cache files; keep models, Python environments, generated scene objects and unpacked images used by the scene'
    scope:EnumProperty(name='Cache',items=[('ALL','All Caches','Clear all generated analysis and reconstruction caches'),
        ('CALIBRATION','Calibration Cache','Clear cached decoded images and perspective fields'),
        ('DEPTH','Depth / Fusion Cache','Clear cached depth and fused observations'),
        ('MESH','Mesh Cache','Clear cached reconstructed meshes and point arrays')],default='ALL')
    @classmethod
    def poll(cls,context):return available()
    def invoke(self,context,event):return context.window_manager.invoke_props_dialog(self,width=420)
    def draw(self,context):
        self.layout.prop(self,'scope')
        self.layout.label(text=tr('Models and Python environments are kept'))
        self.layout.label(text=tr('Unpacked images used by the scene are kept'))
    def execute(self,context):start(True,self.scope);return {'FINISHED'}


def draw(layout):
    header,body=layout.panel('camgeolab_cache_storage',default_closed=True)
    header.label(text=tr('Cache Storage'),icon='DISK_DRIVE')
    if not body:return
    data=_latest if _latest and _latest['parent']==parent() else None
    if working():body.label(text=tr('Updating cache storage...'),icon='TIME')
    body.operator('camgeolab.cache_measure',icon='FILE_REFRESH')
    total=0
    for category,label in [('CALIBRATION','Calibration Cache'),('DEPTH','Depth / Fusion Cache'),('MESH','Mesh Cache')]:
        info=data.get('report',{}).get(category) if data else None
        row=body.row(align=True)
        row.label(text=tr(label))
        row.label(text=size(info['bytes']) if info else tr('Not measured'))
        row.operator('camgeolab.cache_clear',text='',icon='TRASH').scope=category
        if info:total+=info['bytes']
    if data and 'report' in data:
        body.label(text=tr('Total')+': '+size(total))
        if any(v['retained_files'] for v in data['report'].values()):body.label(text=tr('In-use or unrelated files are retained'),icon='INFO')
        if any(v['errors'] for v in data['report'].values()):body.label(text=tr('Some files could not be cleared; see log'),icon='ERROR')
    if data and data.get('error'):body.label(text=tr(data['error']),icon='ERROR')
    body.operator('camgeolab.cache_clear',text=tr('Clear All Caches'),icon='TRASH').scope='ALL'
    body.label(text=tr('Models and Python environments are kept'))


CLASSES=(CAMGEOLAB_OT_cache_measure,CAMGEOLAB_OT_cache_clear)
