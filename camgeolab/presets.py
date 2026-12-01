"""Use Blender's standard Python preset menu and add/remove operators."""
import bpy
from .scene_inputs import animated
from bpy.types import Menu, Operator, Panel
from bl_operators.presets import AddPresetBase

VALUES = ('mode', 'range_mode', 'sample_count', 'include_endpoints','range_start', 'range_end', 'frames',
          'camera_model', 'shared_intrinsics', 'use_clip_sensor', 'sensor_width',
          'manual_focal', 'focal_mm', 'manual_gravity', 'pitch', 'roll', 'device', 'max_edge',
          'use_cache', 'quality_sampling', 'auto_apply', 'apply_lens', 'apply_distortion',
          'apply_pose', 'setup_background', 'set_resolution', 'apply_camera_position',
          'camera_height', 'subject_distance', 'auto_export', 'export_json', 'export_csv',
          'show_overlay', 'overlay_horizon', 'overlay_up', 'overlay_density', 'overlay_opacity',
          'overlay_width', 'horizon_color', 'up_color', 'show_graph', 'graph_value')


class CAMGEOLAB_MT_presets(Menu):
    bl_label = 'Workflow Presets'
    preset_subdir = 'camgeolab/workflow'
    preset_operator = 'script.execute_preset'
    draw = Menu.draw_preset


class CAMGEOLAB_PT_presets(Panel):
    bl_label='Workflow Presets'
    bl_space_type='CLIP_EDITOR'
    bl_region_type='HEADER'
    preset_subdir=CAMGEOLAB_MT_presets.preset_subdir
    preset_operator='script.execute_preset'
    preset_add_operator='camgeolab.preset_add'
    path_menu=Menu.path_menu

    def draw(self,context):
        self.layout.emboss='PULLDOWN_MENU'
        self.layout.operator_context='EXEC_DEFAULT'
        Menu.draw_preset(self,context)


class CAMGEOLAB_OT_preset_add(AddPresetBase, Operator):
    bl_idname = 'camgeolab.preset_add'
    bl_label = 'Add Workflow Preset'
    bl_description = 'Save the current calibration, application and display settings as a Blender preset'
    preset_menu = 'CAMGEOLAB_MT_presets'
    preset_subdir = CAMGEOLAB_MT_presets.preset_subdir
    preset_defines = ['p = bpy.context.scene.camgeolab']
    preset_values = ['p.'+name for name in VALUES]

    @classmethod
    def description(cls, context, properties):
        message = 'Remove the active workflow preset' if properties.remove_active or properties.remove_name else cls.bl_description
        return bpy.app.translations.pgettext_tip(message)


QUALITY_PROFILES = (
    {'max_edge':512,'resolution':1,'da3_resolution':280,'frame_count':3,'fusion_resolution':512,'step':12,'volume_resolution':320,'volume_triangles':150000,'point_step':8},
    {'max_edge':768,'resolution':3,'da3_resolution':504,'frame_count':5,'fusion_resolution':768,'step':8,'volume_resolution':640,'volume_triangles':400000,'point_step':4},
    {'max_edge':1024,'resolution':5,'da3_resolution':672,'frame_count':7,'fusion_resolution':1024,'step':4,'volume_resolution':768,'volume_triangles':800000,'point_step':2},
)


def scene_quality_get(props):
    if props.get('_single_frame_preset',False) and props.frame_mode=='CURRENT':return 4
    if props.get('_quality_custom',False):return 3
    active={'max_edge','step'}
    if props.output_kind=='POINTS':active.discard('step');active.add('point_step')
    elif props.output_kind=='BOTH':active.add('point_step')
    if animated(props) and props.frame_mode!='CURRENT' and props.output_kind!='POINTS' and props.depth_method=='DA3' and props.mesh_source=='FUSED' and props.mesh_method=='VOLUME':
        active.discard('step');active.update(('volume_resolution','volume_triangles'))
    if props.depth_method=='MOGE':active.add('resolution')
    if props.depth_method=='DA3':
        active.add('da3_resolution')
        if animated(props) and props.frame_mode=='AUTO':active.add('frame_count')
        if animated(props) and props.frame_mode!='CURRENT' and props.mesh_source=='FUSED':active.add('fusion_resolution')
    return next((i for i,profile in enumerate(QUALITY_PROFILES) if all(getattr(props,k)==profile[k] for k in active)),3)


def scene_quality_set(props,value):
    if value==4:
        if not props.get('_single_frame_preset',False):
            props['_previous_frame_mode']=props.frame_mode if props.frame_mode!='CURRENT' else 'AUTO'
            props['_previous_mesh_source']=props.mesh_source
        props['_single_frame_preset']=True;props['_quality_custom']=False
        props.frame_mode='CURRENT';props.mesh_source='FRAME'
        return
    if props.get('_single_frame_preset',False) and value<len(QUALITY_PROFILES):
        props.frame_mode=props.get('_previous_frame_mode','AUTO')
        props.mesh_source=props.get('_previous_mesh_source','FUSED')
        props['_single_frame_preset']=False
    if value==3:props['_single_frame_preset']=False
    props['_quality_custom']=value==3
    if 0<=value<len(QUALITY_PROFILES):
        for key,setting in QUALITY_PROFILES[value].items():setattr(props,key,setting)


SCENE_VALUES = ('depth_method','lens_source','max_edge','resolution','da3_resolution',
    'frame_mode','frame_range_mode','frame_count','frame_quality','include_endpoints','mesh_source',
    'output_kind','point_step','point_size','mesh_method','volume_resolution','volume_triangles','image_refine','visibility_cleanup','grid_cleanup',
    'fusion_resolution','fusion_keep_borders','fusion_tolerance','fusion_min_views','fusion_reject',
    'fusion_motion','fusion_motion_pixels','fusion_confidence','fusion_mask_source','fusion_mask_invert','fusion_mask_margin',
    'da3_track_refine','reuse','step','hide_previous_results','scale','track_refine','track_alignment','track_strength',
    'track_max_error','track_min_angle','edge_limit','mask_threshold','invert_mask',
    'pack_texture','auto_project','add_decimate')


class CAMGEOLAB_MT_scene_presets(Menu):
    bl_label='Scene / Mesh Presets'
    preset_subdir='camgeolab/scene'
    preset_operator='script.execute_preset'
    draw=Menu.draw_preset


class CAMGEOLAB_PT_scene_presets(Panel):
    bl_label='Scene / Mesh Presets'
    bl_space_type='VIEW_3D'
    bl_region_type='HEADER'
    preset_subdir=CAMGEOLAB_MT_scene_presets.preset_subdir
    preset_operator='script.execute_preset'
    preset_add_operator='camgeolab.scene_preset_add'
    path_menu=Menu.path_menu

    def draw(self,context):
        self.layout.emboss='PULLDOWN_MENU'
        self.layout.operator_context='EXEC_DEFAULT'
        Menu.draw_preset(self,context)


class CAMGEOLAB_OT_scene_preset_add(AddPresetBase,Operator):
    bl_idname='camgeolab.scene_preset_add'
    bl_label='Add Scene / Mesh Preset'
    bl_description='Save scene reconstruction settings as a Blender preset without clips, cameras, masks, paths or cached results'
    preset_menu='CAMGEOLAB_MT_scene_presets'
    preset_subdir=CAMGEOLAB_MT_scene_presets.preset_subdir
    preset_defines=['p = bpy.context.scene.camgeolab_scene','c = bpy.context.scene.camgeolab']
    preset_values=['p.'+name for name in SCENE_VALUES]+['c.device']

    @classmethod
    def description(cls,context,properties):
        message='Remove this Scene / Mesh preset' if properties.remove_active or properties.remove_name else cls.bl_description
        return bpy.app.translations.pgettext_tip(message)


CLASSES = (CAMGEOLAB_MT_presets, CAMGEOLAB_PT_presets, CAMGEOLAB_OT_preset_add,CAMGEOLAB_MT_scene_presets,
           CAMGEOLAB_PT_scene_presets,CAMGEOLAB_OT_scene_preset_add)
