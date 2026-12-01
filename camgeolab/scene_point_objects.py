"""Editable point attributes with native Geometry Nodes point-cloud display."""
import bpy,numpy as np


def create_points(arrays,label,scale=1):
    mesh=bpy.data.meshes.new('CamGeoLab Points')
    mesh.from_pydata((arrays['positions']*scale).tolist(),[],[]);mesh.update()
    count=len(mesh.vertices)
    color=mesh.color_attributes.new(name='Color',type='FLOAT_COLOR',domain='POINT')
    color.data.foreach_set('color',np.c_[arrays['colors'],np.ones(count)].astype(np.float32).ravel())
    mesh.color_attributes.active_color=color
    normal=mesh.attributes.new(name='surface_normal',type='FLOAT_VECTOR',domain='POINT')
    normal.data.foreach_set('vector',arrays['normals'].astype(np.float32).ravel())
    radius=mesh.attributes.new(name='point_radius',type='FLOAT',domain='POINT')
    radius.data.foreach_set('value',(arrays['radius']*scale).astype(np.float32))
    view=mesh.attributes.new(name='source_view',type='INT',domain='POINT');view.data.foreach_set('value',arrays['views'])
    obj=bpy.data.objects.new('CamGeoLab_Points_'+label,mesh)
    material=bpy.data.materials.new('CamGeoLab Point Color');material.use_nodes=True
    nodes=material.node_tree.nodes;nodes.clear();output=nodes.new('ShaderNodeOutputMaterial')
    emission=nodes.new('ShaderNodeEmission');attribute=nodes.new('ShaderNodeAttribute');attribute.attribute_name='Color'
    material.node_tree.links.new(attribute.outputs['Color'],emission.inputs['Color'])
    material.node_tree.links.new(emission.outputs['Emission'],output.inputs['Surface']);mesh.materials.append(material)
    group=bpy.data.node_groups.new('CamGeoLab Point Display','GeometryNodeTree')
    group.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    group.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    control=group.interface.new_socket(name='Point Size',in_out='INPUT',socket_type='NodeSocketFloat')
    control.default_value=1;control.min_value=0;control.max_value=100
    control.description='Multiply generated point radii without changing positions or rerunning depth estimation'
    nodes=group.nodes;source=nodes.new('NodeGroupInput');target=nodes.new('NodeGroupOutput')
    points=nodes.new('GeometryNodeMeshToPoints');points.mode='VERTICES'
    size=nodes.new('GeometryNodeInputNamedAttribute');size.data_type='FLOAT';size.inputs['Name'].default_value='point_radius'
    multiply=nodes.new('ShaderNodeMath');multiply.operation='MULTIPLY'
    assign=nodes.new('GeometryNodeSetMaterial');assign.inputs['Material'].default_value=material
    group.links.new(source.outputs['Geometry'],points.inputs['Mesh'])
    group.links.new(size.outputs['Attribute'],multiply.inputs[0]);group.links.new(source.outputs['Point Size'],multiply.inputs[1])
    group.links.new(multiply.outputs[0],points.inputs['Radius'])
    group.links.new(points.outputs['Points'],assign.inputs['Geometry']);group.links.new(assign.outputs['Geometry'],target.inputs['Geometry'])
    modifier=obj.modifiers.new('Point Cloud Display','NODES');modifier.node_group=group
    return obj
