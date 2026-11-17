"""Smooth, vascular airway tissue and a separate thin wet surface layer.

Object-space mapping follows the airway during breathing. Detail is shading
only: the full display mesh and all MuJoCo contact geometry stay untouched.
"""
from pathlib import Path
import bpy


def create_mucosa_material(*, subsurface_weight=0., subsurface_scale=.0003):
    material = bpy.data.materials.new('bronchus_tissue')
    material.use_nodes = True
    material.diffuse_color = (.65, .32, .36, 1.)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    shader.inputs['IOR'].default_value = 1.38
    shader.inputs['Specular IOR Level'].default_value = .4
    shader.inputs['Subsurface Weight'].default_value = subsurface_weight
    shader.inputs['Subsurface Scale'].default_value = subsurface_scale
    shader.inputs['Subsurface Radius'].default_value = (1., .45, .25)
    shader.inputs['Coat Weight'].default_value = .55
    shader.inputs['Coat IOR'].default_value = 1.333
    shader.inputs['Coat Roughness'].default_value = .12

    coords = nodes.new('ShaderNodeTexCoord')
    coords.label = 'Tissue coordinates in metres, attached to the airway'
    scale = nodes.new('ShaderNodeVectorMath')
    scale.operation = 'SCALE'
    scale.inputs['Scale'].default_value = 50.  # 20 mm repeat, independent of mesh bounds
    links.new(coords.outputs['Object'], scale.inputs[0])
    albedo = nodes.new('ShaderNodeTexImage')
    albedo.label = 'Pigment and subepithelial vessels; no baked light'
    albedo.image = bpy.data.images.load(str(Path(__file__).with_name('assets') /
                                          'airway_mucosa_albedo.png'), check_existing=True)
    albedo.image.colorspace_settings.name = 'sRGB'
    albedo.projection = 'BOX'
    albedo.projection_blend = .35
    albedo.extension = 'REPEAT'
    albedo.interpolation = 'Linear'
    links.new(scale.outputs['Vector'], albedo.inputs['Vector'])
    links.new(albedo.outputs['Color'], shader.inputs['Base Color'])

    def noise(label, frequency, detail):
        node = nodes.new('ShaderNodeTexNoise')
        node.label = label
        node.inputs['Scale'].default_value = frequency
        node.inputs['Detail'].default_value = detail
        node.inputs['Roughness'].default_value = .5
        links.new(coords.outputs['Object'], node.inputs['Vector'])
        return node

    film = noise('Subtle liquid-film variation, not wall displacement', 450., 2.)
    roughness = nodes.new('ShaderNodeMapRange')
    roughness.inputs['From Min'].default_value = 0.
    roughness.inputs['From Max'].default_value = 1.
    roughness.inputs['To Min'].default_value = .34
    roughness.inputs['To Max'].default_value = .46
    links.new(film.outputs['Fac'], roughness.inputs['Value'])
    links.new(roughness.outputs['Result'], shader.inputs['Roughness'])
    film_roughness = nodes.new('ShaderNodeMapRange')
    film_roughness.inputs['To Min'].default_value = .13
    film_roughness.inputs['To Max'].default_value = .23
    links.new(film.outputs['Fac'], film_roughness.inputs['Value'])
    links.new(film_roughness.outputs['Result'], shader.inputs['Coat Roughness'])

    grain = noise('Fine tissue grain without coarse orange-peel relief', 2800., 2.)
    bump = nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .3
    bump.inputs['Distance'].default_value = .0001  # 0.1 mm shading scale, formerly 3 mm
    links.new(grain.outputs['Fac'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    liquid_normal = nodes.new('ShaderNodeBump')
    liquid_normal.inputs['Strength'].default_value = .08
    liquid_normal.inputs['Distance'].default_value = .000025
    links.new(film.outputs['Fac'], liquid_normal.inputs['Height'])
    links.new(bump.outputs['Normal'], liquid_normal.inputs['Normal'])
    links.new(liquid_normal.outputs['Normal'], shader.inputs['Coat Normal'])
    material['appearance_profile'] = 'reference_mucosa_20261117'
    return material
