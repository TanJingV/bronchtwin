"""Per-pixel wet mucosa in the existing VTK optical view, without source edits."""
import warnings

import numpy as np

from .profiles import selected_profile


def display_surface(mesh):
    """Duplicate UV seam vertices only; preserve the source triangle positions."""
    import pyvista as pv
    from .materials import mucosa_atlas
    atlas = mucosa_atlas()
    faces = np.asarray(mesh.faces).reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise ValueError('Mucosa material requires a triangular display surface')
    original = np.asarray(mesh.points)[faces[:, 1:]]
    if not np.array_equal(original, atlas['vertices'][atlas['faces']]):
        raise ValueError('Mucosa atlas belongs to a different source mesh')
    mapped = atlas['vmapping']
    indices = atlas['indices']
    surface = pv.PolyData(atlas['vertices'][mapped].copy(),
        np.column_stack((np.full(len(indices), 3), indices)).ravel())
    surface.active_texture_coordinates = atlas['uv'].copy()
    surface.point_data['Normals'] = atlas['normals'][mapped].copy()
    surface.point_data.active_normals_name = 'Normals'
    return surface


def add_endoscope_lung(plotter, mesh, *, profile=None):
    """Keep the optical view/projection and segmentation source under UI control."""
    import pyvista as pv
    from .materials import ATLAS
    if selected_profile(profile) == 'original':
        return plotter.add_mesh(mesh.copy(deep=True), color='#c06c6c', specular=.3,
                                specular_power=20, diffuse=.3, ambient=.6,
                                smooth_shading=True, opacity=1.)
    try:
        surface = display_surface(mesh)
        texture = pv.read_texture(ATLAS)
        texture.SetUseSRGBColorSpace(True)
        texture.InterpolateOn()
        actor = plotter.add_mesh(surface, texture=texture, color='white', opacity=1.,
            smooth_shading=True, split_sharp_edges=False, pbr=True, metallic=0.,
            roughness=.20, ambient=.025, diffuse=1.)
        # VTK 9's PBR path reads albedoTex, not the classic actor texture slot.
        actor.GetProperty().SetBaseColorTexture(texture)
        actor.GetProperty().SetCoatStrength(.65)
        actor.GetProperty().SetCoatRoughness(.10)
        actor.GetProperty().SetCoatIOR(1.33)
        actor.SetTexture(None)
    except (OSError, ValueError) as exc:
        warnings.warn(f'Mucosa atlas unavailable in virtual view: {exc}', RuntimeWarning)
        actor = plotter.add_mesh(mesh.copy(deep=True), color='#D9A1A8', opacity=1.,
            smooth_shading=True, specular=.75, specular_power=70, ambient=.025, diffuse=.95)
    plotter.set_background('black')
    plotter.remove_all_lights()
    lights = tuple(pv.Light(light_type='scene light', color='white', intensity=intensity,
        positional=True, cone_angle=85., attenuation_values=(1., .008, .0036))
        for intensity in (3.2, .55))
    for light in lights:
        plotter.add_light(light)
    plotter._mucosa_lights = lights
    update_endoscope_lights(plotter)
    return actor


def update_endoscope_lights(plotter):
    """Follow the existing camera in source millimeters; do not move its pose."""
    lights = getattr(plotter, '_mucosa_lights', ())
    if not lights:
        return
    camera = plotter.camera
    position = np.asarray(camera.position)
    forward = np.asarray(camera.focal_point)-position
    forward /= max(np.linalg.norm(forward), 1e-12)
    up = np.asarray(camera.up)
    right = np.cross(forward, up)
    right /= max(np.linalg.norm(right), 1e-12)
    up = np.cross(right, forward)
    for light, side in zip(lights, (1., -1.)):
        light.position = position+forward+side*.8*right+.25*up
        light.focal_point = np.asarray(light.position)+forward*20.
