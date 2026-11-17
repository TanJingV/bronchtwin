"""Render settings; never change the physics model or mesh coordinates."""
import os

PROFILES = ('original', 'enhanced', 'filament')
# Qualified with the original workbench, control traces, contacts and recording.
DEFAULT_PROFILE = 'enhanced'


def apply_robot_palette(model):
    """Use a slightly darker transition blue for the passive shaft only."""
    import mujoco
    reference = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'cable_stiffG_transition_0')
    if reference < 0:
        reference = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'cable_stiffG29')
    if reference < 0:
        return ()
    rgb = model.geom_rgba[reference,:3].copy() * .88
    changed = []
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        suffix = name.removeprefix('cable_stiffG')
        # G29 is the last part of the refined blue transition, not the shaft.
        if name.startswith('cable_stiffG') and suffix.isdigit() and name != 'cable_stiffG29':
            model.geom_rgba[gid,:3] = rgb
            changed.append(gid)
    return tuple(changed)


def selected_profile(profile=None):
    value = profile or os.environ.get('BRONCHOSCOPE_RENDER_PROFILE') or DEFAULT_PROFILE
    value = value.strip().lower()
    if value not in PROFILES:
        raise ValueError(f'Unknown render profile {value!r}; expected {PROFILES}')
    return value


def add_lung_overview(plotter, mesh, *, profile=None, picking=False):
    """Keep the original mesh, opacity, camera and picking coordinates."""
    profile = selected_profile(profile)
    if profile == 'original':
        if picking:
            return plotter.add_mesh(mesh, color='#D98989', opacity=.72,
                                    smooth_shading=True, specular=.25, specular_power=18)
        return plotter.add_mesh(mesh, color='lightgray', opacity=.5)
    # Normals are display data; smooth shading neither decimates nor moves points.
    # Avoid depth peeling / SSAO here: both add passes to every Qt paint event.
    plotter.enable_anti_aliasing('fxaa')
    # VTK normal generation can reorient a few source triangles in place.
    # Give the overview its own mesh so the virtual camera and picking source
    # retain their exact original cells as well as their original coordinates.
    display_mesh = mesh.copy(deep=True)
    return plotter.add_mesh(display_mesh, color='#D59EA2', opacity=.72 if picking else .5,
                            smooth_shading=True, split_sharp_edges=False,
                            ambient=.16, diffuse=.78, specular=.48, specular_power=64)
