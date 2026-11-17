"""Drop-in RGB camera renderers with presentation-only lung materials.

The original native viewer and its recording renderer remain coupled. These
profiles apply to the tip camera, whose own scene can show an opaque lumen
without changing the external transparent lung, contact surface or camera FOV.
"""
import copy
import os
import subprocess
import sys
import warnings

import mujoco
import numpy as np

from .profiles import selected_profile

LUNG_COLOR = (.90, .67, .69, 1.)
_PREFLIGHT = None


def camera_scene_options(model, camera, scene_option=None):
    """Keep measurement markers out of the embedded lens, only in its scene."""
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'tip_camera')
    if isinstance(camera, str):
        selected = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    elif isinstance(camera, mujoco.MjvCamera):
        selected = camera.fixedcamid if camera.type == mujoco.mjtCamera.mjCAMERA_FIXED else -1
    else:
        selected = camera
    if tip_id < 0 or selected != tip_id:
        return scene_option
    # tip_center is a measurement site on the optical window; its display ball
    # would otherwise sit directly in front of the now-recessed camera. Do not
    # alter the model, tracking coordinates, caller options or external viewer.
    option = copy.copy(scene_option) if scene_option is not None else mujoco.MjvOption()
    option.sitegroup[:] = 0
    return option


class ClassicTipCamera(mujoco.Renderer):
    backend = 'classic_original'

    def update_scene(self, data, camera=-1, scene_option=None):
        return super().update_scene(data, camera=camera,
            scene_option=camera_scene_options(self._model, camera, scene_option))


def lung_geom_id(model):
    mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, 'visual_mesh')
    if mesh < 0:
        return -1
    ids = np.flatnonzero((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
                         & (model.geom_dataid == mesh))
    return int(ids[0]) if len(ids) else -1


class EnhancedCamera:
    """Classic GPU renderer with a local opaque wall and camera light."""
    backend = 'classic_enhanced'

    def __init__(self, model, *, height=480, width=480, xml_path=None):
        self.model = model
        self.height, self.width = height, width
        self.lung_id = lung_geom_id(model)
        self._resource_model = model
        self._texture_id = -1
        self._material_id = -1
        if xml_path is not None and self.lung_id >= 0:
            from .materials import textured_resources, verify_display_geometry
            self._resource_model = textured_resources(str(xml_path))
            verify_display_geometry(model,self._resource_model)
            mat = self._resource_model.material('bronchial_mucosa').id
            self._material_id = mat
            self._texture_id = int(self._resource_model.mat_texid[mat,int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
        self._renderer = ClassicTipCamera(self._resource_model, height=height, width=width)
        # The GPU owns the added UV/texture resources. Scene transforms and
        # masks still come from the live original model, including manual edits.
        self._renderer._model = model
        self._original_flags = self._renderer.scene.flags.copy()
        self._floor_id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'floor')

    def update_scene(self, data, camera=-1, scene_option=None):
        self._renderer.scene.flags[:] = self._original_flags
        self._renderer.update_scene(data, camera=camera, scene_option=scene_option)
        scene = self._renderer.scene
        wall_visible = False
        for geom in scene.geoms[:scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == self.lung_id:
                wall_visible = True
                geom.rgba[:] = (1.,1.,1.,1.) if self._texture_id >= 0 else LUNG_COLOR
                geom.transparent = False
                geom.specular = .90
                geom.shininess = .42
                geom.reflectance = 0.
                if self._texture_id >= 0:
                    geom.texid = self._texture_id
                    geom.matid = self._material_id
                    geom.texcoord = True
                    geom.texuniform = False
                    geom.texrepeat[:] = (1.,1.)
        if not wall_visible:
            return
        # Beyond the cut model outlets use an unlit background, not the virtual
        # checkerboard floor. All openings and their collision boundaries stay.
        for geom in scene.geoms[:scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == self._floor_id:
                geom.rgba[3] = 0.
                geom.transparent = True
        scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
        scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False
        # A local camera lamp provides depth cues without changing mjModel
        # lights, visual settings, physics options, or the viewer's own scene.
        origin = np.mean([c.pos for c in scene.camera], axis=0)
        forward, up = scene.camera[0].forward, scene.camera[0].up
        right = np.cross(forward, up)
        # Small LEDs next to the optical window create moving wet highlights.
        # Keep lighting local: nearby mucosa is pale, deeper branches remain dark.
        for index, side in enumerate((1., -1.)):
            light = scene.lights[index]
            light.type = mujoco.mjtLightType.mjLIGHT_SPOT
            light.headlight = False
            light.pos[:] = origin + .001*forward + side*.0008*right + .00025*up
            light.dir[:] = forward
            light.ambient[:] = .015 if index == 0 else .005
            light.diffuse[:] = (2.05, 2.02, 2.02) if index == 0 else (.20, .21, .22)
            light.specular[:] = 1.50 if index == 0 else .40
            light.attenuation[:] = (1., 8., 3600.)
            light.cutoff = 85.
            light.exponent = .8
            light.castshadow = False
        scene.nlight = 2
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = False

    def render(self):
        return self._renderer.render()

    def close(self):
        self._renderer.close()


def filament_preflight():
    """Contain native backend/asset fatal errors before opening the workbench."""
    global _PREFLIGHT
    if _PREFLIGHT is None:
        # Import Studio first: the 4.0 Windows package registers the filament:
        # material provider there, not in the mjrf module. Explicit OpenGL is
        # required by this wheel; its default Vulkan backend is not built in.
        code = '''import mujoco, mujoco.studio
from mujoco import mjrf
ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
ctx.flush()
del ctx
print("FILAMENT_READY")
'''
        try:
            result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                                    text=True, timeout=30, env=os.environ.copy(),
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            _PREFLIGHT = (result.returncode == 0 and 'FILAMENT_READY' in result.stdout,
                          (result.stderr or result.stdout)[-1600:])
        except (OSError, subprocess.TimeoutExpired) as exc:
            _PREFLIGHT = (False, str(exc))
    return _PREFLIGHT


class FilamentCamera:
    """Retained scene using MuJoCo 4's native Filament renderer (opt-in)."""
    backend = 'filament_opengl'

    def __init__(self, model, *, height=480, width=480, xml_path=None):
        import mujoco.studio  # Registers the packaged material resource provider.
        from mujoco import mjrf
        from mujoco.rendering.filament import renderer
        self.model = model
        self.height, self.width = height, width
        self.lung_id = lung_geom_id(model)
        self._resource_model = model
        if xml_path is not None and self.lung_id >= 0:
            from .materials import textured_resources, verify_display_geometry
            # Each Filament renderer owns mutable display attributes, while
            # cached source resources and the simulation model remain untouched.
            self._resource_model = copy.copy(textured_resources(str(xml_path)))
            verify_display_geometry(model,self._resource_model)
        self._mjrf, self._View = mjrf, renderer.View
        self._ctx = mjrf.Context(mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
        self._renderer = renderer.Renderer(self._ctx)
        self._scene = self._renderer.scene('tip')
        self._scene.configure_from_model(self._resource_model)
        self._scene.set_msaa(4)
        self._resources = mjrf.ModelResources(self._ctx, self._resource_model)
        self._lights = mjrf.ModelLights(self._scene, self._resources)
        self._objects = mjrf.ModelRenderables(self._scene, self._resources)
        self._pixels = np.empty((height, width, 3), dtype=np.uint8)
        self._renderer.target('rgb', self._pixels)
        self._view = None
        self._floor_id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'floor')
        self._floor_removed = False

    def update_scene(self, data, camera=-1, scene_option=None):
        if isinstance(camera, mujoco.MjvCamera):
            cam = copy.copy(camera)
        else:
            cam = mujoco.MjvCamera()
            if isinstance(camera, str):
                camera = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
                if camera < 0:
                    raise ValueError('Unknown camera name')
            if camera < -1 or camera >= self.model.ncam:
                raise ValueError('Camera index out of bounds')
            if camera == -1:
                mujoco.mjv_defaultFreeCamera(self.model, cam)
            else:
                cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                cam.fixedcamid = camera
        opt = camera_scene_options(self.model, cam, scene_option)
        if opt is None:
            opt = mujoco.MjvOption()
        if self._resource_model is not self.model:
            for name in ('geom_group','flex_group','geom_size','geom_rgba','flex_rgba'):
                getattr(self._resource_model,name)[:] = getattr(self.model,name)
            self._resource_model.geom_rgba[self.lung_id] = (1.,1.,1.,1.)
        self._objects.set_options(opt)
        self._objects.update(data)
        self._lights.update(data)
        wall_visible = self.lung_id >= 0 and bool(opt.geomgroup[self.model.geom_group[self.lung_id]])
        if self._floor_id >= 0 and wall_visible != self._floor_removed:
            floor = self._objects.get_renderable(mujoco.mjtObj.mjOBJ_GEOM,self._floor_id)
            if floor is not None:
                if wall_visible:
                    self._scene.remove_renderable(floor)
                else:
                    self._scene.add_renderable(floor)
                self._floor_removed = wall_visible
        if self.lung_id >= 0:
            wall = self._objects.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, self.lung_id)
            if wall is not None:
                material = wall.get_material()
                material.color = (1.,1.,1.,1.) if self._resource_model is not self.model else LUNG_COLOR
                material.metallic = 0.
                material.roughness = .18
                material.reflectance = .45
                wall.set_material(material)
        # Copy every projection field explicitly. The bundled Renderer helper
        # omits frustum_center/width/orthographic when given an MjvGLCamera.
        gl = mujoco.mjv_camera2GLCamera(self.model, data, cam)
        fc = self._mjrf.Camera()
        for name in ('pos','forward','up','frustum_bottom','frustum_top',
                     'frustum_near','frustum_far','frustum_center','frustum_width','orthographic'):
            setattr(fc, name, getattr(gl, name))
        self._view = self._View(scene='tip', target='rgb', camera=fc,
                               headlight=True, headlight_intensity=30000.,
                               shadows=False, reflections=False, haze=False, skybox=not wall_visible)

    def render(self):
        if self._view is None:
            raise RuntimeError('update_scene must precede render')
        self._renderer.render([self._view])
        # Caller owns the frame, as with the original classic Renderer.
        return self._pixels.copy()

    def close(self):
        # Destroy resources in dependency order before releasing the context.
        self._view = None
        self._objects = self._lights = self._resources = None
        self._scene = self._renderer = None
        if self._ctx is not None:
            self._ctx.flush()
            self._ctx = None


def create_tip_renderer(model, *, height=480, width=480, profile=None, xml_path=None):
    profile = selected_profile(profile)
    if profile == 'original':
        return ClassicTipCamera(model, height=height, width=width)
    if profile == 'filament':
        ready, reason = filament_preflight()
        if ready:
            try:
                return FilamentCamera(model, height=height, width=width, xml_path=xml_path)
            except Exception as exc:
                reason = str(exc)
        warnings.warn(f'Filament unavailable; using enhanced classic camera: {reason}', RuntimeWarning)
    try:
        return EnhancedCamera(model, height=height, width=width, xml_path=xml_path)
    except Exception as exc:
        warnings.warn(f'Textured camera unavailable; preserving original renderer: {exc}', RuntimeWarning)
        return ClassicTipCamera(model, height=height, width=width)
