"""Compile texture resources separately; the simulator keeps its original model."""
from functools import lru_cache
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ALBEDO = Path(__file__).with_name('assets')/'bronchial_mucosa_albedo.png'
ATLAS = ALBEDO.with_name('bronchial_mucosa_atlas.png')
ATLAS_LAYOUT = ALBEDO.with_name('bronchial_mucosa_atlas.npz')


@lru_cache(maxsize=1)
def mucosa_atlas():
    """Load pre-baked display attributes; no baking library runs in the UI."""
    with np.load(ATLAS_LAYOUT) as saved:
        result = {name: saved[name] for name in saved.files}
    for value in result.values():
        value.setflags(write=False)
    return result


@lru_cache(maxsize=2)
def textured_resources(xml_path):
    """Keep every triangle position; add continuous 18 mm mucosa color.

    A padded UV atlas samples smooth three-plane material coordinates, so a
    triangle's dominant axis no longer creates visible color/vascular seams.
    An unknown mesh retains the simple fallback mapping. Neither path moves,
    decimates or adds triangles, collision surfaces, or dynamics updates.
    """
    xml_path = Path(xml_path).resolve()
    spec = mujoco.MjSpec.from_file(str(xml_path))
    target = spec.mesh('visual_mesh')
    if target is None:
        raise ValueError('No visual_mesh material target')
    mesh_path = Path(target.file)
    if not mesh_path.is_absolute():
        mesh_path = xml_path.parent / str(spec.meshdir) / mesh_path
    mesh = trimesh.load_mesh(mesh_path, process=False)
    vertices, inverse = np.unique(mesh.vertices,axis=0,return_inverse=True)
    faces = inverse[mesh.faces]
    triangles = vertices[faces]
    normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    axis = np.argmax(np.abs(normals),axis=1)
    # Raw file units are converted by the existing mesh scale, not guessed.
    scaled = triangles * np.asarray(target.scale)
    uv = np.empty((len(faces),3,2),dtype=np.float32)
    for a,dims in enumerate(((1,2),(0,2),(0,1))):
        uv[axis==a] = scaled[axis==a][:,:,dims] / .020
    texture = ALBEDO
    atlas = None
    if ATLAS.is_file() and ATLAS_LAYOUT.is_file():
        candidate = mucosa_atlas()
        if hashlib.sha256(mesh_path.read_bytes()).hexdigest() == str(candidate['source_sha256']):
            atlas = candidate
            if not np.array_equal(vertices[faces], atlas['vertices'][atlas['faces']]):
                raise ValueError('Material atlas does not match the original triangles')
            uv = atlas['uv'][atlas['indices']]
            texture = ATLAS
    target.file = ''
    target.uservert = vertices.ravel().tolist()
    target.userface = faces.ravel().tolist()
    target.usertexcoord = uv.ravel().tolist()
    target.userfacetexcoord = np.arange(len(faces)*3).tolist()
    if atlas is not None:
        target.usernormal = atlas['normals'].ravel().tolist()
        target.userfacenormal = faces.ravel().tolist()
    # The lumen is a smooth mucosal surface. Preserve every position and
    # triangle, but average shading normals across the STL's artificial edges.
    target.smoothnormal = True
    # PNG stores its top row first; atlas UVs use the usual bottom-left origin.
    spec.add_texture(name='bronchial_mucosa_albedo',type=mujoco.mjtTexture.mjTEXTURE_2D,
                     file=str(texture),vflip=atlas is not None)
    material = spec.add_material(name='bronchial_mucosa',rgba=[1.,1.,1.,1.],
                                 specular=.90,shininess=.42,metallic=0.,roughness=.18)
    names = list(material.textures)
    names[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = 'bronchial_mucosa_albedo'
    material.textures = names
    for geom in spec.geoms:
        if geom.meshname == 'visual_mesh':
            geom.material = 'bronchial_mucosa'
            geom.rgba = [1.,1.,1.,1.]
    model = spec.compile()
    return model


def verify_display_geometry(original, resources):
    """Guard against a resource compilation silently moving the visible wall."""
    for attr in ('ngeom','nbody','ncam','nmesh'):
        if getattr(original,attr) != getattr(resources,attr):
            raise ValueError(f'Render resource layout differs: {attr}')
    for attr in ('mesh_pos','mesh_quat','geom_pos','geom_quat'):
        if not np.allclose(getattr(original,attr),getattr(resources,attr),atol=1e-12,rtol=0):
            raise ValueError(f'Render resource geometry differs: {attr}')
    mid = original.mesh('visual_mesh').id
    def triangles(m):
        v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
        f=m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]
        return v[f]
    if not np.array_equal(triangles(original),triangles(resources)):
        raise ValueError('Render resource wall triangles differ')
