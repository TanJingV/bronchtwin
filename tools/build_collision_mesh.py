"""Build a separately audited lumen-offset collision candidate in STL mm.

The flex radius is part of the geometry: the center surface is displaced away
from the lumen by the same radius used in MJCF. Never use the visual solid
directly with a 3.5 mm flex radius. This follows the original Blender wall
construction, but starts at the full visual resolution, reduces the lumen
surface with a strong boundary penalty, checks topology/local surface error,
and only then constructs its outward offset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/'mujoco_desktop_system/meshes/assets'
RAYS = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]] +
                [[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)], float)
RAYS /= np.linalg.norm(RAYS, axis=1, keepdims=True)


def scene_for(mesh):
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return scene


def inner_surface(mesh):
    """Same 14-ray lumen classifier and adjacency vote as the Blender source."""
    scene = scene_for(mesh)
    origins = mesh.triangles_center + .3 * mesh.face_normals
    rays = np.concatenate([np.repeat(origins,len(RAYS),axis=0),
                           np.tile(RAYS,(len(origins),1))],axis=1).astype(np.float32)
    hits = scene.cast_rays(o3d.core.Tensor(rays), nthreads=1)['t_hit'].numpy().reshape(-1,len(RAYS))
    lab = ((np.isfinite(hits) & (hits < 40.)).sum(axis=1) >= 12).astype(np.int8)
    adj = mesh.face_adjacency
    for _ in range(3):
        votes = np.bincount(np.r_[adj[:,0],adj[:,1]],
            weights=np.r_[lab[adj[:,1]],lab[adj[:,0]]],minlength=len(lab))
        count = np.bincount(np.r_[adj[:,0],adj[:,1]],minlength=len(lab))
        lab = np.where(count>0,votes*2>=count,lab>0).astype(np.int8)
    chunks = mesh.submesh([np.flatnonzero(lab)],append=True).split(only_watertight=False)
    surface = max(chunks,key=lambda m:len(m.faces))
    return surface, sorted([len(m.faces) for m in chunks], reverse=True)


def topology(mesh):
    edges = np.sort(mesh.edges,axis=1)
    unique,count = np.unique(edges,axis=0,return_counts=True)
    boundary = unique[count==1]
    vertices = np.unique(boundary)
    components = trimesh.graph.connected_components(boundary,nodes=vertices) if len(boundary) else []
    return dict(vertices=len(mesh.vertices),triangles=len(mesh.faces),
        components=len(trimesh.graph.connected_components(mesh.face_adjacency,nodes=np.arange(len(mesh.faces)))),
        boundary_components=len(components), boundary_edges=len(boundary),
        nonmanifold_edges=int((count>2).sum()),euler_characteristic=int(mesh.euler_number)), vertices


def decimate(mesh,target):
    source=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                   o3d.utility.Vector3iVector(mesh.faces))
    result=source.simplify_quadric_decimation(target,boundary_weight=1e6)
    return trimesh.Trimesh(vertices=np.asarray(result.vertices),
                          faces=np.asarray(result.triangles),process=False)


def sampled_points(mesh,count=30000):
    # Deterministic barycentric samples, together with every source vertex.
    rng=np.random.default_rng(20261117)
    selected=rng.choice(len(mesh.faces),count,p=mesh.area_faces/mesh.area)
    uv=rng.random((count,2));uv[uv.sum(axis=1)>1]=1-uv[uv.sum(axis=1)>1]
    tri=mesh.triangles[selected]
    points=tri[:,0]+uv[:,0,None]*(tri[:,1]-tri[:,0])+uv[:,1,None]*(tri[:,2]-tri[:,0])
    return np.vstack([mesh.vertices,points])


def summary(values):
    return dict(zip(('median','p95','p99','sampled_max'),map(float,np.quantile(values,[.5,.95,.99,1]))))


def distance(source,target):
    return summary(scene_for(target).compute_distance(
        o3d.core.Tensor(sampled_points(source).astype(np.float32)),nthreads=1).numpy())


def effective_lumen_intrusion(lumen,wall,radius):
    # At sampled original lumen-wall positions, distance < R means the thick
    # shell protrudes into that wall location. Not a signed navigation oracle.
    values=scene_for(wall).compute_distance(
        o3d.core.Tensor(sampled_points(lumen).astype(np.float32)),nthreads=1).numpy()
    intrusion=np.maximum(0.,radius-values)
    return dict(**summary(intrusion),fraction_over_02mm=float((intrusion>.2).mean()),
                fraction_over_05mm=float((intrusion>.5).mean()))


def boundary_error(source,target):
    def segments(mesh):
        edges,count=np.unique(np.sort(mesh.edges,axis=1),axis=0,return_counts=True)
        return mesh.vertices[edges[count==1]]
    a,b=segments(source),segments(target)
    points=np.vstack([a[:,0],a[:,1],a.mean(axis=1)])
    origin=b[:,0];vector=b[:,1]-origin;length2=np.sum(vector**2,axis=1)
    values=[]
    for group in np.array_split(points,max(1,len(points)//128)):
        delta=group[:,None,:]-origin
        t=np.clip(np.einsum('ijk,jk->ij',delta,vector)/length2,0.,1.)
        values.extend(np.linalg.norm(delta-t[:,:,None]*vector,axis=2).min(axis=1))
    return summary(values)


def local_errors(lumen,candidate):
    centers=lumen.triangles_center
    # The wall's material-outward normals point into the extracted lumen.
    rays=np.column_stack([centers+.05*lumen.face_normals,lumen.face_normals]).astype(np.float32)
    chords=scene_for(lumen).cast_rays(o3d.core.Tensor(rays),nthreads=1)['t_hit'].numpy()+.05
    narrow=(chords>0)&(chords<8.)
    curved=np.zeros(len(lumen.faces),bool)
    curved[lumen.face_adjacency[lumen.face_adjacency_angles>np.deg2rad(25)].ravel()]=True
    distances=scene_for(candidate).compute_distance(o3d.core.Tensor(centers.astype(np.float32)),nthreads=1).numpy()
    return {name:dict(face_count=int(mask.sum()),**summary(distances[mask]))
            for name,mask in [('narrow_chord_under_8mm',narrow),('high_curvature_over_25deg',curved)] if mask.any()}


def self_intersection_count(mesh):
    surface=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                     o3d.utility.Vector3iVector(mesh.faces))
    return len(surface.get_self_intersecting_triangles())


def build(source,output,report_path,target=25000,radius=.25,error=.3):
    started=time.perf_counter()
    source,output,report_path=map(lambda p:Path(p).resolve(),(source,output,report_path))
    if source==output:raise ValueError('Source must remain unchanged')
    source_mesh=trimesh.load_mesh(source)
    lumen,chunks=inner_surface(source_mesh)
    print('Lumen components / retained faces:',chunks[:12],len(lumen.faces),flush=True)
    before,_=topology(lumen)
    reduced=decimate(lumen,target)
    reduced_topology,_=topology(reduced)
    forward,reverse=distance(lumen,reduced),distance(reduced,lumen)
    boundary_forward,boundary_reverse=boundary_error(lumen,reduced),boundary_error(reduced,lumen)
    preserved=all(before[k]==reduced_topology[k] for k in ('components','boundary_components','nonmanifold_edges','euler_characteristic'))
    normals=np.asarray(reduced.vertex_normals).copy()
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    candidate=trimesh.Trimesh(vertices=reduced.vertices-radius*normals,faces=reduced.faces,process=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    candidate.export(output)
    candidate=trimesh.load_mesh(output)
    after,_=topology(candidate)
    previous=trimesh.load_mesh(ASSETS/'bronchus_wall_blender.stl')
    report=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        output=str(output),output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        target_faces=target,required_flex_radius_m=radius*.001,source_units='mm',
        extracted_lumen_component_sizes=chunks,full_lumen_topology=before,reduced_lumen_topology=reduced_topology,candidate_topology=after,
        method='14-ray lumen classification; Open3D quadric reduction with boundary_weight=1e6; normal offset away from lumen',
        sampled_surface_error_limit_mm=error,full_lumen_to_reduced_mm=forward,reduced_to_full_lumen_mm=reverse,
        boundary_forward_mm=boundary_forward,boundary_reverse_mm=boundary_reverse,topology_preserved=preserved,
        local_surface_errors_mm=local_errors(lumen,reduced),
        candidate_lumen_intrusion_mm=effective_lumen_intrusion(lumen,candidate,radius),
        previous_flex_radius_m=.0035,
        previous_lumen_intrusion_mm=effective_lumen_intrusion(lumen,previous,3.5),
        candidate_offset_self_intersection_pairs=self_intersection_count(candidate),
        previous_offset_self_intersection_pairs=self_intersection_count(previous),
        boundary_error_limit_mm=error,
        geometry_reduction_passed=bool(preserved and max(boundary_forward['sampled_max'],boundary_reverse['sampled_max'])<=error
            and max(forward['sampled_max'],reverse['sampled_max'])<=error),
        full_navigation_qualified=False,
        limitations=['Classification is heuristic; topology is preserved relative to extracted lumen, not proof of all anatomical branches.',
                     'Thick normal-offset shells may intrude at thin septa/carinas; dynamic and branch-clearance checks remain required.',
                     'Distance limits are sampled, not certified Hausdorff bounds.'],elapsed_s=time.perf_counter()-started)
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ASSETS/'bronchus.stl')
    parser.add_argument('--output',type=Path,default=ASSETS/'bronchus_wall_25k.stl')
    parser.add_argument('--report',type=Path,default=ROOT/'data/validation/mesh_25k.json')
    parser.add_argument('--target',type=int,default=25000)
    parser.add_argument('--radius-mm',type=float,default=.25)
    parser.add_argument('--error-mm',type=float,default=.3)
    args=parser.parse_args()
    build(args.source,args.output,args.report,args.target,args.radius_mm,args.error_mm)
