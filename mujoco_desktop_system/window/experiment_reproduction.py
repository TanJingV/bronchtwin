"""Experimental tracking through the existing desktop simulator and actuators.

No XML generation, replacement model, state playback, or hardware connection.
Tracking quality is measured; an unsuccessful run is not called replication.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_observations(session, handles):
    frames = [r for r in read_csv(session / "camera_axes.csv") if int(r["rgb_enqueued"])]
    host = np.array([int(r["capture_host_ns"]) for r in frames], dtype=np.int64)
    origin = host[0]
    times = (host - origin) / 1e9
    if np.any(np.diff(times) <= 0):
        raise ValueError("RGB timestamps must be strictly increasing")
    samples = {h: {} for h in handles}
    for row in read_csv(session / "em_data_100hz.csv"):
        for tool in json.loads(row["all_tools_json"]):
            handle = int(tool["port_handle"])
            if handle not in samples or not tool["valid"]:
                continue
            stamp = int(row["em_host_ns"])
            position = np.array(tool["translation_mm"], float) / 1000
            quat = np.array(tool["quaternion_xyzw"], float)
            if np.isfinite(position).all() and np.isfinite(quat).all() and np.linalg.norm(quat) > .5:
                samples[handle][stamp] = (position, quat)
    positions, rotations, ages, supported = [], [], [], []
    for handle in handles:
        stamps = sorted(samples[handle])
        if len(stamps) < 2:
            raise ValueError(f"Insufficient valid EM samples for port {handle}")
        t = (np.array(stamps, dtype=np.int64) - origin) / 1e9
        p = np.array([samples[handle][s][0] for s in stamps])
        q = np.array([samples[handle][s][1] for s in stamps])
        clipped = np.clip(times, t[0], t[-1])
        positions.append(np.column_stack([np.interp(clipped, t, p[:, j]) for j in range(3)]))
        rotations.append(Slerp(t, Rotation.from_quat(q))(clipped).as_matrix())
        right = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
        left = right - 1
        age = np.minimum(abs(times - t[left]), abs(times - t[right]))
        ages.append(age)
        supported.append((times >= t[0]) & (times <= t[-1]) & ((t[right] - t[left]) <= .15))
    return frames, times, np.stack(positions, 1), np.stack(rotations, 1), np.stack(ages, 1), np.stack(supported, 1)


def text(image, label, point, size=.65, color=(225, 230, 240)):
    cv2.putText(image, label, point, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def centreline_points(ui, simulator):
    points = []
    for entity in ui.pyiges.read(str(Path(ui.BASE_DIR)/"老模型中心线.igs")):
        params = entity.parameters[0]
        curve = np.array([float(v.strip()) for v in params[3:]]).reshape(int(params[2]),3)
        for a,b in zip(curve[:-1],curve[1:]):
            points.extend(np.linspace(a,b,max(2,int(np.linalg.norm(b-a)) + 1)))
    return simulator.model_points_to_world_m(points)


def estimate_alignment(ui, sim, positions):
    """Approximate rigid registration; it is not an experimental calibration."""
    cloud = centreline_points(ui,sim)
    tree = cKDTree(cloud)
    initial_tip = sim.data.site_xpos[sim.keypoint_tip_site_id].copy()
    chord = positions[0,1]-positions[0,0]
    chord /= np.linalg.norm(chord)
    side = np.array([1.,0,0])
    side -= chord*np.dot(side,chord)
    side /= np.linalg.norm(side)
    basis = np.column_stack([chord,side,np.cross(chord,side)])
    source = positions[::15,1]-positions[0,1]
    candidates = []
    for roll in np.arange(0,360,30):
        base_rotation = Rotation.from_rotvec(np.array([np.radians(roll),0,0])).as_matrix()@basis.T

        def residual(x):
            rotation = Rotation.from_rotvec(x[:3]).as_matrix()@base_rotation
            mapped = source@rotation.T+initial_tip+x[3:]
            _,nearest = tree.query(mapped)
            return np.r_[(mapped-cloud[nearest]).ravel()/.003,x[3:]/.003,x[:3]/.12]

        fit = least_squares(residual,np.zeros(6),bounds=(np.r_[[-.3]*3,[-.02]*3],np.r_[[.3]*3,[.02]*3]),
                            loss="soft_l1",max_nfev=70)
        rotation = Rotation.from_rotvec(fit.x[:3]).as_matrix()@base_rotation
        translation = initial_tip+fit.x[3:]-rotation@positions[0,1]
        distance,_ = tree.query(positions[:,1]@rotation.T+translation)
        candidates.append((float(np.mean(distance**2)),rotation,translation,int(roll),distance))
    _,rotation,translation,roll,distance = min(candidates,key=lambda c:c[0])
    return rotation,translation,{
        "method":"rigid EM tip trajectory to existing lung centreline; initial tip anchored to original home",
        "calibrated":False,"scale":1.0,"rotation":rotation.tolist(),"translation_m":translation.tolist(),
        "initial_roll_candidate_deg":roll,"nearest_centreline_rms_mm":float(np.sqrt(np.mean(distance**2))*1000),
        "nearest_centreline_p95_mm":float(np.percentile(distance,95)*1000),
        "warning":"Nearest-centreline fit is not independent registration accuracy; branch correspondence unverified"}


class ActuatorTracker:
    """Resolved-rate tip tracking with existing six tension-only tendon servos."""
    def __init__(self,sim):
        self.sim,self.m,self.d = sim,sim.model,sim.data
        self.tip = sim.keypoint_tip_site_id
        self.groups = [[self.m.joint(f"section_{s}_joint_{j}_{axis}").id for j in range(12)] for s in (1,2) for axis in ("y","z")]
        self.qgroups = np.array([[int(self.m.jnt_qposadr[j]) for j in group] for group in self.groups])
        self.vgroups = np.array([[int(self.m.jnt_dofadr[j]) for j in group] for group in self.groups])
        self.slide_q = int(self.m.joint("slid_M").qposadr[0])
        self.slide_v = int(self.m.joint("slid_M").dofadr[0])
        self.aids = np.array([self.m.actuator(f"act_t{i}").id for i in range(1,7)])
        self.desired = np.zeros(4)
        self.slider_target = 0.
        self.forces = np.full(6,-.3)
        self.jacp,self.jacr = np.zeros((3,self.m.nv)),np.zeros((3,self.m.nv))

    def update_target(self,target,tangent):
        mujoco.mj_jacSite(self.m,self.d,self.jacp,self.jacr,self.tip)
        jp = np.column_stack([self.jacp[:,self.slide_v],*[self.jacp[:,g].sum(1)/12 for g in self.vgroups]])
        jr = np.column_stack([np.zeros(3),*[self.jacr[:,g].sum(1)/12 for g in self.vgroups]])
        actual_tangent = self.d.site_xmat[self.tip].reshape(3,3)[:,0]
        position_error = np.clip(target-self.d.site_xpos[self.tip],-.010,.010)
        rotation_error = np.cross(actual_tangent,tangent)
        jac = np.vstack([jp,.020*jr])
        error = np.r_[position_error,.020*rotation_error]
        # Tikhonov regularization in physically scaled coordinates.
        scale = np.array([.008,.35,.35,.35,.35])
        js = jac*scale
        delta = scale*(js.T@np.linalg.solve(js@js.T+np.eye(6)*1e-7,error))
        actual_angles = self.d.qpos[self.qgroups].sum(1)
        self.desired = np.clip(actual_angles+np.clip(delta[1:],-.12,.12),-2.4,2.4)
        actual_slider = float(self.d.qpos[self.slide_q])
        self.slider_target = float(np.clip(actual_slider+np.clip(delta[0],-.004,.004),0,.577))
        self.d.ctrl[self.sim.slider_act_id] = self.slider_target

    def update_tensions(self):
        moment = np.zeros((self.m.nu,self.m.nv))
        for aid in self.aids:
            adr,nnz = int(self.d.moment_rowadr[aid]),int(self.d.moment_rownnz[aid])
            moment[aid,self.d.moment_colind[adr:adr+nnz]] = self.d.actuator_moment[adr:adr+nnz]
        # Aggregate torques in each constant-curvature coordinate.
        matrix = np.array([moment[self.aids][:,g].sum(1)/12 for g in self.vgroups])
        current = self.d.qpos[self.qgroups].sum(1)
        speed = self.d.qvel[self.vgroups].sum(1)
        passive = np.array([self.d.qfrc_passive[g].sum()/12 for g in self.vgroups])
        desired_torque = -passive+.020*(self.desired-current)-.0004*speed
        result = lsq_linear(np.vstack([matrix,np.eye(6)*.00004]),np.r_[desired_torque,np.full(6,-.3)*.00004],
                            bounds=(-15.,0.),max_iter=30,tol=1e-7)
        self.forces = result.x
        # Position servos generate the requested tensions. Force and command
        # limits remain those in the original XML, with no added active forces.
        kp = self.m.actuator_gainprm[self.aids,0]
        kv = -self.m.actuator_biasprm[self.aids,2]
        commands = self.d.actuator_length[self.aids]+(self.forces+kv*self.d.actuator_velocity[self.aids])/kp
        self.d.ctrl[self.aids] = np.clip(commands,self.m.actuator_ctrlrange[self.aids,0],self.m.actuator_ctrlrange[self.aids,1])


def run_from_cli(ui):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-session",type=Path,required=True)
    parser.add_argument("--replay-output",type=Path,required=True)
    parser.add_argument("--replay-max-frames",type=int,default=0)
    parser.add_argument("--replay-viewer",action="store_true")
    parser.add_argument("--replay-registration",type=Path)
    args = parser.parse_args()
    session,output = args.replay_session.resolve(),args.replay_output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    frames,times,positions,rotations,ages,supported = load_observations(session,(11,10))
    source_hash = sha256(Path(ui.DEFAULT_MUJOCO_XML))
    sim = ui.MujocoDualScopeSimulator(ui.DEFAULT_MUJOCO_XML,open_viewer=args.replay_viewer)
    m,d = sim.model,sim.data
    mujoco.mj_resetDataKeyframe(m,d,m.key("home").id)
    mujoco.mj_forward(m,d)
    if args.replay_registration:
        registration = json.loads(args.replay_registration.read_text(encoding="utf-8"))
        rotation,translation = np.array(registration["rotation"]),np.array(registration["translation_m"])
    else:
        rotation,translation,registration = estimate_alignment(ui,sim,positions)
    (output/"registration.json").write_text(json.dumps(registration,indent=2),encoding="utf-8")
    target = positions@rotation.T+translation
    initial_chord = positions[0,1]-positions[0,0]
    initial_chord /= np.linalg.norm(initial_chord)
    tangent = np.einsum("ij,njk,k->ni",rotation,rotations[:,1]@rotations[0,1].T,initial_chord)
    tracker = ActuatorTracker(sim)
    # Initial relaxation through the existing controllers; no pose replacement.
    for _ in range(250):
        d.qfrc_applied[:] = 0
        sim.contact_regularizer.before_step()
        sim.passive_follower_controller.apply()
        sim.passive_joint_controller.enforce_base_guide(d)
        mujoco.mj_step(m,d)
        sim.passive_joint_controller.enforce_base_guide(d)
    time_origin = d.time
    cap = cv2.VideoCapture(str(session/"rgb.mp4"))
    fps,count = cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert count == len(times)
    n = min(count,args.replay_max_frames) if args.replay_max_frames else count
    m.vis.global_.offwidth,m.vis.global_.offheight = 960,540
    renderer = mujoco.Renderer(m,height=540,width=960)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.34,.005,1.095]
    camera.distance,camera.azimuth,camera.elevation = .65,270,-85
    option = mujoco.MjvOption()
    option.geomgroup[5]=0
    option.flexgroup[4]=0
    writer = cv2.VideoWriter(str(output/"original_program_comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1920,660))
    if not writer.isOpened(): raise RuntimeError("MP4 writer unavailable")
    recorder = ui.DualCameraRecorder(str(output),"experiment",fps=fps) if hasattr(ui,"DualCameraRecorder") else None
    if recorder is None:
        from dual_camera_recording import DualCameraRecorder
        recorder = DualCameraRecorder(str(output),"experiment",fps=fps)
    states = {k:[] for k in ("qpos","qvel","ctrl","actuator_force","actual_tip_m","actual_base_m","tip_error_mm","base_error_mm","penetration_mm","sim_time_s")}
    start = time.monotonic()
    maximum_penetration=0.
    with (output/"tracking.csv").open("w",newline="",encoding="utf-8") as stream:
        log=csv.writer(stream)
        log.writerow(["frame","capture_s","simulation_s","tip_error_mm","base_error_mm","peak_penetration_mm","contacts","em_supported",*[f"ctrl_{i}" for i in range(m.nu)]])
        try:
            for i in range(n):
                ok,rgb=cap.read()
                if not ok: raise RuntimeError(f"Source decode failed: {i}")
                tracker.update_target(target[i,1],tangent[i])
                frame_peak=0.
                inner=0
                while d.time-time_origin < times[i]-1e-8:
                    if inner%10==0: tracker.update_tensions()
                    d.qfrc_applied[:]=0
                    sim.contact_regularizer.before_step()
                    sim.passive_follower_controller.apply()
                    sim.passive_joint_controller.enforce_base_guide(d)
                    mujoco.mj_step(m,d)
                    sim.passive_joint_controller.enforce_base_guide(d)
                    for c in d.contact:
                        if sim.lung_flex_id in c.flex: frame_peak=max(frame_peak,-float(c.dist)*1000)
                    inner+=1
                mujoco.mj_forward(m,d)
                actual_tip=d.site_xpos[sim.keypoint_tip_site_id].copy()
                actual_base=d.site_xpos[sim.keypoint_connection_site_id].copy()
                tip_error=float(np.linalg.norm(actual_tip-target[i,1])*1000)
                base_error=float(np.linalg.norm(actual_base-target[i,0])*1000)
                maximum_penetration=max(maximum_penetration,frame_peak)
                values=(d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.actuator_force.copy(),actual_tip,actual_base,tip_error,base_error,frame_peak,d.time-time_origin)
                for key,value in zip(states,values): states[key].append(value)
                log.writerow([i,times[i],d.time-time_origin,tip_error,base_error,frame_peak,d.ncon,int(supported[i].all()),*d.ctrl])
                renderer.update_scene(d,camera=camera,scene_option=option)
                view=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
                tipview=sim.render_tip_camera()
                canvas=np.full((660,1920,3),(26,22,18),np.uint8)
                canvas[60:600,:960]=cv2.resize(rgb,(960,540))
                canvas[60:600,960:]=view
                text(canvas,"RECORDED EXPERIMENT",(22,38),.8)
                text(canvas,"ORIGINAL DESKTOP MODEL / ACTUATOR DYNAMICS",(982,38),.72)
                text(canvas,f"Frame {i+1}/{count} | capture {times[i]:.2f}s | sim {d.time-time_origin:.2f}s",(22,628),.65)
                text(canvas,f"Tip error {tip_error:.2f} mm | base {base_error:.2f} mm | penetration {frame_peak:.2f} mm",(982,624),.56)
                text(canvas,"Estimated registration; tracking results shown, success not presumed",(982,650),.52,(80,190,255))
                writer.write(canvas)
                recorder.write_pair(rgb,tipview,elapsed_s=times[i],mujoco_frame_bgr=view,keypoint_poses=sim.get_keypoint_poses())
                if i in {0,n//3,2*n//3,n-1}: cv2.imwrite(str(output/f"preview_{i:04d}.jpg"),canvas)
                if sim.viewer is not None:
                    if not sim.viewer.is_running(): raise RuntimeError("Viewer closed during recording")
                    sim.viewer.cam.lookat[:]=camera.lookat
                    sim.viewer.cam.azimuth,sim.viewer.cam.elevation,sim.viewer.cam.distance=camera.azimuth,camera.elevation,camera.distance
                    sim.viewer.sync()
                if not np.isfinite(d.qpos).all() or np.any(d.warning.number):
                    raise RuntimeError(f"MuJoCo numerical warning at frame {i}: {d.warning.number}")
                if i%30==0:
                    stream.flush()
                    print(json.dumps({"frame":i,"total":n,"source_s":round(times[i],3),"tip_error_mm":round(tip_error,3),"peak_penetration_mm":round(maximum_penetration,3),"wall_s":round(time.monotonic()-start,1)}),flush=True)
        finally:
            cap.release();writer.release();recorder.close();renderer.close();sim.close()
            arrays={k:np.asarray(v) for k,v in states.items()}
            np.savez_compressed(output/"simulation_states.npz",**arrays,source_time_s=times[:len(states["qpos"])],reference_world_m=target[:len(states["qpos"])])
    stats=lambda a:{"mean":float(np.mean(a)),"p95":float(np.percentile(a,95)),"max":float(np.max(a))}
    result={"program":str(Path(ui.__file__).resolve()),"model":str(Path(ui.DEFAULT_MUJOCO_XML).resolve()),
            "model_sha256_before":source_hash,"model_sha256_after":sha256(Path(ui.DEFAULT_MUJOCO_XML)),
            "frames":n,"source_frames":count,"full_duration":n==count,"fps":fps,"simulation_duration_s":float(states["sim_time_s"][-1]),
            "actuator_driven":True,"lung_collision_enabled":True,"joint_pose_playback":False,
            "tip_error_mm":stats(states["tip_error_mm"]),"base_error_mm":stats(states["base_error_mm"]),
            "maximum_contact_penetration_mm":maximum_penetration,"registration":registration,
            "replication_verified":False,"wall_seconds":time.monotonic()-start,
            "limitations":["Registration inferred from existing centreline, not experimentally calibrated","No independent full-shape observations","Original 54 mm geometric assembly retained; experiment active length reported as 42 mm","Recorded motor unit conversion unverified; closed-loop simulation commands used"]}
    (output/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
