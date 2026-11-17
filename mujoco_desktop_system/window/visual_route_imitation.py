"""Read-only visual demonstrations and a separately paced physical follower.

No simulator/controller imports: this module never changes the teacher policy.
Image matching establishes a candidate route phase, not a 3-D arrival claim.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass
class View:
    mask: np.ndarray
    centers: np.ndarray
    areas: np.ndarray


def describe_view(image):
    """Describe enclosed dark openings; reject border/background components.

    This appearance adapter must be checked on the installed endoscope. It
    deliberately returns no target for blank, occluded or unsegmented views.
    """
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (160,160), interpolation=cv2.INTER_AREA)
    if np.percentile(gray,99.9)-np.percentile(gray,.1) < 12:
        return View(np.zeros((32,32),np.uint8),np.empty((0,2)),np.empty(0))
    blurred = cv2.GaussianBlur(gray,(5,5),0)
    threshold = min(float(np.percentile(blurred,30)),float(np.percentile(blurred,85))*.55)
    mask = np.uint8(blurred < threshold)*255
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    keep = []
    for i in range(1,count):
        x,y,w,h,area = stats[i]
        if (x <= 2 or y <= 2 or x+w >= 158 or y+h >= 158
                or not 50 <= area <= 8500 or w < 5 or h < 5):
            continue
        keep.append(i)
    accepted = np.uint8(np.isin(labels,keep))*255
    return View(cv2.resize(accepted,(32,32),interpolation=cv2.INTER_AREA),
                np.asarray(centers[keep],float).reshape(-1,2)/160.,
                np.asarray([stats[i,4]/25600. for i in keep]))


def choose_opening(view, hint):
    if len(view.centers) == 0:
        return None
    hint = np.asarray(hint,float)
    distance = np.linalg.norm(view.centers-hint,axis=1)
    order = np.argsort(distance)
    if distance[order[0]] > .25:
        return None
    if len(order)>1 and distance[order[1]]-distance[order[0]] < .035:
        return None
    return int(order[0])


@dataclass
class RouteFrame:
    image: np.ndarray
    joystick: np.ndarray
    feed_mm: float
    pose: np.ndarray
    sim_time: float
    hint: np.ndarray
    annotated: bool = False
    target_index: int = -1
    focal: object = (.5,.5)
    view: View = field(init=False)
    opening: object = field(init=False)

    def __post_init__(self):
        self.image = cv2.resize(np.asarray(self.image),(160,160)).copy()
        self.joystick = np.asarray(self.joystick,float).copy()
        self.pose = np.asarray(self.pose,float).copy()
        self.hint = np.asarray(self.hint,float).copy()
        self.focal = np.asarray(self.focal,float).copy()
        if (self.joystick.shape != (5,) or self.pose.shape != (4,4) or self.hint.shape != (2,)
                or not np.isfinite(np.r_[self.joystick,self.pose.ravel(),self.hint,self.feed_mm,self.sim_time]).all()):
            raise ValueError('视觉示教样本无效')
        if self.focal.shape!=(2,) or not np.isfinite(self.focal).all() or np.any(self.focal<=0):
            raise ValueError('示教图像焦距无效')
        for start in (0,2):
            self.joystick[start:start+2] *= min(1.,1./max(np.linalg.norm(self.joystick[start:start+2]),1e-9))
        self.joystick[4] = np.sign(self.joystick[4])
        self.view = describe_view(self.image)
        self.opening = choose_opening(self.view,self.hint)


class VisualRoute:
    def __init__(self):
        self.frames = []
        self.complete = False
        self.abort_reason = None
        self.image_jacobian = None
        self.goal_sim_mm = None
        self.path_sim_mm = None
        self.goal_tolerance_mm = 3.

    def backfill_initial_projection(self, target_sim_mm, target_index):
        """Project the first observed teacher target into saved initial poses.

        This preserves the original feed baseline. It does not copy a later
        image coordinate or fabricate a target when the teacher has none.
        """
        target=np.asarray(target_sim_mm,float)
        if target.shape!=(3,) or not np.isfinite(target).all():
            return
        for frame in self.frames:
            if frame.annotated:
                break
            local=frame.pose[:3,:3].T@(target-frame.pose[:3,3])
            if local[2]<=0:
                continue
            frame.hint=.5-local[:2]/local[2]*frame.focal
            frame.annotated=True; frame.target_index=int(target_index)
            frame.opening=choose_opening(frame.view,frame.hint)

    def append(self, sample, force=False):
        if len(self.frames)>=2000:
            self.abort_reason = '视觉路线超过 2000 个关键帧，请缩短示教路线'
            return False
        if self.frames and not force:
            previous = self.frames[-1]
            if sample.sim_time <= previous.sim_time:
                return False
            if (abs(sample.feed_mm-previous.feed_mm)<.5
                    and np.linalg.norm(sample.joystick[:4]-previous.joystick[:4])<.02
                    and sample.sim_time-previous.sim_time<.5):
                return False
        self.frames.append(sample)
        if len(self.frames)%10 == 0:
            self.fit_visual_response()
        return True

    def fit_visual_response(self):
        # Learn image motion from the demonstrated controls. Include insertion
        # as a nuisance regressor instead of attributing its flow to bending.
        x,y = [],[]
        for a,b in zip(self.frames[:-1],self.frames[1:]):
            if a.annotated and b.annotated:
                if a.target_index!=b.target_index:
                    continue
                delta = b.hint-a.hint
            else:
                if a.opening is None or b.opening is None or len(a.view.centers)!=len(b.view.centers):
                    continue
                delta = b.view.centers[b.opening]-a.view.centers[a.opening]
            if np.linalg.norm(delta)>.08:
                continue
            x.append(np.r_[b.joystick[:4]-a.joystick[:4],b.feed_mm-a.feed_mm])
            y.append(delta)
        self.image_jacobian = None
        if len(x)<12:
            return
        x,y = np.asarray(x),np.asarray(y)
        coefficients = np.linalg.lstsq(x,y,rcond=.02)[0]
        jacobian = coefficients[:4].T
        singular = np.linalg.svd(jacobian,compute_uv=False)
        if singular[-1]>.02 and singular[0]/singular[-1]<30:
            self.image_jacobian = jacobian

    def save(self,path):
        if not self.frames:
            raise ValueError('还没有视觉示教帧')
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        metadata = json.dumps(dict(schema_version=3,complete=self.complete,abort_reason=self.abort_reason,
                                   goal_sim_mm=None if self.goal_sim_mm is None else np.asarray(self.goal_sim_mm).tolist(),
                                   goal_tolerance_mm=self.goal_tolerance_mm,
                                   path_sim_mm=None if self.path_sim_mm is None else np.asarray(self.path_sim_mm).tolist(),
                                   source='unchanged_simulation_navigation',image_adapter='annotated_teacher_and_real_openings'))
        with path.open('wb') as stream:
            np.savez_compressed(stream,metadata=metadata,
                images=np.array([f.image for f in self.frames]),joysticks=np.array([f.joystick for f in self.frames]),
                feeds=np.array([f.feed_mm for f in self.frames]),poses=np.array([f.pose for f in self.frames]),
                times=np.array([f.sim_time for f in self.frames]),hints=np.array([f.hint for f in self.frames]),
                annotations=np.array([f.annotated for f in self.frames]),indices=np.array([f.target_index for f in self.frames]),
                focals=np.array([f.focal for f in self.frames]))

    @classmethod
    def load(cls,path):
        route = cls()
        with np.load(path,allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata']))
            if metadata.get('schema_version') not in (1,2,3):
                raise ValueError('不支持的视觉路线版本')
            keys = ['images','joysticks','feeds','poses','times','hints']
            if metadata['schema_version']>=2:
                keys += ['annotations','indices','focals']
            sizes = [len(data[key]) for key in keys]
            if not sizes or min(sizes)<1 or max(sizes)>2000 or len(set(sizes))!=1:
                raise ValueError('视觉路线数据长度不一致')
            for args in zip(*(data[k] for k in keys)):
                route.frames.append(RouteFrame(*args))
            route.complete = bool(metadata.get('complete'))
            route.abort_reason = metadata.get('abort_reason')
            route.goal_tolerance_mm=float(metadata.get('goal_tolerance_mm',3.))
            if not np.isfinite(route.goal_tolerance_mm) or route.goal_tolerance_mm<=0:
                raise ValueError('路线到点阈值无效')
            if metadata.get('goal_sim_mm') is not None:
                route.goal_sim_mm=np.asarray(metadata['goal_sim_mm'],float)
                if route.goal_sim_mm.shape!=(3,) or not np.isfinite(route.goal_sim_mm).all():
                    raise ValueError('视觉路线目标点无效')
            if metadata.get('path_sim_mm') is not None:
                route.path_sim_mm=np.asarray(metadata['path_sim_mm'],float)
                if (route.path_sim_mm.ndim!=2 or route.path_sim_mm.shape[1]!=3
                        or not np.isfinite(route.path_sim_mm).all()):
                    raise ValueError('视觉路线空间路径无效')
        route.fit_visual_response()
        return route


def match_view(reference,current):
    if reference.opening is None:
        return None
    expected = reference.view.centers[reference.opening]
    index = choose_opening(current,expected)
    if index is None or len(current.centers)!=len(reference.view.centers):
        return None
    ratio = current.areas[index]/reference.view.areas[reference.opening]
    if not .4 < ratio < 2.5:
        return None
    error = current.centers[index]-expected
    transform = np.float32([[1,0,-error[0]*32],[0,1,-error[1]*32]])
    aligned = cv2.warpAffine(current.mask,transform,(32,32))>64
    target = reference.view.mask>64
    union = np.count_nonzero(aligned|target)
    overlap = np.count_nonzero(aligned&target)/max(1,union)
    if overlap < .5:
        return None
    return error,float(overlap)


class VisualRouteFollower:
    """Closed-loop route phase; all motor output goes through the existing worker."""
    def __init__(self,route,baseline_feed_native,mm_per_native,initial_joystick=None,
                 align_start_view=False,real_focal=(.574,.569),real_principal=(.501,.417)):
        self.route = route
        self.baseline = float(baseline_feed_native)
        self.mm_per_native = float(mm_per_native)
        self.command = np.zeros(5) if initial_joystick is None else np.asarray(initial_joystick,float).copy()
        self.command[4] = 0.
        self.index = 0
        self.last_sequence = None
        self.last_time = None
        self.stable_frames = 0
        self.visual_complete = False
        self.reached_target = False
        self.status = '等待内窥镜画面'
        self.error_px = None
        self.tracking_valid = False
        self.correction = np.zeros(4)
        self.previous_error = None
        self.diverging_frames = 0
        self.fault = None
        self.error_history = []
        self.align_start_view = bool(align_start_view)
        self.real_focal = np.asarray(real_focal,float)
        self.real_principal = np.asarray(real_principal,float)
        if (self.real_focal.shape!=(2,) or self.real_principal.shape!=(2,)
                or not np.isfinite(np.r_[self.real_focal,self.real_principal]).all()
                or np.any(self.real_focal<=0)):
            raise ValueError('内窥镜图像内参无效')
        self.image_scale = None
        self.image_offset = None
        self.last_opening_area = None
        self.last_opening_center = None
        self.last_target_index = None
        self.real_patch = None
        self.real_patch_center = None

    def _match_registered_view(self,reference,current,image):
        # The operator confirmed corresponding start poses. Use the teacher's
        # existing visual target annotation, not RGB texture similarity between
        # a transparent rendering and an illuminated endoscope image.
        if not reference.annotated:
            return None
        gray = cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(160,160),interpolation=cv2.INTER_AREA)
        scale,offset = self.image_scale,self.image_offset
        if offset is None:
            if np.any(reference.hint<0.) or np.any(reference.hint>1.):
                return None
            index = choose_opening(current,self.real_principal)
            if index is None:
                return None
            scale = self.real_focal/reference.focal
            offset = np.rint(current.centers[index]*160.)/160.-scale*reference.hint
        expected = scale*reference.hint+offset
        if np.any(expected<0.) or np.any(expected>1.):
            return None
        center = None
        if self.real_patch is not None and self.last_target_index==reference.target_index:
            # Track actual local texture between fresh images. The segmented
            # dark area's centroid alone jumps with exposure/reflections.
            x,y = np.rint(self.last_opening_center*160.).astype(int)
            x0,y0 = max(0,x-27),max(0,y-27)
            region = gray[y0:min(160,y+28),x0:min(160,x+28)]
            if min(region.shape)<31:
                return None
            scores = cv2.matchTemplate(region,self.real_patch,cv2.TM_CCOEFF_NORMED)
            _,score,_,point = cv2.minMaxLoc(scores)
            if not np.isfinite(score) or score<.8:
                return None
            px,py = point
            others = scores.copy()
            others[max(0,py-3):py+4,max(0,px-3):px+4] = -1.
            if score-float(others.max())<.025:
                return None
            center = np.array([x0+px+15,y0+py+15],float)/160.
        index = choose_opening(current,expected if center is None else center)
        if index is None:
            return None
        if center is None:
            center = np.rint(current.centers[index]*160.)/160.
        elif np.linalg.norm(current.centers[index]-center)>.08:
            return None
        ratio = current.areas[index]/max(self.last_opening_area or current.areas[index],1e-9)
        if not .25 < ratio < 4.:
            return None
        if (self.last_opening_center is not None and self.last_target_index==reference.target_index
                and np.linalg.norm(center-self.last_opening_center)>.1):
            return None
        if np.any(center<.1) or np.any(center>.9) or np.linalg.norm(center-expected)>.25:
            return None
        patch = cv2.getRectSubPix(gray,(31,31),tuple((center*160.).astype(float)))
        if float(patch.std())<5.:
            return None
        self.image_scale,self.image_offset = scale,offset
        if (self.real_patch is None or self.last_target_index!=reference.target_index
                or np.linalg.norm(center-self.real_patch_center)>.04):
            self.real_patch = patch
            self.real_patch_center = center.copy()
        self.last_opening_area = current.areas[index]
        self.last_opening_center = center.copy()
        self.last_target_index = reference.target_index
        return center-expected,1.

    def hold(self,status):
        self.tracking_valid = False
        self.command[4] = 0.
        self.stable_frames = 0
        self.status = status
        return self.command.copy()

    def update(self,image,sequence,captured_at,now,feed_native,goal_error_mm=None,goal_tolerance_mm=3.):
        if self.fault is not None:
            return self.hold(self.fault)
        if not np.isfinite(feed_native):
            return self.hold('真实进给反馈无效')
        if not np.isfinite([now,captured_at]).all() or now-captured_at>.3 or now<captured_at:
            return self.hold('内窥镜画面过期，保持弯曲并停止进给')
        if self.reached_target:
            return self.hold('实机已到达目标（视觉与真实位姿校验）')
        if sequence == self.last_sequence:
            return self.command.copy()
        self.last_sequence = sequence
        dt = .05 if self.last_time is None else float(np.clip(now-self.last_time,0.,.1))
        self.last_time = now
        if not self.route.frames or self.route.abort_reason:
            return self.hold(self.route.abort_reason or '等待仿真视觉示教')
        reference = self.route.frames[self.index]
        current = describe_view(image)
        matched = (self._match_registered_view(reference,current,image) if self.align_start_view
                   else match_view(reference,current))
        if matched is None:
            return self.hold('视野不匹配或分支不明确，停止进给')
        error,confidence = matched
        self.tracking_valid = True
        self.error_px = float(np.linalg.norm(error)*max(image.shape[:2]))
        error_norm = float(np.linalg.norm(error))
        self.error_history = (self.error_history+[error_norm])[-10:]
        if self.previous_error is not None and np.linalg.norm(self.correction)>.005:
            self.diverging_frames = self.diverging_frames+1 if error_norm>self.previous_error+.001 else 0
            if self.diverging_frames>=5 or (len(self.error_history)==10 and error_norm>self.error_history[0]+.02):
                self.fault = '视觉修正后偏差持续增大，已停止；需重新学习图像响应'
                return self.hold(self.fault)
        self.previous_error = error_norm
        progress = -(float(feed_native)-self.baseline)*self.mm_per_native
        target_progress = reference.feed_mm-self.route.frames[0].feed_mm
        if target_progress < -.5 or progress > target_progress+1.:
            return self.hold('进给超出当前视觉关键帧，等待重新对齐')
        aligned = self.error_px <= 5.
        if not aligned:
            jacobian = self.route.image_jacobian
            if jacobian is None:
                return self.hold('视野有偏差，示教尚不足以确定修正方向')
            if self.image_scale is not None:
                jacobian = self.image_scale[:,None]*jacobian
            self.correction -= .8*dt*np.linalg.pinv(jacobian,rcond=.02)@error
            self.correction *= min(1.,.12/max(np.linalg.norm(self.correction),1e-9))
        desired = reference.joystick[:4]+self.correction
        for start in (0,2):
            desired[start:start+2] *= min(1.,1./max(np.linalg.norm(desired[start:start+2]),1e-9))
        self.command[:4] += np.clip(desired-self.command[:4],-.12*dt,.12*dt)
        settled = np.max(abs(desired-self.command[:4])) < .01
        self.command[4] = float(aligned and settled and progress < target_progress-.2)
        at_frame = aligned and settled and abs(progress-target_progress) <= .5
        self.stable_frames = self.stable_frames+1 if at_frame else 0
        self.status = f'视觉跟随 {self.index+1}/{len(self.route.frames)} · 偏差 {self.error_px:.1f} px'
        if self.stable_frames>=3:
            self.command[4] = 0.
            if self.index+1<len(self.route.frames):
                self.index += 1
                self.stable_frames = 0
                self.previous_error = None
                self.diverging_frames = 0
                self.error_history = []
            elif self.route.complete:
                self.visual_complete = True
                self.reached_target = bool(goal_error_mm is not None and np.isfinite(goal_error_mm)
                                           and goal_error_mm<=goal_tolerance_mm)
                self.status = ('实机已到达目标（视觉与真实位姿校验）' if self.reached_target
                               else '终点视野已对齐，停止进给；等待真实位姿确认到点')
            else:
                self.status = '已跟到最新关键帧，等待仿真继续示教'
        return self.command.copy()
