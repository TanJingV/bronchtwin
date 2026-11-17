"""Physical align/advance servo inspired by the standalone 自动对准前进 UI.

Reads the unchanged simulation's route. All outputs are proposals to the single
existing I/O owner; no SDK connection or simulator writes live here.
"""
import json
from pathlib import Path
import numpy as np


def match_path_target(centers, hint):
    """Reference nearest-opening selection, retaining explicit ambiguity/loss."""
    centers=np.asarray(centers,float).reshape(-1,2)
    hint=np.asarray(hint,float)
    if not len(centers) or hint.shape!=(2,) or not np.isfinite(np.r_[centers.ravel(),hint]).all():
        return None
    distances=np.linalg.norm(centers-hint,axis=1); order=np.argsort(distances)
    if distances[order[0]]>(.3 if len(centers)<=3 else .2):
        return None
    if len(order)>1 and distances[order[1]]-distances[order[0]]<.035:
        return None
    return int(order[0])


class DirectionCalibration:
    """Measured axes 3/4/5 increments -> measured 400x400 centroid increments."""
    def __init__(self):
        self.samples=[]; self.previous=None; self.matrix=None
        self.camera=None; self.units=None

    def observe(self,sequence,captured_at,uv,axes):
        axes=np.asarray(axes,float); uv=np.asarray(uv,float)*400.
        if axes.shape!=(7,) or uv.shape!=(2,) or not np.isfinite(np.r_[axes,uv,captured_at]).all():
            self.previous=None; return
        if self.previous is not None:
            seq,stamp,previous_uv,previous_axes=self.previous
            if sequence==seq:
                return
            delta=axes[3:6]-previous_axes[3:6]; pixels=uv-previous_uv
            if (0.<captured_at-stamp<=.5 and abs(axes[6]-previous_axes[6])<.005
                    and np.max(abs(axes[:3]-previous_axes[:3]))<.005
                    and np.max(abs(delta))>=1e-4 and .5<=np.linalg.norm(pixels)<40.):
                self.samples.append((delta.copy(),pixels.copy()))
        self.previous=(sequence,captured_at,uv.copy(),axes.copy())

    def fit(self):
        if len(self.samples)<8:
            raise ValueError('至少需要 8 组真实联动样本，请在手动模式向两个方向转动末端')
        x=np.array([s[0] for s in self.samples]); y=np.array([s[1] for s in self.samples])
        if np.count_nonzero((x.max(axis=1)>1e-4)&(x.min(axis=1)<-1e-4))<4:
            raise ValueError('需要轴 3/4/5 一拉一放的联动样本')
        _,singular,vectors=np.linalg.svd(x,full_matrices=False)
        if singular[0]<=0 or singular[1]/singular[0]<.05:
            raise ValueError('转向采集仅覆盖一个方向，无法拟合二维视觉响应')
        basis=vectors[:2].T
        jacobian=np.linalg.lstsq(x@basis,y,rcond=None)[0].T
        values=np.linalg.svd(jacobian,compute_uv=False)
        if not np.isfinite(jacobian).all() or values[0]<=0 or values[1]/values[0]<.05:
            raise ValueError('视觉响应退化，无法确定转向方向')
        matrix=jacobian@basis.T
        residual=np.linalg.norm(y-x@matrix.T)/max(np.linalg.norm(y),1e-9)
        if residual>.6:
            raise ValueError('真实图像与电机响应不一致，请重新采集转向')
        self.matrix=matrix
        return float(residual)

    def correction(self,error_px,max_step):
        if self.matrix is None:
            raise ValueError('等待实机转向学习：标定与诊断 → 视觉伺服')
        delta=np.linalg.pinv(self.matrix,rcond=.05)@(-np.asarray(error_px,float))
        delta*=min(1.,float(max_step)/max(np.max(abs(delta)),1e-9))
        return delta

    def save(self,path):
        if self.matrix is None:
            raise ValueError('尚未拟合转向映射')
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(schema_version=1,camera=self.camera,units=self.units,
            image_size=[400,400],axes=[3,4,5],matrix_px_per_native=self.matrix.tolist(),
            samples=[(a.tolist(),b.tolist()) for a,b in self.samples]),ensure_ascii=False,indent=2),encoding='utf-8')

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text(encoding='utf-8')); result=cls()
        matrix=np.asarray(data['matrix_px_per_native'],float)
        if (data.get('schema_version')!=1 or data.get('image_size')!=[400,400]
                or data.get('axes')!=[3,4,5] or matrix.shape!=(2,3) or not np.isfinite(matrix).all()
                or np.linalg.matrix_rank(matrix)!=2):
            raise ValueError('实机视觉转向配置无效')
        result.matrix=matrix; result.camera=data.get('camera'); result.units=data.get('units')
        return result


class PathVisualServoFollower:
    """Choose the demonstrated branch, center it, then advance independently."""
    def __init__(self,route,baseline_feed_native,mm_per_native,initial_targets,calibration,
                 center_px=5.,adjust_px=10.,max_step=10.,interval=.5,
                 real_focal=(.574,.569),real_principal=(.501,.417)):
        if not 0<center_px<adjust_px or not 0<max_step<=10 or interval<.1:
            raise ValueError('视觉伺服阈值或动作步长无效')
        self.route=route; self.baseline=float(baseline_feed_native); self.mm_per_native=float(mm_per_native)
        self.motor_target=np.asarray(initial_targets,float).copy(); self.calibration=calibration
        if self.motor_target.shape!=(6,) or not np.isfinite(np.r_[self.motor_target,self.baseline,self.mm_per_native]).all() or self.mm_per_native<=0:
            raise ValueError('真实电机初始反馈无效')
        self.center_px=center_px; self.adjust_px=adjust_px; self.max_step=max_step; self.interval=interval
        self.real_focal=np.asarray(real_focal,float); self.real_principal=np.asarray(real_principal,float)
        self.image_scale=None; self.image_offset=None; self.last_opening_center=None
        self.index=0; self.command=np.zeros(5); self.tracking_valid=False; self.mode='adjust'
        self.status='等待内窥镜分割'; self.error_px=None; self.last_sequence=None
        self.pending=False; self.settled_at=None; self.last_command_at=-np.inf
        self.visual_complete=False; self.reached_target=False; self.stable_frames=0
        self.fault=None; self.previous_adjust_error=None; self.diverging=0
        self.last_target_index=None

    def hold(self,status):
        self.tracking_valid=False; self.command[4]=0.; self.status=status; self.stable_frames=0
        return self.command.copy()

    def update(self,observation,now,state,goal_error_mm=None,goal_tolerance_mm=None):
        goal_tolerance_mm=self.route.goal_tolerance_mm if goal_tolerance_mm is None else goal_tolerance_mm
        if self.fault:
            return self.hold(self.fault)
        if self.reached_target:
            return self.hold('实机到达同一目标（按当前 NDI 配准校验）')
        if observation is None or not 0<=now-observation.captured_at<=.3:
            return self.hold('内窥镜分割过期，停止运动')
        if not 0<=now-state.get('time',-np.inf)<=.3:
            return self.hold('电机反馈过期，停止运动')
        positions=np.asarray(state.get('measured',[]),float)
        idle=np.asarray(state.get('idle',[]),bool)
        if positions.shape!=(7,) or idle.shape!=(7,) or not np.isfinite(positions).all():
            return self.hold('电机位置或空闲反馈无效')
        if not self.route.frames or self.route.abort_reason:
            return self.hold(self.route.abort_reason or '等待仿真视觉路线')
        if observation.sequence==self.last_sequence:
            return self.command.copy()
        self.last_sequence=observation.sequence
        progress=-(positions[6]-self.baseline)*self.mm_per_native
        if progress<-.5:
            return self.hold('实机进给方向与示教不一致')
        while self.index+1<len(self.route.frames) and progress>=self.route.frames[self.index+1].feed_mm-self.route.frames[0].feed_mm:
            self.index+=1
        reference=self.route.frames[self.index]
        if reference.target_index!=self.last_target_index:
            self.last_target_index=reference.target_index
            self.previous_adjust_error=None; self.diverging=0
        if not reference.annotated:
            return self.hold('当前路线没有有效的目标投影，请用原自动导航重新示教')
        if self.image_offset is None:
            if not np.isfinite(reference.hint).all() or np.any(reference.hint<0) or np.any(reference.hint>1):
                return self.hold('起点目标不在仿真视野内')
            scale=self.real_focal/reference.focal
            selected=match_path_target(observation.centers,self.real_principal+scale*(reference.hint-.5))
            if selected is None:
                return self.hold('起点没有唯一可匹配的管腔开口')
            self.image_scale=scale
            self.image_offset=observation.centers[selected]-self.image_scale*reference.hint
        expected=self.image_scale*reference.hint+self.image_offset
        if np.any(expected<0) or np.any(expected>1):
            return self.hold('目标分支投影超出内窥镜视野')
        selected=match_path_target(observation.centers,expected)
        if selected is None:
            return self.hold('目标分支丢失或不明确，等待重新识别')
        target=np.asarray(observation.centers[selected],float)
        self.last_opening_center=target.copy()
        error=(target-.5)*400.
        self.error_px=float(np.linalg.norm(error))
        self.tracking_valid=True; self.command[4]=0.
        # A requested move must settle, then a NEW image must observe its result.
        if self.pending:
            if np.max(abs(positions[3:6]-self.motor_target[3:6]))>.05 or not idle[3:6].all():
                self.status='调向运动中，等待实测位置'; return self.command.copy()
            if self.settled_at is None:
                self.settled_at=now
            if observation.captured_at<=self.settled_at+.05:
                self.status='调向已停稳，等待新图像'; return self.command.copy()
            self.pending=False; self.settled_at=None
            if self.previous_adjust_error is not None and self.error_px>self.previous_adjust_error+2.:
                self.diverging+=1
            else:
                self.diverging=0
            if self.diverging>=3:
                self.fault='连续调向后误差增大，请重新学习实机转向'
                return self.hold(self.fault)
        if self.error_px>self.adjust_px:
            self.mode='adjust'
        elif self.error_px<=self.center_px:
            self.mode='advance'
        if self.mode=='adjust':
            if not idle[3:7].all():
                self.status='停止进给后调向'; return self.command.copy()
            if now-self.last_command_at<self.interval:
                self.status='等待调向间隔'; return self.command.copy()
            try:
                delta=self.calibration.correction(error,self.max_step)
            except ValueError as exc:
                return self.hold(str(exc))
            target_axes=positions[3:6]+delta
            if np.any(abs(target_axes)>160.):
                return self.hold('转向目标超出轴 3/4/5 的原程序行程')
            self.motor_target[3:6]=target_axes
            self.pending=True; self.last_command_at=now; self.previous_adjust_error=self.error_px
            self.status=f'调向 · 分支 {reference.target_index} · 偏差 {self.error_px:.1f} px'
            return self.command.copy()
        available=self.route.frames[-1].feed_mm-self.route.frames[0].feed_mm
        if progress>available+1.:
            return self.hold('实机超过示教进给范围，停止进给')
        if progress>=available-.2:
            if self.route.complete:
                self.stable_frames+=1
                self.visual_complete=self.stable_frames>=3
                self.reached_target=bool(self.visual_complete and goal_error_mm is not None
                    and np.isfinite(goal_error_mm) and 0<=goal_error_mm<=goal_tolerance_mm)
                self.status=('实机到达同一目标（按当前 NDI 配准校验）' if self.reached_target else
                    '示教进给已完成；等待同一目标的真实位置确认')
            else:
                self.status='等待仿真产生后续路线'
            return self.command.copy()
        self.command[4]=1.
        self.stable_frames=0
        self.status=f'对准后前进 · 分支 {reference.target_index} · 偏差 {self.error_px:.1f} px'
        return self.command.copy()
