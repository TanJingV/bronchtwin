"""Optimize interior reference clearance without moving original endpoints."""
import numpy as np
from scipy.optimize import minimize
from safe_branch_navigation import SafeBranchPlanner


def optimize_guide(path, planner=None):
    original=np.asarray(path,dtype=float)
    planner=SafeBranchPlanner() if planner is None else planner
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(original,axis=0),axis=1))]
    active=(arc>10.)&(arc<arc[-1]-8.)
    def objective(flat):
        x=flat.reshape(-1,3)
        distance=[];gradient=[]
        for point in x:
            value,g=planner.clearance_and_gradient(point)
            distance.append(value);gradient.append(g)
        # Entry and terminal points retain their geometry; intermediate points
        # must still remain in the lumen even where the envelope margin is waived.
        required=np.where(active,planner.required_mm,0.)
        residual=np.maximum(0.,required-np.asarray(distance))
        residual[[0,-1]]=0.
        shift=x-original
        second=np.diff(x,n=2,axis=0)
        cost=40.*np.sum(residual**2)+.2*np.sum(shift**2)+.5*np.sum(second**2)
        grad=-80.*residual[:,None]*np.asarray(gradient)+.4*shift
        grad[:-2]+=second;grad[1:-1]-=2.*second;grad[2:]+=second
        return cost,grad.ravel()
    bounds=list(zip((original-2.).ravel(),(original+2.).ravel()))
    for i in [0,len(original)-1]:
        for axis in range(3):bounds[i*3+axis]=(original[i,axis],original[i,axis])
    result=minimize(objective,original.ravel(),jac=True,bounds=bounds,method='L-BFGS-B',
                    options=dict(maxiter=90,ftol=1e-8,maxls=30))
    guide=result.x.reshape(-1,3)
    original_clearance=np.array([planner.clearance(p) for p in original])
    guide_clearance=np.array([planner.clearance(p) for p in guide])
    # Reject an optimizer step which moves a valid point across the wall. The
    # source route may itself contain invalid endpoints; retain and report them.
    accepted=not np.any((original_clearance>=0.)&(guide_clearance<0.))
    for a,b,oa,ob in zip(guide[:-1],guide[1:],original[:-1],original[1:]):
        if planner.lumen.crosses_wall(a-planner.offset,b-planner.offset) and not \
                planner.lumen.crosses_wall(oa-planner.offset,ob-planner.offset):
            accepted=False
            break
    if not accepted:
        guide=original.copy()
        guide_clearance=original_clearance.copy()
    return guide,dict(optimization_success=bool(result.success),iterations=int(result.nit),
        original_objective=float(objective(original.ravel())[0]),optimized_objective=float(objective(guide.ravel())[0]),
        max_displacement_mm=float(np.max(np.linalg.norm(guide-original,axis=1))),
        optimization_accepted=accepted,
        outside_lumen_points_before=int(np.count_nonzero(original_clearance<0.)),
        outside_lumen_points_after=int(np.count_nonzero(guide_clearance<0.)),
        lumen_classification=dict(planner.lumen.metadata),
        endpoints_unchanged=bool(np.array_equal(guide[[0,-1]],original[[0,-1]])))
