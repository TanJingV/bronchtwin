"""Length-preserving refinement of the last passive link at the active splice."""
import copy
import math
import xml.etree.ElementTree as ET

TIP_PARTS = 6
TIP_JOINT_NAMES = [f"cable_stiffJ_transition_{i}" for i in range(TIP_PARTS - 1)] + ["cable_stiffJ_last"]
TIP_CURVATURE_RAMP = (0.0, 0.104, 0.352, 0.648, 0.896, 1.0)


def refine_passive_tip(root: ET.Element) -> None:
    """Split only the terminal 21.7 mm rod; preserve mass and total length."""
    last = root.find(".//body[@name='cable_stiffB_last']")
    if last is None:
        raise ValueError("Missing passive terminal body")
    refined = root.find(".//joint[@name='cable_stiffJ_transition_0']") is not None
    if not refined:
        parent = next(e for e in root.iter() if last in list(e))
        visual = last.find("geom[@name='cable_stiffG29']")
        capsule = last.find("geom[@name='smooth_collision_cable_stiffG29']")
        joint = last.find("joint")
        length = 2 * float(visual.get("size").split()[1])
        step = length / TIP_PARTS
        mass = float(visual.get("mass")) / TIP_PARTS
        for geom in (visual, capsule):
            radius = geom.get("size").split()[0]
            geom.set("size", f"{radius} {step / 2:.12g}")
            geom.set("pos", f"{step / 2:.12g} 0 0")
        visual.set("mass", f"{mass:.12g}")
        index = list(parent).index(last)
        parent.remove(last)
        previous = parent
        for i in range(TIP_PARTS - 1):
            body = ET.Element("body", name=f"cable_stiffB_transition_{i}",
                              pos=last.get("pos") if i == 0 else f"{step:.12g} 0 0")
            new_joint = copy.deepcopy(joint)
            new_joint.set("name", TIP_JOINT_NAMES[i])
            body.append(new_joint)
            for geom in (visual, capsule):
                clone = copy.deepcopy(geom)
                clone.set("name", ("smooth_collision_" if geom is capsule else "") + f"cable_stiffG_transition_{i}")
                body.append(clone)
            # Joint springs model the local refinement; do not extend the
            # cable plugin's rest-shape topology into newly inserted bodies.
            if i == 0:
                previous.insert(index, body)
            else:
                previous.append(body)
            previous = body
        previous.append(last)
        last.set("pos", f"{step:.12g} 0 0")
        for child in list(last):
            if child.tag == "plugin":
                last.remove(child)
            elif child.tag in ("site", "body"):
                child.set("pos", f"{step:.12g} 0 0")
        # Explicit state vectors would need remapping rather than silent reuse.
        for key in root.findall(".//key"):
            if any(key.get(a) for a in ("qpos", "qvel")):
                raise ValueError("Cannot refine an explicit joint-state keyframe")
    # The cable plugin renders the original passive rod blue. The refined
    # spring links have no plugin, so preserve that display colour explicitly.
    for name in [*(f"cable_stiffG_transition_{i}" for i in range(TIP_PARTS - 1)), "cable_stiffG29"]:
        root.find(f".//geom[@name='{name}']").set("rgba", "0 0 1 1")
    for name in TIP_JOINT_NAMES:
        joint = root.find(f".//joint[@name='{name}']")
        # The former 3.6 damping per short link dominated the follower response.
        # Keep positive damping, but allow the transition to bend before pushing.
        joint.set("stiffness", "3")
        joint.set("damping", "0.45")
        joint.set("armature", f"{0.01 / TIP_PARTS:.12g}")
        joint.set("limited", "true")
        joint.set("range", f"0 {math.radians(12):.12g}")
