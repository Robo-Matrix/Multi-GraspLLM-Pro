"""Sanitized URDF builder and DRO-Grasp closure controller for all 5 Multi-GraspSet hands.

Handles every quirk of Multi-GraspSet's original hand_model URDFs so they load
cleanly into NVIDIA Isaac Sim (PhysX 5) with accurate collision geometry:
  - ``allegro``: resolves ``package://`` mesh paths, injects default <inertial>.
  - ``shadow``:  resolves ``package://`` mesh paths, bakes the Y/Z axis swap
                 (``v = [x, -z, y]``) used by Multi-GraspSet's ``HandModel`` so
                 collision meshes align 100% with the dataset poses.
  - ``barrett``: copies missing ``<collision>`` from ``<visual>`` (original
                 ``Barrett.urdf`` has 0 collision shapes!) and normalizes
                 non-unit joint axes.
  - ``jaco``:    resolves relative mesh paths and ensures valid inertials.
  - ``panda``:   generates an exact 2-prismatic-joint URDF matching
                 ``Multi-GraspSet/utils/panda_gripper.py``.

Also wraps each hand with a 3-DoF prismatic virtual lift stage
(``virtual_lift_x``, ``virtual_lift_y``, ``virtual_lift_z``) when
``add_lift_stage=True``, enabling both:
  1. DRO-Grasp 6-direction external force stability validation, and
  2. Multi-GraspLLM (CoRL 2026 Sec. 5.1) 3-random-gravity 10 cm lift test.
"""

import copy
import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh as tm


HAND_RAW_SPECS = {
    "allegro": {
        "urdf": "allegro_hand_description/allegro_hand_description_right.urdf",
        "meshes": "allegro_hand_description/meshes",
    },
    "shadow": {
        "urdf": "shadow_hand_description/urdf/shadowhand_adjust.urdf",
        "meshes": "shadow_hand_description/meshes",
    },
    "barrett": {
        "urdf": "barrett_hand_description/Barrett.urdf",
        "meshes": "barrett_hand_description/meshes",
    },
    "jaco": {
        "urdf": "jaco_hand_description/jaco_robot.urdf",
        "meshes": "jaco_hand_description",
    },
    "panda": {
        "urdf": None,
        "meshes": "panda_gripper_description/gripper_models/panda_gripper",
    },
}

# Exact joint order matching Multi-GraspSet pickle angle[2] / pytorch_kinematics
HAND_JOINT_ORDERS: Dict[str, List[str]] = {
    "allegro": [
        "joint_0.0", "joint_1.0", "joint_2.0", "joint_3.0",
        "joint_4.0", "joint_5.0", "joint_6.0", "joint_7.0",
        "joint_8.0", "joint_9.0", "joint_10.0", "joint_11.0",
        "joint_12.0", "joint_13.0", "joint_14.0", "joint_15.0",
    ],
    "shadow": [
        "FFJ4", "FFJ3", "FFJ2", "FFJ1",
        "MFJ4", "MFJ3", "MFJ2", "MFJ1",
        "RFJ4", "RFJ3", "RFJ2", "RFJ1",
        "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
        "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
    ],
    "barrett": [
        "a_palm_link1_joint", "a_link1_link2_joint", "a_link2_link3_joint",
        "b_palm_link1_joint", "b_link1_link2_joint", "b_link2_link3_joint",
        "c_palm_link2_joint_0", "c_link2_link3_joint",
    ],
    "jaco": [
        "jaco_finger_joint_0", "jaco_finger_joint_2", "jaco_finger_joint_4",
    ],
    "panda": [
        "panda_finger_joint1", "panda_finger_joint2",
    ],
}

# Joint limits (lower, upper) per hand in HAND_JOINT_ORDERS
HAND_JOINT_LIMITS: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
    "allegro": (
        np.array([-0.47, -0.196, -0.174, -0.227,
                  -0.47, -0.196, -0.174, -0.227,
                  -0.47, -0.196, -0.174, -0.227,
                   0.263, -0.105, -0.189, -0.162], dtype=np.float32),
        np.array([ 0.47,  1.61,   1.709,  1.618,
                   0.47,  1.61,   1.709,  1.618,
                   0.47,  1.61,   1.709,  1.618,
                   1.396, 1.163,  1.644,  1.719], dtype=np.float32),
    ),
    "shadow": (
        np.array([-0.349, 0.0, 0.0, 0.0,
                  -0.349, 0.0, 0.0, 0.0,
                  -0.349, 0.0, 0.0, 0.0,
                   0.0, -0.349, 0.0, 0.0, 0.0,
                  -1.047, 0.0, -0.209, -0.5237, -1.571], dtype=np.float32),
        np.array([ 0.349, 1.5708, 1.5708, 1.5708,
                   0.349, 1.5708, 1.5708, 1.5708,
                   0.349, 1.5708, 1.5708, 1.5708,
                   0.785, 0.349, 1.5708, 1.5708, 1.5708,
                   1.047, 1.222,  0.209,  0.5237,  0.0], dtype=np.float32),
    ),
    "barrett": (
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([3.14159, 2.51327, 2.51327, 3.14159, 2.51327, 2.51327, 2.51327, 2.51327], dtype=np.float32),
    ),
    "jaco": (
        np.array([-0.0045, -0.0045, -0.0045], dtype=np.float32),
        np.array([1.05, 1.05, 1.05], dtype=np.float32),
    ),
    "panda": (
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0.04, 0.04], dtype=np.float32),
    ),
}

# Closing direction (+1 means increasing joint angle closes finger toward palm/object,
# -1 means decreasing closes, 0 means abduction/spread joint kept fixed during squeeze).
# Adapted from DRO-Grasp utils/controller.py and verified against Multi-GraspSet URDFs.
HAND_CLOSE_SIGN: Dict[str, np.ndarray] = {
    "allegro": np.array([
        0, +1, +1, +1,   # index (joint_0 is abduction)
        0, +1, +1, +1,   # middle
        0, +1, +1, +1,   # ring
        +1, 0, +1, +1,   # thumb (joint_13 is proximal abduction)
    ], dtype=np.float32),
    "shadow": np.array([
        0, +1, +1, +1,       # FF
        0, +1, +1, +1,       # MF
        0, +1, +1, +1,       # RF
        +1, 0, +1, +1, +1,   # LF
        0, +1, +1, +1, -1,   # TH (THJ1 axis=[-1,0,0], lim=(-1.571, 0), more negative closes)
    ], dtype=np.float32),
    "barrett": np.array([
        0, +1, +1,   # finger A (a_palm_link1_joint is spread)
        0, +1, +1,   # finger B (b_palm_link1_joint is spread)
        +1, +1,      # finger C
    ], dtype=np.float32),
    "jaco": np.array([+1, +1, +1], dtype=np.float32),
    "panda": np.array([-1, -1], dtype=np.float32),  # 0.04 = open, 0.0 = closed
}


def rot6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    """Convert 6D rotation (column-major [col0, col1]) to (3, 3) rotation matrix."""
    x_raw = rot6d[:3]
    y_raw = rot6d[3:6]
    x = x_raw / (np.linalg.norm(x_raw) + 1e-8)
    z = np.cross(x, y_raw)
    z = z / (np.linalg.norm(z) + 1e-8)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def compute_outer_inner_q(
    hand_name: str,
    joints: np.ndarray,
    open_ratio: float = 0.12,
    close_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """DRO-Grasp style pre-grasp (outer_q) -> squeeze (inner_q) joint targets.

    - ``outer_q``: slightly opened pose (used as initial spawn pose so fingers
      don't start deeply penetrating the object, or start right at predicted q).
    - ``inner_q``: slightly closed target pose driven by PD controller during the
      1-second grasp closure phase to establish positive contact normal force.
    """
    low, high = HAND_JOINT_LIMITS[hand_name]
    sign = HAND_CLOSE_SIGN[hand_name]

    if hand_name == "panda":
        # Multi-GraspSet panda poses have 0 joints (4x4 wrist only); start at
        # open 0.04m and squeeze shut to 0.0m (matching PandaGripper).
        outer_q = np.array([0.04, 0.04], dtype=np.float32)
        inner_q = np.array([0.0, 0.0], dtype=np.float32)
        return outer_q, inner_q

    q = np.asarray(joints, dtype=np.float32).reshape(-1).copy()
    q = np.clip(q, low, high)
    outer_q = q.copy()
    inner_q = q.copy()

    for i in range(len(q)):
        s = sign[i]
        if s > 0:
            # Close toward high, open toward low
            outer_q[i] = q[i] + open_ratio * (low[i] - q[i])
            inner_q[i] = q[i] + close_ratio * (high[i] - q[i])
        elif s < 0:
            # Close toward low, open toward high
            outer_q[i] = q[i] + open_ratio * (high[i] - q[i])
            inner_q[i] = q[i] + close_ratio * (low[i] - q[i])

    return np.clip(outer_q, low, high), np.clip(inner_q, low, high)


def _add_default_inertial(link_el: ET.Element, mass: float = 0.02, ixx: float = 1e-5):
    iner = link_el.find("inertial")
    if iner is not None:
        m_el = iner.find("mass")
        if m_el is not None and float(m_el.attrib.get("value", "0") or 0) <= 1e-6:
            m_el.attrib["value"] = str(mass)
        i_el = iner.find("inertia")
        if i_el is not None:
            for k in ("ixx", "iyy", "izz"):
                if float(i_el.attrib.get(k, "0") or 0) <= 1e-7:
                    i_el.attrib[k] = str(ixx)
        return
    iner = ET.SubElement(link_el, "inertial")
    ET.SubElement(iner, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(iner, "mass", value=str(mass))
    ET.SubElement(
        iner, "inertia",
        ixx=str(ixx), ixy="0", ixz="0",
        iyy=str(ixx), iyz="0", izz=str(ixx),
    )


def _resolve_mesh_path(hand_name: str, raw_filename: str, urdf_dir: str, mesh_root: str) -> Optional[str]:
    fname = raw_filename.strip()
    if fname.startswith("package://"):
        # e.g. package://allegro_hand_description/meshes/base_link.STL
        tail = fname.split("/")[-1]
        cand = os.path.join(mesh_root, tail)
        if os.path.exists(cand):
            return os.path.abspath(cand)
        # Try last two path components
        parts = fname.split("/")
        if len(parts) >= 2:
            cand2 = os.path.join(mesh_root, parts[-2], parts[-1])
            if os.path.exists(cand2):
                return os.path.abspath(cand2)
    else:
        cand = os.path.join(urdf_dir, fname)
        if os.path.exists(cand):
            return os.path.abspath(cand)
        cand2 = os.path.join(mesh_root, os.path.basename(fname))
        if os.path.exists(cand2):
            return os.path.abspath(cand2)
    return None


def _bake_shadow_mesh(src_path: str, bake_dir: str) -> str:
    """Apply Multi-GraspSet's shadowhand Y/Z coordinate swap and export as STL."""
    os.makedirs(bake_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src_path))[0]
    dst_path = os.path.join(bake_dir, f"{stem}_flipped.stl")
    if not os.path.exists(dst_path):
        mesh = tm.load(src_path, force="mesh", process=False)
        v = np.array(mesh.vertices, dtype=np.float64)
        v = v[:, [0, 2, 1]].copy()
        v[:, 1] *= -1.0
        baked = tm.Trimesh(vertices=v, faces=mesh.faces, process=False)
        baked.export(dst_path)
    return os.path.abspath(dst_path)


def _build_panda_urdf(mesh_root: str, out_path: str) -> str:
    """Create a 2-prismatic-joint Panda gripper URDF matching panda_gripper.py."""
    hand_stl = os.path.abspath(os.path.join(mesh_root, "hand.stl"))
    finger_stl = os.path.abspath(os.path.join(mesh_root, "finger.stl"))
    xml_str = f"""<?xml version="1.0"?>
<robot name="panda_gripper">
  <link name="panda_hand">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{hand_stl}"/></geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{hand_stl}"/></geometry>
    </collision>
  </link>
  <link name="panda_leftfinger">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.05"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 3.141592653589793"/>
      <geometry><mesh filename="{finger_stl}"/></geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 3.141592653589793"/>
      <geometry><mesh filename="{finger_stl}"/></geometry>
    </collision>
  </link>
  <link name="panda_rightfinger">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.05"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{finger_stl}"/></geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{finger_stl}"/></geometry>
    </collision>
  </link>
  <joint name="panda_finger_joint1" type="prismatic">
    <parent link="panda_hand"/>
    <child link="panda_leftfinger"/>
    <origin xyz="0 0 0.0584" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="0.0" upper="0.04" effort="80.0" velocity="0.2"/>
  </joint>
  <joint name="panda_finger_joint2" type="prismatic">
    <parent link="panda_hand"/>
    <child link="panda_rightfinger"/>
    <origin xyz="0 0 0.0584" rpy="0 0 0"/>
    <axis xyz="-1 0 0"/>
    <limit lower="0.0" upper="0.04" effort="80.0" velocity="0.2"/>
  </joint>
</robot>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(xml_str)
    return out_path


def _find_root_link(robot_el: ET.Element) -> str:
    links = [el.attrib["name"] for el in robot_el.findall("link")]
    children = set()
    for j in robot_el.findall("joint"):
        c = j.find("child")
        if c is not None:
            children.add(c.attrib["link"])
    roots = [l for l in links if l not in children]
    return roots[0] if roots else links[0]


def _prepend_lift_stage(robot_el: ET.Element):
    """Prepend 3 prismatic joints (virtual_lift_x/y/z) before the original root link."""
    orig_root = _find_root_link(robot_el)

    def _dummy_link(name: str) -> ET.Element:
        lk = ET.Element("link", name=name)
        _add_default_inertial(lk, mass=0.05, ixx=1e-4)
        return lk

    def _pris_joint(name: str, parent: str, child: str, axis: str) -> ET.Element:
        jt = ET.Element("joint", name=name, type="prismatic")
        ET.SubElement(jt, "parent", link=parent)
        ET.SubElement(jt, "child", link=child)
        ET.SubElement(jt, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(jt, "axis", xyz=axis)
        ET.SubElement(jt, "limit", lower="-0.5", upper="0.5", effort="500.0", velocity="1.0")
        return jt

    new_elems = [
        _dummy_link("virtual_lift_base"),
        _dummy_link("virtual_lift_link_x"),
        _dummy_link("virtual_lift_link_y"),
        _pris_joint("virtual_lift_x", "virtual_lift_base", "virtual_lift_link_x", "1 0 0"),
        _pris_joint("virtual_lift_y", "virtual_lift_link_x", "virtual_lift_link_y", "0 1 0"),
        _pris_joint("virtual_lift_z", "virtual_lift_link_y", orig_root, "0 0 1"),
    ]
    for idx, el in enumerate(new_elems):
        robot_el.insert(idx, el)


def prepare_sanitized_hand_urdf(
    hand_name: str,
    hand_model_root: str,
    cache_dir: str,
    add_lift_stage: bool = True,
) -> str:
    """Return path to a PhysX-ready sanitized URDF for ``hand_name``."""
    os.makedirs(cache_dir, exist_ok=True)
    suffix = "_lift" if add_lift_stage else ""
    out_urdf = os.path.abspath(os.path.join(cache_dir, f"{hand_name}{suffix}.urdf"))

    spec = HAND_RAW_SPECS[hand_name]
    mesh_root = os.path.join(hand_model_root, spec["meshes"])

    if hand_name == "panda":
        base_urdf = os.path.join(cache_dir, "panda_raw.urdf")
        _build_panda_urdf(mesh_root, base_urdf)
        tree = ET.parse(base_urdf)
        root = tree.getroot()
        if add_lift_stage:
            _prepend_lift_stage(root)
        tree.write(out_urdf, encoding="utf-8", xml_declaration=True)
        return out_urdf

    src_urdf = os.path.join(hand_model_root, spec["urdf"])
    urdf_dir = os.path.dirname(src_urdf)
    tree = ET.parse(src_urdf)
    root = tree.getroot()

    shadow_bake_dir = os.path.join(cache_dir, "shadow_meshes_flipped")

    for link in root.findall("link"):
        _add_default_inertial(link, mass=0.02, ixx=1e-5)

        # Rewrite mesh filenames in both <visual> and <collision>
        for tag in ("visual", "collision"):
            for el in link.findall(tag):
                geom = el.find("geometry")
                if geom is None:
                    continue
                mesh_el = geom.find("mesh")
                if mesh_el is None:
                    continue
                raw_fn = mesh_el.attrib.get("filename", "")
                resolved = _resolve_mesh_path(hand_name, raw_fn, urdf_dir, mesh_root)
                if resolved is not None:
                    if hand_name == "shadow":
                        resolved = _bake_shadow_mesh(resolved, shadow_bake_dir)
                    mesh_el.attrib["filename"] = resolved

        # If a link has <visual> but no <collision> (e.g. Barrett.urdf!), copy visual -> collision
        if not link.findall("collision") and link.findall("visual"):
            for vis in link.findall("visual"):
                col = copy.deepcopy(vis)
                col.tag = "collision"
                for mat in list(col.findall("material")):
                    col.remove(mat)
                link.append(col)

    # Normalize any non-unit joint axis (e.g. Barrett 0.33333333) and ensure effort/velocity
    for joint in root.findall("joint"):
        axis_el = joint.find("axis")
        if axis_el is not None and "xyz" in axis_el.attrib:
            vals = np.array([float(x) for x in axis_el.attrib["xyz"].split()], dtype=np.float64)
            norm = np.linalg.norm(vals)
            if norm > 1e-8 and abs(norm - 1.0) > 1e-3:
                vals = vals / norm
                axis_el.attrib["xyz"] = f"{vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f}"
        if joint.attrib.get("type") in ("revolute", "prismatic"):
            lim = joint.find("limit")
            if lim is not None:
                if float(lim.attrib.get("effort", "0") or 0) <= 0:
                    lim.attrib["effort"] = "50.0"
                if float(lim.attrib.get("velocity", "0") or 0) <= 0:
                    lim.attrib["velocity"] = "2.0"

    # Sanitize dots in link/joint names (e.g. Allegro joint_0.0 -> joint_0_0)
    # so USD never transcodes them into tn__joint_00_nC hashes.
    for link in root.findall("link"):
        if "." in link.attrib.get("name", ""):
            link.attrib["name"] = link.attrib["name"].replace(".", "_")
    for joint in root.findall("joint"):
        if "." in joint.attrib.get("name", ""):
            joint.attrib["name"] = joint.attrib["name"].replace(".", "_")
        for tag in ("parent", "child"):
            el = joint.find(tag)
            if el is not None and "." in el.attrib.get("link", ""):
                el.attrib["link"] = el.attrib["link"].replace(".", "_")

    if add_lift_stage:
        _prepend_lift_stage(root)

    tree.write(out_urdf, encoding="utf-8", xml_declaration=True)
    return out_urdf
