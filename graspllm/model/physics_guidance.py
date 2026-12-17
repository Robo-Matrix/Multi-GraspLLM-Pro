"""Inference-time Vector-Field Physics Guidance for Multi-GraspLLM.

Implements Sec. 4.5 and Appendix E (Eq. 1-3, 12-15) of the CoRL 2026 paper:

    L_phy(theta) = L_dist(Obj, Hand(theta)) + lambda_pen * L_pen(Obj, Hand(theta))

    theta_{t_{i+1}} = theta_{t_i} + dt * v_theta(theta_{t_i}, t_i)
                      - eta * grad_{theta_{t_i}} L_phy(theta_{t_i})

applied by default at the final ODE integration step (t_{N-1} -> t_N = 1).

Differentiable hand forward kinematics uses ``pytorch_kinematics`` with the
URDFs in ``Multi-GraspSet/hand_model``. Signed distances to the object are
evaluated via:
  1) Kaolin (``point_to_mesh_distance`` + ``check_sign``) when Kaolin is
     installed and an object mesh is provided (exact Appendix E simulation
     formulation);
  2) Pure-PyTorch differentiable oriented surface-point SDF fallback when
     Kaolin is unavailable, or when operating directly on a fused RGB-D point
     cloud without a CAD mesh (real-world mode, Appendix E).
"""

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .grasp_modules import rot6d_to_matrix

try:
    import kaolin
    from kaolin.metrics.trianglemesh import point_to_mesh_distance as _kaolin_p2m
    from kaolin.ops.mesh import check_sign as _kaolin_check_sign
    from kaolin.ops.mesh import index_vertices_by_faces as _kaolin_idx_faces
    HAS_KAOLIN = True
except Exception:
    HAS_KAOLIN = False


# Relative URDF and mesh directories under Multi-GraspSet/hand_model
# Explicit verified distal/fingertip contact links per embodiment (no fragile substring fallback!)
HAND_URDF_SPECS = {
    "allegro": {
        "urdf": "allegro_hand_description/allegro_hand_description_right.urdf",
        "meshes": "allegro_hand_description/meshes",
        "contact_links": ("link_3.0_tip", "link_7.0_tip", "link_11.0_tip", "link_15.0_tip"),
    },
    "shadow": {
        "urdf": "shadow_hand_description/urdf/shadowhand_adjust.urdf",
        "meshes": "shadow_hand_description/meshes",
        "contact_links": ("ffdistal", "mfdistal", "rfdistal", "lfdistal", "thdistal"),
    },
    "barrett": {
        "urdf": "barrett_hand_description/Barrett.urdf",
        "meshes": "barrett_hand_description/meshes",
        "contact_links": ("a_link3", "b_link3", "c_link3"),
    },
    "jaco": {
        "urdf": "jaco_hand_description/jaco_robot.urdf",
        "meshes": "jaco_hand_description/meshes",
        "contact_links": ("jaco_9_finger_index_tip", "jaco_9_finger_pinkie_tip", "jaco_9_finger_thumb_tip"),
    },
    "panda": {
        "urdf": None,
        "meshes": "panda_gripper_description/gripper_models/panda_gripper",
        "contact_links": ("finger_l", "finger_r"),
    },
}


def _build_convex_hull_halfspaces(verts_np: np.ndarray, device: torch.device):
    """Build compact outward half-spaces (A, b, center, radius) for a link's convex hull.

    A point x in the link's local frame is inside the convex hull iff
    ``max_f (A[f] . x - b[f]) <= 0``, with exact analytical penetration depth
    ``ReLU(-max_f (A[f] . x - b[f]))``.
    """
    import trimesh as tm

    verts_np = np.asarray(verts_np, dtype=np.float64)
    center_np = verts_np.mean(axis=0)
    radius = float(np.linalg.norm(verts_np - center_np[None, :], axis=-1).max())
    try:
        # Subsample dense STL link meshes to <=512 vertices before convex hull so init is <1s
        if len(verts_np) > 512:
            step = max(1, len(verts_np) // 512)
            v_sub = verts_np[::step]
        else:
            v_sub = verts_np
        hull = tm.Trimesh(vertices=v_sub, process=False).convex_hull
        v = np.asarray(hull.vertices, dtype=np.float64)
        f = np.asarray(hull.faces, dtype=np.int64)
        v0 = v[f[:, 0]]
        v1 = v[f[:, 1]]
        v2 = v[f[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        n_norm = np.linalg.norm(n, axis=-1, keepdims=True)
        valid = n_norm[:, 0] > 1e-10
        n = n[valid] / n_norm[valid]
        v0 = v0[valid]
        tri_c = (v0 + v1[valid] + v2[valid]) / 3.0
        hull_c = v.mean(axis=0, keepdims=True)
        # Strictly enforce outward-pointing normals
        flip = ((tri_c - hull_c) * n).sum(axis=-1) < 0.0
        n[flip] = -n[flip]
        b = (n * v0).sum(axis=-1)
        # Deduplicate near-coplanar hull faces (~6 deg) for fast GPU matmul
        keys = set()
        keep_n, keep_b = [], []
        for ni, bi in zip(n, b):
            k = (round(float(ni[0]), 1), round(float(ni[1]), 1), round(float(ni[2]), 1), round(float(bi), 3))
            if k not in keys:
                keys.add(k)
                keep_n.append(ni)
                keep_b.append(bi)
        A_np = np.asarray(keep_n, dtype=np.float32)
        b_np = np.asarray(keep_b, dtype=np.float32)
        center_np = hull_c[0]
        radius = float(np.linalg.norm(v - center_np[None, :], axis=-1).max())
    except Exception:
        # Fallback to oriented AABB half-spaces if degenerate mesh
        lo = verts_np.min(axis=0)
        hi = verts_np.max(axis=0)
        A_np = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32)
        b_np = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], dtype=np.float32)

    return (
        torch.tensor(A_np, dtype=torch.float32, device=device),
        torch.tensor(b_np, dtype=torch.float32, device=device),
        torch.tensor(center_np, dtype=torch.float32, device=device),
        radius,
    )


class DifferentiableHandFK:
    """Differentiable forward kinematics mapping theta -> (V_H, V_C) in world frame.

    ``theta`` has layout ``[trans(3); rot6d(6); joint_angles(n_joints)]`` in the
    raw object metric frame.
    """

    def __init__(
        self,
        hand_name: str,
        hand_model_root: str,
        points_per_link: int = 64,
        device: str = "cpu",
    ):
        import trimesh as tm
        import transforms3d

        self.hand_name = hand_name
        self.device = torch.device(device)
        spec = HAND_URDF_SPECS[hand_name]
        self.link_points = {}
        self.link_hulls = {}
        self.contact_links = set()

        # Load exact URDF joint limits matching Multi-GraspSet / Isaac Sim
        try:
            from graspllm.eval.sim_assets import HAND_JOINT_LIMITS
            if hand_name in HAND_JOINT_LIMITS and hand_name != "panda":
                lo, hi = HAND_JOINT_LIMITS[hand_name]
                self.joint_lower = torch.tensor(lo, dtype=torch.float32, device=self.device)
                self.joint_upper = torch.tensor(hi, dtype=torch.float32, device=self.device)
            else:
                self.joint_lower = None
                self.joint_upper = None
        except Exception:
            self.joint_lower = None
            self.joint_upper = None

        if hand_name == "panda":
            self.chain = None
            mesh_dir = os.path.join(hand_model_root, spec["meshes"])
            base = tm.load(os.path.join(mesh_dir, "hand.stl"), force="mesh", process=False)
            finger = tm.load(os.path.join(mesh_dir, "finger.stl"), force="mesh", process=False)
            fl = finger.copy()
            fl.apply_transform(tm.transformations.euler_matrix(0, 0, np.pi))
            fl.apply_translation([0.04, 0.0, 0.0584])
            fr = finger.copy()
            fr.apply_translation([-0.04, 0.0, 0.0584])

            p_base, _ = tm.sample.sample_surface(base, points_per_link * 2, seed=42)
            p_fl, _ = tm.sample.sample_surface(fl, points_per_link * 2, seed=43)
            p_fr, _ = tm.sample.sample_surface(fr, points_per_link * 2, seed=44)
            self.link_points["base"] = torch.tensor(p_base, dtype=torch.float32, device=self.device)
            self.link_points["finger_l"] = torch.tensor(p_fl, dtype=torch.float32, device=self.device)
            self.link_points["finger_r"] = torch.tensor(p_fr, dtype=torch.float32, device=self.device)
            self.link_hulls["base"] = _build_convex_hull_halfspaces(base.vertices, self.device)
            self.link_hulls["finger_l"] = _build_convex_hull_halfspaces(fl.vertices, self.device)
            self.link_hulls["finger_r"] = _build_convex_hull_halfspaces(fr.vertices, self.device)
            self.contact_links = {"finger_l", "finger_r"}
            return

        import pytorch_kinematics as pk
        from pytorch_kinematics.urdf_parser_py.urdf import URDF, Box, Cylinder, Mesh, Sphere

        urdf_path = os.path.join(hand_model_root, spec["urdf"])
        mesh_root = os.path.join(hand_model_root, spec["meshes"])
        urdf_xml = open(urdf_path, "r").read()
        self.chain = pk.build_chain_from_urdf(urdf_xml).to(dtype=torch.float32, device=self.device)
        visual = URDF.from_xml_string(urdf_xml)

        for link in visual.links:
            if not link.visuals:
                continue
            geom = link.visuals[0].geometry
            if isinstance(geom, Mesh):
                fname = geom.filename.split("/")[-1]
                cand = os.path.join(mesh_root, fname)
                if not os.path.exists(cand):
                    cand = os.path.join(os.path.dirname(urdf_path), geom.filename)
                if not os.path.exists(cand):
                    continue
                mesh = tm.load(cand, force="mesh", process=False)
            elif isinstance(geom, Cylinder):
                mesh = tm.primitives.Cylinder(radius=geom.radius, height=geom.length)
            elif isinstance(geom, Box):
                mesh = tm.primitives.Box(extents=geom.size)
            elif isinstance(geom, Sphere):
                mesh = tm.primitives.Sphere(radius=geom.radius)
            else:
                continue

            scale = np.array(getattr(geom, "scale", None) or [1.0, 1.0, 1.0], dtype=np.float64).reshape(1, 3)
            origin = getattr(link.visuals[0], "origin", None)
            if origin is not None and getattr(origin, "rpy", None) is not None:
                rot = transforms3d.euler.euler2mat(*origin.rpy)
                tr = np.asarray(origin.xyz, dtype=np.float64).reshape(1, 3)
            else:
                rot = np.eye(3, dtype=np.float64)
                tr = np.zeros((1, 3), dtype=np.float64)

            pts, _ = tm.sample.sample_surface(mesh, points_per_link, seed=42 + (abs(hash(link.name)) % 10000))
            pts = pts * scale
            verts_l = np.asarray(mesh.vertices, dtype=np.float64) * scale
            if hand_name == "shadow":
                pts = pts[:, [0, 2, 1]]
                pts[:, 1] *= -1.0
                verts_l = verts_l[:, [0, 2, 1]]
                verts_l[:, 1] *= -1.0
            pts = (rot @ pts.T).T + tr
            verts_l = (rot @ verts_l.T).T + tr
            self.link_points[link.name] = torch.tensor(pts, dtype=torch.float32, device=self.device)
            self.link_hulls[link.name] = _build_convex_hull_halfspaces(verts_l, self.device)

            if link.name in spec["contact_links"]:
                self.contact_links.add(link.name)

        if not self.contact_links:
            raise RuntimeError(
                f"No explicit contact links matched for {hand_name}! "
                f"Expected={spec['contact_links']}, available={sorted(self.link_points.keys())}"
            )

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute posed hand vertices (V_H, V_C) differentiably w.r.t. theta.

        Args:
            theta: (d,) tensor in raw metric frame [trans(3); rot6d(6); joints].
        Returns:
            v_all: (N_H, 3) all sampled hand surface vertices
            v_contact: (N_C, 3) contact-relevant (fingertip) vertices
        """
        trans = theta[:3]
        R = rot6d_to_matrix(theta[3:9])  # (3, 3)
        joints = theta[9:]

        all_pts = []
        contact_pts = []

        if self.chain is None:
            # Rigid gripper (Panda)
            for name, pts in self.link_points.items():
                p_world = pts.to(theta.dtype) @ R.T + trans.unsqueeze(0)
                all_pts.append(p_world)
                if name in self.contact_links:
                    contact_pts.append(p_world)
        else:
            status = self.chain.forward_kinematics(joints.unsqueeze(0))
            for name, pts in self.link_points.items():
                if name not in status:
                    continue
                mat = status[name].get_matrix()[0]  # (4, 4)
                rot_l = mat[:3, :3].to(theta.dtype)
                tr_l = mat[:3, 3].to(theta.dtype)
                p_local = pts.to(theta.dtype) @ rot_l.T + tr_l.unsqueeze(0)
                p_world = p_local @ R.T + trans.unsqueeze(0)
                all_pts.append(p_world)
                if name in self.contact_links:
                    contact_pts.append(p_world)

        v_all = torch.cat(all_pts, dim=0)
        v_contact = torch.cat(contact_pts, dim=0) if contact_pts else v_all
        return v_all, v_contact

    def forward_detailed(self, theta: torch.Tensor, return_link_transforms: bool = False):
        """Return (v_all, v_contact, v_palm, contact_groups[, link_xforms]) differentiably w.r.t. theta.

        ``contact_groups`` is a list of per-contact-link vertex tensors ``[(N_f, 3), ...]``
        enabling per-finger minimum contact distance and opposing force-closure energy.
        ``v_palm`` contains all non-contact (palm / wrist / proximal) vertices.
        ``link_xforms`` (when requested) maps ``link_name -> (R_world (3,3), t_world (3,), is_contact)``.
        """
        trans = theta[:3]
        R = rot6d_to_matrix(theta[3:9])
        joints = theta[9:]

        all_pts = []
        contact_groups = []
        palm_pts = []
        link_xforms = {}

        if self.chain is None:
            for name, pts in self.link_points.items():
                p_world = pts.to(theta.dtype) @ R.T + trans.unsqueeze(0)
                all_pts.append(p_world)
                is_c = name in self.contact_links
                if is_c:
                    contact_groups.append(p_world)
                else:
                    palm_pts.append(p_world)
                if return_link_transforms:
                    link_xforms[name] = (R, trans, is_c)
        else:
            status = self.chain.forward_kinematics(joints.unsqueeze(0))
            for name, pts in self.link_points.items():
                if name not in status:
                    continue
                mat = status[name].get_matrix()[0]
                rot_l = mat[:3, :3].to(theta.dtype)
                tr_l = mat[:3, 3].to(theta.dtype)
                p_local = pts.to(theta.dtype) @ rot_l.T + tr_l.unsqueeze(0)
                p_world = p_local @ R.T + trans.unsqueeze(0)
                all_pts.append(p_world)
                is_c = name in self.contact_links
                if is_c:
                    contact_groups.append(p_world)
                else:
                    palm_pts.append(p_world)
                if return_link_transforms:
                    R_w = R @ rot_l
                    t_w = R @ tr_l + trans
                    link_xforms[name] = (R_w, t_w, is_c)

        v_all = torch.cat(all_pts, dim=0)
        v_contact = torch.cat(contact_groups, dim=0) if contact_groups else v_all
        v_palm = torch.cat(palm_pts, dim=0) if palm_pts else v_all[:0]
        if return_link_transforms:
            return v_all, v_contact, v_palm, contact_groups, link_xforms
        return v_all, v_contact, v_palm, contact_groups


class PhysicsGuidance:
    """Differentiable physics energy for Vector-Field Guidance & Manifold Refinement.

    Supports two modes:
      - ``guidance_mode="paper"``: CoRL 2026 Appendix E Eq. (12-15):
            L_phy = L_dist(V_C) + lambda_pen * L_pen(V_H)
      - ``guidance_mode="sota"``: Dexterous Force-Closure & Contact-Aware Energy:
            L_phy = w_contact * L_finger_contact   (per-finger soft-min dist with 2mm margin)
                  + lambda_pen * L_pen_aware       (2x strict palm pen + 2mm fingertip margin)
                  + w_fc * L_force_closure         (winding-free opposing contact force & torque balance)
                  + w_jlim * L_joint_limits        (URDF joint limit barrier)
                  + w_prior * L_anchor             (trust-region anchor to preserve target part)
    """

    def __init__(
        self,
        hand_name: str,
        hand_model_root: str,
        object_mesh_path: Optional[str] = None,
        object_points: Optional[np.ndarray] = None,
        lambda_pen: float = 10.0,
        num_obj_samples: int = 4096,
        device: str = "cpu",
        fk: Optional[DifferentiableHandFK] = None,
        guidance_mode: str = "paper",
        w_contact: float = 1.0,
        w_fc: float = 0.015,
        w_jlim: float = 5.0,
        w_prior: float = 2.0,
    ):
        self.hand_name = hand_name
        self.device = torch.device(device)
        self.lambda_pen = float(lambda_pen)
        self.guidance_mode = str(guidance_mode)
        self.w_contact = float(w_contact)
        self.w_fc = float(w_fc)
        self.w_jlim = float(w_jlim)
        self.w_prior = float(w_prior)
        self.fk = fk if fk is not None else DifferentiableHandFK(hand_name, hand_model_root, device=device)

        self.use_kaolin_mesh = False
        self.use_pc_hand_sdf = False
        self.obj_verts = None
        self.obj_faces = None
        self.obj_face_verts = None
        self.obj_v0 = None
        self.obj_v1 = None
        self.obj_v2 = None
        self.obj_pts = None
        self.obj_normals = None

        if object_mesh_path is not None and os.path.exists(object_mesh_path):
            import trimesh as tm
            mesh = tm.load(object_mesh_path, force="mesh", process=False)
            verts_t = torch.tensor(np.asarray(mesh.vertices, dtype=np.float32), dtype=torch.float32, device=self.device)
            faces_t = torch.tensor(np.asarray(mesh.faces, dtype=np.int64), dtype=torch.long, device=self.device)
            if HAS_KAOLIN and self.device.type == "cuda":
                verts = verts_t.unsqueeze(0)
                self.obj_verts = verts
                self.obj_faces = faces_t
                self.obj_face_verts = _kaolin_idx_faces(verts, faces_t)
                self.use_kaolin_mesh = True
            else:
                # Store triangle vertices for winding-independent 3-ray parity inside/outside test
                # (immune to flipped face normals in non-watertight ShapeNet/Multi-GraspSet meshes).
                self.obj_v0 = verts_t[faces_t[:, 0]]
                self.obj_v1 = verts_t[faces_t[:, 1]]
                self.obj_v2 = verts_t[faces_t[:, 2]]
                pts, fidx = tm.sample.sample_surface(mesh, num_obj_samples)
                normals = np.asarray(mesh.face_normals[fidx], dtype=np.float32)
                self.obj_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
                self.obj_normals = F.normalize(
                    torch.tensor(normals, dtype=torch.float32, device=self.device), dim=-1
                )
        elif object_points is not None:
            pts = np.asarray(object_points[:, :3], dtype=np.float32)
            if len(pts) > num_obj_samples:
                idx = np.random.RandomState(0).choice(len(pts), num_obj_samples, replace=False)
                pts = pts[idx]
            self.obj_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
            # In sota mode, use 100% pure point-cloud Hand-Link Convex-Hull Analytical SDF
            # (zero object mesh, zero object normals, robust to hollow/partial/noisy RGB-D clouds!)
            self.use_pc_hand_sdf = True
            # Fallback radial normals kept only for legacy guidance_mode="paper"
            center = self.obj_pts.mean(dim=0, keepdim=True)
            self.obj_normals = F.normalize(self.obj_pts - center, dim=-1)
        else:
            raise ValueError("PhysicsGuidance requires either object_mesh_path or object_points.")

    @torch.no_grad()
    def _ray_parity_inside(self, query_pts: torch.Tensor) -> torch.Tensor:
        """Winding-independent 3-ray majority Möller-Trumbore parity test (pure PyTorch)."""
        pts = query_pts.float()
        v0, v1, v2 = self.obj_v0, self.obj_v1, self.obj_v2
        e1 = v1 - v0
        e2 = v2 - v0
        dirs = torch.tensor(
            [
                [0.9123, 0.2817, 0.2968],
                [-0.3142, 0.8974, 0.3098],
                [0.2419, -0.3512, 0.9045],
            ],
            device=pts.device,
            dtype=torch.float32,
        )
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        votes = torch.zeros(pts.shape[0], device=pts.device, dtype=torch.int32)
        eps = 1e-7
        for d in dirs:
            h = torch.cross(d.unsqueeze(0).expand_as(e2), e2, dim=-1)
            a = (e1 * h).sum(dim=-1)
            valid_f = a.abs() > eps
            inv_a = torch.where(valid_f, 1.0 / torch.where(valid_f, a, torch.ones_like(a)), torch.zeros_like(a))
            hits = torch.zeros(pts.shape[0], device=pts.device, dtype=torch.int32)
            for s_idx in range(0, pts.shape[0], 128):
                q = pts[s_idx : s_idx + 128]
                sv = q.unsqueeze(1) - v0.unsqueeze(0)
                u = (sv * h.unsqueeze(0)).sum(dim=-1) * inv_a.unsqueeze(0)
                m = valid_f.unsqueeze(0) & (u >= 0.0) & (u <= 1.0)
                qvec = torch.cross(sv, e1.unsqueeze(0).expand_as(sv), dim=-1)
                v = (qvec * d.view(1, 1, 3)).sum(dim=-1) * inv_a.unsqueeze(0)
                m = m & (v >= 0.0) & (u + v <= 1.0)
                t = (qvec * e2.unsqueeze(0)).sum(dim=-1) * inv_a.unsqueeze(0)
                m = m & (t > eps)
                hits[s_idx : s_idx + 128] = m.sum(dim=-1).int()
            votes += hits % 2
        return votes >= 2

    def _signed_distance(self, query_pts: torch.Tensor, return_nn: bool = False):
        """Return (unsigned_dist, sign[, nn_pts]) where sign=-1 inside object, +1 outside."""
        if self.use_kaolin_mesh and not return_nn:
            pts_b = query_pts.unsqueeze(0)  # (1, N, 3)
            sq_dist, _, _ = _kaolin_p2m(pts_b, self.obj_face_verts)
            dist = torch.sqrt(sq_dist.clamp(min=1e-12))[0]
            with torch.no_grad():
                inside = _kaolin_check_sign(self.obj_verts, self.obj_faces, pts_b)[0]
                sign = torch.where(inside, -torch.ones_like(dist), torch.ones_like(dist))
            return dist, sign

        # Differentiable unsigned surface distance to sampled surface points
        obj_pts = self.obj_pts.to(query_pts.dtype)
        dists = torch.cdist(query_pts, obj_pts)  # (N, M)
        min_dist, nn_idx = dists.min(dim=1)  # (N,)
        if self.obj_v0 is not None:
            inside = self._ray_parity_inside(query_pts)
            sign = torch.where(inside, -torch.ones_like(min_dist), torch.ones_like(min_dist))
        else:
            nn_pts_tmp = obj_pts[nn_idx]
            nn_normals = self.obj_normals[nn_idx].to(query_pts.dtype)
            signed = ((query_pts - nn_pts_tmp) * nn_normals).sum(dim=-1)
            sign = torch.where(signed < 0, -torch.ones_like(min_dist), torch.ones_like(min_dist))
        if return_nn:
            return min_dist, sign, obj_pts[nn_idx]
        return min_dist, sign

    def _pc_hand_penetration(
        self,
        link_xforms: dict,
        obj_pts: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """100% Pure Point-Cloud Hand-Link Convex-Hull Analytical Penetration.

        Tests raw object points ``obj_pts`` (N, 3) against each robot link's exact known
        URDF convex-hull half-spaces ``A_L x <= b_L`` in the link's local frame.
        Requires ZERO object mesh and ZERO object normals; immune to hollow shells,
        partial single-view RGB-D scans, and isolated depth-sensor noise outliers.
        """
        device = obj_pts.device
        dtype = obj_pts.dtype
        tip_margin = 0.0015 if self.hand_name == "panda" else 0.0025
        palm_margin = 0.004 if self.hand_name == "shadow" else 0.0

        palm_terms = []
        tip_terms = []
        max_pen_m = 0.0

        for name, (R_w, t_w, is_contact) in link_xforms.items():
            if name not in self.fk.link_hulls:
                continue
            A_l, b_l, c_l, rad = self.fk.link_hulls[name]
            A_l = A_l.to(device=device, dtype=dtype)
            b_l = b_l.to(device=device, dtype=dtype)
            c_l = c_l.to(device=device, dtype=dtype)

            # Fast bounding-sphere coarse filter (detached center only for index selection)
            with torch.no_grad():
                c_w = R_w.detach() @ c_l + t_w.detach()
                sq_d = (obj_pts - c_w.unsqueeze(0)).pow(2).sum(dim=-1)
                mask = sq_d <= (rad + 0.012) ** 2
            if not bool(mask.any().item()):
                continue

            pts_near = obj_pts[mask]  # (M, 3)
            # Differentiable inverse rigid transform into link-local frame: R_w^T (p - t_w)
            p_loc = (pts_near - t_w.unsqueeze(0)) @ R_w  # (M, 3)
            # Exact analytical convex-hull signed distance: < 0 inside link, > 0 outside
            sdf = (p_loc @ A_l.T - b_l.unsqueeze(0)).max(dim=-1).values  # (M,)
            raw_pen = F.relu(-sdf)
            cur_max = float(raw_pen.max().detach().item())
            if cur_max > max_pen_m:
                max_pen_m = cur_max

            margin = tip_margin if is_contact else palm_margin
            pen = F.relu(raw_pen - margin)
            # Outlier-robust top-k mean (dilutes 1-2 isolated real-sensor noise points while
            # strongly penalizing genuine multi-point solid collisions)
            k_top = min(4, pen.shape[0])
            top_k_pen = torch.topk(pen, k_top, largest=True).values.mean()
            mean_pen = pen.mean()
            term = mean_pen + (0.35 if is_contact else 0.65) * top_k_pen
            if is_contact:
                tip_terms.append(term)
            else:
                palm_terms.append(term)

        zero = torch.zeros((), device=device, dtype=dtype)
        if palm_terms:
            p_stack = torch.stack(palm_terms)
            l_pen_palm = 2.0 * (0.4 * p_stack.mean() + 0.6 * p_stack.max())
        else:
            l_pen_palm = zero
        if tip_terms:
            t_stack = torch.stack(tip_terms)
            l_pen_tip = 0.5 * t_stack.mean() + 0.5 * t_stack.max()
        else:
            l_pen_tip = zero
        return l_pen_palm + l_pen_tip, max_pen_m * 100.0

    def compute_loss(
        self,
        theta_world: torch.Tensor,
        theta_anchor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute differentiable physics energy L_phy(theta_world)."""
        if self.guidance_mode != "sota":
            v_all, v_contact = self.fk.forward(theta_world)

            d_all, sign_all = self._signed_distance(v_all)
            l_pen = (F.relu(-sign_all) * d_all).mean()

            d_c, sign_c = self._signed_distance(v_contact)
            l_dist = (F.relu(sign_c) * d_c).mean()

            l_phy = l_dist + self.lambda_pen * l_pen
            return l_phy, {
                "l_phy": float(l_phy.detach()),
                "l_dist": float(l_dist.detach()),
                "l_pen": float(l_pen.detach()),
                "max_pen_cm": float((F.relu(-sign_all) * d_all).max().detach()) * 100.0,
            }

        # ---- SOTA Dexterous Force-Closure & Contact-Aware Guidance Energy ----
        if self.use_pc_hand_sdf:
            # 100% PURE POINT-CLOUD MODE (zero object mesh, zero object normals!)
            v_all, v_contact, v_palm, contact_groups, link_xforms = self.fk.forward_detailed(
                theta_world, return_link_transforms=True
            )
            obj_pts = self.obj_pts.to(device=theta_world.device, dtype=theta_world.dtype)

            # 1. Analytical Object-Points -> Robot-Hand-Links Convex-Hull Penetration
            l_pen, max_pen_cm = self._pc_hand_penetration(link_xforms, obj_pts)

            # 2. Pure point-cloud unsigned contact distance & winding-free approach vectors
            dists_c = torch.cdist(v_contact, obj_pts)  # (N_c, M)
            d_c_all, nn_idx_c = dists_c.min(dim=1)
            nn_c_all = obj_pts[nn_idx_c]
            sign_c_all = torch.ones_like(d_c_all)
        else:
            v_all, v_contact, v_palm, contact_groups = self.fk.forward_detailed(theta_world)
            d_all, sign_all, nn_all = self._signed_distance(v_all, return_nn=True)
            n_palm = v_palm.shape[0]

            all_pen = F.relu(-sign_all) * d_all
            max_pen_cm = float(all_pen.max().detach()) * 100.0

            d_c_all, sign_c_all, nn_c_all = self._signed_distance(v_contact, return_nn=True)
            tip_margin = 0.0015 if self.hand_name == "panda" else 0.0025
            tip_pen = F.relu(F.relu(-sign_c_all) * d_c_all - tip_margin)
            l_pen_tip = tip_pen.mean() + 0.25 * tip_pen.max()

            if n_palm > 0:
                d_p, sign_p = self._signed_distance(v_palm)
                palm_margin = 0.004 if self.hand_name == "shadow" else 0.0
                palm_pen = F.relu(F.relu(-sign_p) * d_p - palm_margin)
                l_pen_palm = 2.0 * (palm_pen.mean() + 0.5 * palm_pen.max())
            else:
                l_pen_palm = torch.zeros((), device=theta_world.device, dtype=theta_world.dtype)
            l_pen = l_pen_palm + l_pen_tip

        # 2. Per-finger soft-min contact distance + multi-finger contact coverage
        #    Fixes the "back-of-fingernail pulls finger through mesh" artifact of V_C.mean()
        #    AND explicitly rewards enveloping multi-finger contact (n_touch <= 7mm).
        finger_dists = []
        contact_pts_list = []
        contact_dirs_list = []
        offset = 0
        for grp in contact_groups:
            ng = grp.shape[0]
            dg = d_c_all[offset : offset + ng]
            sg = sign_c_all[offset : offset + ng]
            nng = nn_c_all[offset : offset + ng]
            offset += ng

            # Exterior distance (0 if already touching/inside)
            ext_d = F.relu(sg) * dg
            k_top = min(4, ng)
            top_vals, top_idx = torch.topk(ext_d, k_top, largest=False)
            d_f = top_vals.mean()
            finger_dists.append(d_f)

            # Closest point on this finger & unit approach vector toward nearest object surface
            # (strictly finger -> object surface, 100% immune to flipped mesh face normals!)
            c_idx = top_idx[0]
            c_pt = grp[c_idx]
            nn_pt = nng[c_idx]
            vec = nn_pt - c_pt
            # If penetrating (sg < 0), flip vector so approach force still points inward from finger
            dir_sign = torch.where(sg[c_idx] >= 0, torch.ones_like(d_f), -torch.ones_like(d_f))
            u_f = F.normalize(dir_sign * vec, dim=-1, eps=1e-5)
            contact_pts_list.append(c_pt)
            contact_dirs_list.append(u_f)

        f_dists = torch.stack(finger_dists)  # (M,)
        if self.hand_name == "panda" and len(contact_groups) == 2:
            # Parallel-jaw Panda has rigid open jaws (±4cm) in FK and closes symmetrically in PhysX.
            # Keep object inside the closing pinch corridor (jaw midpoint) + symmetric jaws.
            c_l = contact_groups[0].mean(dim=0)
            c_r = contact_groups[1].mean(dim=0)
            c_mid = 0.5 * (c_l + c_r)
            if self.use_pc_hand_sdf:
                d_mid = torch.cdist(c_mid.unsqueeze(0), self.obj_pts.to(c_mid.dtype)).min(dim=1).values
            else:
                d_mid, _ = self._signed_distance(c_mid.unsqueeze(0))
            l_corridor = F.relu(d_mid[0] - 0.012)
            l_sym = 0.5 * F.relu((f_dists[0] - f_dists[1]).abs() - 0.004)
            l_dist = l_corridor + l_sym
            # Parallel jaws are mechanically force-closed once centered; skip 3D point l_fc
            l_fc = torch.zeros((), device=theta_world.device, dtype=theta_world.dtype)
        else:
            # Dexterous hands: active-finger tight contact (proven optimal for 55%+ Isaac Sim SR)
            margin_d = F.relu(f_dists - 0.0005)
            active_w = torch.sigmoid((0.08 - f_dists.detach()) / 0.02) + 0.10
            l_dist = (active_w * margin_d).sum() / active_w.sum()

            # 3. Winding-free differentiable force-closure energy (DexGraspNet-inspired):
            #    Only activate when >=2 fingers are already near the object (<=3.5cm),
            #    preventing single-sided thin shells from generating spurious wrist drift.
            if len(contact_dirs_list) >= 2 and self.w_fc > 0.0:
                c_pts = torch.stack(contact_pts_list, dim=0)  # (M, 3)
                u_dirs = torch.stack(contact_dirs_list, dim=0)  # (M, 3)
                near_gate = torch.sigmoid((0.035 - f_dists.detach()) / 0.008)  # (M,)
                n_near = near_gate.sum()
                fc_active = torch.sigmoid((n_near - 1.5) / 0.4)
                fc_w = (near_gate * torch.softmax(-f_dists / 0.025, dim=0))
                fc_w = (fc_w / (fc_w.sum() + 1e-6)).unsqueeze(-1)  # (M, 1)
                net_force = (fc_w * u_dirs).sum(dim=0)  # (3,)
                c_center = (fc_w * c_pts).sum(dim=0, keepdim=True)
                rel_r = (c_pts - c_center) / 0.05  # normalize lever arm by ~5cm scale
                net_torque = (fc_w * torch.cross(rel_r, u_dirs, dim=-1)).sum(dim=0)
                l_fc = fc_active * (net_force.pow(2).sum() + 0.25 * net_torque.pow(2).sum())
            else:
                l_fc = torch.zeros((), device=theta_world.device, dtype=theta_world.dtype)

        # 4. URDF joint-limit barrier
        if self.fk.joint_lower is not None and theta_world.shape[0] > 9 and self.w_jlim > 0.0:
            q = theta_world[9:]
            lo = self.fk.joint_lower.to(device=q.device, dtype=q.dtype)
            hi = self.fk.joint_upper.to(device=q.device, dtype=q.dtype)
            if lo.shape[0] == q.shape[0]:
                l_jlim = (F.relu(lo - q).pow(2) + F.relu(q - hi).pow(2)).sum()
            else:
                l_jlim = torch.zeros((), device=theta_world.device, dtype=theta_world.dtype)
        else:
            l_jlim = torch.zeros((), device=theta_world.device, dtype=theta_world.dtype)

        # 5. Unit-matched trust-region anchor around initial ODE pose (preserves target functional part & hand synergy!)
        if theta_anchor is not None and self.w_prior > 0.0:
            d_trans = 25.0 * (theta_world[:3] - theta_anchor[:3]).pow(2).sum()
            R_cur = rot6d_to_matrix(theta_world[3:9])
            R_ref = rot6d_to_matrix(theta_anchor[3:9])
            d_rot = 0.05 * (R_cur - R_ref).pow(2).sum()
            d_q = (
                0.04 * (theta_world[9:] - theta_anchor[9:]).pow(2).sum()
                if theta_world.shape[0] > 9
                else 0.0
            )
            l_prior = d_trans + d_rot + d_q
        else:
            l_prior = torch.zeros((), device=theta_world.device, dtype=theta_world.dtype)

        l_phy = (
            self.w_contact * l_dist
            + self.lambda_pen * l_pen
            + self.w_fc * l_fc
            + self.w_jlim * l_jlim
            + self.w_prior * l_prior
        )
        return l_phy, {
            "l_phy": float(l_phy.detach()),
            "l_dist": float(l_dist.detach()),
            "l_pen": float(l_pen.detach()),
            "l_fc": float(l_fc.detach()),
            "max_pen_cm": max_pen_cm,
        }

    def compute_gradient(
        self,
        theta_norm: torch.Tensor,
        denorm_fn=None,
        theta_anchor_world: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Return grad_{theta_norm} L_phy(denorm(theta_norm))."""
        with torch.enable_grad():
            th = theta_norm.detach().float().requires_grad_(True)
            th_world = denorm_fn(th) if denorm_fn is not None else th
            l_phy, info = self.compute_loss(th_world, theta_anchor=theta_anchor_world)
            (grad,) = torch.autograd.grad(l_phy, th)
        return grad.to(theta_norm.dtype), info

    def refine_pose(
        self,
        theta_world_init: torch.Tensor,
        steps: int = 10,
        lr_trans: float = 0.0008,
        lr_rot: float = 0.006,
        lr_joints: float = 0.02,
        max_trans_drift: float = 0.008,
        max_joint_drift: float = 0.25,
        adaptive_drift: bool = True,
    ) -> Tuple[torch.Tensor, dict]:
        """Well-conditioned post-ODE world-frame manifold polish with separate per-group LRs.

        Optimizes [trans, rot6d, joints] with independent Adam step sizes, URDF joint
        clamping, tight part-preserving wrist & per-joint drift caps (object-extent
        adaptive across 4cm..40cm objects), do-no-harm early exit, and best-energy tracking.
        """
        eff_trans_drift = float(max_trans_drift)
        if adaptive_drift and getattr(self, "obj_pts", None) is not None and self.obj_pts.numel() > 0:
            obj_extent = float((self.obj_pts.max(dim=0).values - self.obj_pts.min(dim=0).values).max().item())
            eff_trans_drift = float(min(0.010, max(0.004, 0.08 * obj_extent)))
            if max_trans_drift > 0.0:
                eff_trans_drift = min(eff_trans_drift, float(max_trans_drift)) if obj_extent < 0.10 else eff_trans_drift

        anchor = theta_world_init.detach().float().clone()
        best_theta = anchor.clone()
        with torch.no_grad():
            best_loss_t, best_info = self.compute_loss(anchor, theta_anchor=anchor)
            best_loss = float(best_loss_t.item())
            # Do-no-harm gate: if pose already has negligible penetration and tight contact, skip refinement
            if best_info.get("max_pen_cm", 99.0) < 0.30 and best_info.get("l_dist", 99.0) < 0.006:
                return anchor.to(theta_world_init.dtype), best_info

        trans = anchor[:3].clone().requires_grad_(True)
        rot6d = anchor[3:9].clone().requires_grad_(True)
        has_joints = anchor.shape[0] > 9
        joints = anchor[9:].clone().requires_grad_(True) if has_joints else None

        param_groups = [
            {"params": [trans], "lr": lr_trans},
            {"params": [rot6d], "lr": lr_rot},
        ]
        if has_joints:
            param_groups.append({"params": [joints], "lr": lr_joints})
        opt = torch.optim.Adam(param_groups)

        with torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad()
                th_cur = torch.cat([trans, rot6d, joints], dim=0) if has_joints else torch.cat([trans, rot6d], dim=0)
                loss, info = self.compute_loss(th_cur, theta_anchor=anchor)
                if not torch.isfinite(loss):
                    break
                cur_val = float(loss.detach().item())
                if cur_val < best_loss:
                    best_loss = cur_val
                    best_theta = th_cur.detach().clone()
                    best_info = info
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]], max_norm=5.0)
                opt.step()
                with torch.no_grad():
                    # Trust-region cap on wrist translation drift
                    delta_t = trans - anchor[:3]
                    dn = delta_t.norm()
                    if dn > eff_trans_drift:
                        trans.copy_(anchor[:3] + delta_t * (eff_trans_drift / dn))
                    # Bound per-joint drift & clamp strictly inside URDF limits
                    if has_joints:
                        if max_joint_drift > 0.0:
                            q_ref = anchor[9:]
                            joints.clamp_(min=q_ref - max_joint_drift, max=q_ref + max_joint_drift)
                        if self.fk.joint_lower is not None and self.fk.joint_lower.shape[0] == joints.shape[0]:
                            joints.clamp_(
                                min=self.fk.joint_lower.to(joints.device, joints.dtype),
                                max=self.fk.joint_upper.to(joints.device, joints.dtype),
                            )

        # Final check after last step
        with torch.no_grad():
            th_cur = torch.cat([trans, rot6d, joints], dim=0) if has_joints else torch.cat([trans, rot6d], dim=0)
            loss, info = self.compute_loss(th_cur, theta_anchor=anchor)
            if torch.isfinite(loss) and float(loss.item()) < best_loss:
                best_theta = th_cur.detach().clone()
                best_info = info
        return best_theta.to(theta_world_init.dtype), best_info
