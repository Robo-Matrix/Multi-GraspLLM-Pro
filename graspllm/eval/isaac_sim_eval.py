"""Headless NVIDIA Isaac Sim (PhysX 5) grasp physics evaluation for Multi-GraspLLM.

Adapted from DRO-Grasp (Wei et al., arXiv:2410.01702, ``validation/isaac_validator.py``
and ``utils/controller.py``) and extended to Isaac Sim 6.x (Python 3.12, headless)
covering all 5 Multi-GraspSet hands (allegro, shadow, barrett, jaco, panda).

Supports two evaluation protocols:
  1. ``paper_3dir`` (Multi-GraspLLM CoRL 2026 Sec. 5.1, default):
       For each of 3 random unit gravity directions u_k, close the hand
       (outer_q -> inner_q), turn on gravity g = 9.81 * u_k, smoothly lift
       the hand 10 cm along -u_k, and verify no-slip (relative object
       displacement <= 2 cm) across all 3 directions.
  2. ``dro_6dir`` (DRO-Grasp exact protocol):
       Zero gravity, close hand for 1.0 s (outer_q -> inner_q), then apply
       external acceleration 0.5 m/s^2 (F = 0.5 * m) sequentially along
       +x, +y, +z, -x, -y, -z for 1.0 s each; success iff ||end - start|| <= 2 cm.

Usage (inside .venv-isaac, completely headless - no X11 display needed):
    # 1. Validate Multi-GraspSet GT grasps (calibrate against Paper Table 1 Raw Dataset):
    python graspllm/eval/isaac_sim_eval.py \
        --from_dataset --hands allegro shadow barrett jaco panda \
        --max_per_hand 5 --protocol paper_3dir

    # 2. Evaluate predictions exported by eval_grasp.py --save_preds preds.json:
    python graspllm/eval/isaac_sim_eval.py \
        --preds outputs/eval_preds.json --protocol paper_3dir
"""

import argparse
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh as tm
from scipy.spatial.transform import Rotation


def _load_sim_assets():
    """Import sibling sim_assets.py without triggering graspllm/__init__.py."""
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("sim_assets", os.path.join(here, "sim_assets.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim_assets = _load_sim_assets()


def _parse_dataset_samples(
    data_root: str,
    hands: List[str],
    max_per_hand: int = 5,
    seed: int = 42,
) -> List[Dict]:
    """Load a balanced subset of GT grasps from Multi-GraspSet for calibration."""
    rng = np.random.default_rng(seed)
    samples = []
    for hand in hands:
        pkl_path = os.path.join(data_root, "mid-level-data", f"{hand}.pkl")
        if not os.path.exists(pkl_path):
            print(f"[warn] Missing {pkl_path}, skipping {hand}")
            continue
        with open(pkl_path, "rb") as f:
            meta = pickle.load(f)

        cands = []
        for obj_code, entries in meta.items():
            if not isinstance(entries, dict):
                continue
            mesh_path = os.path.join(data_root, "Mesh_nor", f"{obj_code}.obj")
            if not os.path.exists(mesh_path):
                continue
            if hand == "panda":
                for part_name, mats in entries.items():
                    if isinstance(mats, list) and len(mats) > 0:
                        cands.append((obj_code, part_name, mats[0]))
            else:
                for idx_k, rec in entries.items():
                    if isinstance(rec, dict) and "angle" in rec:
                        cands.append((obj_code, str(idx_k), rec["angle"]))
                        break  # 1 grasp per object for diversity

        if not cands:
            continue
        chosen_idx = rng.choice(len(cands), size=min(max_per_hand, len(cands)), replace=False)
        for ci in chosen_idx:
            obj_code, tag, raw_ang = cands[int(ci)]
            if hand == "panda":
                mat = np.asarray(raw_ang, dtype=np.float64)
                trans = mat[:3, 3]
                rot = mat[:3, :3]
                joints = np.zeros(0, dtype=np.float32)
            else:
                trans = np.asarray(raw_ang[0], dtype=np.float64)
                rot = np.asarray(raw_ang[1], dtype=np.float64)
                joints = np.asarray(raw_ang[2], dtype=np.float32)
            samples.append({
                "hand": hand,
                "obj_code": obj_code,
                "translation": trans.tolist(),
                "rotation": rot.tolist(),
                "joints": joints.tolist(),
            })
    return samples


def _mat_to_wxyz(rot_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to Isaac Sim quaternion [w, x, y, z]."""
    xyzw = Rotation.from_matrix(rot_mat).as_quat()  # scipy returns [x, y, z, w]
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


class HeadlessIsaacGraspValidator:
    """Headless Isaac Sim 6.x PhysX grasp stability evaluator."""

    def __init__(
        self,
        data_root: str,
        cache_dir: str,
        dt: float = 0.01,
        substeps: int = 2,
        robot_friction: float = 3.0,
        object_friction: float = 3.0,
        object_density: float = 500.0,
        stiffness: float = 1000.0,
        damping: float = 200.0,
        lift_stiffness: float = 20000.0,
        lift_damping: float = 2000.0,
        grasp_steps: int = 60,
        lift_steps: int = 100,
        hold_steps: int = 50,
        lift_distance: float = 0.10,
        slip_threshold: float = 0.02,
        dro_force_acc: float = 0.5,
        dro_steps_per_dir: int = 100,
    ):
        self.data_root = data_root
        self.hand_model_root = os.path.join(data_root, "hand_model")
        self.mesh_dir = os.path.join(data_root, "Mesh_nor")
        self.cache_dir = cache_dir
        self.urdf_cache_dir = os.path.join(cache_dir, "hand_urdfs")
        self.usd_cache_dir = os.path.join(cache_dir, "hand_usds")
        os.makedirs(self.urdf_cache_dir, exist_ok=True)
        os.makedirs(self.usd_cache_dir, exist_ok=True)

        self.dt = dt
        self.substeps = substeps
        self.robot_friction = robot_friction
        self.object_friction = object_friction
        self.object_density = object_density
        self.stiffness = stiffness
        self.damping = damping
        self.lift_stiffness = lift_stiffness
        self.lift_damping = lift_damping
        self.grasp_steps = grasp_steps
        self.lift_steps = lift_steps
        self.hold_steps = hold_steps
        self.lift_distance = lift_distance
        self.slip_threshold = slip_threshold
        self.dro_force_acc = dro_force_acc
        self.dro_steps_per_dir = dro_steps_per_dir

        # Deferred Isaac Sim imports (must happen AFTER SimulationApp is created)
        import omni.kit.commands
        import omni.usd
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

        self.omni_commands = omni.kit.commands
        self.omni_usd = omni.usd
        self.Gf = Gf
        self.Usd = Usd
        self.UsdGeom = UsdGeom
        self.UsdPhysics = UsdPhysics
        self.PhysxSchema = PhysxSchema
        self.UsdShade = UsdShade

        # Resolve Isaac Sim 5.x/6.x core API namespace
        try:
            from isaacsim.core.api import World
            from isaacsim.core.api.materials import PhysicsMaterial
            from isaacsim.core.prims import SingleArticulation as Articulation
            from isaacsim.core.prims import SingleRigidPrim as RigidPrim
            from isaacsim.core.utils.types import ArticulationAction
        except ImportError:
            from omni.isaac.core import World
            from omni.isaac.core.articulations import Articulation
            from omni.isaac.core.materials import PhysicsMaterial
            from omni.isaac.core.prims import RigidPrim
            from omni.isaac.core.utils.types import ArticulationAction

        self.World = World
        self.Articulation = Articulation
        self.PhysicsMaterial = PhysicsMaterial
        self.RigidPrim = RigidPrim
        self.ArticulationAction = ArticulationAction

        # Enable URDF importer extension
        self._enable_urdf_extension()
        self.hand_usd_cache: Dict[str, str] = {}
        self._mesh_cache: Dict[str, Tuple] = {}

    def _enable_urdf_extension(self):
        import omni.kit.app
        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        if not ext_mgr.is_extension_enabled("isaacsim.asset.importer.urdf"):
            ext_mgr.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

    def _get_hand_usd(self, hand_name: str) -> str:
        if hand_name in self.hand_usd_cache and os.path.exists(self.hand_usd_cache[hand_name]):
            return self.hand_usd_cache[hand_name]

        hand_usd_dir = os.path.abspath(os.path.join(self.usd_cache_dir, hand_name))
        os.makedirs(hand_usd_dir, exist_ok=True)
        for cand in (
            os.path.join(hand_usd_dir, f"{hand_name}_lift", f"{hand_name}_lift.usda"),
            os.path.join(hand_usd_dir, f"{hand_name}_lift", f"{hand_name}_lift.usd"),
            os.path.join(hand_usd_dir, f"{hand_name}_lift.usda"),
            os.path.join(hand_usd_dir, f"{hand_name}_lift.usd"),
        ):
            if os.path.exists(cand):
                self.hand_usd_cache[hand_name] = cand
                return cand

        urdf_path = sim_assets.prepare_sanitized_hand_urdf(
            hand_name, self.hand_model_root, self.urdf_cache_dir, add_lift_stage=True
        )
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        cfg = URDFImporterConfig(
            urdf_path=os.path.normpath(urdf_path),
            usd_path=os.path.normpath(hand_usd_dir),
            merge_fixed_joints=False,
            merge_mesh=False,
            collision_from_visuals=False,
            collision_type="Convex Hull",
            allow_self_collision=False,
            fix_base=True,
            joint_drive_type="force",
            joint_target_type="position",
            override_joint_stiffness=float(self.stiffness),
            override_joint_damping=float(self.damping),
        )
        importer = URDFImporter()
        importer.config = cfg
        usd_path = os.path.normpath(importer.import_urdf())
        if not os.path.exists(usd_path):
            raise RuntimeError(f"URDFImporter failed for {hand_name}: expected {usd_path}")
        self.hand_usd_cache[hand_name] = usd_path
        print(f"[Isaac] Converted {hand_name} URDF -> {usd_path}", flush=True)
        return usd_path

    def _set_stage_gravity(self, stage, gravity_vec: np.ndarray):
        g_norm = float(np.linalg.norm(gravity_vec))
        for prim in stage.Traverse():
            if prim.IsA(self.UsdPhysics.Scene):
                scene_api = self.UsdPhysics.Scene(prim)
                if g_norm < 1e-8:
                    scene_api.GetGravityDirectionAttr().Set(self.Gf.Vec3f(0.0, 0.0, -1.0))
                    scene_api.GetGravityMagnitudeAttr().Set(0.0)
                else:
                    d = gravity_vec / g_norm
                    scene_api.GetGravityDirectionAttr().Set(
                        self.Gf.Vec3f(float(d[0]), float(d[1]), float(d[2]))
                    )
                    scene_api.GetGravityMagnitudeAttr().Set(g_norm)
                break

    def _bind_physics_material(self, stage, prim_root_path: str, mat_path: str, friction: float):
        mat_prim = self.UsdShade.Material.Define(stage, mat_path)
        phys_mat = self.UsdPhysics.MaterialAPI.Apply(mat_prim.GetPrim())
        phys_mat.CreateStaticFrictionAttr().Set(float(friction))
        phys_mat.CreateDynamicFrictionAttr().Set(float(friction))
        phys_mat.CreateRestitutionAttr().Set(0.0)
        physx_mat = self.PhysxSchema.PhysxMaterialAPI.Apply(mat_prim.GetPrim())
        physx_mat.CreateFrictionCombineModeAttr().Set("average")

        root_prim = stage.GetPrimAtPath(prim_root_path)
        for prim in self.Usd.PrimRange(root_prim):
            if prim.HasAPI(self.UsdPhysics.CollisionAPI):
                binding = self.UsdShade.MaterialBindingAPI.Apply(prim)
                binding.Bind(mat_prim, self.UsdShade.Tokens.weakerThanDescendants, "physics")

    def _spawn_object_mesh(
        self,
        stage,
        prim_path: str,
        mesh_path: str,
        offset: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray]:
        """Load an .obj mesh as a dynamic convex-decomposed rigid body at the origin (or offset)."""
        cached = self._mesh_cache.get(mesh_path)
        if cached is None:
            mesh = tm.load(mesh_path, force="mesh", process=False)
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int32)
            pts_gf = [self.Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts]
            f_counts = [3] * len(faces)
            f_indices = faces.reshape(-1).tolist()
            mass = 0.25
            try:
                if mesh.is_watertight:
                    vol = abs(float(mesh.volume))
                    if np.isfinite(vol) and vol > 1e-7:
                        mass = float(np.clip(vol * self.object_density, 0.05, 2.0))
            except Exception:
                pass
            com = np.asarray(mesh.bounding_box.centroid, dtype=np.float64)
            cached = (pts_gf, f_counts, f_indices, mass, com)
            self._mesh_cache[mesh_path] = cached
        pts_gf, f_counts, f_indices, mass, com = cached

        usd_mesh = self.UsdGeom.Mesh.Define(stage, prim_path)
        usd_mesh.CreatePointsAttr(pts_gf)
        usd_mesh.CreateFaceVertexCountsAttr(f_counts)
        usd_mesh.CreateFaceVertexIndicesAttr(f_indices)
        usd_mesh.CreateSubdivisionSchemeAttr().Set("none")

        if offset is not None:
            xform = self.UsdGeom.Xformable(usd_mesh)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(
                self.Gf.Vec3d(float(offset[0]), float(offset[1]), float(offset[2]))
            )

        prim = usd_mesh.GetPrim()
        self.UsdPhysics.RigidBodyAPI.Apply(prim)
        self.UsdPhysics.CollisionAPI.Apply(prim)
        mesh_col = self.UsdPhysics.MeshCollisionAPI.Apply(prim)
        mesh_col.CreateApproximationAttr().Set("convexDecomposition")

        physx_col = self.PhysxSchema.PhysxCollisionAPI.Apply(prim)
        physx_col.CreateContactOffsetAttr().Set(0.005)
        physx_col.CreateRestOffsetAttr().Set(0.0)

        mass_api = self.UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr().Set(mass)

        self._bind_physics_material(stage, prim_path, "/World/ObjectMat", self.object_friction)
        return mass, com

    def _configure_hand_prim(self, stage, hand_prim_path: str):
        """Disable gravity on hand links, tune collision offsets & joint drives."""
        root = stage.GetPrimAtPath(hand_prim_path)
        for prim in self.Usd.PrimRange(root):
            if prim.HasAPI(self.UsdPhysics.RigidBodyAPI):
                physx_rb = self.PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                physx_rb.CreateDisableGravityAttr().Set(True)
            if prim.HasAPI(self.UsdPhysics.CollisionAPI):
                physx_col = self.PhysxSchema.PhysxCollisionAPI.Apply(prim)
                physx_col.CreateContactOffsetAttr().Set(0.005)
                physx_col.CreateRestOffsetAttr().Set(0.0)
            # Tune drive stiffness / damping
            jname = prim.GetName()
            if prim.IsA(self.UsdPhysics.PrismaticJoint):
                drv = self.UsdPhysics.DriveAPI.Apply(prim, "linear")
                if jname.startswith("virtual_lift_"):
                    drv.CreateStiffnessAttr().Set(float(self.lift_stiffness))
                    drv.CreateDampingAttr().Set(float(self.lift_damping))
                    drv.CreateMaxForceAttr().Set(500.0)
                else:
                    # Panda parallel-jaw prismatic fingers (N/m, Ns/m)
                    drv.CreateStiffnessAttr().Set(8000.0)
                    drv.CreateDampingAttr().Set(100.0)
                    drv.CreateMaxForceAttr().Set(120.0)
            elif prim.IsA(self.UsdPhysics.RevoluteJoint):
                drv = self.UsdPhysics.DriveAPI.Apply(prim, "angular")
                drv.CreateStiffnessAttr().Set(float(self.stiffness))
                drv.CreateDampingAttr().Set(float(self.damping))
                drv.CreateMaxForceAttr().Set(50.0)

        self._bind_physics_material(stage, hand_prim_path, "/World/HandMat", self.robot_friction)

    def _build_joint_vector(
        self,
        dof_names: List[str],
        hand_name: str,
        finger_q: np.ndarray,
        lift_xyz_local: np.ndarray,
    ) -> np.ndarray:
        """Map finger joints + 3D local lift offset into Isaac articulation DOF order."""
        q_out = np.zeros(len(dof_names), dtype=np.float32)
        finger_order = sim_assets.HAND_JOINT_ORDERS[hand_name]
        fmap = {}
        for i, jn in enumerate(finger_order):
            val = float(finger_q[i])
            fmap[jn] = val
            fmap[jn.replace(".", "_")] = val
        fmap["virtual_lift_x"] = float(lift_xyz_local[0])
        fmap["virtual_lift_y"] = float(lift_xyz_local[1])
        fmap["virtual_lift_z"] = float(lift_xyz_local[2])
        matched = 0
        for idx, name in enumerate(dof_names):
            if name in fmap:
                q_out[idx] = fmap[name]
                matched += 1
        if matched < len(finger_order) + 3:
            print(f"[warn] {hand_name}: matched {matched}/{len(finger_order)+3} DOFs; dof_names={dof_names}", flush=True)
        return q_out

    def _setup_scene(
        self,
        hand_name: str,
        obj_code: str,
        translation: np.ndarray,
        rotation: np.ndarray,
    ):
        """Reset stage and spawn one hand + one object cleanly."""
        self.omni_usd.get_context().new_stage()
        world = self.World(
            stage_units_in_meters=1.0,
            physics_dt=self.dt,
            rendering_dt=self.dt,
            backend="numpy",
        )
        stage = self.omni_usd.get_context().get_stage()

        # Configure TGS solver & substeps matching DRO-Grasp
        for prim in stage.Traverse():
            if prim.IsA(self.UsdPhysics.Scene):
                px_scene = self.PhysxSchema.PhysxSceneAPI.Apply(prim)
                px_scene.CreateSolverTypeAttr().Set("TGS")
                px_scene.CreateEnableCCDAttr().Set(True)
                px_scene.CreateEnableStabilizationAttr().Set(True)
                break

        # Load object mesh at origin
        mesh_path = os.path.join(self.mesh_dir, f"{obj_code}.obj")
        obj_mass, obj_com = self._spawn_object_mesh(stage, "/World/Object", mesh_path)

        # Load hand USD referenced at /World/Hand
        hand_usd = self._get_hand_usd(hand_name)
        hand_prim = stage.DefinePrim("/World/Hand", "Xform")
        hand_prim.GetReferences().AddReference(hand_usd)

        # Isaac Sim 6.2 URDF USD Converter stores PhysX schemas under Physics="physx" variant
        vsets = hand_prim.GetVariantSets()
        if vsets.HasVariantSet("Physics"):
            vset = vsets.GetVariantSet("Physics")
            if "physx" in vset.GetVariantNames():
                vset.SetVariantSelection("physx")

        # Set root wrist pose (translation, rotation) on /World/Hand
        xform = self.UsdGeom.Xformable(hand_prim)
        xform.ClearXformOpOrder()
        t_op = xform.AddTranslateOp()
        t_op.Set(self.Gf.Vec3d(float(translation[0]), float(translation[1]), float(translation[2])))
        wxyz = _mat_to_wxyz(rotation)
        q_op = xform.AddOrientOp(self.UsdGeom.XformOp.PrecisionDouble)
        q_op.Set(self.Gf.Quatd(float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[3])))

        self._configure_hand_prim(stage, "/World/Hand")

        # Locate actual ArticulationRootAPI prim (may be on /World/Hand or child virtual_lift_base)
        art_prim_path = "/World/Hand"
        for prim in self.Usd.PrimRange(hand_prim):
            if prim.HasAPI(self.UsdPhysics.ArticulationRootAPI):
                art_prim_path = str(prim.GetPath())
                break

        hand_art = self.Articulation(prim_path=art_prim_path, name="hand")
        obj_prim = self.RigidPrim(prim_path="/World/Object", name="object")
        world.scene.add(hand_art)
        world.scene.add(obj_prim)
        return world, stage, hand_art, obj_prim, obj_mass

    def evaluate_single(
        self,
        hand_name: str,
        obj_code: str,
        translation: np.ndarray,
        rotation: np.ndarray,
        joints: np.ndarray,
        protocol: str = "paper_3dir",
        seed: int = 0,
        early_exit: bool = True,
        reuse_stage: bool = False,
    ) -> Dict:
        """Validate a single grasp in headless Isaac Sim."""
        translation = np.asarray(translation, dtype=np.float64).reshape(3)
        rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        joints = np.asarray(joints, dtype=np.float32).reshape(-1)
        outer_q, inner_q = sim_assets.compute_outer_inner_q(hand_name, joints)

        if protocol == "paper_3dir":
            rng = np.random.default_rng(seed)
            dirs = []
            for _ in range(3):
                v = rng.normal(size=3)
                v = v / (np.linalg.norm(v) + 1e-8)
                dirs.append(v)

            dir_slips = []
            dir_passed = []
            world = stage = hand_art = obj_prim = None
            dof_names = q_init = q_close = q_zeros = None
            idx_lx = idx_ly = idx_lz = 0

            try:
                for dir_idx, u_g in enumerate(dirs):
                    if (not reuse_stage) or (dir_idx == 0):
                        if world is not None:
                            world.clear_instance()
                        world, stage, hand_art, obj_prim, _ = self._setup_scene(
                            hand_name, obj_code, translation, rotation
                        )
                        self._set_stage_gravity(stage, np.zeros(3))
                        world.reset()
                        dof_names = list(hand_art.dof_names)
                        q_init = self._build_joint_vector(dof_names, hand_name, outer_q, np.zeros(3))
                        q_close = self._build_joint_vector(dof_names, hand_name, inner_q, np.zeros(3))
                        q_zeros = np.zeros_like(q_init)
                        idx_lx = dof_names.index("virtual_lift_x")
                        idx_ly = dof_names.index("virtual_lift_y")
                        idx_lz = dof_names.index("virtual_lift_z")
                    else:
                        # Fast stage-reuse mode: stop & restart PhysX timeline without re-cooking USD
                        world.stop()
                        self._set_stage_gravity(stage, np.zeros(3))
                        world.play()
                        hand_art.initialize()
                        obj_prim.initialize()

                    hand_art.set_joint_positions(q_init)
                    hand_art.set_joint_velocities(q_zeros)
                    hand_art.apply_action(self.ArticulationAction(joint_positions=q_close))

                    # Phase 1: Close fingers onto object (zero gravity)
                    for _ in range(self.grasp_steps):
                        world.step(render=False)

                    obj_pos_0, _ = obj_prim.get_world_pose()
                    obj_pos_0 = np.asarray(obj_pos_0, dtype=np.float64)

                    # Phase 2: Turn on gravity along u_g, lift 10 cm along -u_g
                    self._set_stage_gravity(stage, 9.81 * u_g)
                    lift_world_total = -self.lift_distance * u_g
                    lift_local_total = rotation.T @ lift_world_total
                    q_step = q_close.copy()

                    for s in range(1, self.lift_steps + 1):
                        frac = s / float(self.lift_steps)
                        q_step[idx_lx] = frac * lift_local_total[0]
                        q_step[idx_ly] = frac * lift_local_total[1]
                        q_step[idx_lz] = frac * lift_local_total[2]
                        hand_art.apply_action(self.ArticulationAction(joint_positions=q_step))
                        world.step(render=False)

                    # Phase 3: Hold at lifted pose under gravity
                    for _ in range(self.hold_steps):
                        world.step(render=False)

                    obj_pos_1, _ = obj_prim.get_world_pose()
                    obj_pos_1 = np.asarray(obj_pos_1, dtype=np.float64)

                    # Actual hand displacement from virtual lift joints
                    cur_q = np.asarray(hand_art.get_joint_positions(), dtype=np.float64)
                    actual_lift_world = rotation @ np.array(
                        [cur_q[idx_lx], cur_q[idx_ly], cur_q[idx_lz]], dtype=np.float64
                    )

                    expected_obj_pos = obj_pos_0 + actual_lift_world
                    slip = float(np.linalg.norm(obj_pos_1 - expected_obj_pos))
                    passed = bool(
                        np.isfinite(slip)
                        and slip <= self.slip_threshold
                        and np.linalg.norm(actual_lift_world) >= 0.5 * self.lift_distance
                    )
                    dir_slips.append(slip)
                    dir_passed.append(passed)
                    if early_exit and not passed:
                        break
            finally:
                if world is not None:
                    world.clear_instance()

            return {
                "success": bool(len(dir_passed) == len(dirs) and all(dir_passed)),
                "dir_passed": dir_passed,
                "max_slip_cm": float(max(dir_slips) * 100.0),
                "mean_slip_cm": float(np.mean(dir_slips) * 100.0),
            }

        elif protocol == "dro_6dir":
            world, stage, hand_art, obj_prim, obj_mass = self._setup_scene(
                hand_name, obj_code, translation, rotation
            )
            self._set_stage_gravity(stage, np.zeros(3))
            world.reset()

            dof_names = list(hand_art.dof_names)
            q_init = self._build_joint_vector(dof_names, hand_name, outer_q, np.zeros(3))
            q_close = self._build_joint_vector(dof_names, hand_name, inner_q, np.zeros(3))

            hand_art.set_joint_positions(q_init)
            hand_art.set_joint_velocities(np.zeros_like(q_init))
            hand_art.apply_action(self.ArticulationAction(joint_positions=q_close))

            # Phase 1: 1.0s grasp closure
            for _ in range(max(self.grasp_steps, 100)):
                world.step(render=False)

            start_pos, _ = obj_prim.get_world_pose()
            start_pos = np.asarray(start_pos, dtype=np.float64)

            # Phase 2: 6 orthogonal directions via gravity = +/- dro_force_acc
            # (Applying uniform body acceleration a = F/m = 0.5 m/s^2 on the
            # dynamic object while hand has disable_gravity=True is exact!)
            axes = [
                np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1]),
                np.array([-1, 0, 0]), np.array([0, -1, 0]), np.array([0, 0, -1]),
            ]
            for ax in axes:
                self._set_stage_gravity(stage, self.dro_force_acc * ax)
                for _ in range(self.dro_steps_per_dir):
                    world.step(render=False)

            end_pos, _ = obj_prim.get_world_pose()
            end_pos = np.asarray(end_pos, dtype=np.float64)
            disp = float(np.linalg.norm(end_pos - start_pos))
            world.clear_instance()

            return {
                "success": bool(np.isfinite(disp) and disp <= self.slip_threshold),
                "disp_cm": float(disp * 100.0),
            }

        else:
            raise ValueError(f"Unknown protocol: {protocol}")

    def _setup_batch_scene(
        self,
        hand_name: str,
        items: List[Dict],
        spacing: float = 2.0,
    ):
        """Spawn N independent (hand, object) grasp envs side-by-side in ONE Stage."""
        self.omni_usd.get_context().new_stage()
        world = self.World(
            stage_units_in_meters=1.0,
            physics_dt=self.dt,
            rendering_dt=self.dt,
            backend="numpy",
        )
        stage = self.omni_usd.get_context().get_stage()

        for prim in stage.Traverse():
            if prim.IsA(self.UsdPhysics.Scene):
                px_scene = self.PhysxSchema.PhysxSceneAPI.Apply(prim)
                px_scene.CreateSolverTypeAttr().Set("TGS")
                px_scene.CreateEnableCCDAttr().Set(True)
                px_scene.CreateEnableStabilizationAttr().Set(True)
                break

        hand_usd = self._get_hand_usd(hand_name)
        hand_arts = []
        obj_prims = []

        for k, it in enumerate(items):
            env_root = f"/World/Env_{k}"
            stage.DefinePrim(env_root, "Xform")
            offset = np.array([k * spacing, 0.0, 0.0], dtype=np.float64)

            obj_path = f"{env_root}/Object"
            mesh_path = os.path.join(self.mesh_dir, f"{it['obj_code']}.obj")
            self._spawn_object_mesh(stage, obj_path, mesh_path, offset=offset)

            hand_path = f"{env_root}/Hand"
            hand_prim = stage.DefinePrim(hand_path, "Xform")
            hand_prim.GetReferences().AddReference(hand_usd)

            vsets = hand_prim.GetVariantSets()
            if vsets.HasVariantSet("Physics"):
                vset = vsets.GetVariantSet("Physics")
                if "physx" in vset.GetVariantNames():
                    vset.SetVariantSelection("physx")

            t_world = offset + it["translation"]
            xform = self.UsdGeom.Xformable(hand_prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(
                self.Gf.Vec3d(float(t_world[0]), float(t_world[1]), float(t_world[2]))
            )
            wxyz = _mat_to_wxyz(it["rotation"])
            xform.AddOrientOp(self.UsdGeom.XformOp.PrecisionDouble).Set(
                self.Gf.Quatd(float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[3]))
            )

            self._configure_hand_prim(stage, hand_path)

            art_prim_path = hand_path
            for prim in self.Usd.PrimRange(hand_prim):
                if prim.HasAPI(self.UsdPhysics.ArticulationRootAPI):
                    art_prim_path = str(prim.GetPath())
                    break

            h_art = self.Articulation(prim_path=art_prim_path, name=f"hand_{k}")
            o_prim = self.RigidPrim(prim_path=obj_path, name=f"obj_{k}")
            world.scene.add(h_art)
            world.scene.add(o_prim)
            hand_arts.append(h_art)
            obj_prims.append(o_prim)

        return world, stage, hand_arts, obj_prims

    def evaluate_batch(
        self,
        hand_name: str,
        items: List[Dict],
        protocol: str = "paper_3dir",
        seed: int = 42,
        early_exit: bool = True,
        spacing: float = 2.0,
    ) -> List[Dict]:
        """Vectorized multi-environment evaluation of N grasps of the same hand in ONE PhysX stage.

        Spawns up to N independent (hand, object) pairs spaced ``spacing`` meters apart and steps
        all environments simultaneously, cutting wall-clock time by ~10-15x with fresh Stage per
        gravity direction (zero contact-cache drift).
        """
        n = len(items)
        if n == 0:
            return []

        prepped = []
        for it in items:
            t = np.asarray(it["translation"], dtype=np.float64).reshape(3)
            R = np.asarray(it["rotation"], dtype=np.float64).reshape(3, 3)
            q = np.asarray(it["joints"], dtype=np.float32).reshape(-1)
            oq, iq = sim_assets.compute_outer_inner_q(hand_name, q)
            prepped.append({
                "obj_code": it["obj_code"],
                "translation": t,
                "rotation": R,
                "outer_q": oq,
                "inner_q": iq,
            })

        if protocol == "paper_3dir":
            rng = np.random.default_rng(seed)
            dirs = []
            for _ in range(3):
                v = rng.normal(size=3)
                v = v / (np.linalg.norm(v) + 1e-8)
                dirs.append(v)

            dir_passed_all = [[] for _ in range(n)]
            dir_slips_all = [[] for _ in range(n)]
            active = list(range(n))

            for u_g in dirs:
                if not active:
                    break
                batch_items = [prepped[i] for i in active]
                world, stage, hand_arts, obj_prims = self._setup_batch_scene(
                    hand_name, batch_items, spacing=spacing
                )
                try:
                    self._set_stage_gravity(stage, np.zeros(3))
                    world.reset()

                    dof_names = list(hand_arts[0].dof_names)
                    idx_lx = dof_names.index("virtual_lift_x")
                    idx_ly = dof_names.index("virtual_lift_y")
                    idx_lz = dof_names.index("virtual_lift_z")

                    q_inits = []
                    q_closes = []
                    q_zeros = np.zeros(len(dof_names), dtype=np.float32)
                    lift_locals = []
                    lift_world_total = -self.lift_distance * u_g

                    for k, it in enumerate(batch_items):
                        qi = self._build_joint_vector(dof_names, hand_name, it["outer_q"], np.zeros(3))
                        qc = self._build_joint_vector(dof_names, hand_name, it["inner_q"], np.zeros(3))
                        q_inits.append(qi)
                        q_closes.append(qc)
                        lift_locals.append(it["rotation"].T @ lift_world_total)
                        hand_arts[k].set_joint_positions(qi)
                        hand_arts[k].set_joint_velocities(q_zeros)
                        hand_arts[k].apply_action(self.ArticulationAction(joint_positions=qc))

                    # Phase 1: Close fingers onto objects simultaneously (zero gravity)
                    for _ in range(self.grasp_steps):
                        world.step(render=False)

                    obj_pos_0s = [
                        np.asarray(op.get_world_pose()[0], dtype=np.float64) for op in obj_prims
                    ]

                    # Phase 2: Gravity + smooth lift across all active envs simultaneously
                    self._set_stage_gravity(stage, 9.81 * u_g)
                    q_steps = [qc.copy() for qc in q_closes]
                    for s in range(1, self.lift_steps + 1):
                        frac = s / float(self.lift_steps)
                        for k in range(len(batch_items)):
                            ll = lift_locals[k]
                            qs = q_steps[k]
                            qs[idx_lx] = frac * ll[0]
                            qs[idx_ly] = frac * ll[1]
                            qs[idx_lz] = frac * ll[2]
                            hand_arts[k].apply_action(self.ArticulationAction(joint_positions=qs))
                        world.step(render=False)

                    # Phase 3: Hold under gravity
                    for _ in range(self.hold_steps):
                        world.step(render=False)

                    next_active = []
                    for k, orig_idx in enumerate(active):
                        obj_pos_1 = np.asarray(obj_prims[k].get_world_pose()[0], dtype=np.float64)
                        cur_q = np.asarray(hand_arts[k].get_joint_positions(), dtype=np.float64)
                        actual_lift_world = batch_items[k]["rotation"] @ np.array(
                            [cur_q[idx_lx], cur_q[idx_ly], cur_q[idx_lz]], dtype=np.float64
                        )
                        expected_obj_pos = obj_pos_0s[k] + actual_lift_world
                        slip = float(np.linalg.norm(obj_pos_1 - expected_obj_pos))
                        passed = bool(
                            np.isfinite(slip)
                            and slip <= self.slip_threshold
                            and np.linalg.norm(actual_lift_world) >= 0.5 * self.lift_distance
                        )
                        dir_slips_all[orig_idx].append(slip)
                        dir_passed_all[orig_idx].append(passed)
                        if (not early_exit) or passed:
                            next_active.append(orig_idx)
                    active = next_active
                finally:
                    world.clear_instance()

            out = []
            for i in range(n):
                dp = dir_passed_all[i]
                ds = dir_slips_all[i]
                out.append({
                    "success": bool(len(dp) == len(dirs) and all(dp)),
                    "dir_passed": dp,
                    "max_slip_cm": float(max(ds) * 100.0) if ds else 999.0,
                    "mean_slip_cm": float(np.mean(ds) * 100.0) if ds else 999.0,
                })
            return out

        elif protocol == "dro_6dir":
            world, stage, hand_arts, obj_prims = self._setup_batch_scene(
                hand_name, prepped, spacing=spacing
            )
            try:
                self._set_stage_gravity(stage, np.zeros(3))
                world.reset()
                dof_names = list(hand_arts[0].dof_names)
                q_zeros = np.zeros(len(dof_names), dtype=np.float32)
                for k, it in enumerate(prepped):
                    qi = self._build_joint_vector(dof_names, hand_name, it["outer_q"], np.zeros(3))
                    qc = self._build_joint_vector(dof_names, hand_name, it["inner_q"], np.zeros(3))
                    hand_arts[k].set_joint_positions(qi)
                    hand_arts[k].set_joint_velocities(q_zeros)
                    hand_arts[k].apply_action(self.ArticulationAction(joint_positions=qc))

                for _ in range(max(self.grasp_steps, 100)):
                    world.step(render=False)

                start_pos = [np.asarray(op.get_world_pose()[0], dtype=np.float64) for op in obj_prims]
                axes = [
                    np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1]),
                    np.array([-1, 0, 0]), np.array([0, -1, 0]), np.array([0, 0, -1]),
                ]
                for ax in axes:
                    self._set_stage_gravity(stage, self.dro_force_acc * ax)
                    for _ in range(self.dro_steps_per_dir):
                        world.step(render=False)

                out = []
                for k in range(n):
                    end_pos = np.asarray(obj_prims[k].get_world_pose()[0], dtype=np.float64)
                    disp = float(np.linalg.norm(end_pos - start_pos[k]))
                    out.append({
                        "success": bool(np.isfinite(disp) and disp <= self.slip_threshold),
                        "disp_cm": float(disp * 100.0),
                    })
                return out
            finally:
                world.clear_instance()

        else:
            raise ValueError(f"Unknown protocol: {protocol}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.environ.get("GRASPLLM_DATA_ROOT", "./data/Multi-GraspSet-16M-pro/mini"))
    ap.add_argument("--cache_dir", default=os.environ.get("GRASPLLM_SIM_CACHE", "./.sim_cache"))
    ap.add_argument("--preds", default=None, help="JSON exported by eval_grasp.py --save_preds")
    ap.add_argument("--from_dataset", action="store_true", help="Sample GT grasps from Multi-GraspSet")
    ap.add_argument("--hands", nargs="+", default=["allegro", "shadow", "barrett", "jaco", "panda"])
    ap.add_argument("--max_per_hand", type=int, default=5)
    ap.add_argument("--protocol", default="paper_3dir", choices=["paper_3dir", "dro_6dir"])
    ap.add_argument("--slip_threshold", type=float, default=0.02, help="Max slip/displacement in meters")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", type=int, nargs="+", default=None,
                    help="GPU IDs to distribute parallel workers across (e.g. --gpus 0 1)")
    ap.add_argument("--num_workers", type=int, default=1,
                    help="Number of parallel Isaac Sim headless worker processes (e.g. 4-16 per node)")
    ap.add_argument("--carb_threads", type=int, default=0,
                    help="Override Carb/TBB thread count per worker (0=auto: 8 if num_workers>1 else 16)")
    ap.add_argument("--no_early_exit", action="store_true",
                    help="Disable exact early-exit on first failed direction in paper_3dir")
    ap.add_argument("--reuse_stage", action="store_true",
                    help="Reuse USD stage across gravity dirs via world.stop()+play() (~25%% faster, ~97%% match)")
    ap.add_argument("--batch_envs", type=int, default=0,
                    help="Multi-env batch size per Stage on one GPU (e.g. 20 -> ~10-15x faster, 100 grasps in ~1 min)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_json", default=None)
    ap.add_argument("--_worker_rank", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--_worker_world", type=int, default=1, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.preds:
        with open(args.preds, "r", encoding="utf-8") as f:
            samples = json.load(f)
        if args.hands:
            allowed = set(args.hands)
            samples = [s for s in samples if s["hand"] in allowed]
    elif args.from_dataset:
        samples = _parse_dataset_samples(
            args.data_root, args.hands, max_per_hand=args.max_per_hand, seed=args.seed
        )
    else:
        raise SystemExit("Provide either --preds <file.json> or --from_dataset")

    # ---- Multi-process parallel launcher (parent never spawns SimulationApp) ----
    if args.num_workers > 1 and args._worker_rank < 0:
        n_workers = min(args.num_workers, max(1, len(samples)))
        gpus = args.gpus if args.gpus else [args.gpu]
        carb_threads = args.carb_threads if args.carb_threads > 0 else max(4, min(16, 36 // n_workers))
        print(
            f"[IsaacEval] Launching {n_workers} parallel workers across GPUs {gpus} "
            f"for {len(samples)} grasps (protocol={args.protocol}, early_exit={not args.no_early_exit}, "
            f"threads/worker={carb_threads})",
            flush=True,
        )
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="isaac_eval_shards_") as tmpdir:
            # Materialize full sample list once so workers share identical deterministic inputs
            all_samples_path = os.path.join(tmpdir, "all_samples.json")
            with open(all_samples_path, "w", encoding="utf-8") as f:
                json.dump(samples, f)

            procs = []
            shard_outs = []
            for rank in range(n_workers):
                gpu_id = gpus[rank % len(gpus)]
                out_p = os.path.join(tmpdir, f"shard_{rank}.json")
                shard_outs.append(out_p)
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--data_root", args.data_root,
                    "--cache_dir", args.cache_dir,
                    "--preds", all_samples_path,
                    "--hands", *args.hands,
                    "--protocol", args.protocol,
                    "--slip_threshold", str(args.slip_threshold),
                    "--gpu", str(gpu_id),
                    "--num_workers", "1",
                    "--carb_threads", str(carb_threads),
                    "--seed", str(args.seed),
                    "--output_json", out_p,
                    "--_worker_rank", str(rank),
                    "--_worker_world", str(n_workers),
                ]
                if args.no_early_exit:
                    cmd.append("--no_early_exit")
                if args.reuse_stage:
                    cmd.append("--reuse_stage")
                if args.batch_envs > 0:
                    cmd.extend(["--batch_envs", str(args.batch_envs)])
                log_p = os.path.join(tmpdir, f"worker_{rank}.log")
                log_f = open(log_p, "w", encoding="utf-8")
                procs.append((rank, gpu_id, subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT), log_f, log_p))

            failed = []
            for rank, gpu_id, proc, log_f, log_p in procs:
                rc = proc.wait()
                log_f.close()
                if rc != 0:
                    failed.append((rank, gpu_id, rc, log_p))
                    print(f"[IsaacEval][ERR] Worker {rank} (GPU {gpu_id}) exited with code {rc}:", flush=True)
                    with open(log_p, "r", encoding="utf-8", errors="replace") as lf:
                        tail = lf.readlines()[-30:]
                    print("".join(tail), flush=True)
            if failed:
                sys.exit(1)

            # Merge shards in exact original sample order
            indexed_results = {}
            for out_p in shard_outs:
                with open(out_p, "r", encoding="utf-8") as f:
                    shard_data = json.load(f)
                for item in shard_data["results"]:
                    idx = item.pop("_orig_idx")
                    indexed_results[idx] = item

            results = [indexed_results[i] for i in range(len(samples))]
            per_hand = defaultdict(list)
            for i, rec in enumerate(results):
                res = rec["isaac_sim"]
                per_hand[rec["hand"]].append(res["success"])
                slip_val = res.get("max_slip_cm", res.get("disp_cm", 0.0))
                print(
                    f"  [{i+1:3d}/{len(samples)}] {rec['hand']:8s} | {rec['obj_code']:28s} | "
                    f"SR={'PASS' if res['success'] else 'FAIL'} | slip={slip_val:.2f} cm",
                    flush=True,
                )

            elapsed = time.time() - t0
            print(f"\n================ Headless Isaac Sim Evaluation ({args.protocol}, {elapsed:.1f}s, {n_workers} workers) ================", flush=True)
            hand_srs = []
            summary = {"protocol": args.protocol, "elapsed_s": elapsed, "num_workers": n_workers, "per_hand": {}}
            for h in args.hands:
                if h not in per_hand or not per_hand[h]:
                    continue
                sr = float(np.mean(per_hand[h]))
                hand_srs.append(sr)
                summary["per_hand"][h] = {"n": len(per_hand[h]), "sr": sr}
                print(f"  {h:8s} (n={len(per_hand[h]):3d}) | SR = {sr*100:5.1f}%", flush=True)
            if hand_srs:
                avg_sr = float(np.mean(hand_srs))
                summary["avg_sr"] = avg_sr
                print(f"  {'AVG':8s}          | SR = {avg_sr*100:5.1f}%", flush=True)

            if args.output_json:
                os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
                with open(args.output_json, "w", encoding="utf-8") as f:
                    json.dump({"summary": summary, "results": results}, f, indent=2)
                print(f"[IsaacEval] Wrote detailed results to {args.output_json}", flush=True)
        return

    # Single-process or child-worker shard slice (round-robin balances hands & objects evenly)
    if args._worker_rank >= 0:
        indexed_samples = [
            (i, samples[i]) for i in range(args._worker_rank, len(samples), args._worker_world)
        ]
    else:
        indexed_samples = list(enumerate(samples))

    print(
        f"[IsaacEval] Loaded {len(indexed_samples)}/{len(samples)} grasps "
        f"(protocol={args.protocol}, gpu={args.gpu}, rank={args._worker_rank}, "
        f"early_exit={not args.no_early_exit})",
        flush=True,
    )

    # Launch headless Isaac Sim (must happen before omni.* / isaacsim.core.* imports)
    # Disable RealTimePathTracing (64-SPP), multi_gpu, sync_loads, and viewport updates
    # so headless physics workers run with zero RTX rendering/shader stalls and 100% exact physics.
    from isaacsim import SimulationApp
    app_cfg = {
        "headless": True,
        "hide_ui": True,
        "active_gpu": args.gpu,
        "physics_gpu": args.gpu,
        "multi_gpu": False,
        "sync_loads": False,
        "width": 64,
        "height": 64,
        "renderer": "MinimalRendering",
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
        "limit_cpu_threads": args.carb_threads if args.carb_threads > 0 else 16,
    }
    simulation_app = SimulationApp(app_cfg)

    exit_code = 0
    try:
        validator = HeadlessIsaacGraspValidator(
            data_root=args.data_root,
            cache_dir=args.cache_dir,
            slip_threshold=args.slip_threshold,
        )

        per_hand = defaultdict(list)
        results = []
        t0 = time.time()

        def _extract_pose(rec):
            if "translation" in rec and "rotation" in rec:
                return rec["translation"], rec["rotation"], rec.get("joints", [])
            theta = np.asarray(rec["theta"], dtype=np.float64)
            return theta[:3], sim_assets.rot6d_to_matrix_np(theta[3:9]), theta[9:]

        if args.batch_envs and args.batch_envs > 1:
            # Group by hand_name and evaluate in vectorized multi-env batches
            by_hand = defaultdict(list)
            for local_i, (orig_i, rec) in enumerate(indexed_samples):
                by_hand[rec["hand"]].append((local_i, orig_i, rec))

            res_by_local = {}
            done_cnt = 0
            for hand, group in by_hand.items():
                for start in range(0, len(group), args.batch_envs):
                    chunk = group[start : start + args.batch_envs]
                    batch_in = []
                    for _, _, rec in chunk:
                        tr, rt, jt = _extract_pose(rec)
                        batch_in.append({
                            "obj_code": rec["obj_code"],
                            "translation": tr,
                            "rotation": rt,
                            "joints": jt,
                        })
                    batch_out = validator.evaluate_batch(
                        hand_name=hand,
                        items=batch_in,
                        protocol=args.protocol,
                        seed=args.seed + chunk[0][1],
                        early_exit=not args.no_early_exit,
                    )
                    for (local_i, orig_i, rec), res in zip(chunk, batch_out):
                        done_cnt += 1
                        per_hand[hand].append(res["success"])
                        out_rec = dict(rec)
                        out_rec["isaac_sim"] = res
                        if args._worker_rank >= 0:
                            out_rec["_orig_idx"] = orig_i
                        res_by_local[local_i] = out_rec
                        slip_val = res.get("max_slip_cm", res.get("disp_cm", 0.0))
                        print(
                            f"  [{done_cnt:3d}/{len(indexed_samples)}] {hand:8s} | {rec['obj_code']:28s} | "
                            f"SR={'PASS' if res['success'] else 'FAIL'} | slip={slip_val:.2f} cm",
                            flush=True,
                        )
            results = [res_by_local[i] for i in range(len(indexed_samples))]
        else:
            for local_i, (orig_i, rec) in enumerate(indexed_samples):
                hand = rec["hand"]
                obj_code = rec["obj_code"]
                trans, rot, joints = _extract_pose(rec)

                res = validator.evaluate_single(
                    hand_name=hand,
                    obj_code=obj_code,
                    translation=trans,
                    rotation=rot,
                    joints=joints,
                    protocol=args.protocol,
                    seed=args.seed + orig_i,
                    early_exit=not args.no_early_exit,
                    reuse_stage=args.reuse_stage,
                )
                per_hand[hand].append(res["success"])
                out_rec = dict(rec)
                out_rec["isaac_sim"] = res
                if args._worker_rank >= 0:
                    out_rec["_orig_idx"] = orig_i
                results.append(out_rec)
                slip_val = res.get("max_slip_cm", res.get("disp_cm", 0.0))
                print(
                    f"  [{local_i+1:3d}/{len(indexed_samples)}] {hand:8s} | {obj_code:28s} | "
                    f"SR={'PASS' if res['success'] else 'FAIL'} | slip={slip_val:.2f} cm",
                    flush=True,
                )

        elapsed = time.time() - t0
        print(f"\n================ Headless Isaac Sim Evaluation ({args.protocol}, {elapsed:.1f}s) ================", flush=True)
        hand_srs = []
        summary = {"protocol": args.protocol, "elapsed_s": elapsed, "per_hand": {}}
        for h in args.hands:
            if h not in per_hand or not per_hand[h]:
                continue
            sr = float(np.mean(per_hand[h]))
            hand_srs.append(sr)
            summary["per_hand"][h] = {"n": len(per_hand[h]), "sr": sr}
            print(f"  {h:8s} (n={len(per_hand[h]):3d}) | SR = {sr*100:5.1f}%", flush=True)
        if hand_srs:
            avg_sr = float(np.mean(hand_srs))
            summary["avg_sr"] = avg_sr
            print(f"  {'AVG':8s}          | SR = {avg_sr*100:5.1f}%", flush=True)

        if args.output_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump({"summary": summary, "results": results}, f, indent=2)
            print(f"[IsaacEval] Wrote detailed results to {args.output_json}", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        exit_code = 1
    finally:
        simulation_app.close()
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
