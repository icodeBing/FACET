import math
import torch
import einops

from active_adaptation.envs.mdp.rewards.base import Reward
from active_adaptation.utils.math import (
    wrap_to_pi,
    euler_from_quat,
    quat_rotate_inverse,
    yaw_quat,
    quat_from_yaw,
)
from .impedance_manip import ImpedanceCommandManager


class facet_external_force_norm(Reward[ImpedanceCommandManager]):
    """Diagnostic only: magnitude of the force currently applied at pelvis."""
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self) -> torch.Tensor:
        force = self.command_manager.current_external_force
        return force.norm(dim=-1, keepdim=True)


class facet_external_force_active(Reward[ImpedanceCommandManager]):
    """Diagnostic only: 1 while the sampled pelvis impulse is active."""
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self) -> torch.Tensor:
        force = self.command_manager.current_external_force
        return (force.norm(dim=-1, keepdim=True) > 1e-5).float()


class facet_external_force_component(Reward[ImpedanceCommandManager]):
    """Diagnostic only: signed world-frame pelvis force component."""
    def __init__(self, env, axis: int, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        self.axis = axis

    def _compute(self) -> torch.Tensor:
        force = self.command_manager.current_external_force
        return force[:, self.axis:self.axis + 1]


class facet_pelvis_ref_pos_error(Reward[ImpedanceCommandManager]):
    """Diagnostic only: xy distance between the real CoM and FACET reference."""
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        target = self.command_manager.surr_pos_target[:, 0, :2]
        current = self.asset.data.root_com_pos_w[:, :2]
        return (target - current).norm(dim=-1, keepdim=True)


class facet_pelvis_ref_vel_error(Reward[ImpedanceCommandManager]):
    """Diagnostic only: xy CoM velocity tracking error to the FACET reference."""
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        target = self.command_manager.surr_lin_vel_target[:, 0, :2]
        current = self.asset.data.root_com_lin_vel_w[:, :2]
        return (target - current).norm(dim=-1, keepdim=True)


class facet_track_lin_vel(Reward[ImpedanceCommandManager]):
    """Nominal walking anchor: track the commanded CoM velocity without force.

    FACET's primary objective remains reference-model tracking.  This small
    auxiliary term is active only when no external impulse is present, so it
    prevents a stationary solution during nominal gait learning without
    making the policy reject the compliant response during a disturbance.
    """

    def __init__(self, env, weight: float, sigma: float = 0.25):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.sigma = float(sigma)

    def _compute(self) -> torch.Tensor:
        command = self.command_manager.cmd_linvel_w[:, :2]
        current = self.asset.data.root_com_lin_vel_w[:, :2]
        error_l2 = (current - command).square().sum(dim=-1, keepdim=True)
        reward = torch.exp(-error_l2 / self.sigma)
        # In admittance mode the generated velocity is the locomotion target;
        # only the separate impulse disturbance suppresses this anchor.
        force_active = self.command_manager.disturbance_force_active
        active = ~self.command_manager.is_standing_env & ~force_active
        return reward, active


class root_yaw_rate_l2(Reward[ImpedanceCommandManager]):
    """Penalize yaw-rate error for straight walking without disturbances."""

    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        current = self.asset.data.root_com_ang_vel_b[:, 2:3]
        target = self.command_manager.cmd_yawvel_b
        error = (current - target).square()
        force_active = self.command_manager.disturbance_force_active
        active = (~self.command_manager.is_standing_env) & (~force_active)
        return -error, active


class root_lateral_velocity_l2(Reward[ImpedanceCommandManager]):
    """Keep lateral CoM velocity at its command, with opt-in force following."""

    def __init__(
        self, env, weight: float, reference_frame: str = "body",
        allow_force_drive: bool = False, velocity_sigma: float = 1.0,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        if reference_frame not in ("body", "task"):
            raise ValueError("reference_frame must be body or task")
        if velocity_sigma <= 0.0:
            raise ValueError("velocity_sigma must be positive")
        self.reference_frame = reference_frame
        self.allow_force_drive = bool(allow_force_drive)
        self.velocity_sigma = float(velocity_sigma)

    def _compute(self) -> torch.Tensor:
        if self.reference_frame == "task":
            current = _actual_com_linvel_h(self.command_manager, self.asset)[:, 1:2]
            target = self.command_manager.cmd_linvel_h[:, 1:2]
        else:
            current = self.asset.data.root_com_lin_vel_b[:, 1:2]
            target = self.command_manager.cmd_linvel_b[:, 1:2]
        error = ((current - target) / self.velocity_sigma).square()
        force_active = (
            self.command_manager.impulse_force_active if self.allow_force_drive
            else self.command_manager.disturbance_force_active
        )
        active = (~self.command_manager.is_standing_env) & (~force_active)
        return -error, active


class facet_force_velocity_tracking(Reward[ImpedanceCommandManager]):
    """Track signed FACET preview velocity for either drive direction.

    The target is generated by the force dynamics, not sampled independently.
    Unlike the legacy nominal anchor, a drive force does not disable this term.
    """

    def __init__(self, env, weight: float, velocity_sigma: float = 0.12):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.velocity_sigma = float(velocity_sigma)
        if self.velocity_sigma <= 0.0:
            raise ValueError("velocity_sigma must be positive")

    def _compute(self):
        current = _actual_com_linvel_h(self.command_manager, self.asset)[:, :2]
        target = self.command_manager.cmd_linvel_h[:, :2]
        error = ((current - target) / self.velocity_sigma).square().sum(-1, keepdim=True)
        reward = torch.exp(-error) - 0.25 * torch.log1p(error)
        active = (~self.command_manager.is_standing_env) & (
            ~self.command_manager.impulse_force_active
        )
        self.env.extra["force_tracking/active_fraction"] = active.float().mean()
        self.env.extra["force_tracking/velocity_error_mps"] = (
            ((current - target).norm(dim=-1, keepdim=True) * active).sum()
            / active.sum().clamp_min(1)
        )
        return reward, active


class facet_foot_lateral_corridor(Reward[ImpedanceCommandManager]):
    """Soft per-foot lateral bounds, also during dynamic zero-speed balance.

    Mirroring right-foot y gives both feet the same outward-coordinate range.
    A small negative inner bound permits weight transfer across the root; no
    exact width, phase, contact state or left/right trajectory is prescribed.
    """

    def __init__(
        self, env, weight: float, body_names,
        inner_bound: float = -0.02, outer_bound: float = 0.20,
        position_sigma: float = 0.08,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.foot_ids = self.asset.find_bodies(body_names, preserve_order=True)[0]
        if len(self.foot_ids) != 2:
            raise ValueError("lateral corridor requires ordered left/right feet")
        self.inner_bound = float(inner_bound)
        self.outer_bound = float(outer_bound)
        self.position_sigma = float(position_sigma)
        if not self.inner_bound < self.outer_bound or self.position_sigma <= 0.0:
            raise ValueError("invalid lateral corridor bounds or sigma")

    def _compute(self):
        feet = quat_rotate_inverse(
            yaw_quat(self.asset.data.root_link_quat_w).unsqueeze(1),
            self.asset.data.body_link_pos_w[:, self.foot_ids]
            - self.asset.data.root_link_pos_w.unsqueeze(1),
        )
        outward = torch.stack((feet[:, 0, 1], -feet[:, 1, 1]), dim=-1)
        error = (self.inner_bound - outward).clamp_min(0.0)
        error += (outward - self.outer_bound).clamp_min(0.0)
        return -(error / self.position_sigma).square().mean(-1, keepdim=True)


class facet_knee_extension_margin(Reward[ImpedanceCommandManager]):
    """Keep a contacting knee away from the nearly straight lower stop.

    This is a soft lower bound on the measured angle, not a joint target.
    Swing knees remain free; either force direction and release use the same
    support-knee rule. G1 knee flexion has the same positive sign on both sides.
    """

    def __init__(
        self, env, weight: float, joint_names, body_names,
        min_flexion: float = 0.05, angle_sigma: float = 0.12,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.knee_ids = self.asset.find_joints(joint_names, preserve_order=True)[0]
        self.contact_sensor = self.env.scene.sensors["contact_forces"]
        self.contact_ids = self.contact_sensor.find_bodies(
            body_names, preserve_order=True
        )[0]
        if len(self.knee_ids) != 2 or len(self.contact_ids) != 2:
            raise ValueError("knee margin requires ordered left/right knees and feet")
        self.min_flexion = float(min_flexion)
        self.angle_sigma = float(angle_sigma)
        if self.min_flexion < 0.0 or self.angle_sigma <= 0.0:
            raise ValueError("knee margin needs nonnegative flexion and positive sigma")

    def _compute(self):
        knee = self.asset.data.joint_pos[:, self.knee_ids]
        contact = (
            self.contact_sensor.data.current_contact_time[:, self.contact_ids]
            > self.env.physics_dt
        )
        deficit = (self.min_flexion - knee).clamp_min(0.0)
        cost = (deficit / self.angle_sigma).square() * contact
        # One healthy leg must not hide the other knee resting on its stop.
        reward = -cost.amax(dim=-1, keepdim=True)
        self.env.extra["support/knee_margin_violation_fraction"] = (
            ((deficit > 0.0) & contact).float().sum()
            / contact.sum().clamp_min(1)
        )
        return reward, contact.any(dim=-1, keepdim=True)


class facet_stand_support_center(Reward[ImpedanceCommandManager]):
    """Limit sustained lateral bias and unilateral loading after release.

    Signed CoM offsets, vertical impulses and foot width are averaged over a
    balance cycle. An optional width cost prevents a wide stance from making
    a persistent lateral bias cheap, without constraining force-driven steps.
    Alternating support can cancel; repeatedly lifting one almost unloaded foot
    cannot disable the cost. No instantaneous double-contact or mirror pose is
    required, and the force/release transition clears the entire window.
    """

    def __init__(
        self, env, weight: float, body_names, settling_time: float = 0.8,
        averaging_time: float = 0.8, lateral_tolerance: float = 0.04,
        position_sigma: float = 0.06, load_tolerance: float = 0.40,
        load_sigma: float = 0.40, load_weight: float = 0.50,
        max_foot_separation: float = 0.24, separation_sigma: float = 0.04,
        separation_weight: float = 0.0,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.foot_ids = self.asset.find_bodies(body_names, preserve_order=True)[0]
        self.contact_sensor = self.env.scene.sensors["contact_forces"]
        self.contact_ids = self.contact_sensor.find_bodies(
            body_names, preserve_order=True
        )[0]
        if len(self.foot_ids) != 2 or len(self.contact_ids) != 2:
            raise ValueError("support centering requires ordered left/right feet")
        if min(settling_time, lateral_tolerance, load_weight, separation_weight) < 0.0:
            raise ValueError("support times, tolerance and weight must be nonnegative")
        if min(averaging_time, position_sigma, load_sigma,
               max_foot_separation, separation_sigma) <= 0.0:
            raise ValueError("support averaging time, separation limit and sigmas must be positive")
        if not 0.0 <= load_tolerance < 1.0:
            raise ValueError("load tolerance must lie in [0, 1)")
        self.settling_steps = max(1, math.ceil(settling_time / env.step_dt))
        self.window = max(1, math.ceil(averaging_time / env.step_dt))
        self.lateral_tolerance = float(lateral_tolerance)
        self.position_sigma = float(position_sigma)
        self.load_tolerance = float(load_tolerance)
        self.load_sigma = float(load_sigma)
        self.load_weight = float(load_weight)
        self.max_foot_separation = float(max_foot_separation)
        self.separation_sigma = float(separation_sigma)
        self.separation_weight = float(separation_weight)
        self.history = torch.zeros(self.num_envs, self.window, 4, device=self.device)
        self.sample_sum = torch.zeros(self.num_envs, 4, device=self.device)
        self.sample_count = torch.zeros(self.num_envs, 1, device=self.device)
        self.stand_steps = torch.zeros_like(self.sample_count)
        self.was_standing = torch.zeros_like(self.sample_count, dtype=torch.bool)
        self.cursor = 0

    def reset(self, env_ids):
        self.history[env_ids] = 0.0
        self.sample_sum[env_ids] = 0.0
        self.sample_count[env_ids] = 0.0
        self.stand_steps[env_ids] = 0.0
        self.was_standing[env_ids] = False

    def update(self):
        standing = self.command_manager.is_standing_env & (
            ~self.command_manager.disturbance_force_active
        )
        continuing = standing & self.was_standing
        self.history.mul_(continuing.unsqueeze(-1))
        self.sample_sum.mul_(continuing)
        self.sample_count.mul_(continuing)
        self.stand_steps.add_(1.0).mul_(standing).clamp_max_(self.settling_steps)
        feet = self.asset.data.body_link_pos_w[:, self.foot_ids]
        midpoint = feet.mean(dim=1)
        heading = yaw_quat(self.asset.data.root_link_quat_w)
        offset = quat_rotate_inverse(
            heading,
            self.asset.data.root_com_pos_w - midpoint,
        )[:, 1:2]
        separation = quat_rotate_inverse(heading, feet[:, 0] - feet[:, 1])[:, 1:2].abs()
        # Integrating forces before dividing measures load over the window;
        # single-support frames and brief unloaded contacts remain meaningful.
        loads = self.contact_sensor.data.net_forces_w[:, self.contact_ids, 2].clamp_min(0.0)
        sample = torch.cat((offset, loads, separation), dim=-1) * standing
        old = self.history[:, self.cursor]
        self.sample_sum.sub_(old).add_(sample)
        old.copy_(sample)
        self.sample_count.add_(standing).clamp_max_(self.window)
        self.was_standing.copy_(standing)
        self.cursor = (self.cursor + 1) % self.window

    def _compute(self):
        mean = self.sample_sum / self.sample_count.clamp_min(1.0)
        offset = mean[:, :1]
        total_load = mean[:, 1:3].sum(dim=-1, keepdim=True)
        grounded = total_load > 10.0  # reject unsupported/noise-only load ratios
        imbalance = (mean[:, 1:2] - mean[:, 2:3]) / total_load.clamp_min(10.0)
        position_error = (offset.abs() - self.lateral_tolerance).clamp_min(0.0)
        load_error = (imbalance.abs() - self.load_tolerance).clamp_min(0.0)
        cost = torch.log1p((position_error / self.position_sigma).square())
        cost += self.load_weight * torch.log1p((load_error / self.load_sigma).square()) * grounded
        # Penalize a sustained wide base, not an isolated balance step. The
        # existing gait geometry term still handles crossing and minimum width.
        separation = mean[:, 3:4]
        separation_error = (separation - self.max_foot_separation).clamp_min(0.0)
        cost += self.separation_weight * torch.log1p(
            (separation_error / self.separation_sigma).square()
        )
        active = (
            self.command_manager.is_standing_env
            & ~self.command_manager.disturbance_force_active
            & (self.stand_steps >= self.settling_steps)
            & (self.sample_count >= self.window)
        )
        self.env.extra["release/support_center_active_fraction"] = active.float().mean()
        self.env.extra["release/support_center_error_m"] = (
            (offset.abs() * active).sum() / active.sum().clamp_min(1)
        )
        self.env.extra["release/support_foot_separation_m"] = (
            (separation * active).sum() / active.sum().clamp_min(1)
        )
        load_active = active & grounded
        self.env.extra["release/support_load_active_fraction"] = load_active.float().mean()
        self.env.extra["release/support_load_imbalance"] = (
            (imbalance.abs() * load_active).sum() / load_active.sum().clamp_min(1)
        )
        return -cost, active


class facet_waist_yaw_stability(Reward[ImpedanceCommandManager]):
    """Softly center and damp relative waist yaw during drive and release.

    Pelvis heading tracking cannot see torso/pelvis counter-rotation. This
    measured-joint cost leaves a small angle deadband and retains all waist
    action authority; only independent impulse recovery suppresses it.
    """

    def __init__(
        self, env, weight: float, joint_name: str = "waist_yaw_joint",
        angle_tolerance: float = 0.08, angle_sigma: float = 0.20,
        rate_sigma: float = 1.0, rate_weight: float = 0.35,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.joint_ids = self.asset.find_joints(joint_name, preserve_order=True)[0]
        if len(self.joint_ids) != 1:
            raise ValueError("waist yaw stability requires exactly one joint")
        if min(angle_sigma, rate_sigma) <= 0.0 or min(angle_tolerance, rate_weight) < 0.0:
            raise ValueError("waist yaw sigmas must be positive and tolerance/weight nonnegative")
        self.default = self.asset.data.default_joint_pos[:, self.joint_ids].clone()
        self.angle_tolerance = float(angle_tolerance)
        self.angle_sigma = float(angle_sigma)
        self.rate_sigma = float(rate_sigma)
        self.rate_weight = float(rate_weight)

    def _compute(self):
        angle = self.asset.data.joint_pos[:, self.joint_ids] - self.default
        rate = self.asset.data.joint_vel[:, self.joint_ids]
        error = (angle.abs() - self.angle_tolerance).clamp_min(0.0)
        cost = torch.log1p((error / self.angle_sigma).square())
        cost += self.rate_weight * torch.log1p((rate / self.rate_sigma).square())
        active = ~self.command_manager.impulse_force_active
        self.env.extra["waist/yaw_abs_rad"] = (
            (angle.abs() * active).sum() / active.sum().clamp_min(1)
        )
        self.env.extra["waist/yaw_rate_rms_radps"] = (
            (rate.square() * active).sum() / active.sum().clamp_min(1)
        ).sqrt()
        return -cost, active


class facet_stand_leg_balance(Reward[ImpedanceCommandManager]):
    """Penalize sustained sagittal leg asymmetry over a full balance cycle.

    Averaging signed left-minus-right knee/hip-pitch offsets permits alternating
    steps. Unlike an instantaneous mirror pose or a double-contact-only gate,
    this also detects a knee pinned at its stop while the other foot shuffles.
    """

    def __init__(
        self, env, weight: float, knee_names, hip_names,
        averaging_time: float = 0.8, knee_tolerance: float = 0.08,
        hip_tolerance: float = 0.10, angle_sigma: float = 0.12,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        knees = self.asset.find_joints(knee_names, preserve_order=True)[0]
        hips = self.asset.find_joints(hip_names, preserve_order=True)[0]
        if len(knees) != 2 or len(hips) != 2:
            raise ValueError("leg balance requires ordered left/right knees and hip pitch")
        if averaging_time <= 0.0 or angle_sigma <= 0.0:
            raise ValueError("leg balance averaging time and sigma must be positive")
        if min(knee_tolerance, hip_tolerance) < 0.0:
            raise ValueError("leg balance tolerances must be nonnegative")
        self.joint_ids = knees + hips
        self.default = self.asset.data.default_joint_pos[:, self.joint_ids].clone()
        self.tolerance = torch.tensor(
            [knee_tolerance, hip_tolerance], device=self.device
        )
        self.angle_sigma = float(angle_sigma)
        self.window = max(1, math.ceil(averaging_time / env.step_dt))
        self.history = torch.zeros(self.num_envs, self.window, 2, device=self.device)
        self.difference_sum = torch.zeros(self.num_envs, 2, device=self.device)
        self.sample_count = torch.zeros(self.num_envs, 1, device=self.device)
        self.was_standing = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)
        self.cursor = 0

    def reset(self, env_ids):
        self.history[env_ids] = 0.0
        self.difference_sum[env_ids] = 0.0
        self.sample_count[env_ids] = 0.0
        self.was_standing[env_ids] = False

    def update(self):
        standing = self.command_manager.is_standing_env & (
            ~self.command_manager.disturbance_force_active
        )
        continuing = standing & self.was_standing
        self.history.mul_(continuing.unsqueeze(-1))
        self.difference_sum.mul_(continuing)
        self.sample_count.mul_(continuing)
        delta = self.asset.data.joint_pos[:, self.joint_ids] - self.default
        difference = (delta[:, 0::2] - delta[:, 1::2]) * standing
        old = self.history[:, self.cursor]
        self.difference_sum.sub_(old).add_(difference)
        old.copy_(difference)
        self.sample_count.add_(standing).clamp_max_(self.window)
        self.was_standing.copy_(standing)
        self.cursor = (self.cursor + 1) % self.window

    def _compute(self):
        difference = self.difference_sum / self.sample_count.clamp_min(1.0)
        error = (difference.abs() - self.tolerance).clamp_min(0.0)
        reward = -torch.log1p((error / self.angle_sigma).square().mean(dim=-1, keepdim=True))
        active = (
            self.command_manager.is_standing_env
            & ~self.command_manager.disturbance_force_active
            & (self.sample_count >= self.window)
        )
        self.env.extra["release/leg_balance_active_fraction"] = active.float().mean()
        self.env.extra["release/mean_knee_difference_rad"] = (
            (difference[:, :1].abs() * active).sum() / active.sum().clamp_min(1)
        )
        return reward, active


class root_pitch_rate_l2(Reward[ImpedanceCommandManager]):
    """Damp forward/backward torso angular motion during nominal walking."""

    def __init__(self, env, weight: float, body_name: str = "torso_link"):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.body_id = self.asset.find_bodies(body_name, preserve_order=True)[0]
        if len(self.body_id) != 1:
            raise ValueError("root_pitch_rate_l2 requires exactly one body")
        self.body_id = self.body_id[0]

    def _compute(self) -> torch.Tensor:
        body_quat = self.asset.data.body_quat_w[:, self.body_id]
        body_ang_vel_b = quat_rotate_inverse(
            body_quat, self.asset.data.body_ang_vel_w[:, self.body_id]
        )
        pitch_rate = body_ang_vel_b[:, 1:2]
        error = pitch_rate.square()
        force_active = self.command_manager.disturbance_force_active
        active = (~self.command_manager.is_standing_env) & (~force_active)
        return -error, active


class root_pitch_exp(Reward[ImpedanceCommandManager]):
    """Keep the CoM/root pitch near the small nominal walking lean."""

    def __init__(
        self,
        env,
        weight: float,
        target_pitch: float = -0.03,
        sigma: float = 0.10,
        body_name: str = "torso_link",
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.body_id = self.asset.find_bodies(body_name, preserve_order=True)[0]
        if len(self.body_id) != 1:
            raise ValueError("root_pitch_exp requires exactly one body")
        self.body_id = self.body_id[0]
        self.target_pitch = float(target_pitch)
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("root_pitch_exp sigma must be positive")

    def _compute(self) -> torch.Tensor:
        pitch = euler_from_quat(
            self.asset.data.body_quat_w[:, self.body_id]
        )[:, 1:2]
        reward = torch.exp(-((pitch - self.target_pitch) / self.sigma).square())
        force_active = self.command_manager.disturbance_force_active
        active = (~self.command_manager.is_standing_env) & (~force_active)
        return reward, active


class facet_root_pitch_roll_l2(Reward[ImpedanceCommandManager]):
    """Keep the pelvis/root close to level while the torso remains compliant.

    ``body_upright`` is normally attached to ``torso_link``.  With an unlocked
    waist that lets the pelvis pitch forward while the torso stays nearly
    vertical, which is exactly the shortcut visible in the forward replay.
    This term observes the ``pelvis`` root body directly and remains active
    for walking, force following, and standing commands.
    """

    def __init__(
        self,
        env,
        weight: float,
        target_roll: float = 0.0,
        target_pitch: float = 0.0,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        body_ids = self.asset.find_bodies("pelvis", preserve_order=True)[0]
        if len(body_ids) != 1:
            raise ValueError("facet_root_pitch_roll_l2 requires exactly one pelvis body")
        self.body_id = body_ids[0]
        self.target_roll = float(target_roll)
        self.target_pitch = float(target_pitch)

    def _compute(self) -> torch.Tensor:
        roll, pitch, _ = euler_from_quat(
            self.asset.data.body_quat_w[:, self.body_id]
        ).unbind(-1)
        error = (
            (roll - self.target_roll).square()
            + (pitch - self.target_pitch).square()
        )
        return -error.reshape(self.num_envs, 1)


class facet_root_pitch_roll_exp(Reward[ImpedanceCommandManager]):
    """Strong smooth penalty against a tilted pelvis during force walking."""

    def __init__(
        self,
        env,
        weight: float,
        target_roll: float = 0.0,
        target_pitch: float = 0.0,
        sigma: float = 0.12,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        body_ids = self.asset.find_bodies("pelvis", preserve_order=True)[0]
        if len(body_ids) != 1:
            raise ValueError("facet_root_pitch_roll_exp requires one pelvis body")
        self.body_id = body_ids[0]
        self.target_roll = float(target_roll)
        self.target_pitch = float(target_pitch)
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("sigma must be positive")

    def _compute(self) -> torch.Tensor:
        roll, pitch, _ = euler_from_quat(
            self.asset.data.body_quat_w[:, self.body_id]
        ).unbind(-1)
        error = (roll - self.target_roll).square() + (
            pitch - self.target_pitch
        ).square()
        return torch.exp(-error.unsqueeze(-1) / self.sigma**2)


class facet_body_pitch_roll_exp(Reward[ImpedanceCommandManager]):
    """Keep a selected body upright even while force-following is active."""

    def __init__(
        self,
        env,
        weight: float,
        body_name: str = "torso_link",
        target_roll: float = 0.0,
        target_pitch: float = 0.0,
        sigma: float = 0.16,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        body_ids = self.asset.find_bodies(body_name, preserve_order=True)[0]
        if len(body_ids) != 1:
            raise ValueError("facet_body_pitch_roll_exp requires one body")
        self.body_id = body_ids[0]
        self.target_roll = float(target_roll)
        self.target_pitch = float(target_pitch)
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("sigma must be positive")

    def _compute(self) -> torch.Tensor:
        roll, pitch, _ = euler_from_quat(
            self.asset.data.body_quat_w[:, self.body_id]
        ).unbind(-1)
        error = (roll - self.target_roll).square() + (
            pitch - self.target_pitch
        ).square()
        return torch.exp(-error.unsqueeze(-1) / self.sigma**2)


class facet_body_pitch_roll_l2(Reward[ImpedanceCommandManager]):
    """Dense force-active cost for torso roll and pitch error."""

    def __init__(
        self,
        env,
        weight: float,
        body_name: str = "torso_link",
        target_roll: float = 0.0,
        target_pitch: float = 0.0,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        body_ids = self.asset.find_bodies(body_name, preserve_order=True)[0]
        if len(body_ids) != 1:
            raise ValueError("facet_body_pitch_roll_l2 requires one body")
        self.body_id = body_ids[0]
        self.target_roll = float(target_roll)
        self.target_pitch = float(target_pitch)

    def _compute(self) -> torch.Tensor:
        roll, pitch, _ = euler_from_quat(
            self.asset.data.body_quat_w[:, self.body_id]
        ).unbind(-1)
        error = (roll - self.target_roll).square() + (
            pitch - self.target_pitch
        ).square()
        return -error.unsqueeze(-1)


class facet_stand_joint_posture(Reward[ImpedanceCommandManager]):
    """Keep the legs near the asset's nominal upright pose while standing.

    The locomotion terms are intentionally inactive for a zero-velocity
    command. Without a leg-pose target, PPO can widen the hips to obtain a
    large passive support polygon. The default joint pose is the same pose
    used by the asset reset, so this term does not impose a new walking gait.
    """

    def __init__(
        self,
        env,
        weight: float,
        joint_names,
        sigma: float = 0.22,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        ids = self.asset.find_joints(joint_names, preserve_order=True)[0]
        if not ids:
            raise ValueError("facet_stand_joint_posture found no joints")
        self.joint_ids = torch.tensor(ids, device=self.device)
        self.default = self.asset.data.default_joint_pos[:, self.joint_ids].clone()
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("facet_stand_joint_posture sigma must be positive")

    def _compute(self):
        error = (self.asset.data.joint_pos[:, self.joint_ids] - self.default) / self.sigma
        reward = torch.exp(-error.square().mean(dim=-1, keepdim=True))
        return reward, self.command_manager.is_standing_env


class facet_stand_foot_width(Reward[ImpedanceCommandManager]):
    """Target a normal, fixed lateral foot separation during standing."""

    def __init__(
        self,
        env,
        weight: float,
        body_names,
        target_separation: float = 0.23,
        sigma: float = 0.04,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        ids = self.asset.find_bodies(body_names, preserve_order=True)[0]
        if len(ids) != 2:
            raise ValueError("facet_stand_foot_width requires two ordered feet")
        self.foot_ids = torch.tensor(ids, device=self.device)
        self.target_separation = float(target_separation)
        self.sigma = float(sigma)
        if self.target_separation <= 0.0 or self.sigma <= 0.0:
            raise ValueError("invalid standing foot-width target or sigma")

    def _compute(self):
        root_pos = self.asset.data.root_link_pos_w
        root_yaw = yaw_quat(self.asset.data.root_link_quat_w).unsqueeze(1)
        feet_pos_b = quat_rotate_inverse(
            root_yaw,
            self.asset.data.body_link_pos_w[:, self.foot_ids]
            - root_pos.unsqueeze(1),
        )
        # Ordered left-minus-right separation is signed, preventing the policy
        # from satisfying the target by crossing the feet.
        separation = feet_pos_b[:, 0, 1] - feet_pos_b[:, 1, 1]
        reward = torch.exp(-((separation - self.target_separation) / self.sigma).square())
        return reward.unsqueeze(1), self.command_manager.is_standing_env


class facet_stand_foot_pose(Reward[ImpedanceCommandManager]):
    """Keep both feet parallel and aligned in the nominal standing pose.

    A width-only target can still be satisfied by putting one foot in front of
    the other.  The mean fore-aft target and the left/right stagger target are
    expressed in the root yaw frame, so they remain valid when the episode
    starts at a different heading.
    """

    def __init__(
        self,
        env,
        weight: float,
        body_names,
        target_fore_aft: float = -0.026,
        fore_aft_sigma: float = 0.05,
        stagger_sigma: float = 0.04,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        ids = self.asset.find_bodies(body_names, preserve_order=True)[0]
        if len(ids) != 2:
            raise ValueError("facet_stand_foot_pose requires two ordered feet")
        self.foot_ids = torch.tensor(ids, device=self.device)
        self.target_fore_aft = float(target_fore_aft)
        self.fore_aft_sigma = float(fore_aft_sigma)
        self.stagger_sigma = float(stagger_sigma)
        if self.fore_aft_sigma <= 0.0 or self.stagger_sigma <= 0.0:
            raise ValueError("standing foot-pose sigmas must be positive")

    def _compute(self):
        root_pos = self.asset.data.root_link_pos_w
        root_yaw = yaw_quat(self.asset.data.root_link_quat_w).unsqueeze(1)
        feet_pos_b = quat_rotate_inverse(
            root_yaw,
            self.asset.data.body_link_pos_w[:, self.foot_ids]
            - root_pos.unsqueeze(1),
        )
        fore_aft_mean = feet_pos_b[:, :, 0].mean(dim=1)
        fore_aft_stagger = feet_pos_b[:, 0, 0] - feet_pos_b[:, 1, 0]
        error = (
            ((fore_aft_mean - self.target_fore_aft) / self.fore_aft_sigma).square()
            + (fore_aft_stagger / self.stagger_sigma).square()
        )
        reward = torch.exp(-error).unsqueeze(1)
        return reward, self.command_manager.is_standing_env


class facet_stand_foot_contact(Reward[ImpedanceCommandManager]):
    """Require simultaneous contact from both feet during a stand command."""

    def __init__(self, env, weight: float, body_names):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.contact_sensor = self.env.scene.sensors["contact_forces"]
        ids = self.contact_sensor.find_bodies(body_names, preserve_order=True)[0]
        if len(ids) != 2:
            raise ValueError("facet_stand_foot_contact requires two ordered feet")
        self.contact_ids = torch.tensor(ids, device=self.device)

    def _compute(self):
        contact = (
            self.contact_sensor.data.current_contact_time[:, self.contact_ids] > 0.0
        )
        reward = contact.all(dim=-1, keepdim=True).float()
        return reward, self.command_manager.is_standing_env


class facet_stand_foot_velocity(Reward[ImpedanceCommandManager]):
    """Suppress foot shuffling while the command asks for a stand."""

    def __init__(self, env, weight: float, body_names, sigma: float = 0.08):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        ids = self.asset.find_bodies(body_names, preserve_order=True)[0]
        if len(ids) != 2:
            raise ValueError("facet_stand_foot_velocity requires two ordered feet")
        self.foot_ids = torch.tensor(ids, device=self.device)
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("facet_stand_foot_velocity sigma must be positive")

    def _compute(self):
        # Include vertical velocity as well.  A horizontal-only metric can
        # reward a periodic toe lift because the foot is nearly stationary in
        # xy while it is moving through the air.
        velocity = self.asset.data.body_lin_vel_w[:, self.foot_ids, :3]
        reward = torch.exp(-(velocity.norm(dim=-1).square() / self.sigma**2))
        reward = reward.amin(dim=-1, keepdim=True)
        return reward, self.command_manager.is_standing_env


class facet_stand_root_motion(Reward[ImpedanceCommandManager]):
    """Keep the CoM and torso quiet for an explicit zero-velocity command."""

    def __init__(
        self,
        env,
        weight: float,
        linear_sigma: float = 0.08,
        angular_sigma: float = 0.20,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.linear_sigma = float(linear_sigma)
        self.angular_sigma = float(angular_sigma)
        if self.linear_sigma <= 0.0 or self.angular_sigma <= 0.0:
            raise ValueError("standing motion sigmas must be positive")

    def _compute(self):
        linear = self.asset.data.root_com_lin_vel_b[:, :2] / self.linear_sigma
        angular = self.asset.data.root_com_ang_vel_b / self.angular_sigma
        # Keep gradients useful when the robot is far from stationary.
        motion_cost = torch.log1p(
            linear.square().sum(-1, keepdim=True)
            + angular.square().sum(-1, keepdim=True)
        )
        reward = -motion_cost
        return reward, self.command_manager.is_standing_env


class facet_stand_mean_velocity(Reward[ImpedanceCommandManager]):
    """Suppress net drift over a gait cycle while allowing balance steps.

    History is per environment and is cleared at reset and at every transition
    into/out of standing. Pulled locomotion must not contaminate the release
    average. The short settling interval permits the first recovery step.
    """

    def __init__(
        self, env, weight: float, averaging_time: float = 0.8,
        velocity_sigma: float = 0.04, settling_time: float = 0.4,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.velocity_sigma = float(velocity_sigma)
        if averaging_time <= 0.0 or self.velocity_sigma <= 0.0:
            raise ValueError("mean velocity averaging_time and sigma must be positive")
        if not 0.0 <= settling_time <= averaging_time:
            raise ValueError("settling_time must lie within the averaging window")
        self.window = max(1, math.ceil(averaging_time / env.step_dt))
        self.min_samples = max(1, math.ceil(settling_time / env.step_dt))
        self.history_w = torch.zeros(self.num_envs, self.window, 2, device=self.device)
        self.velocity_sum_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.sample_count = torch.zeros(self.num_envs, 1, device=self.device)
        self.was_standing = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)
        self.cursor = 0

    def reset(self, env_ids):
        self.history_w[env_ids] = 0.0
        self.velocity_sum_w[env_ids] = 0.0
        self.sample_count[env_ids] = 0.0
        self.was_standing[env_ids] = False

    def update(self):
        standing = self.command_manager.is_standing_env
        continuing = standing & self.was_standing
        self.history_w.mul_(continuing.unsqueeze(-1))
        self.velocity_sum_w.mul_(continuing)
        self.sample_count.mul_(continuing)
        old = self.history_w[:, self.cursor]
        sample = self.asset.data.root_com_lin_vel_w[:, :2] * standing
        self.velocity_sum_w.sub_(old).add_(sample)
        old.copy_(sample)
        self.sample_count.add_(standing).clamp_max_(self.window)
        self.was_standing.copy_(standing)
        self.cursor = (self.cursor + 1) % self.window

    def _compute(self):
        mean_w = self.velocity_sum_w / self.sample_count.clamp_min(1.0)
        mean_task = quat_rotate_inverse(
            quat_from_yaw(self.command_manager.command_heading_w),
            torch.cat((mean_w, torch.zeros_like(mean_w[:, :1])), dim=-1),
        )[:, :2]
        speed = mean_task.norm(dim=-1, keepdim=True)
        active = self.command_manager.is_standing_env & (
            self.sample_count >= self.min_samples
        )
        self.env.extra["release/mean_speed_mps"] = (
            (speed * active).sum() / active.sum().clamp_min(1)
        )
        self.env.extra["release/velocity_active_fraction"] = active.float().mean()
        return -torch.log1p((speed / self.velocity_sigma).square()), active


class facet_stand_torso_stability(Reward[ImpedanceCommandManager]):
    """Penalize torso roll/pitch tilt and angular motion during standing."""

    def __init__(
        self,
        env,
        weight: float,
        body_name: str = "torso_link",
        angle_sigma: float = 0.18,
        rate_sigma: float = 0.8,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        body_ids = self.asset.find_bodies(body_name, preserve_order=True)[0]
        if len(body_ids) != 1:
            raise ValueError("facet_stand_torso_stability requires exactly one body")
        self.body_id = body_ids[0]
        self.angle_sigma = float(angle_sigma)
        self.rate_sigma = float(rate_sigma)
        if self.angle_sigma <= 0.0 or self.rate_sigma <= 0.0:
            raise ValueError("standing torso stability sigmas must be positive")

    def _compute(self):
        body_quat = self.asset.data.body_quat_w[:, self.body_id]
        roll_pitch = euler_from_quat(body_quat)[:, :2]
        body_ang_vel = quat_rotate_inverse(
            body_quat, self.asset.data.body_ang_vel_w[:, self.body_id]
        )[:, :2]
        cost = (roll_pitch / self.angle_sigma).square().sum(-1, keepdim=True)
        cost += (body_ang_vel / self.rate_sigma).square().sum(-1, keepdim=True)
        return -torch.log1p(cost), self.command_manager.is_standing_env


class facet_stand_root_position(Reward[ImpedanceCommandManager]):
    """Keep the CoM near the position where an explicit stand began.

    A velocity-only standing term permits slow drift: the instantaneous speed
    can be small while the robot walks away over several seconds.  The command
    manager rebases ``stand_anchor_pos_w`` whenever a stand command starts, so
    this term constrains displacement without freezing normal walking.
    """

    def __init__(
        self,
        env,
        weight: float,
        position_sigma: float = 0.08,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.position_sigma = float(position_sigma)
        if self.position_sigma <= 0.0:
            raise ValueError("standing position sigma must be positive")

    def _compute(self):
        anchor = self.command_manager.stand_anchor_pos_w[:, :2]
        current = self.asset.data.root_com_pos_w[:, :2]
        error = (current - anchor).norm(dim=-1, keepdim=True)
        # Unlike exp(-error^2), log1p keeps a useful gradient after the robot
        # has drifted several sigma away from its standing anchor.
        reward = -torch.log1p((error / self.position_sigma).square())
        return reward, self.command_manager.is_standing_env


class facet_backward_com_velocity_tracking(Reward[ImpedanceCommandManager]):
    """Track signed backward CoM velocity in the fixed task-heading frame."""

    def __init__(
        self,
        env,
        weight: float,
        sigma: float = 0.12,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("backward velocity sigma must be positive")

    def _compute(self):
        command = self.command_manager.cmd_linvel_h[:, 0:1]
        actual = _actual_com_linvel_h(self.command_manager, self.asset)[:, 0:1]
        backward = _backward_command_mask(self.command_manager)
        error = (actual - command) / self.sigma
        # Retain b89cfc8's accurate-tracking bonus with a mild error-sensitive
        # tail. PPO learns from reward differences; it does not differentiate
        # through this formula or through the simulator.
        reward = torch.exp(-error.square()) - 0.25 * torch.log1p(error.square())
        return reward, backward


class facet_backward_straightness(Reward[ImpedanceCommandManager]):
    """Limit lateral drift and heading error during backward commands."""

    def __init__(
        self,
        env,
        weight: float,
        lateral_velocity_sigma: float = 0.10,
        cross_track_sigma: float = 0.12,
        heading_sigma: float = 0.12,
    ):
        super().__init__(env, weight)
        self.command_manager: ImpedanceCommandManager = self.env.command_manager
        self.asset = self.command_manager.asset
        self.lateral_velocity_sigma = float(lateral_velocity_sigma)
        self.cross_track_sigma = float(cross_track_sigma)
        self.heading_sigma = float(heading_sigma)
        if min(
            self.lateral_velocity_sigma,
            self.cross_track_sigma,
            self.heading_sigma,
        ) <= 0.0:
            raise ValueError("backward straightness sigmas must be positive")

    def _compute(self):
        backward = _backward_command_mask(self.command_manager)
        lateral_velocity = _actual_com_linvel_h(
            self.command_manager, self.asset
        )[:, 1:2]

        delta_w = (
            self.asset.data.root_com_pos_w
            - self.command_manager.backward_anchor_pos_w
        )
        heading_ref = self.command_manager.command_heading_w
        cross_track_error = (
            -torch.sin(heading_ref) * delta_w[:, 0]
            + torch.cos(heading_ref) * delta_w[:, 1]
        ).unsqueeze(-1)

        heading = self.asset.data.heading_w.reshape(-1, 1)
        heading_error = wrap_to_pi(
            heading - self.command_manager.command_heading_w.unsqueeze(-1)
        )
        cost = (lateral_velocity / self.lateral_velocity_sigma).square()
        cost += (cross_track_error / self.cross_track_sigma).square()
        cost += (heading_error / self.heading_sigma).square()
        # Straightness must be learned while the pull is active.  Disabling
        # this term during force application lets the policy rotate until a
        # backward pull appears as a forward body-frame command.
        return -torch.log1p(cost), backward


class _BackwardStraightnessDiagnostic(Reward[ImpedanceCommandManager]):
    def __init__(self, env, component: str, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.command_manager: ImpedanceCommandManager = self.env.command_manager
        self.asset = self.command_manager.asset
        self.component = component

    def _compute(self):
        backward = _backward_command_mask(self.command_manager)
        if self.component == "lateral_velocity":
            value = _actual_com_linvel_h(
                self.command_manager, self.asset
            )[:, 1:2].abs()
        elif self.component == "cross_track":
            delta_w = (
                self.asset.data.root_com_pos_w
                - self.command_manager.backward_anchor_pos_w
            )
            heading_ref = self.command_manager.command_heading_w
            cross_track = (
                -torch.sin(heading_ref) * delta_w[:, 0]
                + torch.cos(heading_ref) * delta_w[:, 1]
            )
            value = cross_track.unsqueeze(-1).abs()
        elif self.component == "heading_error":
            heading = self.asset.data.heading_w.reshape(-1, 1)
            value = wrap_to_pi(
                heading - self.command_manager.command_heading_w.unsqueeze(-1)
            ).abs()
        else:
            raise ValueError(f"unknown backward straightness component: {self.component}")
        return value, backward


class facet_backward_lateral_speed(_BackwardStraightnessDiagnostic):
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, "lateral_velocity", weight, enabled)


class facet_backward_cross_track_error(_BackwardStraightnessDiagnostic):
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, "cross_track", weight, enabled)


class facet_backward_heading_error(_BackwardStraightnessDiagnostic):
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, "heading_error", weight, enabled)


class facet_joint_mirror(Reward[ImpedanceCommandManager]):
    """Reward signed left/right joint mirroring around the nominal pose.

    ``mirror_signs`` is +1 for sagittal-plane joints and -1 for joints whose
    positive axis reverses under left/right reflection. This same-time mirror
    term is restricted to standing commands; dynamic gait symmetry is handled
    by phase-aware rewards instead of forcing alternating legs into one pose.
    """

    def __init__(
        self,
        env,
        weight: float,
        joint_pairs,
        mirror_signs,
        sigma: float = 0.20,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        if len(joint_pairs) == 0 or len(joint_pairs) != len(mirror_signs):
            raise ValueError(
                "joint_pairs and mirror_signs must be nonempty and aligned"
            )
        pair_ids = []
        for pair in joint_pairs:
            if len(pair) != 2:
                raise ValueError(
                    "each mirror joint pair must contain left and right names"
                )
            left_ids = self.asset.find_joints([pair[0]], preserve_order=True)[0]
            right_ids = self.asset.find_joints([pair[1]], preserve_order=True)[0]
            if len(left_ids) != 1 or len(right_ids) != 1:
                raise ValueError(f"mirror pair did not resolve to one joint per side: {pair}")
            pair_ids.append((left_ids[0], right_ids[0]))
        self.pair_ids = torch.tensor(pair_ids, device=self.device)
        self.mirror_signs = torch.tensor(
            mirror_signs, dtype=torch.float, device=self.device
        )
        if not torch.all((self.mirror_signs == 1.0) | (self.mirror_signs == -1.0)):
            raise ValueError("mirror_signs entries must be +1 or -1")
        self.default = self.asset.data.default_joint_pos[:, self.pair_ids]
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("mirror sigma must be positive")

    def _compute(self):
        joint_pos = self.asset.data.joint_pos[:, self.pair_ids]
        delta = joint_pos - self.default
        left_delta = delta[:, :, 0]
        right_delta = delta[:, :, 1]
        error = left_delta - self.mirror_signs * right_delta
        reward = torch.exp(-((error / self.sigma).square().mean(dim=-1, keepdim=True)))
        return reward, self.command_manager.is_standing_env


class facet_backward_step_symmetry(Reward[ImpedanceCommandManager]):
    """Match left/right touchdown stride lengths along the backward command."""

    def __init__(
        self,
        env,
        weight: float,
        body_names,
        sigma: float = 0.06,
    ):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.contact_sensor = self.env.scene.sensors["contact_forces"]
        self.foot_ids = self.asset.find_bodies(body_names, preserve_order=True)[0]
        self.contact_ids = self.contact_sensor.find_bodies(
            body_names, preserve_order=True
        )[0]
        if len(self.foot_ids) != 2 or len(self.contact_ids) != 2:
            raise ValueError("backward step symmetry requires ordered left/right feet")
        self.foot_ids = torch.tensor(self.foot_ids, device=self.device)
        self.contact_ids = torch.tensor(self.contact_ids, device=self.device)
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("step symmetry sigma must be positive")
        self.last_touchdown_w = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.has_touchdown = torch.zeros(
            self.num_envs, 2, dtype=torch.bool, device=self.device
        )
        self.last_stride = torch.zeros(self.num_envs, 2, device=self.device)
        self.has_stride = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.last_episode_step = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )

    def _compute(self):
        episode_step = self.env.episode_length_buf
        command = self.command_manager.cmd_linvel_h[:, :2]
        backward = _backward_command_mask(self.command_manager)
        reset = (self.last_episode_step >= 0) & (
            episode_step < self.last_episode_step
        )
        self.has_touchdown[reset] = False
        self.has_stride[reset] = False
        inactive = ~backward.squeeze(-1)
        self.has_touchdown[inactive] = False
        self.has_stride[inactive] = False
        self.last_episode_step.copy_(episode_step)

        feet_w = self.asset.data.body_link_pos_w[:, self.foot_ids]
        touchdown = self.contact_sensor.compute_first_contact(self.env.step_dt)[
            :, self.contact_ids
        ].bool()
        task_yaw = quat_from_yaw(self.command_manager.command_heading_w)
        command_dir = command / command.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        for foot_index in range(2):
            event = touchdown[:, foot_index]
            previous_valid = self.has_touchdown[:, foot_index] & event
            delta_w = feet_w[:, foot_index] - self.last_touchdown_w[:, foot_index]
            delta_b = quat_rotate_inverse(task_yaw, delta_w)
            stride = (delta_b[:, :2] * command_dir).sum(dim=-1).clamp_min(0.0)
            self.last_stride[:, foot_index] = torch.where(
                previous_valid, stride, self.last_stride[:, foot_index]
            )
            self.has_stride[:, foot_index] |= previous_valid
            self.last_touchdown_w[:, foot_index] = torch.where(
                event.unsqueeze(-1),
                feet_w[:, foot_index],
                self.last_touchdown_w[:, foot_index],
            )
            self.has_touchdown[:, foot_index] |= event

        error = self.last_stride[:, 0:1] - self.last_stride[:, 1:2]
        reward = torch.exp(-((error / self.sigma).square()))
        active = backward & self.has_stride.all(dim=-1, keepdim=True)
        return reward, active


class facet_command_linvel_x(Reward[ImpedanceCommandManager]):
    """Diagnostic: commanded forward velocity in the world frame (m/s)."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self):
        return self.command_manager.cmd_linvel_w[:, 0:1]


class facet_reference_linvel_x(Reward[ImpedanceCommandManager]):
    """Diagnostic: mean forward velocity of the smoothed FACET targets."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self):
        return self.command_manager.surr_lin_vel_target[:, :, 0].mean(
            dim=1, keepdim=True
        )


class facet_actual_com_linvel_x(Reward[ImpedanceCommandManager]):
    """Diagnostic: actual CoM forward velocity in the world frame (m/s)."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        return self.asset.data.root_com_lin_vel_w[:, 0:1]


class facet_command_reference_vel_error(Reward[ImpedanceCommandManager]):
    """Diagnostic: commanded velocity versus the smoothed reference target."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self):
        command = self.command_manager.cmd_linvel_w[:, :2].unsqueeze(1)
        target = self.command_manager.surr_lin_vel_target[:, :, :2]
        return (target - command).norm(dim=-1).mean(dim=1, keepdim=True)


class facet_command_actual_vel_error(Reward[ImpedanceCommandManager]):
    """Diagnostic: commanded velocity versus actual CoM velocity."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        command = self.command_manager.cmd_linvel_w[:, :2]
        current = self.asset.data.root_com_lin_vel_w[:, :2]
        return (current - command).norm(dim=-1, keepdim=True)


class facet_backward_actual_com_linvel_b_x(Reward[ImpedanceCommandManager]):
    """Diagnostic: actual task-axis CoM velocity on backward commands."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        backward = _backward_command_mask(self.command_manager)
        return _actual_com_linvel_h(self.command_manager, self.asset)[:, 0:1], backward


class facet_backward_actual_com_linvel_b_x_error(Reward[ImpedanceCommandManager]):
    """Diagnostic: backward-command CoM velocity tracking error."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        command = self.command_manager.cmd_linvel_h[:, 0:1]
        actual = _actual_com_linvel_h(self.command_manager, self.asset)[:, 0:1]
        backward = _backward_command_mask(self.command_manager)
        return (actual - command).abs(), backward


class facet_stand_actual_com_speed(Reward[ImpedanceCommandManager]):
    """Diagnostic: horizontal CoM speed on standing commands."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        speed = self.asset.data.root_com_lin_vel_b[:, :2].norm(dim=-1, keepdim=True)
        return speed, self.command_manager.is_standing_env


def _reference_linvel_b(command_manager: ImpedanceCommandManager, asset):
    """Convert the world-frame FACET velocity preview to the yaw body frame."""
    yaw = yaw_quat(asset.data.root_link_quat_w).unsqueeze(1)
    return quat_rotate_inverse(yaw, command_manager.surr_lin_vel_target)


def _actual_com_linvel_h(command_manager: ImpedanceCommandManager, asset):
    """Project CoM velocity into the fixed task-heading frame."""
    return quat_rotate_inverse(
        quat_from_yaw(command_manager.command_heading_w),
        asset.data.root_com_lin_vel_w,
    )


def _backward_command_mask(command_manager: ImpedanceCommandManager):
    return (
        command_manager.cmd_linvel_h[:, 0:1] < -command_manager.stand_speed_threshold
    ) & ~command_manager.is_standing_env


class facet_command_linvel_b_x(Reward[ImpedanceCommandManager]):
    """Diagnostic: commanded forward velocity in the robot yaw frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self):
        return self.command_manager.cmd_linvel_b[:, 0:1]


class facet_command_linvel_b_y(Reward[ImpedanceCommandManager]):
    """Diagnostic: commanded lateral velocity in the robot yaw frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self):
        return self.command_manager.cmd_linvel_b[:, 1:2]


class facet_reference_linvel_b_x(Reward[ImpedanceCommandManager]):
    """Diagnostic: mean FACET preview forward velocity in the yaw frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        target_b = _reference_linvel_b(self.command_manager, self.asset)
        return target_b[:, :, 0].mean(dim=1, keepdim=True)


class facet_reference_linvel_b_y(Reward[ImpedanceCommandManager]):
    """Diagnostic: mean FACET preview lateral velocity in the yaw frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        target_b = _reference_linvel_b(self.command_manager, self.asset)
        return target_b[:, :, 1].mean(dim=1, keepdim=True)


class facet_actual_com_linvel_b_x(Reward[ImpedanceCommandManager]):
    """Diagnostic: actual CoM forward velocity in the robot body frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        return self.asset.data.root_com_lin_vel_b[:, 0:1]


class facet_actual_com_linvel_b_y(Reward[ImpedanceCommandManager]):
    """Diagnostic: actual CoM lateral velocity in the robot body frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        return self.asset.data.root_com_lin_vel_b[:, 1:2]


class facet_command_speed(Reward[ImpedanceCommandManager]):
    """Diagnostic: commanded horizontal CoM speed."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)

    def _compute(self):
        return self.command_manager.cmd_linvel_b[:, :2].norm(dim=-1, keepdim=True)


class facet_actual_com_speed(Reward[ImpedanceCommandManager]):
    """Diagnostic: actual horizontal CoM speed in the body frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        return self.asset.data.root_com_lin_vel_b[:, :2].norm(dim=-1, keepdim=True)


class facet_command_reference_vel_b_error(Reward[ImpedanceCommandManager]):
    """Diagnostic: command-to-reference velocity error in yaw body frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        command = self.command_manager.cmd_linvel_b[:, :2].unsqueeze(1)
        target = _reference_linvel_b(self.command_manager, self.asset)[:, :, :2]
        return (target - command).norm(dim=-1).mean(dim=1, keepdim=True)


class facet_command_actual_vel_b_error(Reward[ImpedanceCommandManager]):
    """Diagnostic: command-to-CoM velocity error in the body frame."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        command = self.command_manager.cmd_linvel_b[:, :2]
        current = self.asset.data.root_com_lin_vel_b[:, :2]
        return (current - command).norm(dim=-1, keepdim=True)


class facet_root_link_com_vel_delta(Reward[ImpedanceCommandManager]):
    """Diagnostic: root-link versus CoM velocity discrepancy."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        delta = (
            self.asset.data.root_link_lin_vel_w[:, :2]
            - self.asset.data.root_com_lin_vel_w[:, :2]
        )
        return delta.norm(dim=-1, keepdim=True)


class facet_root_link_com_pos_delta(Reward[ImpedanceCommandManager]):
    """Diagnostic: root-link versus CoM position discrepancy in xy (m)."""

    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self):
        delta = (
            self.asset.data.root_link_pos_w[:, :2]
            - self.asset.data.root_com_pos_w[:, :2]
        )
        return delta.norm(dim=-1, keepdim=True)


class facet_pelvis_pitch_roll_abs(Reward[ImpedanceCommandManager]):
    """Diagnostic only: absolute pelvis roll/pitch angle in radians."""
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        rpy = euler_from_quat(self.asset.data.root_link_quat_w)
        return rpy[:, :2].abs().norm(dim=-1, keepdim=True)


class facet_leg_joint_pos_dev(Reward):
    """Diagnostic only: RMS leg joint deviation from the default pose."""
    def __init__(self, env, joint_names, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = env.command_manager.asset
        self.joint_ids = self.asset.find_joints(joint_names)[0]

    def _compute(self) -> torch.Tensor:
        error = self.asset.data.joint_pos[:, self.joint_ids] - self.asset.data.default_joint_pos[:, self.joint_ids]
        return error.square().mean(dim=-1, keepdim=True).sqrt()


class facet_leg_joint_vel_rms(Reward):
    """Diagnostic only: RMS velocity of leg joints."""
    def __init__(self, env, joint_names, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = env.command_manager.asset
        self.joint_ids = self.asset.find_joints(joint_names)[0]

    def _compute(self) -> torch.Tensor:
        velocity = self.asset.data.joint_vel[:, self.joint_ids]
        return velocity.square().mean(dim=-1, keepdim=True).sqrt()


class _FacetFootDiagnostic(Reward):
    """Base for scalar diagnostics attached to one ordered foot."""

    def __init__(self, env, body_names, foot_index: int = 0, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.contact_sensor = env.scene.sensors["contact_forces"]
        body_ids, _ = self.contact_sensor.find_bodies(body_names, preserve_order=True)
        if len(body_ids) != 2 or foot_index not in (0, 1):
            raise ValueError("foot diagnostics require two ordered foot bodies")
        self.body_id = body_ids[foot_index]
        self.foot_index = foot_index

    def _contact(self):
        return self.contact_sensor.data.current_contact_time[:, self.body_id:self.body_id + 1] > 0.0


class facet_foot_contact(_FacetFootDiagnostic):
    """Instantaneous left/right foot contact state (0 or 1)."""

    def _compute(self):
        return self._contact().float()


class facet_foot_air_time(_FacetFootDiagnostic):
    """Current air time; it resets to zero at touchdown."""

    def _compute(self):
        return self.contact_sensor.data.current_air_time[:, self.body_id:self.body_id + 1]


class facet_foot_touchdown_interval(_FacetFootDiagnostic):
    """Time between consecutive touchdowns for the selected foot."""

    def __init__(self, env, body_names, foot_index: int = 0, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, body_names, foot_index, weight, enabled)
        self.prev_contact = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self.last_touchdown = torch.full((self.num_envs, 1), -1.0, device=self.device)
        self.interval = torch.zeros(self.num_envs, 1, device=self.device)

    def reset(self, env_ids):
        self.prev_contact[env_ids] = False
        self.last_touchdown[env_ids] = -1.0
        self.interval[env_ids] = 0.0

    def _compute(self):
        contact = self._contact()
        touchdown = contact & ~self.prev_contact
        now = self.env.episode_length_buf.to(torch.float32).unsqueeze(1) * self.env.step_dt
        valid = touchdown & (self.last_touchdown >= 0.0)
        self.interval = torch.where(valid, now - self.last_touchdown, self.interval)
        self.last_touchdown = torch.where(touchdown, now, self.last_touchdown)
        self.prev_contact = contact
        return self.interval


class facet_foot_step_length(_FacetFootDiagnostic):
    """Horizontal distance travelled by a foot between touchdowns."""

    def __init__(self, env, body_names, foot_index: int = 0, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, body_names, foot_index, weight, enabled)
        self.asset = env.command_manager.asset
        self.prev_contact = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self.last_touchdown_pos = torch.zeros(self.num_envs, 2, device=self.device)
        self.step_length = torch.zeros(self.num_envs, 1, device=self.device)

    def reset(self, env_ids):
        self.prev_contact[env_ids] = False
        self.last_touchdown_pos[env_ids] = self.asset.data.body_pos_w[env_ids, self.body_id, :2]
        self.step_length[env_ids] = 0.0

    def _compute(self):
        contact = self._contact()
        touchdown = contact & ~self.prev_contact
        pos = self.asset.data.body_pos_w[:, self.body_id, :2]
        distance = (pos - self.last_touchdown_pos).norm(dim=-1, keepdim=True)
        self.step_length = torch.where(touchdown, distance, self.step_length)
        self.last_touchdown_pos = torch.where(touchdown, pos, self.last_touchdown_pos)
        self.prev_contact = contact
        return self.step_length


class facet_foot_knee_peak_flexion(_FacetFootDiagnostic):
    """Peak knee flexion offset observed during the current swing."""

    def __init__(self, env, body_names, knee_names, foot_index: int = 0, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, body_names, foot_index, weight, enabled)
        self.asset = env.command_manager.asset
        knee_ids, _ = self.asset.find_joints(knee_names, preserve_order=True)
        if len(knee_ids) != 2:
            raise ValueError("knee diagnostics require two ordered knee joints")
        self.knee_id = knee_ids[foot_index]
        self.default_knee = self.asset.data.default_joint_pos[:, self.knee_id:self.knee_id + 1]
        self.prev_contact = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self.peak = torch.zeros(self.num_envs, 1, device=self.device)

    def reset(self, env_ids):
        self.prev_contact[env_ids] = False
        self.peak[env_ids] = 0.0

    def _compute(self):
        contact = self._contact()
        knee_flexion = (self.asset.data.joint_pos[:, self.knee_id:self.knee_id + 1] - self.default_knee).clamp_min(0.0)
        self.peak = torch.where(contact, self.peak, torch.maximum(self.peak, knee_flexion))
        touchdown = contact & ~self.prev_contact
        self.peak = torch.where(touchdown, knee_flexion, self.peak)
        self.prev_contact = contact
        return self.peak


class facet_root_y_position(Reward):
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = env.command_manager.asset

    def _compute(self):
        return self.asset.data.root_com_pos_w[:, 1:2]


class facet_root_yaw(Reward):
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = env.command_manager.asset

    def _compute(self):
        return self.asset.data.heading_w[:, None]


class facet_root_yaw_rate(Reward):
    def __init__(self, env, weight: float = 1.0, enabled: bool = False):
        super().__init__(env, weight, enabled)
        self.asset = env.command_manager.asset

    def _compute(self):
        return self.asset.data.root_link_ang_vel_w[:, 2:3]


class impedance_pos(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        target_pos_xy = self.command_manager.surr_pos_target[:, :, :2]
        current_pos_xy = self.asset.data.root_com_pos_w[:, :2].unsqueeze(1)
        diff = target_pos_xy - current_pos_xy
        error_l2 = diff.square().sum(dim=-1, keepdim=True)
        r = (- error_l2 / 0.25).exp().mean(1)
        return r.reshape(self.num_envs, 1)


class impedance_eef_pos(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.eef_body_id = self.command_manager.eef_body_id

    def _compute(self) -> torch.Tensor:
        target_pos_xy = self.command_manager.surr_eef_pos_target
        current_pos_xy = self.asset.data.body_pos_w[:, self.eef_body_id].unsqueeze(1)
        diff = target_pos_xy - current_pos_xy
        error_l2 = diff.square().sum(dim=-1, keepdim=True)
        r = (- error_l2 / 0.1).exp().mean(1)
        return r.reshape(self.num_envs, 1)


class impedance_vel(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        target_vel_xy = self.command_manager.surr_lin_vel_target[:, :, :2]
        diff = target_vel_xy - self.asset.data.root_com_lin_vel_w[:, :2].unsqueeze(1)
        error_l2 = diff.square().sum(dim=-1, keepdim=True)
        r = ((- error_l2 / 0.25).exp() - 0.25 * error_l2).mean(1)
        return r.reshape(self.num_envs, 1)


class impedance_eef_vel(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        self.eef_body_id = self.command_manager.eef_body_id

    def _compute(self) -> torch.Tensor:
        target_vel_xy = self.command_manager.surr_eef_lin_vel_target
        current_vel_xy = self.asset.data.body_lin_vel_w[:, self.eef_body_id].unsqueeze(1)
        diff = target_vel_xy - current_vel_xy
        error_l2 = diff.square().sum(dim=-1, keepdim=True)
        r = ((- error_l2 / 0.25).exp()).mean(1)
        return r.reshape(self.num_envs, 1)


class impedance_acc(Reward):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.command_manager: ImpedanceCommandManager = self.env.command_manager
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        lin_acc_w = self.asset.data.body_acc_w[:, 0, :2]
        ref_lin_acc_w = self.command_manager.pos_base.acc_w[:, 0, :2]
        error_l2 = (ref_lin_acc_w - lin_acc_w).square().sum(1, True)
        return torch.exp(- error_l2 / 2.0)


class impedance_yaw_pos(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset
        
    def _compute(self) -> torch.Tensor:
        target_yaw = self.command_manager.surr_yaw_target 
        diff = target_yaw - self.asset.data.heading_w.reshape(-1, 1, 1)
        diff = wrap_to_pi(diff)
        error_l2 = diff.square()
        r = torch.exp(-error_l2 / 0.25).mean(1)
        return r


class impedance_yaw_vel(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        target_yaw_vel = self.command_manager.surr_yaw_vel_target
        current_yaw_vel = self.asset.data.root_link_ang_vel_w[:, 2:3].unsqueeze(1)
        diff = target_yaw_vel - current_yaw_vel
        error_l2 = diff.square()
        r = ((- error_l2 / 0.25).exp() - 0.25 * error_l2).mean(1)
        return r.reshape(self.num_envs, 1)


class impedance_pos_error(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        target = self.command_manager.surr_pos_target[:, :, :2]
        current = self.asset.data.root_link_pos_w[:, :2].unsqueeze(1)
        diff = target - current
        error_l2 = diff[:, :, :2].square().sum(dim=-1, keepdim=True)
        return error_l2.mean(1)


class impedance_vel_error(Reward[ImpedanceCommandManager]):
    def __init__(self, env, weight: float):
        super().__init__(env, weight)
        self.asset = self.command_manager.asset

    def _compute(self) -> torch.Tensor:
        target = self.command_manager.surr_lin_vel_target[:, :, :2]
        current = self.asset.data.root_link_lin_vel_w[:, :2].unsqueeze(1)
        diff = target - current
        error_l2 = diff[:, :, :2].square().sum(dim=-1, keepdim=True)
        return error_l2.mean(1)


# class impedance_acc_error(Reward[Impedance]):
#     def __init__(self, env, weight: float):
#         super().__init__(env, weight)
#         self.impedance: Impedance = self.env.command_manager

#     def compute(self) -> torch.Tensor:
#         diff = self.impedance.ref_lin_acc_w[:, 0] - self.impedance.asset.data.body_acc_w[:, 0, :3]
#         error_l2 = diff[:, :2].square().sum(dim=-1, keepdim=True)
#         return error_l2
