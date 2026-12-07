"""
MuJoCo physics simulation configuration.
MuJoCo physics parameters.
"""

from dataclasses import dataclass


@dataclass
class PhysicsConfig:
    """MuJoCo physics simulation parameters."""

    # Time stepping
    dt: float = 1.0 / 120.0  # Physics timestep (seconds)
    max_simulation_time: float = 5.0  # Max time before timeout (seconds)

    # Settling detection
    settle_velocity_threshold: float = 0.001  # Velocity threshold for "settled" (m/s)
    settle_frames: int = 30  # Consecutive frames below threshold

    # Failure detection (CoM tracking)
    com_delta_threshold: float = 2.0  # Max allowed CoM movement per timestep (meters)
    max_com_displacement: float = 10.0  # Max total displacement from initial position

    # MuJoCo solver settings
    solver: int = 2  # 0=PGS, 1=CG, 2=Newton (recommended)
    solver_iterations: int = 50  # Max solver iterations
    solver_tolerance: float = 1e-8  # Solver convergence tolerance
    integrator: int = 2  # 0=Euler, 1=RK4, 2=implicit (recommended), 3=implicitfast
    cone: int = 0  # 0=pyramidal, 1=elliptic
    noslip_iterations: int = 0  # Post-processing for slip suppression (0=disabled)

    # MuJoCo contact parameters
    # solref: spring-damper reference [timeconst, dampratio]
    #   timeconst: smaller = stiffer contact
    #   dampratio: 1.0 = critical damping, <1 = bouncy, >1 = overdamped
    solref_timeconst: float = 0.02
    solref_dampratio: float = 1.0

    # solimp: impedance function [dmin, dmax, width, midpoint, power]
    solimp_dmin: float = 0.9
    solimp_dmax: float = 0.95
    solimp_width: float = 0.001
    solimp_midpoint: float = 0.5
    solimp_power: float = 2.0

    # Contact dimensionality: 1=frictionless, 3=standard, 4=+torsional, 6=+rolling
    condim: int = 3

    # Contact margin (distance at which contacts are detected)
    margin: float = 0.005  # 5mm

    # Material properties (mapped to MuJoCo friction)
    # MuJoCo friction: [tangent1, tangent2, spin, roll1, roll2]
    static_friction: float = 0.7
    dynamic_friction: float = 0.5
    spin_friction: float = 0.001

    # Damping
    # MuJoCo: applied as dof_damping on free joints, or custom per-step
    linear_damping: float = 0.95
    angular_damping: float = 0.95

    # Lateral damping: dampen velocity orthogonal to gravity direction
    lateral_damping: float = 0.0  # 0.0 = no damping, 1.0 = full kill
    lateral_velocity_cap: float = 0.0  # Hard cap (m/s). 0.0 = no cap.

    # Flying damping: dampen velocity in anti-gravity direction (upward)
    flying_damping: float = 0.0  # 0.0 = no damping

    # Rollback on first contact
    rollback_on_first_contact: bool = False
    rollback_cooldown_steps: int = 10
    rollback_speed_threshold: float = 0.03  # m/s

    # Freeze on first contact
    freeze_on_first_contact: bool = False
    freeze_grace_period: float = 0.0  # seconds
    freeze_grace_from_contact: bool = False  # If True, grace period per-object from first contact

    # Contact-stabilized rollback for sequential placement.
    # If an object rotates too far from its sim-start pose, or the sim times
    # out, restore the most recent contact snapshot. If no contact snapshot
    # exists, restore the sim-start pose.
    rollback_to_contact_on_reject: bool = True
    contact_rotation_reject_deg: float = 45.0
    contact_velocity_reset_grace: float = 0.1
    contact_snapshot_interval: float = 0.0

    # Gravity
    gravity_magnitude: float = 9.81

    @property
    def solref(self):
        return [self.solref_timeconst, self.solref_dampratio]

    @property
    def solimp(self):
        return [self.solimp_dmin, self.solimp_dmax, self.solimp_width, self.solimp_midpoint, self.solimp_power]

    @property
    def friction(self):
        return [self.static_friction, self.dynamic_friction, self.spin_friction]


def create_default_physics_config() -> PhysicsConfig:
    """Default config — friction matches MuJoCo factory `[1.0, 0.005, 0.0001]`
    so objects without VLM-estimated friction see neutral, physics-standard
    contacts. MJCF 3-elem friction maps as [sliding, torsional, rolling].
    """
    return PhysicsConfig(
        dt=1.0 / 120.0,
        max_simulation_time=5.0,
        solver=2,
        integrator=2,
        solref_timeconst=0.02,
        solref_dampratio=1.0,
        static_friction=1.0,     # sliding
        dynamic_friction=0.005,  # torsional
        spin_friction=0.0001,    # rolling
        linear_damping=0.95,
        angular_damping=0.95,
    )


# NOTE: create_gentle_physics_config() was removed — unused in active pipeline.
# If you need penetration-safe settings, use --resolver-mode enhanced in main.py.


def create_gravity_alignment_physics_config() -> PhysicsConfig:
    """Zero-restitution gravity drop — overdamped, high friction, fine timestep.

    Pure physics mode: no behavioral modifiers (freeze/rollback/directional damping).
    Those are controlled via CLI flags in main.py.
    """
    return PhysicsConfig(
        dt=1.0 / 480.0,           # denser timestep for stability
        max_simulation_time=15.0,
        settle_velocity_threshold=0.005,
        settle_frames=30,          # more frames at higher rate
        solver=2,  # Newton
        integrator=2,  # implicit
        solver_iterations=50,
        # Fully inelastic contacts: stiff + overdamped
        # CRITICAL: solref_timeconst must be >= 2*dt for stability
        # dt=1/480=0.00208s, so timeconst >= 0.00417s
        solref_timeconst=0.01,    # 4.8x dt — stable + stiff
        solref_dampratio=2.0,     # heavily overdamped (no bounce)
        margin=0.002,             # 2mm contact detection margin
        static_friction=1.0,
        dynamic_friction=0.95,
        spin_friction=0.01,
        condim=4,  # tangent + torsional friction
        # Heavy damping everywhere
        linear_damping=0.99,      # 99% velocity retained per step (heavy global damping)
        angular_damping=0.99,
        # NOTE: lateral_damping, flying_damping, freeze_on_first_contact removed.
        # These are behavioral modifiers, controlled via CLI flags only.
    )
