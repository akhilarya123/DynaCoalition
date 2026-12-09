"""Multi-package VMAS transport (fork of ``vmas/scenarios/transport.py``).

What changed from stock VMAS (EXPERIMENT_PLAN.md Section 1):

* ``M = N/3`` packages, each in its own box, all delivered to one goal circle.
* A delivered package **respawns** at a random valid spot, so coalitions must
  re-form inside an episode. ``done`` is therefore the time limit only.
* Exactly 5 discrete actions: stay, up, down, left, right.
* Per-agent observation is partial by default: own pos/vel plus the ``obs_k_packages``
  nearest packages (so ``obs_dim = 4 + 6 * k`` and it does not grow with M).
* Ground-truth contact labels (``gt_coalitions``) every step, from
  :mod:`dc.envs.labels`.
* Shared team reward = potential-based progress shaping + delivery bonus - collision penalty.
  Optional extras, all off by default (see ``Reward options`` below).

Reward options (added after Sync A, EXPERIMENT_PLAN.md Section 1). Package shaping is
``Phi(s') - Phi(s)`` with ``Phi = -shaping_factor * sum_k dist(package_k, goal)``, as in stock
VMAS; it is re-baselined at a respawn so the teleport earns or costs nothing.

* ``agent_shaping_factor`` (default 0 = off): adds ``-w2 * sum_i dist(agent_i, hit_i)`` to Phi,
  where ``hit_i`` is the point behind agent i's nearest package, opposite the goal
  (:func:`dc.envs.labels.hit_positions`, the dribble heuristic's hit position). It pays agents
  for getting on the correct side of a package, the behaviour random exploration never finds.
  It is re-baselined at a respawn exactly like the package term, otherwise every delivery would
  be charged for the crew being far from the new package.
* ``shaping_gamma`` (default 1.0 = stock): ``Phi(s') -> gamma * Phi(s')``. Only ``gamma`` equal to
  the learner's discount makes the shaping exactly policy-invariant (Ng et al., 1999); stock
  VMAS uses 1.0. Over a full push journey the two differ by about 25% in discounted value.
* ``TransportEnv.set_package_spawn_radius(r)`` (curriculum): respawned and reset packages land
  within ``r`` of the goal instead of anywhere in the arena (usable from about r = 0.6 at N = 12 and
  0.8 at N = 24; smaller rings run out of room, and ``curriculum_fallbacks`` counts how often). Runtime-only on purpose: call it on
  the TRAINING env, never on the evaluation env, which must stay at full difficulty.

Randomness: the env owns a ``torch.Generator`` seeded from ``seed``. Reset layouts
(VMAS draws them from torch's global RNG) run inside a forked global-RNG block seeded
from that generator, and respawns draw from it directly, so two runs with the same
seed see identical layouts however many random numbers the networks consume. The
global RNG is left exactly as it was.

All game logic (progress, delivery, respawn) runs in ``post_step`` so that the
observation VMAS builds right afterwards already reflects respawned packages.

Public API (PROPOSED: to be agreed with the training-loop owner before it is
frozen)::

    env = TransportEnv(spec, num_envs=128, device="cpu", seed=0)
    data = env.reset()
    data, reward, done, info = env.step(actions)   # actions: (E, N) ints

``data`` holds the *observation-like* batch keys for the current state plus
``gt_coalitions``; ``reward`` and ``done`` are ``(E, 1)``. Packing T steps into
the ``(B, T+1, ...)`` replay batch is the replay buffer's job
(:func:`rollout_to_batch` shows the convention and is used by the tests).
"""

from __future__ import annotations

import math
from typing import Any

from dc.contracts import ContractError, EnvSpec
from dc.envs.labels import contact_labels, hit_positions, on_goal

__all__ = ["TransportEnv", "TransportScenario", "state_dim_for", "obs_dim_for",
           "x_dim_for", "obs_dims_from_physics", "OBS_FLAGS", "rollout_to_batch"]

# Our action index -> VMAS flat discrete index. VMAS discrete is 3 actions per
# axis (0 = stay, 1 = negative, 2 = positive), flattened x-major: flat = 3*ix + iy.
#   stay -> (0,0)=0   up (+y) -> (0,2)=2   down (-y) -> (0,1)=1
#   left (-x) -> (1,0)=3   right (+x) -> (2,0)=6
ACTION_NAMES = ("stay", "up", "down", "left", "right")
_VMAS_FLAT_ACTION = (0, 2, 1, 3, 6)


def obs_dim_for(
    k_packages: int,
    *,
    n_packages: int | None = None,
    n_agents: int = 0,
    package_attrs: bool = False,
    crew_count: bool = False,
    all_packages: bool = False,
    other_agents: bool = False,
) -> int:
    """Width of one agent's observation.

    With every flag off this is the historical ``4 + 6k``, so every config that
    predates 3.38 reproduces its observations byte for byte. The optional blocks
    exist because the v4 ladder found that NOTHING in the method could see the
    quantity the task is built around:

    * ``all_packages``  every package in FIXED index order rather than the k
      nearest. Distance-sorting left an agent with no stable identity for a
      package -- "slot 0" meant "whatever is closest right now" -- so nothing
      package-specific was learnable.
    * ``package_attrs`` per package: required crew and mass, both normalised.
      v4's premise is crews of [1,2,3,3] and no agent, and no part of the graph
      net that decides memberships, could tell those packages apart.
    * ``crew_count``    per package: how many agents are touching it right now.
      The "we are one short" signal.
    * ``other_agents``  every other agent's relative position and velocity.
      SMAC and MPE both provide this; transport never did, so no agent could
      condition on what anyone else was doing.
    """
    if all_packages and n_packages is None:
        raise ContractError("obs_dim_for(all_packages=True) needs n_packages")
    if other_agents and n_agents <= 0:
        raise ContractError("obs_dim_for(other_agents=True) needs n_agents")
    k = n_packages if all_packages else k_packages
    per_pkg = 6 + (2 if package_attrs else 0) + (1 if crew_count else 0)
    others = 4 * (n_agents - 1) if other_agents else 0
    return 4 + per_pkg * k + others


def x_dim_for(*, package_attrs: bool = False, crew_count: bool = False) -> int:
    """Width of ``agent_features`` (x), the graph net's per-agent input.

    x is gated by the same flags as the observation on purpose: if the agents
    can see a package's crew requirement but ``S`` cannot, the membership network
    is still blind to the thing it is supposed to be grouping around.
    """
    return 7 + (2 if package_attrs else 0) + (1 if crew_count else 0)


OBS_FLAGS = ("obs_all_packages", "obs_package_attrs", "obs_crew_count", "obs_other_agents")


def obs_dims_from_physics(physics: dict, n_agents: int, n_packages: int) -> tuple[int, int]:
    """``(obs_dim, x_dim)`` implied by a physics dict.

    One source of truth shared by the env, its contract check and the tests, so
    a config can never disagree with what the scenario actually emits.
    """
    flags = {name: bool(physics.get(name, False)) for name in OBS_FLAGS}
    obs = obs_dim_for(
        int(physics.get("obs_k_packages", 2)),
        n_packages=n_packages,
        n_agents=n_agents,
        package_attrs=flags["obs_package_attrs"],
        crew_count=flags["obs_crew_count"],
        all_packages=flags["obs_all_packages"],
        other_agents=flags["obs_other_agents"],
    )
    x = x_dim_for(package_attrs=flags["obs_package_attrs"],
                  crew_count=flags["obs_crew_count"])
    return obs, x


def state_dim_for(n_agents: int, n_packages: int) -> int:
    """agent pos+vel (4N) + package pos+vel (4M) + goal pos (2)."""
    return 4 * n_agents + 4 * n_packages + 2


def _make_scenario_class():
    """Defined lazily so importing this module never needs torch or vmas."""
    from contextlib import contextmanager

    import torch
    from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
    from vmas.simulator.scenario import BaseScenario
    from vmas.simulator.utils import Color, ScenarioUtils

    class TransportScenario(BaseScenario):
        # ---------------------------------------------------------- world
        def make_world(self, batch_dim: int, device: torch.device, **kwargs):
            self.n_agents = kwargs.pop("n_agents", 12)
            self.n_packages = kwargs.pop("n_packages", 4)
            self.package_width = kwargs.pop("package_width", 0.15)
            self.package_length = kwargs.pop("package_length", 0.15)
            self.package_mass = kwargs.pop("package_mass", 3.0)
            self.agent_u_multiplier = kwargs.pop("agent_u_multiplier", 2.0)
            self.agent_radius = kwargs.pop("agent_radius", 0.03)
            self.goal_radius = kwargs.pop("goal_radius", 0.15)
            self.shaping_factor = kwargs.pop("shaping_factor", 100.0)
            self.delivery_bonus = kwargs.pop("delivery_bonus", 25.0)
            # Pay per unit MASS delivered instead of per package. Under a count
            # reward every package is worth the same +1, so a heavy one is a TRAP:
            # same payoff for ~3x the agent-seconds, and the best policy is to
            # ignore it. Measured on the scripted gate for v3 (3.25): mass-aware
            # assignment beats mass-blind partition 2.38x on MASS delivered but
            # only 1.58x on COUNT, and flat QMIX saturates the count ceiling
            # (2.10 of 2.21). The coalition structure is only worth anything if
            # the reward is denominated in the thing that makes packages differ.
            # Normalised by the mean mass so delivery_bonus keeps its old scale.
            self.delivery_bonus_mass_scaled = bool(
                kwargs.pop("delivery_bonus_mass_scaled", False))
            # v5 (3.29/3.31): a FINITE package set. With respawn the set is
            # stationary and "go to the nearest package" is a complete strategy
            # that never pays for ignoring anything -- respawn is a scarcity
            # VALVE, and 3.28 established that scarcity is what makes membership
            # content pay. With respawn off, ignoring a package forfeits its
            # reward for good and the team must SEQUENCE: form a crew, deliver,
            # dissolve, re-form. First task here where the correct S must CHANGE
            # within an episode.
            self.package_respawn = bool(kwargs.pop("package_respawn", True))
            # Decayed delivery bonus: d(t) = floor + (1-floor)*(1 - t/T).
            # The floor matters: at floor 0 a late delivery is worth ~nothing and
            # abandoning the awkward package becomes optimal again, rebuilding the
            # exact pathology no-respawn is meant to remove.
            self.delivery_decay_floor = kwargs.pop("delivery_decay_floor", None)
            if self.delivery_decay_floor is not None:
                f = float(self.delivery_decay_floor)
                if not 0.0 <= f <= 1.0:
                    raise ContractError(f"delivery_decay_floor must be in [0,1], got {f}")
                self.delivery_decay_floor = f
            self.collision_penalty = kwargs.pop("collision_penalty", 0.0)
            self.contact_threshold = kwargs.pop("contact_threshold", 0.02)
            # Coulomb-style kinetic friction on packages (VMAS ``linear_friction``,
            # a deceleration in units/s^2; friction force = coeff * mass). None = off.
            # Gives a real "need >= theta pushers" threshold: motion needs
            # k * agent_u_multiplier > package_friction * package_mass.
            self.package_friction = kwargs.pop("package_friction", 0.93)
            # Hard cap on package speed (VMAS ``max_speed``). This is the only
            # physics route we have to a NON-MONOTONE payoff in crew size: once a
            # crew is big enough to reach v_max, extra pushers add nothing, so
            # surplus agents are wasted the way surplus damage is wasted to SMAC's
            # overkill. None = uncapped. See 3.21.
            self.package_max_speed = kwargs.pop("package_max_speed", None)
            # STATIC friction (stiction). VMAS ``linear_friction`` is KINETIC only:
            # it decelerates moving bodies but never opposes a body at rest, which
            # is why 3.21 found a lone agent creeps a heavy package home at
            # 0.005/step and the force threshold k*u > friction*mass never held.
            # Real static friction needs applied force to exceed a breakaway value
            # before anything moves at all. With equal-strength agents the applied
            # force is proportional to the number of agents in contact, so stiction
            # is exactly a MINIMUM CREW: below it the package does not move, period.
            # That is what turns a wrong-sized crew from "slower" into "useless",
            # which is the precondition for WHICH-coalition to matter. Scalar or
            # per-package sequence; None = off (default), so this is inert unless
            # a config asks for it.
            self.package_stiction_crew = kwargs.pop("package_stiction_crew", None)
            self.obs_k = kwargs.pop("obs_k_packages", 2)
            # 3.38 observability flags. All default False, so every config that
            # predates them produces identical observations and x.
            self.obs_all_packages = bool(kwargs.pop("obs_all_packages", False))
            self.obs_package_attrs = bool(kwargs.pop("obs_package_attrs", False))
            self.obs_crew_count = bool(kwargs.pop("obs_crew_count", False))
            self.obs_other_agents = bool(kwargs.pop("obs_other_agents", False))
            env_seed = int(kwargs.pop("env_seed", 0))
            self.agent_shaping_factor = float(kwargs.pop("agent_shaping_factor", 0.0))
            self.shaping_gamma = float(kwargs.pop("shaping_gamma", 1.0))
            hit_offset = kwargs.pop("hit_offset", None)
            ScenarioUtils.check_kwargs_consumed(kwargs)
            if self.agent_shaping_factor < 0:
                raise ContractError(f"agent_shaping_factor must be >= 0, got {self.agent_shaping_factor}")
            if not 0.0 < self.shaping_gamma <= 1.0:
                raise ContractError(f"shaping_gamma must be in (0, 1], got {self.shaping_gamma}")
            self.spawn_radius: float | None = None  # curriculum; set via TransportEnv.set_package_spawn_radius
            self.spawn_fallbacks = torch.zeros(batch_dim, device=device)  # packages the ring could not hold
            if self.n_packages < self.obs_k:
                raise ContractError(f"need n_packages >= obs_k_packages ({self.obs_k})")

            # package_mass is a scalar (every package identical) OR a per-package
            # sequence. Heterogeneous masses make the crew size a package needs
            # differ -- motion needs k * agent_u_multiplier > package_friction * mass
            # -- so WHICH agents group with WHICH package starts to matter, not just
            # how many groups there are. With identical packages any balanced split
            # is as good as any other by symmetry, which is a problem for any method
            # whose job is to learn the grouping.
            if self.package_stiction_crew is None:
                self.stiction_crews = None
            elif isinstance(self.package_stiction_crew, (list, tuple)):
                if len(self.package_stiction_crew) != self.n_packages:
                    raise ContractError(
                        f"package_stiction_crew has {len(self.package_stiction_crew)} "
                        f"entries, need one per package (n_packages={self.n_packages})"
                    )
                self.stiction_crews = [int(c) for c in self.package_stiction_crew]
            else:
                self.stiction_crews = [int(self.package_stiction_crew)] * self.n_packages
            if self.stiction_crews is not None and min(self.stiction_crews) < 0:
                raise ContractError("package_stiction_crew entries must be >= 0")
            if isinstance(self.package_mass, (list, tuple)):
                if len(self.package_mass) != self.n_packages:
                    raise ContractError(
                        f"package_mass has {len(self.package_mass)} entries, "
                        f"need one per package (n_packages={self.n_packages})"
                    )
                self.package_masses = [float(m) for m in self.package_mass]
            else:
                self.package_masses = [float(self.package_mass)] * self.n_packages
            if any(m <= 0 for m in self.package_masses):
                raise ContractError(f"package masses must be positive, got {self.package_masses}")

            # Per-package constants the observation can expose (3.38). Normalised
            # so a config change to absolute mass does not rescale the inputs:
            # mass by the heaviest package, crew by the team size.
            self._mass_norm = torch.tensor(
                self.package_masses, device=device, dtype=torch.float
            ) / float(max(self.package_masses))
            _crews = self.stiction_crews if self.stiction_crews is not None else [0] * self.n_packages
            self._crew_norm = torch.tensor(
                _crews, device=device, dtype=torch.float
            ) / float(self.n_agents)

            # agent_u_multiplier is a scalar (every agent identical) OR a per-agent
            # sequence. This is the symmetry that matters most: with identical agents,
            # agent i and agent j are interchangeable, so the grouping {1,2}|{3,4} is
            # isomorphic to {1,3}|{2,4} and only the group SIZES carry information.
            # Heterogeneous strengths make "put the two strong agents on the heavy
            # package" a specific assignment that no constant matrix can express and
            # that position alone does not determine.
            if isinstance(self.agent_u_multiplier, (list, tuple)):
                if len(self.agent_u_multiplier) != self.n_agents:
                    raise ContractError(
                        f"agent_u_multiplier has {len(self.agent_u_multiplier)} entries, "
                        f"need one per agent (n_agents={self.n_agents})"
                    )
                self.agent_strengths = [float(u) for u in self.agent_u_multiplier]
            else:
                self.agent_strengths = [float(self.agent_u_multiplier)] * self.n_agents
            if any(u <= 0 for u in self.agent_strengths):
                raise ContractError(f"agent strengths must be positive, got {self.agent_strengths}")

            # The env's own random stream: layouts and respawns depend only on this
            # seed, never on how much of torch's global RNG the networks have used.
            self._rng = torch.Generator(device=device)
            self._rng.manual_seed(env_seed)

            self.world_semidim = 1.0
            self.half_extents = (self.package_length / 2, self.package_width / 2)
            self.pkg_circum = (self.half_extents[0] ** 2 + self.half_extents[1] ** 2) ** 0.5
            # stand this far behind a package centre: half-size + agent radius (= the dribble heuristic's)
            self.hit_offset = float(hit_offset) if hit_offset is not None else max(self.half_extents) + self.agent_radius
            pad = 2 * self.agent_radius + max(self.package_length, self.package_width)

            world = World(
                batch_dim,
                device,
                x_semidim=self.world_semidim + pad,
                y_semidim=self.world_semidim + pad,
            )
            for i in range(self.n_agents):
                world.add_agent(
                    Agent(
                        name=f"agent_{i}",
                        shape=Sphere(self.agent_radius),
                        u_multiplier=self.agent_strengths[i],
                    )
                )
            self.goal = Landmark(
                name="goal",
                collide=False,
                shape=Sphere(radius=self.goal_radius),
                color=Color.LIGHT_GREEN,
            )
            world.add_landmark(self.goal)
            self.packages = []
            for k in range(self.n_packages):
                pkg = Landmark(
                    name=f"package_{k}",
                    collide=True,
                    movable=True,
                    mass=self.package_masses[k],
                    linear_friction=self.package_friction,
                    max_speed=self.package_max_speed,
                    shape=Box(length=self.package_length, width=self.package_width),
                    color=Color.RED,
                )
                self.packages.append(pkg)
                world.add_landmark(pkg)

            e = batch_dim
            self.shaping = torch.zeros(e, self.n_packages, device=device)
            self.agent_shaping = torch.zeros(e, device=device)  # agent-positioning baseline (E,)
            self._parts = {k: torch.zeros(e, device=device) for k in ("package", "agent", "bonus", "collision")}
            self.delivered_total = torch.zeros(e, device=device)
            self.delivered_now = torch.zeros(e, device=device)
            self.delivered_mask = torch.zeros(e, self.n_packages, dtype=torch.bool, device=device)
            # active[k] goes False once package k is delivered and respawn is off.
            # An inactive package is parked outside the arena and must be invisible
            # to delivery detection, to shaping, and to contact labels.
            self.active = torch.ones(e, self.n_packages, dtype=torch.bool, device=device)
            self._step_t = torch.zeros(e, device=device)
            self._rew = torch.zeros(e, device=device)
            self._obs_all = torch.zeros(e, self.n_agents, self._obs_width(), device=device)
            return world

        # ------------------------------------------------- state accessors
        def agent_pos(self):
            return torch.stack([a.state.pos for a in self.world.agents], dim=1)  # (E,N,2)

        def agent_vel(self):
            return torch.stack([a.state.vel for a in self.world.agents], dim=1)

        def pkg_pos(self):
            return torch.stack([p.state.pos for p in self.packages], dim=1)  # (E,M,2)

        def pkg_vel(self):
            return torch.stack([p.state.vel for p in self.packages], dim=1)

        def pkg_rot(self):
            return torch.stack([p.state.rot.squeeze(-1) for p in self.packages], dim=1)  # (E,M)

        def goal_pos(self):
            return self.goal.state.pos  # (E,2)

        # --------------------------------------------------------- reset
        @contextmanager
        def _isolated_global_rng(self):
            """Run VMAS's spawner (which draws from torch's *global* RNG) on our stream.

            A seed is drawn from the env's own generator, torch's global RNG state is
            forked for the duration and restored afterwards, so the layout is a function
            of the env seed alone and the networks' random draws are left untouched.
            """
            seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self._rng,
                                     device=self._rng.device).item())
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                yield

        def reset_world_at(self, env_index: int | None = None):
            with self._isolated_global_rng():
                ScenarioUtils.spawn_entities_randomly(
                    self.world.agents,
                    self.world,
                    env_index,
                    min_dist_between_entities=self.agent_radius * 2,
                    x_bounds=(-self.world_semidim, self.world_semidim),
                    y_bounds=(-self.world_semidim, self.world_semidim),
                )
                occupied = self.agent_pos()
                if env_index is not None:
                    occupied = occupied[env_index].unsqueeze(0)
                ScenarioUtils.spawn_entities_randomly(
                    [self.goal] + self.packages,
                    self.world,
                    env_index,
                    min_dist_between_entities=self.pkg_circum + self.goal_radius + 0.01,
                    x_bounds=(-self.world_semidim, self.world_semidim),
                    y_bounds=(-self.world_semidim, self.world_semidim),
                    occupied_positions=occupied,
                )
            if self.spawn_radius is not None:
                self._place_packages_near_goal(env_index)
            dist = (self.pkg_pos() - self.goal_pos()[:, None, :]).norm(dim=-1)
            sel = slice(None) if env_index is None else env_index
            self.shaping[sel] = (dist * self.shaping_factor)[sel]
            self.agent_shaping[sel] = self._agent_potential()[sel]
            for part in self._parts.values():
                part[sel] = 0.0
            self.delivered_total[sel] = 0.0
            self.delivered_now[sel] = 0.0
            self.delivered_mask[sel] = False
            self.active[sel] = True
            self._step_t[sel] = 0.0
            self._rew[sel] = 0.0
            self._refresh_obs()

        # ------------------------------------------------- potentials, curriculum
        def _agent_potential(self):
            """``w2 * sum_i dist(agent_i, hit_i)`` per env (zeros when the term is off)."""
            if self.agent_shaping_factor == 0.0:
                return torch.zeros(self.world.batch_dim, device=self.world.device)
            ap = self.agent_pos()
            hit = hit_positions(ap, self.pkg_pos(), self.goal_pos(), self.hit_offset)
            return (ap - hit).norm(dim=-1).sum(-1) * self.agent_shaping_factor

        def _polar_candidates(self, shape, goal_b):
            """Uniform-by-area points in the ring ``[r_min, spawn_radius]`` around the goal: ``shape + (2,)``."""
            r_min = self.goal_radius + self.pkg_circum + 0.05
            r_max = max(self.spawn_radius, r_min + 0.02)
            u = torch.rand(*shape, 2, device=self.world.device, generator=self._rng)
            r = torch.sqrt(r_min**2 + u[..., 0] * (r_max**2 - r_min**2))
            th = u[..., 1] * (2 * math.pi)
            return goal_b + torch.stack([r * torch.cos(th), r * torch.sin(th)], dim=-1)

        def _place_packages_near_goal(self, env_index=None, tries: int = 32):
            """Curriculum reset: put every package in the ring around the goal, not overlapping each other."""
            e, m, dev = self.world.batch_dim, self.n_packages, self.world.device
            lim, goal = self.world_semidim, self.goal_pos()
            placed = torch.full((e, m, 2), float("inf"), device=dev)  # unplaced = infinitely far
            r_min = self.goal_radius + self.pkg_circum + 0.05
            sep = 2 * self.pkg_circum + 0.02
            fallbacks = torch.zeros(e, device=dev)
            for k in range(m):
                ring = self._polar_candidates((e, tries), goal[:, None, :])  # (E, R, 2)
                arena = (torch.rand(e, tries, 2, device=dev, generator=self._rng) * 2 - 1) * lim
                cand = torch.cat([ring, arena], dim=1)  # ring first; arena-wide spots only if the ring is full
                inside = (cand.abs() <= lim).all(-1)
                off_goal = (cand - goal[:, None, :]).norm(dim=-1) >= r_min
                d_oth = (cand[:, :, None, :] - placed[:, None, :, :]).norm(dim=-1)  # (E, 2R, M)
                ok = inside & off_goal & (d_oth >= sep).all(-1)
                first = ok.int().argmax(-1)  # first valid candidate (0 if none: very rare)
                fallbacks += (first >= tries).float()  # ring was full: used an arena-wide spot
                pick = torch.gather(cand, 1, first[:, None, None].expand(e, 1, 2)).squeeze(1)
                placed[:, k] = pick.clamp(-lim, lim)
            self.spawn_fallbacks = fallbacks
            for k, p in enumerate(self.packages):
                if env_index is None:
                    p.set_pos(placed[:, k], batch_index=None)
                else:
                    p.set_pos(placed[env_index, k], batch_index=env_index)

        # ------------------------------------------------------ game logic
        def post_step(self):
            g = self.shaping_gamma
            pkg, goal = self.pkg_pos(), self.goal_pos()
            dist = (pkg - goal[:, None, :]).norm(dim=-1)  # (E,M)
            # An inactive package contributes NOTHING to the potential. Freezing
            # its term is not enough: with shaping_gamma < 1 a frozen-but-nonzero
            # term drips (1-g)*shaping_k every step forever -- free income for
            # having delivered something. Both sides must be zeroed.
            shaping = dist * self.shaping_factor * self.active.float()
            r_pkg = (self.shaping - g * shaping).sum(-1)  # Phi(s') - Phi(s), Phi = -shaping
            a_pot = self._agent_potential()  # (E,), pre-respawn state
            r_agent = self.agent_shaping - g * a_pot
            # Parked packages sit outside the arena, but gate on `active` anyway
            # so a delivery can never be double-counted.
            delivered = on_goal(pkg, goal, self.goal_radius) & self.active  # (E,M) bool
            n_del = delivered.sum(-1).float()

            ap = self.agent_pos()
            d = (ap[:, :, None, :] - ap[:, None, :, :]).norm(dim=-1)  # (E,N,N)
            eye = torch.eye(self.n_agents, dtype=torch.bool, device=d.device)
            n_coll = ((d < 2 * self.agent_radius) & ~eye).sum((1, 2)).float() / 2

            if self.delivery_bonus_mass_scaled:
                mv = torch.tensor(self.package_masses, device=delivered.device,
                                  dtype=torch.float)
                paid = (delivered.float() * mv).sum(-1) / float(mv.mean())
            else:
                paid = n_del
            # Decay applies to the BONUS only, never to shaping, which must stay a
            # clean potential (otherwise it is no longer telescoping).
            if self.delivery_decay_floor is not None:
                T_lim = float(getattr(self, "episode_limit", 0) or 1)
                f = self.delivery_decay_floor
                paid = paid * (f + (1.0 - f) * (1.0 - (self._step_t / T_lim).clamp(0.0, 1.0)))
            bonus, coll = self.delivery_bonus * paid, -self.collision_penalty * n_coll
            self._rew = r_pkg + r_agent + bonus + coll
            self._parts = {"package": r_pkg, "agent": r_agent, "bonus": bonus, "collision": coll}
            self.shaping = shaping
            self.agent_shaping = a_pot
            self.delivered_now = n_del
            self.delivered_mask = delivered.clone()  # (E, M): package k <-> gt label k + 1
            self.delivered_total = self.delivered_total + n_del

            self._step_t = self._step_t + 1.0
            if bool(delivered.any()):
                if self.package_respawn:
                    self._respawn(delivered)
                else:
                    self._park(delivered)
                # the teleport moves every hit position: re-baseline so it earns or costs nothing
                self.agent_shaping = torch.where(delivered.any(-1), self._agent_potential(), self.agent_shaping)
            self._refresh_obs()

        def _park(self, delivered):
            """Retire delivered packages: park them outside the arena for good.

            VMAS cannot delete entities mid-episode, so "removed" means parked
            where no agent can reach and flagged inactive. Three things then treat
            it as gone: delivery detection (gated on ``active`` in post_step), the
            shaping potential (zeroed on BOTH sides, here and there), and contact
            labels (nothing is within contact_threshold of a body 3 semidims out,
            so ``gt_coalitions`` falls out for free).

            3 semidims, not 10: the parked position still enters the state vector
            raw, and feeding a network coordinates an order of magnitude outside
            its training range invites trouble. Agents are clamped to +/-1 semidim,
            so 3x is already unreachable.
            """
            lim = self.world_semidim
            far = torch.tensor([3.0 * lim, 3.0 * lim], device=delivered.device)
            for k, pk in enumerate(self.packages):
                hit = delivered[:, k : k + 1]                     # (E,1)
                pk.set_pos(torch.where(hit, far.expand_as(pk.state.pos), pk.state.pos),
                           batch_index=None)
                pk.set_vel(torch.where(hit, torch.zeros_like(pk.state.vel), pk.state.vel),
                           batch_index=None)
            self.active = self.active & ~delivered
            # Re-baseline: zero the potential term for everything now inactive so
            # the next step's (self.shaping - g*shaping) contributes exactly 0.
            self.shaping = torch.where(self.active, self.shaping,
                                       torch.zeros_like(self.shaping))

        def _respawn(self, delivered, tries: int = 16):
            """Move delivered packages to random valid spots; zero their motion."""
            e, m = delivered.shape
            dev = delivered.device
            lim = self.world_semidim
            if self.spawn_radius is not None:
                tries = max(tries, 32)  # a ring is a tighter target than the whole arena
            pkg, goal = self.pkg_pos(), self.goal_pos()
            if self.spawn_radius is None:
                cand = (torch.rand(e, m, tries, 2, device=dev, generator=self._rng) * 2 - 1) * lim
            else:
                cand = self._polar_candidates((e, m, tries), goal[:, None, None, :])
            d_goal = (cand - goal[:, None, None, :]).norm(dim=-1)  # (E,M,R)
            d_oth = (cand[:, :, :, None, :] - pkg[:, None, None, :, :]).norm(dim=-1)  # (E,M,R,M)
            self_mask = torch.eye(m, dtype=torch.bool, device=dev)[None, :, None, :]
            ok_oth = ((d_oth >= 2 * self.pkg_circum + 0.02) | self_mask).all(-1)
            ok = (d_goal >= self.goal_radius + self.pkg_circum + 0.05) & ok_oth & (cand.abs() <= lim).all(-1)
            first = ok.int().argmax(-1)  # first valid candidate (0 if none: rare)
            new = torch.gather(cand, 2, first[..., None, None].expand(e, m, 1, 2)).squeeze(2).clamp(-lim, lim)
            for k, p in enumerate(self.packages):
                hit = delivered[:, k : k + 1]  # (E,1)
                p.set_pos(torch.where(hit, new[:, k], p.state.pos), batch_index=None)
                p.set_vel(torch.where(hit, torch.zeros_like(p.state.vel), p.state.vel), batch_index=None)
                p.set_rot(torch.where(hit, torch.zeros_like(p.state.rot), p.state.rot), batch_index=None)
                p.set_ang_vel(
                    torch.where(hit, torch.zeros_like(p.state.ang_vel), p.state.ang_vel),
                    batch_index=None,
                )
            newdist = (self.pkg_pos() - goal[:, None, :]).norm(dim=-1) * self.shaping_factor
            self.shaping = torch.where(delivered, newdist, self.shaping)

        # ----------------------------------------------- obs / reward / info
        def _nearest_k(self, ap):
            pkg = self.pkg_pos()
            d = (ap[:, :, None, :] - pkg[:, None, :, :]).norm(dim=-1)  # (E,N,M)
            idx = d.topk(self.obs_k, dim=-1, largest=False).indices  # (E,N,k)
            return pkg, idx

        def _obs_width(self):
            return obs_dim_for(
                self.obs_k,
                n_packages=self.n_packages,
                n_agents=self.n_agents,
                package_attrs=self.obs_package_attrs,
                crew_count=self.obs_crew_count,
                all_packages=self.obs_all_packages,
                other_agents=self.obs_other_agents,
            )

        def contact_counts(self):
            """(E, M) float: how many agents are touching each package right now.

            Derived from the same ``contact_labels`` the stiction rule and the
            oracle provider use, so the three can never disagree about who is on
            what.
            """
            labels = self.gt_coalitions()  # (E,N): 0 = touching nothing, k+1 = package k
            return torch.stack(
                [(labels == (k + 1)).sum(dim=-1) for k in range(self.n_packages)], dim=-1
            ).float()

        def _refresh_obs(self):
            ap, av = self.agent_pos(), self.agent_vel()
            pkg, pv, goal = self.pkg_pos(), self.pkg_vel(), self.goal_pos()
            e, n = ap.shape[0], ap.shape[1]

            if self.obs_all_packages:
                # Fixed index order: package j is always observation slot j, so an
                # agent can learn something about a SPECIFIC package. The default
                # path sorts by distance and has no stable identity at all.
                k = self.n_packages
                idx = torch.arange(k, device=ap.device)[None, None].expand(e, n, k)
            else:
                _, idx = self._nearest_k(ap)
                k = idx.shape[-1]

            take = lambda t: torch.gather(  # noqa: E731
                t[:, None].expand(e, n, t.shape[1], 2), 2, idx[..., None].expand(e, n, k, 2)
            )
            pp, vv = take(pkg), take(pv)  # (E,N,k,2)
            feats = [pp - ap[:, :, None, :], pp - goal[:, None, None, :], vv]

            if self.obs_package_attrs:
                crew = self._crew_norm[None, None, :].expand(e, n, self.n_packages)
                mass = self._mass_norm[None, None, :].expand(e, n, self.n_packages)
                feats.append(torch.gather(crew, 2, idx)[..., None])
                feats.append(torch.gather(mass, 2, idx)[..., None])
            if self.obs_crew_count:
                cnt = (self.contact_counts() / float(self.n_agents))[:, None, :]
                feats.append(torch.gather(cnt.expand(e, n, self.n_packages), 2, idx)[..., None])

            parts = [ap, av, torch.cat(feats, dim=-1).reshape(e, n, -1)]

            if self.obs_other_agents:
                # Every OTHER agent, in fixed index order (SMAC's ally block).
                # rel_p[:, i, j] is agent j seen from agent i.
                rel_p = ap[:, None, :, :] - ap[:, :, None, :]
                rel_v = av[:, None, :, :] - av[:, :, None, :]
                off_diag = ~torch.eye(n, dtype=torch.bool, device=ap.device)
                rel_p = rel_p[:, off_diag].reshape(e, n, n - 1, 2)
                rel_v = rel_v[:, off_diag].reshape(e, n, n - 1, 2)
                parts.append(torch.cat([rel_p, rel_v], dim=-1).reshape(e, n, -1))

            self._obs_all = torch.cat(parts, dim=-1)

        def observation(self, agent):
            return self._obs_all[:, self.world.agents.index(agent)]

        def reward(self, agent):
            return self._rew

        def done(self):
            return torch.zeros(self.world.batch_dim, dtype=torch.bool, device=self.world.device)

        # ------------------------------------------------- batch-key helpers
        def global_state(self):
            e = self.world.batch_dim
            return torch.cat(
                [
                    self.agent_pos().reshape(e, -1),
                    self.agent_vel().reshape(e, -1),
                    self.pkg_pos().reshape(e, -1),
                    self.pkg_vel().reshape(e, -1),
                    self.goal_pos(),
                ],
                dim=-1,
            )

        def agent_features(self):
            """x: position(2), velocity(2), offset to nearest package(2), distance(1),
            and -- when the 3.38 flags are on -- that package's required crew,
            its mass, and how many agents are on it.

            The graph net that produces ``S`` sees only this and ``sg(h)``. Until
            the extra channels exist it cannot group agents by a package's crew
            requirement, because it has never been shown one.
            """
            ap, av = self.agent_pos(), self.agent_vel()
            pkg, idx = self._nearest_k(ap)
            nearest = idx[..., 0]  # (E,N)
            e, n = nearest.shape
            tgt = torch.gather(pkg[:, None].expand(e, n, pkg.shape[1], 2), 2,
                               nearest[..., None, None].expand(e, n, 1, 2)).squeeze(2)
            off = tgt - ap
            out = [ap, av, off, off.norm(dim=-1, keepdim=True)]
            if self.obs_package_attrs:
                out.append(self._crew_norm[nearest][..., None])
                out.append(self._mass_norm[nearest][..., None])
            if self.obs_crew_count:
                cnt = self.contact_counts() / float(self.n_agents)  # (E,M)
                out.append(torch.gather(cnt, 1, nearest)[..., None])
            return torch.cat(out, dim=-1)

        def gt_coalitions(self):
            return contact_labels(
                self.agent_pos(),
                self.pkg_pos(),
                self.pkg_rot(),
                half_extents=self.half_extents,
                agent_radius=self.agent_radius,
                threshold=self.contact_threshold,
            )

    return TransportScenario


class TransportEnv:
    """Thin wrapper turning the VMAS env into contract-shaped step dicts."""

    def __init__(
        self,
        spec: EnvSpec,
        *,
        num_envs: int = 128,
        device: str = "cpu",
        seed: int = 0,
        **physics: Any,
    ) -> None:
        import torch
        import vmas

        self.spec = spec
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self._torch = torch
        want_obs, want_x = obs_dims_from_physics(physics, spec.n_agents, spec.n_packages)
        if spec.obs_dim != want_obs:
            flags = [f for f in OBS_FLAGS if physics.get(f)]
            raise ContractError(
                f"obs_dim must be {want_obs} for obs_k_packages="
                f"{physics.get('obs_k_packages', 2)} and flags {flags or 'none'}, "
                f"got {spec.obs_dim}"
            )
        if spec.state_dim != state_dim_for(spec.n_agents, spec.n_packages):
            raise ContractError(
                f"state_dim must be {state_dim_for(spec.n_agents, spec.n_packages)}, got {spec.state_dim}"
            )
        if spec.x_dim != want_x:
            raise ContractError(f"transport emits x_dim={want_x} for these obs flags, got {spec.x_dim}")
        if spec.n_actions != 5:
            raise ContractError(f"transport has 5 actions, got {spec.n_actions}")

        self.scenario: Any = _make_scenario_class()()
        self._env = vmas.make_env(
            scenario=self.scenario,
            num_envs=self.num_envs,
            device=str(self.device),
            continuous_actions=False,
            max_steps=None,  # the wrapper owns the time limit
            seed=None,  # VMAS would reseed torch's GLOBAL RNG; the scenario keeps its own stream
            env_seed=seed,
            n_agents=spec.n_agents,
            n_packages=spec.n_packages,
            **physics,
        )
        # The scenario computes the decayed bonus but only the wrapper knows T.
        self.scenario.episode_limit = int(spec.episode_limit)
        self._action_table = torch.tensor(_VMAS_FLAT_ACTION, dtype=torch.long, device=self.device)
        self._t = 0

    # ------------------------------------------------------------------
    def _data(self) -> dict[str, Any]:
        sc, torch = self.scenario, self._torch
        e = self.num_envs
        return {
            "obs": sc._obs_all.clone(),
            "state": sc.global_state(),
            "positions": sc.agent_pos(),
            "agent_features": sc.agent_features(),
            "avail_actions": torch.ones(e, self.spec.n_agents, self.spec.n_actions,
                                        device=self.device),
            "gt_coalitions": sc.gt_coalitions(),
        }

    def set_package_spawn_radius(self, radius: float | None) -> None:
        """Curriculum: spawn packages within ``radius`` of the goal (``None`` = anywhere in the arena).

        Takes effect at the next reset or respawn. Call it on the TRAINING env only; the evaluation
        env must stay at full difficulty or its returns are not comparable across methods.
        """
        if radius is not None and radius <= 0:
            raise ContractError(f"radius must be positive or None, got {radius}")
        self.scenario.spawn_radius = None if radius is None else float(radius)

    @property
    def package_spawn_radius(self) -> float | None:
        return self.scenario.spawn_radius

    @property
    def curriculum_fallbacks(self) -> Any:
        """``(E,)`` count, at the last reset, of packages the ring around the goal had no room for."""
        return self.scenario.spawn_fallbacks.clone()

    def reset(self) -> dict[str, Any]:
        self._env.reset()
        self._t = 0
        return self._data()

    def step(self, actions: Any):
        """``actions``: ``(E, N)`` ints in ``[0, 4]``. Returns ``(data, reward, done, info)``."""
        torch = self._torch
        if self._t >= self.spec.episode_limit:
            raise RuntimeError("episode is over; call reset()")
        a = torch.as_tensor(actions, device=self.device).long()
        if a.shape != (self.num_envs, self.spec.n_agents):
            raise ValueError(f"actions must be {(self.num_envs, self.spec.n_agents)}, got {tuple(a.shape)}")
        if int(a.min()) < 0 or int(a.max()) >= self.spec.n_actions:
            raise ValueError("actions out of range [0, 4]")
        flat = self._action_table[a]  # (E, N)
        sc = self.scenario
        # STICTION: snapshot before the step so an under-crewed package can be put
        # back exactly where it was. Zeroing velocity alone is not enough -- the
        # integrator has already advanced the position by the time we see it.
        stic = getattr(sc, "stiction_crews", None)
        if stic is not None:
            prev_pos = [pk.state.pos.clone() for pk in sc.packages]
            prev_vel = [pk.state.vel.clone() for pk in sc.packages]
        self._env.step([flat[:, i : i + 1] for i in range(self.spec.n_agents)])
        if stic is not None:
            # gt_coalitions is (E, N): 0 = touching nothing, k+1 = touching package k.
            labels = sc.gt_coalitions()
            # A package DELIVERED this step was just teleported away by _respawn.
            # Reverting it would drop it back on the goal, where it is re-counted
            # as delivered every subsequent step -- an infinite delivery farm that
            # produced 365 deliveries per 400-step episode before this guard.
            just_delivered = sc.delivered_mask                # (E,M) bool, this step
            for k, pk in enumerate(sc.packages):
                need = stic[k]
                if need <= 1:
                    continue  # a crew of 1 is no constraint; skip the work
                crew = (labels == (k + 1)).sum(dim=-1)        # (E,) agents in contact
                # `active` is required: a package parked on an EARLIER step has
                # crew 0 < need and just_delivered False, so without it the revert
                # path fires every step for the rest of the episode.
                stuck = ((crew < need) & ~just_delivered[:, k] & sc.active[:, k])[:, None]
                pk.state.pos = torch.where(stuck, prev_pos[k], pk.state.pos)
                pk.state.vel = torch.where(stuck, torch.zeros_like(prev_vel[k]), pk.state.vel)
        self._t += 1

        done_flag = self._t >= self.spec.episode_limit
        done = torch.full((self.num_envs, 1), float(done_flag), device=self.device)
        info = {
            "delivered_now": sc.delivered_now.clone(),
            "delivered_total": sc.delivered_total.clone(),
            "delivered_mask": sc.delivered_mask.clone(),  # (E, M) bool; True at k = package k delivered
            "active": sc.active.clone(),  # (E, M) bool; False once retired (respawn off)
            "truncated": done.clone(),  # time limit only: bootstrap-vs-terminal is the loop's call
            # the reward split into its terms; they sum to the reward. (E,) each.
            "reward_package": sc._parts["package"].clone(),
            "reward_agent": sc._parts["agent"].clone(),
            "reward_bonus": sc._parts["bonus"].clone(),
            "reward_collision": sc._parts["collision"].clone(),
        }
        return self._data(), sc._rew.clone().unsqueeze(-1), done, info


def rollout_to_batch(env: TransportEnv, horizon: int, action_fn=None) -> dict[str, Any]:
    """Run ``horizon`` steps and pack them in the contract's T / T+1 layout.

    Every env contributes one episode (B = num_envs), all fully unmasked.
    Used by the tests and as the reference for the replay buffer's packing.
    """
    import torch

    spec = env.spec
    if action_fn is None:
        action_fn = lambda d: torch.randint(  # noqa: E731
            0, spec.n_actions, (env.num_envs, spec.n_agents), device=env.device
        )
    data = env.reset()
    obs_like = {k: [v] for k, v in data.items() if k != "gt_coalitions"}
    gt, acts, rews, dones = [data["gt_coalitions"]], [], [], []
    for _ in range(horizon):
        a = action_fn(data)
        data, r, d, _ = env.step(a)
        acts.append(a[..., None])
        rews.append(r)
        dones.append(d)
        for k in obs_like:
            obs_like[k].append(data[k])
        gt.append(data["gt_coalitions"])
    batch = {k: torch.stack(v, dim=1) for k, v in obs_like.items()}  # (B, T+1, ...)
    batch["actions"] = torch.stack(acts, dim=1)
    batch["gt_coalitions"] = torch.stack(gt, dim=1)  # (B, T+1, N): observation-like, like the other state keys
    batch["rewards"] = torch.stack(rews, dim=1)
    batch["dones"] = torch.stack(dones, dim=1)
    batch["mask"] = torch.ones_like(batch["rewards"])
    return batch


def __getattr__(name: str):
    # ``TransportScenario`` is built on first access so imports stay torch-free.
    if name == "TransportScenario":
        return _make_scenario_class()
    raise AttributeError(name)
