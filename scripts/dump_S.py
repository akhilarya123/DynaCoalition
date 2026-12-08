"""Dump the real soft membership matrix S from a trained checkpoint."""
import sys, json
from pathlib import Path
import numpy as np, torch, yaml
from dc.contracts import resolve
from dc.seeding import set_seed
from dc.train.config import spec_from_config
from dc.train.loop import Trainer

out = {}
for run_dir in sys.argv[1:]:
    run = Path(run_dir); cfg = yaml.safe_load((run / "config.yaml").read_text())
    seed = int(cfg.get("seed", 0)); set_seed(seed)
    spec = spec_from_config(cfg)
    physics = dict((cfg.get("env") or {}).get("physics") or {})
    EnvClass = resolve((cfg.get("env") or {}).get("target", "dc.envs.transport:TransportEnv"))
    env = EnvClass(spec, num_envs=8, device="cpu", seed=seed + 10_000, **physics)
    tmp = Path("/tmp/claude-1000/s/784656142207/scratchpad/sdump")
    tr = Trainer(cfg, spec, env, eval_env=env, device=torch.device("cpu"), run_root=str(tmp))
    st = torch.load(run / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    tr.agent.load_state_dict(st["agent"]); tr.mixer.load_state_dict(st["mixer"])
    tr.agent.eval(); tr.mixer.eval()
    with torch.no_grad():
        b, _ = tr.rollout(env, epsilon=0.0)
        q, h = tr.agent(b["obs"])
        qs = q[:, :-1].gather(-1, b["actions"]).squeeze(-1)
        _, S, _ = tr.mixer(qs, h[:, :-1], b["agent_features"][:, :-1], b["state"][:, :-1],
                           b["positions"][:, :-1], gt=b["gt_coalitions"][:, :-1],
                           mask=b["mask"], temperature=0.5)
    S = S.detach().cpu().numpy()                       # (E, T, N, K+1)
    gt = b["gt_coalitions"].cpu().numpy()[:, :-1]      # (E, T, N); 0 = touching nothing
    ncon = (gt > 0).sum(-1)
    e, t = np.unravel_index(int(np.argmax(ncon)), ncon.shape)   # busiest moment
    algo = cfg.get("name", run.name)
    out[algo] = {"snapshot": S[e, t].tolist(),
                 "mean": S.reshape(-1, S.shape[-2], S.shape[-1]).mean(0).tolist(),
                 "max_row": float(S.max(-1).mean()), "step": int(st.get("env_step", 0))}
    print(f"{algo:10s} step={out[algo]['step']:,}  mean max-membership={out[algo]['max_row']:.3f}")
    print(np.round(S[e, t], 2))
Path("results/probe_v4_b25/_derived").mkdir(parents=True, exist_ok=True)
Path("results/probe_v4_b25/_derived/S_matrices.json").write_text(json.dumps(out, indent=1))
print("\nsaved results/probe_v4_b25/_derived/S_matrices.json")
