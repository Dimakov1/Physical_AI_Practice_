"""Десять детерминированных прогонов каждой политики в одной и той же среде."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from mujoco_playground import registry
from rsl_rl.runners import OnPolicyRunner
from config import ENV_NAME, build_runner_cfg
from inference import SUCCESS_THRESHOLD, GRASP_Z_THRESHOLD
from native import NativePanda

NAMES = ['baseline', 'max_iters_500', 'box_target_strong', 'qpos_strong', 'gripper_strong']


def evaluate(env, name, videos=False):
    path = Path('logs') / name
    checkpoint = max(path.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
    world = NativePanda(env, 10, 42, evaluation=True)
    runner = OnPolicyRunner(world, build_runner_cfg(66), None, device='cpu')
    runner.load(str(checkpoint), map_location='cpu')
    policy = runner.get_inference_policy(device='cpu')
    obs = world.get_observations()
    active = np.ones(10, dtype=bool)
    rows = []
    poses = []
    with torch.inference_mode():
        for step in range(1,151):
            obs, _, done, _ = world.step(policy(obs))
            for i in np.flatnonzero(active):
                d = world.ds[i]
                gap, z, error = world.stats[i,3:]
                assert np.isclose(error,np.linalg.norm(d.qpos[9:12]-d.mocap_pos[0]))
                rows.append([i+1, 42+i, step, *d.qpos[9:12], *d.mocap_pos[0], *d.site_xpos[world.site], gap, error])
                if done[i]:
                    active[i] = False
            if videos:
                poses.append(np.stack([d.qpos.copy() for d in world.ds]))
            if not active.any():
                break
    dest = Path('results') / name
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/'trajectory.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('episode seed step x y z tx ty tz gx gy gz gap error'.split())
        writer.writerows(rows)
    with (dest/'episodes.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('episode seed steps min_gap max_height final_error lift success'.split())
        for i in range(10):
            episode=np.array([r for r in rows if r[0]==i+1])
            z=max(episode[:,5])
            err=episode[-1,-1]
            writer.writerow([i+1,42+i,len(episode),min(episode[:,-2]),z,err,
                             int(z>GRASP_Z_THRESHOLD),int(err<SUCCESS_THRESHOLD)])
    if videos:
        np.savez_compressed(dest/'poses.npz',qpos=poses,targets=world.init[:,16:])
    print(name,checkpoint)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='*')
    args=parser.parse_args()
    env=registry.load(ENV_NAME)
    for name in args.names or NAMES:
        evaluate(env,name,True)
