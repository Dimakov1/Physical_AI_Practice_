"""Проверка моделей в штатном MJX. Используется rollout_single_episode из inference.py."""
import csv
from pathlib import Path
import jax
import numpy as np
from mujoco_playground import registry
from inference import (ENV_NAME, build_runner, rollout_single_episode, _pos_err,
                       _box_pos, _target_pos, apply_mjx_overrides_to_playground_cfg)
from summarize import RUNS


def main():
    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    env = registry.load(ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    output = Path('results/mjx')
    output.mkdir(parents=True, exist_ok=True)
    for name in RUNS:
        folder = Path('logs') / name
        import time
        for attempt in range(240):
            if (folder/'elapsed.txt').exists(): break
            time.sleep(3)
        else: raise TimeoutError(name)
        ckpt = max(folder.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
        runner = build_runner(str(ckpt),'cpu')
        policy = runner.get_inference_policy(device='cpu')
        rows, points, poses, targets = [], [], [], []
        for i in range(10):
            traj, reward, lift, ok, error = rollout_single_episode(
                env, policy, jax.random.PRNGKey(42+i), cfg.episode_length,
                isinstance(env.observation_size,dict), reset, step)
            q = np.stack([np.asarray(s.data.qpos) for s in traj])
            poses.append(np.pad(q, ((0,151-len(q)),(0,0)),mode='edge'))
            targets.append(_target_pos(traj[0]))
            gaps = []
            for t,s in enumerate(traj[1:],1):
                g = np.array(s.data.site_xpos[env._gripper_site])
                gap = float(np.linalg.norm(np.array(s.data.xpos[env._obj_body])-g))
                gaps.append(gap)
                points.append([i+1,42+i,t,*_box_pos(s),*_target_pos(s),*g,gap,_pos_err(s)])
            rows.append([i+1,42+i,len(traj)-1,min(gaps),q[:,11].max(),error,int(lift),int(ok)])
            print(name, i+1, error, int(ok),flush=True)
        dest = output / name
        dest.mkdir(exist_ok=True)
        for file,header,values in [
                ('episodes','episode seed steps min_gap max_height final_error lift success',rows),
                ('trajectory','episode seed step x y z tx ty tz gx gy gz gap error',points)]:
            with (dest/(file+'.csv')).open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(header.split())
                w.writerows(values)
        np.savez_compressed(dest/'poses.npz',qpos=poses, targets=targets)


if __name__ == '__main__':
    main()
