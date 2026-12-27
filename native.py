"""Опциональный CPU-адаптер для PandaPickCube. Состояния старта берутся из Playground."""
import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np
import jax
import mujoco as mj
import torch
from tensordict import TensorDict


def make_step():
    lib = Path(mj.__file__).parent
    target = Path('libpanda.so').resolve()
    src = Path('native.c')
    if not target.exists() or target.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(['gcc', '-O3', '-fPIC', '-shared', '-fopenmp', src, '-I', lib/'include',
                        lib/'libmujoco.so.3.5.0', '-lm', '-o', target], check=True)
    fn = ct.CDLL(str(target)).step_batch
    fn.argtypes = [ct.c_void_p]*2 + [ct.c_int]*3 + [ct.c_void_p]*8 + [ct.c_int]
    fn.restype = None
    return fn


class NativePanda:
    device = torch.device('cpu')
    cfg = {}
    num_actions = 8
    max_episode_length = 150

    def __init__(self, env, n, seed, evaluation=False):
        self.fn = make_step()
        self.num_envs = n
        self.evaluation = evaluation
        self.model = m = env.mj_model
        assert (m.nq, m.nv, m.nu, m.nmocap) == (16,15,8,1)
        assert m.key('home').id == 0 and env.n_substeps == 4
        self.ds = [mj.MjData(m) for _ in range(n)]
        self.ptr = (ct.c_void_p*n)(*[d._address for d in self.ds])
        self.site = m.site('gripper').id
        self.box = m.body('box').id
        if evaluation:
            keys = np.array([jax.random.PRNGKey(seed+i) for i in range(n)])
        else:
            keys = jax.random.split(jax.random.split(jax.random.PRNGKey(seed))[0], n)
            keys = jax.vmap(jax.random.split)(keys)[:, 1]
        state = jax.vmap(env.reset)(keys)
        self.init = np.ascontiguousarray(np.column_stack([state.data.qpos, state.info['target_pos']]), dtype='d')
        self.first = np.array(state.obs, dtype='f', order='C')
        assert self.first.shape == (n,66)
        self.age = np.zeros(n, 'i')
        self.reached = np.zeros(n, 'i')
        s = env._config.reward_config.scales
        self.weights = np.array([s.gripper_box, s.box_target, s.no_floor_collision, s.robot_target_qpos], 'd')
        for d, row in zip(self.ds,self.init):
            mj.mj_resetDataKeyframe(m,d,0)
            d.qpos[:] = row[:16]
            d.mocap_pos[0] = row[16:]

    def pack(self, obs):
        return TensorDict({'state':torch.from_numpy(obs)}, batch_size=[self.num_envs])

    def get_observations(self):
        return self.pack(self.first)

    def step(self, action):
        a = action.detach().contiguous().numpy()
        assert a.shape == (self.num_envs,8) and a.dtype == np.float32
        obs = np.empty_like(self.first)
        res = np.empty((self.num_envs,6),'f')
        self.fn(self.model._address,self.ptr,self.num_envs,self.site,self.box,
                *[x.ctypes.data for x in (a,obs,res,self.weights,self.age,self.reached,self.init,self.first)],
                int(not self.evaluation))
        self.stats = res
        reward, done, timeout = torch.from_numpy(res[:,:3].T.copy())
        return self.pack(obs), reward, done, {'time_outs':timeout}
