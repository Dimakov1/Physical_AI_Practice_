"""Сверка наблюдений и награды CPU-адаптера с функциями Playground на одних состояниях."""
from types import SimpleNamespace
import numpy as np
import torch
from mujoco_playground import registry
from native import NativePanda


def test_native():
    env = registry.load('PandaPickCube')
    world = NativePanda(env, 3, 42, evaluation=True)
    torch.manual_seed(7)
    for k in range(150):
        before = world.reached.copy()
        obs, rewards, done, _ = world.step(torch.rand(3,8)*2-1)
        if k not in (0,1,7,30,75,149):
            continue
        for i,d in enumerate(world.ds):
            data = SimpleNamespace(qpos=d.qpos, qvel=d.qvel, site_xpos=d.site_xpos,
                site_xmat=d.site_xmat.reshape(-1,3,3), xpos=d.xpos, xmat=d.xmat.reshape(-1,3,3),
                ctrl=d.ctrl, sensordata=d.sensordata, mocap_quat=d.mocap_quat)
            info = {'target_pos':d.mocap_pos[0], 'reached_box':float(before[i])}
            expected = env._get_obs(data,info)
            np.testing.assert_allclose(obs['state'][i].numpy(),expected,atol=2e-6,rtol=2e-6)
            parts = env._get_reward(data,info)
            value = sum(float(v)*env._config.reward_config.scales[key] for key,v in parts.items())
            np.testing.assert_allclose(float(rewards[i]),value,atol=1e-5)
            assert int(info['reached_box']) == world.reached[i]
    assert done.all()
    print('OK: 18 состояний, 66 признаков, награда, reached_box, лимит 150 шагов')


if __name__ == '__main__':
    test_native()
