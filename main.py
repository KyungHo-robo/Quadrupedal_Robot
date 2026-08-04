import numpy as np
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
if not hasattr(np, 'float_'):
    np.float_ = np.float64
if not hasattr(np, 'int_'):
    np.int_ = np.int64
if not hasattr(np, 'object_'):
    pass

import gym
import pickle
from typing import Any, Literal, Mapping, Sequence, Tuple
from brax.training import distribution
from brax.training import networks
from brax.training import types
from brax.training.types import PRNGKey
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.acme import running_statistics
from brax.io import model as brax_model
import flax
from flax import linen
import jax
from quadruped_robot.envs import quadruped_robot_env
import numpy as np
import jax.numpy as jnp
from controller import joystick

"""
####################################
####################################
####################################
    읽어주세요.

    기존 pygame 관련된 내용을 -> coltroller/joystick을 통해 바로 불어오기 작업 필요
    추후 실질적인 로봇에서 돌아가는 코드입니다.

####################################
####################################
####################################
"""


env_name = 'quadruped_robot-v0'
env = gym.make(env_name)

'''with open("D:/wonhee/mini_cheetah_control/Mujoco_quadruped/model/mini_cheetah_quadruped_policy", "rb") as f:
    params = pickle.load(f)'''

observation_size = 465
action_size = 12

ppo_network = ppo_networks.make_ppo_networks(
    observation_size=observation_size,
    action_size=action_size,
    preprocess_observations_fn=running_statistics.normalize,
    policy_hidden_layer_sizes=(128, 128, 128, 128),
)

make_policy = ppo_networks.make_inference_fn(ppo_network)
params = brax_model.load_params("D:/wonhee/mini_cheetah_control/Mujoco_quadruped/model/mini_cheetah_quadruped_policy")
inference_fn = make_policy(params, deterministic=True)
jit_inference_fn = jax.jit(inference_fn)

rng = jax.random.PRNGKey(0)

left_y = -joystick.get_axis(1)
left_x = joystick.get_axis(0)
right_x = joystick.get_axis(3)

vx = left_y * 1.5
vy = left_x * 0.8
yaw = right_x * 0.7

vx = np.clip(vx, -0.6, 1.5)

env.set_command(vx, vy, yaw)
state = env.reset()

for _ in range(10000):
    pygame.event.pump()
    left_y = -joystick.get_axis(1)
    left_x = joystick.get_axis(0)
    right_x = joystick.get_axis(3)
    vx = left_y * 1.5
    vy = left_x * 0.8
    yaw = right_x * 0.7 
    vx = np.clip(vx, -0.6, 1.5)
    env.set_command(vx, vy, yaw)

    act_rng, rng = jax.random.split(rng)
    action, _ = jit_inference_fn(state, act_rng)
    state, rewards, done, info = env.step(action)
    if done:
        state = env.reset()