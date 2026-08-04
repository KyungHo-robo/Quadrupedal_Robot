import os
import gym
from gym import spaces
import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import math

env_name = "quadruped_robot-v0"
xml_path = 'mini_cheetah/mini_cheetah/xml/scene_mjx.xml'
button_left = False
button_middle = False
button_right = False
lastx = 0
lasty = 0
scores, episodes = [], []
_overlay = {}

def add_overlay(gridpos, text1, text2):
    if gridpos not in _overlay:
        _overlay[gridpos] = ["", ""]
    _overlay[gridpos][0] += text1 + "\n"
    _overlay[gridpos][1] += text2 + "\n"

def create_overlay(model, data, episode, total_return, target_vx, vx, target_wz, wz):
    topleft = mj.mjtGridPos.mjGRID_TOPLEFT
    topright = mj.mjtGridPos.mjGRID_TOPRIGHT
    bottomleft = mj.mjtGridPos.mjGRID_BOTTOMLEFT
    bottomright = mj.mjtGridPos.mjGRID_BOTTOMRIGHT
    add_overlay(bottomleft, "episode", str(episode),)
    add_overlay(bottomleft, "Time", '%.2f' % data.time,)
    add_overlay(bottomleft, "reward", '%.2f' % total_return,)
    add_overlay(bottomleft, "target_xvel", '%.2f' % target_vx,)
    add_overlay(bottomleft, "xvel", '%.2f' % vx,)
    add_overlay(bottomleft, "target_xvel", '%.2f' % target_wz,)
    add_overlay(bottomleft, "xvel", '%.2f' % wz,)

def init_controller(model, data):
    pass

def controller(model, data):
    pass

def keyboard(window, key, scancode, act, mods):
    if act == glfw.PRESS and key == glfw.KEY_BACKSPACE:
        mj.mj_resetData(model, data)
        mj.mj_forward(model, data)

def mouse_button(window, button, act, mods):
    global button_left
    global button_middle
    global button_right

    button_left = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS)
    button_middle = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS)
    button_right = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS)
    glfw.get_cursor_pos(window)

def mouse_move(window, xpos, ypos):
    global lastx
    global lasty
    global button_left
    global button_middle
    global button_right
    dx = xpos - lastx
    dy = ypos - lasty
    lastx = xpos
    lasty = ypos

    if (not button_left) and (not button_middle) and (not button_right):
        return

    width, height = glfw.get_window_size(window)

    PRESS_LEFT_SHIFT = glfw.get_key(
        window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
    PRESS_RIGHT_SHIFT = glfw.get_key(
        window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
    mod_shift = (PRESS_LEFT_SHIFT or PRESS_RIGHT_SHIFT)

    if button_right:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_MOVE_H
        else:
            action = mj.mjtMouse.mjMOUSE_MOVE_V
    elif button_left:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_ROTATE_H
        else:
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
    else:
        action = mj.mjtMouse.mjMOUSE_ZOOM

    mj.mjv_moveCamera(model, action, dx/height,
                      dy/height, scene, cam)

def scroll(window, xoffset, yoffset):
    action = mj.mjtMouse.mjMOUSE_ZOOM
    mj.mjv_moveCamera(model, action, 0.0, -0.05 *
                      yoffset, scene, cam)

dirname = os.path.dirname(__file__)
abspath = os.path.join(dirname + "/" + xml_path)
xml_path = abspath

model = mj.MjModel.from_xml_path(xml_path)
model.actuator_gainprm[:, 0] = 35.0
model.actuator_biasprm[:, 1] = -35.0
model.dof_damping[6:] = 0.5239 
data = mj.MjData(model)
cam = mj.MjvCamera()
opt = mj.MjvOption()

init_controller(model, data)
mj.set_mjcb_control(controller)

glfw.init()
window = glfw.create_window(1200, 900, env_name, None, None)
glfw.make_context_current(window)
glfw.swap_interval(1)
mj.mjv_defaultCamera(cam)
mj.mjv_defaultOption(opt)
glfw.set_key_callback(window, keyboard)
glfw.set_cursor_pos_callback(window, mouse_move)
glfw.set_mouse_button_callback(window, mouse_button)
glfw.set_scroll_callback(window, scroll)
scene = mj.MjvScene(model, maxgeom=10000)
context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)
cam.azimuth = 90
cam.elevation = -30
cam.distance = 3
cam.lookat = np.array([0.0, 0, 0])


def quat_rotate_inverse(quat: np.ndarray, v: np.ndarray) -> float:
    w = quat[0]
    q_vec = quat[1:4]
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * w * 2.0
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c

class Quadruped_robot(gym.Env):

    def __init__(self):
        self.history_len = 15
        self.obs_history = np.zeros(31 * 15, dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(12,), dtype="float64")
        self.observation_space = spaces.Box(low=-10**2, high=10**2, shape=(31 * self.history_len,), dtype="float64")
        self.done = False
        self.rend = True
        self.action_scale = 0.3
        self.target_lin_vel_x = 0.0     # target linear velocity (vx_cmd)
        self.target_lin_vel_y = 0.0     # target linear velocity (vy_cmd)
        self.target_ang_vel = 0.0       # target angular velocity (wz_cmd)
        self.last_action = np.zeros(12) # for action rate penalty
        self.res = [0, 0.78, -1.53, 0, 0.78, -1.53, 0, 0.78, -1.53, 0, 0.78, -1.53]

    def step(self, action):
        for i in range(12):
            data.ctrl[i] = self.action_scale * action[i] + self.res[i]

        time_prev = data.time
        while (data.time - time_prev < 0.02):
            mj.mj_step(model, data)

        base_quat = data.qpos[3:7].copy()
        state1 = data.qvel[5] * 0.25 #yaw rate
        gravity_vec = np.array([0.0, 0.0, -1.0])
        state2 = quat_rotate_inverse(base_quat, gravity_vec).tolist() #projected_gravity
        state3 = [2.0 * self.target_lin_vel_x, 2.0 * self.target_lin_vel_y, 0.25 * self.target_ang_vel] #command
        state4 = [data.qpos[i] - self.res[i - 7] for i in range(7, 19)] #joint angles
        state5 = self.last_action.tolist() #last action

        state = np.concatenate(
            [[state1], state2, state3, state4, state5]
        ).astype(np.float32)
        state = np.clip(state, -100.0, 100.0)
        
        self.obs_history = np.concatenate([state, self.obs_history[:-31]])
        self.last_action = np.asarray(action, dtype=np.float32)

        if self.rend:
            viewport_width, viewport_height = glfw.get_framebuffer_size(window)
            viewport = mj.MjrRect(0, 0, viewport_width, viewport_height)
            mj.mjv_updateScene(model, data, opt, None, cam,
                               mj.mjtCatBit.mjCAT_ALL.value, scene)
            mj.mjr_render(viewport, scene, context)
            for gridpos, [t1, t2] in _overlay.items():
                mj.mjr_overlay(
                    mj.mjtFontScale.mjFONTSCALE_150, gridpos, viewport, t1, t2, context)
            glfw.swap_buffers(window)
            glfw.poll_events()

        if data.qpos[2] <= 0.15:
            self.done = True

        _overlay.clear()
        return self.obs_history.copy(), 0, self.done, {}

    def set_command(self, vx, vy, wz):
        self.target_lin_vel_x = vx
        self.target_lin_vel_y = vy
        self.target_ang_vel = wz

    def reset(self):
        self.done = False
        self.last_action = np.zeros(12)

        mj.mj_resetData(model, data)
        mj.mj_resetDataKeyframe(model, data, 0)
        mj.mj_forward(model, data)

        base_quat = data.qpos[3:7].copy()
        state1 = data.qvel[5] * 0.25 #yaw rate
        gravity_vec = np.array([0.0, 0.0, -1.0])
        state2 = quat_rotate_inverse(base_quat, gravity_vec).tolist() #projected_gravity
        state3 = [2.0 * self.target_lin_vel_x, 2.0 * self.target_lin_vel_y, 0.25 * self.target_ang_vel] #command
        state4 = [data.qpos[i] - self.res[i - 7] for i in range(7, 19)] #joint angles
        state5 = self.last_action.tolist() #last action

        state = np.concatenate(
            [[state1], state2, state3, state4, state5]
        ).astype(np.float32)
        state = np.clip(state, -100.0, 100.0)

        self.obs_history[:] = 0.0
        self.obs_history[:31] = state
        return self.obs_history.copy()