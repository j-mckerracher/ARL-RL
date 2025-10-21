import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

from pysc2.env import sc2_env
from pysc2.lib import features, actions
from pysc2.lib.actions import FUNCTIONS

import numpy as np
import random
from collections import namedtuple, deque
import os
import json
import logging
import matplotlib.pyplot as plt
from absl import app
from datetime import datetime
# using torch.amp.GradScaler('cuda') for mixed precision
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

# ==============================
# Config (Updated Action Space)
# ==============================
class Config:
    SAVE_PATH = "/depot/sbagchi/data/preeti/RL/FindAndDefeatZerglings/results_split_advanced"
    LOG_DIR = "/depot/sbagchi/data/josh/RL/FindAndDefeatZerglings/logs"
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Stage E1/E2 flags
    USE_DOUBLE_DQN = True
    USE_DUELING_DQN = True  # E2: enable dueling on non-spatial head
    LR_SCHEDULER = "cosine"  # options: "none", "cosine", "step"
    SCHEDULER_TMAX = None     # defaults to NUM_EPISODES when None
    MIN_LR = 1e-6
    STEP_LR_STEP_SIZE = 1000
    STEP_LR_GAMMA = 0.5

    MAP_NAME = "FindAndDefeatZerglings"
    STEP_MUL = 8
    SCREEN_RESOLUTION = 64
    MINIMAP_RESOLUTION = 64

    START_EPISODE = 0
    NUM_EPISODES = 10000
    BATCH_SIZE = 32
    GAMMA = 0.99
    EPS_START = 0.95
    EPS_END = 0.05
    EPS_DECAY = 10000 
    TARGET_UPDATE_FREQ = 20
    LEARNING_RATE = 1e-4 
    REPLAY_MEMORY_SIZE = 10000

    NUM_TEST_EPISODES = 100

    ACTION_NO_OP = 0
    ACTION_SELECT_ARMY = 1
    ACTION_FORM_CONTROL_GROUPS = 2 # Macro to split army
    ACTION_SELECT_GROUP_1 = 3
    ACTION_SELECT_GROUP_2 = 4
    ACTION_ATTACK_SCREEN = 5
    NUM_ACTIONS = 6

    # Reward shaping
    REWARD_KILL_UNIT = 1.0
    REWARD_DESTROY_BUILDING = 5.0
    REWARD_MOVE_CLOSER = 0.05
    REWARD_PER_STEP = -0.001


# ==============================
# Env overrides (new)
# ==============================

def write_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def dump_effective_config(config: Config):
    # capture only uppercase attributes from Config as parameters
    keys = [k for k in dir(config) if k.isupper()]
    return {k: getattr(config, k) for k in keys}

def save_run_config(config: Config):
    os.makedirs(config.SAVE_PATH, exist_ok=True)
    cfg = dump_effective_config(config)
    env_snapshot = {k: v for k, v in os.environ.items()
                    if k.startswith('RL_') or k in ('SC2PATH', 'CUDA_VISIBLE_DEVICES', 'PYTORCH_CUDA_ALLOC_CONF')}
    meta = {
        'timestamp_utc': datetime.utcnow().isoformat() + 'Z',
        'config': cfg,
        'env': env_snapshot,
    }
    write_json(os.path.join(config.SAVE_PATH, 'config.json'), meta)


def resolve_run_id(config: Config):
    # Prefer explicit RL_RUN_ID; fallback to timestamp
    run_id = os.environ.get('RL_RUN_ID')
    if run_id and len(run_id) > 0:
        return run_id
    return datetime.utcnow().strftime('%Y%m%d_%H%M%S')


def setup_logging(config: Config):
    os.makedirs(config.LOG_DIR, exist_ok=True)
    run_id = resolve_run_id(config)
    logfile = os.path.join(config.LOG_DIR, f"{run_id}.log")
    logger = logging.getLogger()
    # Reset handlers to avoid duplicate logs if run multiple times in same process
    for h in list(logger.handlers):
        logger.removeHandler(h)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)sZ | %(levelname)s | %(message)s')
    fh = logging.FileHandler(logfile)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    logging.info(f"Logging initialized. Log file: {logfile}")
    return logfile

def override_from_env(config: Config):
    import os
    def get_env(name, cast, default):
        v = os.getenv(name)
        if v is None or v == "":
            return default
        try:
            return cast(v)
        except Exception:
            return default

    # Core training params
    config.SEED = get_env('RL_SEED', int, config.SEED)
    config.NUM_EPISODES = get_env('RL_NUM_EPISODES', int, config.NUM_EPISODES)
    config.START_EPISODE = get_env('RL_START_EPISODE', int, config.START_EPISODE)
    config.BATCH_SIZE = get_env('RL_BATCH_SIZE', int, config.BATCH_SIZE)
    config.GAMMA = get_env('RL_GAMMA', float, config.GAMMA)
    config.EPS_START = get_env('RL_EPS_START', float, config.EPS_START)
    config.EPS_END = get_env('RL_EPS_END', float, config.EPS_END)
    config.EPS_DECAY = get_env('RL_EPS_DECAY', int, config.EPS_DECAY)
    config.TARGET_UPDATE_FREQ = get_env('RL_TARGET_UPDATE_FREQ', int, config.TARGET_UPDATE_FREQ)
    config.LEARNING_RATE = get_env('RL_LEARNING_RATE', float, config.LEARNING_RATE)
    config.REPLAY_MEMORY_SIZE = get_env('RL_REPLAY_MEMORY_SIZE', int, config.REPLAY_MEMORY_SIZE)

    # Tests
    config.NUM_TEST_EPISODES = get_env('RL_NUM_TEST_EPISODES', int, config.NUM_TEST_EPISODES)

    # Env/obs params
    config.STEP_MUL = get_env('RL_STEP_MUL', int, config.STEP_MUL)
    config.SCREEN_RESOLUTION = get_env('RL_SCREEN_RES', int, config.SCREEN_RESOLUTION)
    config.MINIMAP_RESOLUTION = get_env('RL_MINIMAP_RES', int, config.MINIMAP_RESOLUTION)

    # Reward shaping
    config.REWARD_PER_STEP = get_env('RL_STEP_PENALTY', float, config.REWARD_PER_STEP)
    config.REWARD_MOVE_CLOSER = get_env('RL_MOVE_CLOSER_REWARD', float, config.REWARD_MOVE_CLOSER)
    config.REWARD_KILL_UNIT = get_env('RL_REWARD_KILL_UNIT', float, config.REWARD_KILL_UNIT)
    config.REWARD_DESTROY_BUILDING = get_env('RL_REWARD_DESTROY_BUILDING', float, config.REWARD_DESTROY_BUILDING)

    # Stage E1/E2 toggles (optional overrides)
    v = os.getenv('RL_USE_DOUBLE_DQN')
    if v is not None:
        config.USE_DOUBLE_DQN = str(v).lower() in ('1', 'true', 'yes', 'on')
    v = os.getenv('RL_USE_DUELING_DQN')
    if v is not None:
        config.USE_DUELING_DQN = str(v).lower() in ('1', 'true', 'yes', 'on')
    sched = os.getenv('RL_LR_SCHEDULER')
    if sched:
        config.LR_SCHEDULER = sched
    v = os.getenv('RL_SCHEDULER_TMAX')
    if v:
        try:
            config.SCHEDULER_TMAX = int(v)
        except Exception:
            pass
    config.MIN_LR = get_env('RL_MIN_LR', float, config.MIN_LR)
    config.STEP_LR_STEP_SIZE = get_env('RL_STEP_LR_STEP_SIZE', int, config.STEP_LR_STEP_SIZE)
    config.STEP_LR_GAMMA = get_env('RL_STEP_LR_GAMMA', float, config.STEP_LR_GAMMA)

    # I/O
    sp = os.getenv('RL_SAVE_PATH')
    if sp:
        config.SAVE_PATH = sp
    run_id = os.getenv('RL_RUN_ID')
    if run_id:
        config.SAVE_PATH = os.path.join(config.SAVE_PATH, run_id)
    log_dir = os.getenv('RL_LOG_DIR')
    if log_dir:
        config.LOG_DIR = log_dir


# ==============================
# Replay Memory (Unchanged)
# ==============================
Transition = namedtuple('Transition',
                        ('state_screen', 'state_minimap', 'state_non_spatial',
                         'action', 'action_xy', 'reward', 'next_state_screen',
                         'next_state_minimap', 'next_state_non_spatial', 'done'))

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


# ==============================
# Network (Unchanged)
# ==============================
class DQN(nn.Module):
    def __init__(self, screen_channels, minimap_channels, non_spatial_dim, num_actions, resolution, use_dueling=False):
        super(DQN, self).__init__()
        self.res = resolution
        self.use_dueling = use_dueling

        self.screen_conv = nn.Sequential(
            nn.Conv2d(screen_channels, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.minimap_conv = nn.Sequential(
            nn.Conv2d(minimap_channels, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.non_spatial_fc = nn.Sequential(
            nn.Linear(non_spatial_dim, 64),
            nn.ReLU(),
        )
        combined_size = (32 * self.res * self.res) + (32 * self.res * self.res) + 64
        self.combined_fc = nn.Sequential(
            nn.Linear(combined_size, 256),
            nn.ReLU()
        )

        if self.use_dueling:
            self.value_head = nn.Linear(256, 1)
            self.advantage_head = nn.Linear(256, num_actions)
        else:
            self.action_head = nn.Linear(256, num_actions)
        
        self.spatial_head = nn.Sequential(
            nn.Conv2d(32 + 32, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1)
        )

    def forward(self, screen, minimap, non_spatial):
        s = self.screen_conv(screen)
        m = self.minimap_conv(minimap)

        s_flat = s.view(screen.size(0), -1)
        m_flat = m.view(minimap.size(0), -1)
        ns_out = self.non_spatial_fc(non_spatial)
        combined = torch.cat((s_flat, m_flat, ns_out), dim=1)
        fc_out = self.combined_fc(combined)
        if self.use_dueling:
            v = self.value_head(fc_out)
            a = self.advantage_head(fc_out)
            action_q = v + (a - a.mean(dim=1, keepdim=True))
        else:
            action_q = self.action_head(fc_out)

        spatial_features = torch.cat((s, m), dim=1)
        spatial_q = self.spatial_head(spatial_features)

        return action_q, spatial_q.view(screen.size(0), -1)


# ==============================
# Utilities (Unchanged)
# ==============================
def shaped_reward(obs, prev_obs, config: Config):
    r = config.REWARD_PER_STEP
    if prev_obs is None:
        return r

    # unit kills
    killed_units = obs.observation.score_cumulative[5] - prev_obs.observation.score_cumulative[5]
    r += config.REWARD_KILL_UNIT * killed_units

    # building kills
    killed_buildings = obs.observation.score_cumulative[6] - prev_obs.observation.score_cumulative[6]
    r += config.REWARD_DESTROY_BUILDING * killed_buildings

    # move closer to enemy base (only if camera_position exists)
    if hasattr(obs.observation, "camera_position") and hasattr(prev_obs.observation, "camera_position"):
        cam_x, cam_y = obs.observation.camera_position
        dist_prev = np.linalg.norm(np.array(prev_obs.observation.camera_position) - np.array([63, 63]))
        dist_now = np.linalg.norm(np.array([cam_x, cam_y]) - np.array([63, 63]))
        r += config.REWARD_MOVE_CLOSER * (dist_prev - dist_now)

    return r


# ==============================
# Agent (Heavily Modified)
# ==============================
class DQNAgent:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        self.res = config.SCREEN_RESOLUTION

        self.feature_screen_channels = [
            features.SCREEN_FEATURES.player_relative.index,
            features.SCREEN_FEATURES.unit_type.index,
            features.SCREEN_FEATURES.unit_hit_points_ratio.index,
            features.SCREEN_FEATURES.selected.index
        ]
        self.feature_minimap_channels = [
            features.MINIMAP_FEATURES.player_relative.index,
            features.MINIMAP_FEATURES.camera.index
        ]
        self.non_spatial_dim = 11

        screen_channels = len(self.feature_screen_channels)
        minimap_channels = len(self.feature_minimap_channels)

        self.policy_net = DQN(screen_channels, minimap_channels, self.non_spatial_dim,
                              config.NUM_ACTIONS, self.res, use_dueling=getattr(config, 'USE_DUELING_DQN', False)).to(self.device)
        self.target_net = DQN(screen_channels, minimap_channels, self.non_spatial_dim,
                              config.NUM_ACTIONS, self.res, use_dueling=getattr(config, 'USE_DUELING_DQN', False)).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.LEARNING_RATE)
        self.memory = ReplayMemory(config.REPLAY_MEMORY_SIZE)
        self.steps_done = 0
        self.scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None
        
        # Force optimizer state initialization with a dummy backward pass
        # This preallocates Adam's momentum buffers to avoid OOM during first real step
        if torch.cuda.is_available():
            logging.info("Preallocating optimizer state to avoid OOM...")
            dummy_screen = torch.zeros(1, screen_channels, self.res, self.res, device=self.device)
            dummy_minimap = torch.zeros(1, minimap_channels, self.res, self.res, device=self.device)
            dummy_nonspatial = torch.zeros(1, self.non_spatial_dim, device=self.device)
            with torch.amp.autocast('cuda'):
                action_q_dummy, spatial_q_dummy = self.policy_net(dummy_screen, dummy_minimap, dummy_nonspatial)
            dummy_loss = action_q_dummy.sum() + spatial_q_dummy.sum()
            self.optimizer.zero_grad()
            dummy_loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            del dummy_screen, dummy_minimap, dummy_nonspatial, dummy_loss, action_q_dummy, spatial_q_dummy
            torch.cuda.empty_cache()
            logging.info("Optimizer state preallocation complete.")

        # LR Scheduler (Stage E1)
        self.scheduler = None
        if getattr(config, 'LR_SCHEDULER', 'none') and config.LR_SCHEDULER.lower() != 'none':
            if config.LR_SCHEDULER.lower() == 'cosine':
                tmax = config.SCHEDULER_TMAX or config.NUM_EPISODES
                self.scheduler = CosineAnnealingLR(self.optimizer, T_max=tmax, eta_min=config.MIN_LR)
            elif config.LR_SCHEDULER.lower() == 'step':
                self.scheduler = StepLR(self.optimizer, step_size=config.STEP_LR_STEP_SIZE, gamma=config.STEP_LR_GAMMA)

    def _preprocess_state(self, obs):
        if obs is None:
            screen = np.zeros((len(self.feature_screen_channels), self.res, self.res), dtype=np.float32)
            minimap = np.zeros((len(self.feature_minimap_channels), self.res, self.res), dtype=np.float32)
            non_spatial = np.zeros(self.non_spatial_dim, dtype=np.float32)
        else:
            screen = np.array(obs.observation.feature_screen, dtype=np.float32)[self.feature_screen_channels, :, :]
            minimap = np.array(obs.observation.feature_minimap, dtype=np.float32)[self.feature_minimap_channels, :, :]
            non_spatial = np.array(obs.observation.player, dtype=np.float32)
        return screen, minimap, non_spatial

    def _state_to_tensors(self, screen_np, minimap_np, non_spatial_np):
        return {
            'screen': torch.from_numpy(screen_np).unsqueeze(0).to(self.device),
            'minimap': torch.from_numpy(minimap_np).unsqueeze(0).to(self.device),
            'non_spatial': torch.from_numpy(non_spatial_np).unsqueeze(0).to(self.device)
        }

    def select_action(self, state_tensors, available_actions, is_testing=False):
        eps_threshold = self.config.EPS_END + (self.config.EPS_START - self.config.EPS_END) * \
                        np.exp(-1. * self.steps_done / self.config.EPS_DECAY)
        if not is_testing:
            self.steps_done += 1
    
        # Prioritize selecting army if we cannot attack yet
        if (actions.FUNCTIONS.Attack_screen.id not in available_actions) and \
           (actions.FUNCTIONS.select_army.id in available_actions):
            action = torch.tensor([[self.config.ACTION_SELECT_ARMY]], device=self.device, dtype=torch.long)
            spatial_arg = torch.tensor([[0]], device=self.device, dtype=torch.long)
            return action, spatial_arg

        # --- Exploration ---
        if not is_testing and random.random() < eps_threshold:
            # Sample from available actions only
            valid_actions = []
            if actions.FUNCTIONS.no_op.id in available_actions:
                valid_actions.append(self.config.ACTION_NO_OP)
            if actions.FUNCTIONS.select_army.id in available_actions:
                valid_actions.append(self.config.ACTION_SELECT_ARMY)
                valid_actions.append(self.config.ACTION_FORM_CONTROL_GROUPS)
            if 'RecallControlGroup' in actions.FUNCTIONS._func_dict and \
               actions.FUNCTIONS.RecallControlGroup.id in available_actions:
                valid_actions.append(self.config.ACTION_SELECT_GROUP_1)
                valid_actions.append(self.config.ACTION_SELECT_GROUP_2)
            if actions.FUNCTIONS.Attack_screen.id in available_actions:
                valid_actions.append(self.config.ACTION_ATTACK_SCREEN)

            # If any non-NO_OP exists, drop NO_OP from the sampling pool
            if any(a != self.config.ACTION_NO_OP for a in valid_actions):
                valid_actions = [a for a in valid_actions if a != self.config.ACTION_NO_OP]

            # fallback to no_op if nothing is available
            if not valid_actions:
                valid_actions = [self.config.ACTION_NO_OP]

            action_id = random.choice(valid_actions)
            action = torch.tensor([[action_id]], device=self.device, dtype=torch.long)
            spatial_arg = torch.tensor([[random.randrange(self.res**2)]], device=self.device, dtype=torch.long)
            return action, spatial_arg

        # --- Exploitation ---
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=(self.device.type == 'cuda')):
                action_q, spatial_q = self.policy_net(**state_tensors)

            q_masked = action_q.clone().squeeze(0)
            # Use a large negative that is safe under FP16 autocast to mask unavailable actions
            neg_large = -1e4 if q_masked.dtype == torch.float16 else -1e9
            mask = torch.full_like(q_masked, neg_large)

            # Only unmask actions that are available
            if actions.FUNCTIONS.no_op.id in available_actions:
                mask[self.config.ACTION_NO_OP] = 0
            if actions.FUNCTIONS.select_army.id in available_actions:
                mask[self.config.ACTION_SELECT_ARMY] = 0
                mask[self.config.ACTION_FORM_CONTROL_GROUPS] = 0
            if 'RecallControlGroup' in actions.FUNCTIONS._func_dict and \
               actions.FUNCTIONS.RecallControlGroup.id in available_actions:
                mask[self.config.ACTION_SELECT_GROUP_1] = 0
                mask[self.config.ACTION_SELECT_GROUP_2] = 0
            if actions.FUNCTIONS.Attack_screen.id in available_actions:
                mask[self.config.ACTION_ATTACK_SCREEN] = 0

            q_masked += mask

            # If NO_OP is available but any other meaningful action is also available, heavily penalize NO_OP
            if (actions.FUNCTIONS.no_op.id in available_actions) and (
                (actions.FUNCTIONS.select_army.id in available_actions) or
                (('RecallControlGroup' in actions.FUNCTIONS._func_dict) and (actions.FUNCTIONS.RecallControlGroup.id in available_actions)) or
                (actions.FUNCTIONS.Attack_screen.id in available_actions)
            ):
                q_masked[self.config.ACTION_NO_OP] = neg_large

            best_ns_q, best_ns_action_idx = q_masked.max(0)
            best_s_q, best_s_arg = spatial_q.max(1)

            # Decide if spatial or non-spatial action
            if best_ns_q >= best_s_q:
                action = best_ns_action_idx.view(1, 1)
                spatial_arg = torch.tensor([[0]], device=self.device, dtype=torch.long)
            else:
                action = torch.tensor([[self.config.ACTION_ATTACK_SCREEN]], device=self.device, dtype=torch.long)
                spatial_arg = best_s_arg.view(1, 1)

        return action, spatial_arg

    
    def _get_pysc2_action(self, action_id_tensor, xy_tensor, available_actions, obs):
        """
        Converts agent's chosen action and spatial arg into a safe PySC2 action list.
        """
        action_id = action_id_tensor.item()
        actions_list = []
        x, y = 0, 0
    
        # Handle spatial argument if the action requires it
        if action_id == self.config.ACTION_ATTACK_SCREEN:
            xy = xy_tensor.item()
            y = xy // self.res
            x = xy % self.res
    
        # NO_OP
        if action_id == self.config.ACTION_NO_OP:
            actions_list.append(actions.FUNCTIONS.no_op())
    
        # SELECT_ARMY
        elif action_id == self.config.ACTION_SELECT_ARMY:
            if actions.FUNCTIONS.select_army.id in available_actions:
                actions_list.append(actions.FUNCTIONS.select_army("select"))
    
        # FORM_CONTROL_GROUPS (macro: can be a select_rect)
        elif action_id == self.config.ACTION_FORM_CONTROL_GROUPS:
            if actions.FUNCTIONS.select_rect.id in available_actions:
                top_left = (0, 0)
                bottom_right = (self.res - 1, self.res // 2 - 1)
                actions_list.append(actions.FUNCTIONS.select_rect("select", top_left, bottom_right))
    
        # SELECT_GROUP_1 and SELECT_GROUP_2 via RecallControlGroup
        elif action_id in [self.config.ACTION_SELECT_GROUP_1, self.config.ACTION_SELECT_GROUP_2]:
            if 'RecallControlGroup' in actions.FUNCTIONS._func_dict and \
               actions.FUNCTIONS.RecallControlGroup.id in available_actions:
    
                group_id = 1 if action_id == self.config.ACTION_SELECT_GROUP_1 else 2
                actions_list.append(actions.FUNCTIONS.RecallControlGroup("select", group_id))
    
        # ATTACK_SCREEN
        elif action_id == self.config.ACTION_ATTACK_SCREEN:
            if actions.FUNCTIONS.Attack_screen.id in available_actions:
                actions_list.append(actions.FUNCTIONS.Attack_screen("now", (x, y)))
    
        # Fallback to no_op if nothing valid
        if not actions_list:
            actions_list.append(actions.FUNCTIONS.no_op())
    
        return actions_list

    
    
    def optimize_model(self):
        if len(self.memory) < self.config.BATCH_SIZE:
            return None

        transitions = self.memory.sample(self.config.BATCH_SIZE)
        batch = Transition(*zip(*transitions))

        state_screen_b = torch.from_numpy(np.array(batch.state_screen)).to(self.device)
        state_minimap_b = torch.from_numpy(np.array(batch.state_minimap)).to(self.device)
        state_non_spatial_b = torch.from_numpy(np.array(batch.state_non_spatial)).to(self.device)
        action_b = torch.cat(batch.action).to(self.device)
        action_xy_b = torch.cat(batch.action_xy).to(self.device)
        reward_b = torch.clamp(torch.cat(batch.reward).to(self.device), -5.0, 5.0)
        done_b = torch.tensor(batch.done, device=self.device, dtype=torch.bool)
        next_state_screen_b = torch.from_numpy(np.array(batch.next_state_screen)).to(self.device)
        next_state_minimap_b = torch.from_numpy(np.array(batch.next_state_minimap)).to(self.device)
        next_state_non_spatial_b = torch.from_numpy(np.array(batch.next_state_non_spatial)).to(self.device)

        with torch.amp.autocast('cuda', enabled=(self.device.type == 'cuda')):
            q_action_all, q_spatial_all = self.policy_net(state_screen_b, state_minimap_b, state_non_spatial_b)
        
        is_spatial_mask = (action_b.squeeze(1) == self.config.ACTION_ATTACK_SCREEN)
        
        q_taken = torch.where(
            is_spatial_mask,
            q_spatial_all.gather(1, action_xy_b).squeeze(1),
            q_action_all.gather(1, action_b).squeeze(1)
        )

        with torch.no_grad():
            if getattr(self.config, 'USE_DOUBLE_DQN', False):
                # Double DQN: select via policy_net, evaluate via target_net
                with torch.amp.autocast('cuda', enabled=(self.device.type == 'cuda')):
                    q_action_next_pol, q_spatial_next_pol = self.policy_net(next_state_screen_b,
                                                                            next_state_minimap_b,
                                                                            next_state_non_spatial_b)
                best_ns_idx = q_action_next_pol.argmax(1)  # [B]
                best_sp_idx = q_spatial_next_pol.argmax(1)  # [B]

                with torch.amp.autocast('cuda', enabled=(self.device.type == 'cuda')):
                    q_action_next_tgt, q_spatial_next_tgt = self.target_net(next_state_screen_b,
                                                                             next_state_minimap_b,
                                                                             next_state_non_spatial_b)
                best_ns_q_tgt = q_action_next_tgt.gather(1, best_ns_idx.unsqueeze(1)).squeeze(1)
                best_sp_q_tgt = q_spatial_next_tgt.gather(1, best_sp_idx.unsqueeze(1)).squeeze(1)
                next_state_value = torch.max(best_ns_q_tgt, best_sp_q_tgt)
            else:
                # Vanilla DQN target
                with torch.amp.autocast('cuda', enabled=(self.device.type == 'cuda')):
                    q_action_next, q_spatial_next = self.target_net(next_state_screen_b,
                                                                     next_state_minimap_b,
                                                                     next_state_non_spatial_b)
                q_action_next_max = q_action_next.max(1)[0]
                q_spatial_next_max = q_spatial_next.max(1)[0]
                next_state_value = torch.max(q_action_next_max, q_spatial_next_max)

            next_state_value[done_b] = 0.0

        expected_q = (next_state_value * self.config.GAMMA) + reward_b
        loss = F.smooth_l1_loss(q_taken, expected_q)

        self.optimizer.zero_grad()
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
            self.optimizer.step()

        return loss.item()

# ==============================
# Test Function & Plotting (Small change to use new agent logic)
# ==============================
def test_agent(agent, config):
    print("\n--- Testing Agent ---")
    model_path = os.path.join(config.SAVE_PATH, f"model_ep{config.NUM_EPISODES}.pth")
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Train first!")
        return

    agent.policy_net.load_state_dict(torch.load(model_path, map_location=agent.device))
    agent.policy_net.eval()

    test_wins = 0
    total_reward = 0

    agent_interface_format = features.AgentInterfaceFormat(
        feature_dimensions=features.Dimensions(screen=config.SCREEN_RESOLUTION,
                                               minimap=config.MINIMAP_RESOLUTION),
        use_feature_units=True
    )

    with sc2_env.SC2Env(
        map_name=config.MAP_NAME,
        players=[sc2_env.Agent(sc2_env.Race.terran)],
        agent_interface_format=[agent_interface_format],
        step_mul=config.STEP_MUL,
        game_steps_per_episode=0,
        visualize=False
    ) as env:
        test_episodes = tqdm(range(config.NUM_TEST_EPISODES), desc="Test Episodes")
        for _ in test_episodes:
            timesteps = env.reset()
            obs = timesteps[0]
            ep_reward = 0

            while not obs.last():
                s, m, ns = agent._preprocess_state(obs)
                st = agent._state_to_tensors(s, m, ns)
                a_simple, a_xy = agent.select_action(st, obs.observation.available_actions, is_testing=True)
                pysc2_actions = agent._get_pysc2_action(a_simple, a_xy, obs.observation.available_actions,obs)
                timesteps = env.step(actions=pysc2_actions)
                obs = timesteps[0]
                ep_reward += obs.reward

            total_reward += ep_reward
            if ep_reward > 0:
                test_wins += 1
            test_episodes.set_postfix({"Reward": ep_reward, "Wins": test_wins})

    win_rate = 100 * test_wins / config.NUM_TEST_EPISODES
    avg_reward = total_reward / config.NUM_TEST_EPISODES
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Avg reward: {avg_reward:.2f}")
    logging.info(f"Test completed: win_rate={win_rate:.2f}% avg_reward={avg_reward:.2f} wins={test_wins}/{config.NUM_TEST_EPISODES}")

    # Persist test results for sweep aggregation
    eval_dir = os.path.join(config.SAVE_PATH, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    # Ensure built-in Python numeric types for JSON serialization
    results = {
        'timestamp_utc': datetime.utcnow().isoformat() + 'Z',
        'map': str(config.MAP_NAME),
        'test_episodes': int(config.NUM_TEST_EPISODES),
        'wins': int(test_wins),
        'win_rate': float(win_rate),
        'total_reward': float(total_reward),
        'avg_reward': float(avg_reward),
    }
    try:
        write_json(os.path.join(eval_dir, 'test_results.json'), results)
        logging.info(f"Wrote test results JSON to {os.path.join(eval_dir, 'test_results.json')}")
    except Exception as e:
        logging.exception("Failed to write test_results.json", exc_info=e)


def plot_training_curves(rewards, losses, save_path):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards, label="Episode Reward")
    if len(rewards) > 50:
        ma = np.convolve(rewards, np.ones(50)/50, mode='valid')
        plt.plot(np.arange(49, len(rewards)), ma, label="Moving Avg (50)", color="orange")
    plt.title("Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(losses, label="Avg Loss")
    if len(losses) > 50:
        ma = np.convolve(losses, np.ones(50)/50, mode='valid')
        plt.plot(np.arange(49, len(losses)), ma, label="Moving Avg (50)", color="orange")
    plt.title("Losses")
    plt.xlabel("Episode")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "training_curves.png"))
    plt.close()

# ==============================
# Training Loop (Small change to use new agent logic)
# ==============================
def main(unused_argv):
    config = Config()
    # Allow environment variable overrides (for sweeps without editing this file)
    override_from_env(config)
    os.makedirs(config.SAVE_PATH, exist_ok=True)

    # Initialize logging and exception hook
    logfile = setup_logging(config)
    def _excepthook(exctype, value, tb):
        logging.exception("Unhandled exception", exc_info=(exctype, value, tb))
    import sys as _sys
    _sys.excepthook = _excepthook

    logging.info("Run starting. Saving effective config and env snapshot.")
    logging.info(
        f"DoubleDQN: {getattr(config, 'USE_DOUBLE_DQN', False)}; "
        f"Dueling: {getattr(config, 'USE_DUELING_DQN', False)}; "
        f"Scheduler: {getattr(config, 'LR_SCHEDULER', 'none')} "
        f"(T_max={getattr(config, 'SCHEDULER_TMAX', None) or config.NUM_EPISODES}, "
        f"min_lr={getattr(config, 'MIN_LR', None)})"
    )
    # Save effective run configuration and env snapshot for traceability
    save_run_config(config)
    logging.info(f"Config saved to {os.path.join(config.SAVE_PATH, 'config.json')}")

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.SEED)

    agent = DQNAgent(config)

    agent_interface_format = features.AgentInterfaceFormat(
        feature_dimensions=features.Dimensions(screen=config.SCREEN_RESOLUTION,
                                               minimap=config.MINIMAP_RESOLUTION),
        use_feature_units=True
    )
    
    model_path = os.path.join(config.SAVE_PATH, f"model_ep{config.NUM_EPISODES}.pth")
    if os.path.exists(model_path):
        agent.policy_net.load_state_dict(torch.load(model_path, map_location=agent.device))
        msg = f"Loaded checkpoint: {model_path}"
        print(msg)
        logging.info(msg)
        # Optional: quick pre-training test
        test_agent(agent, config)
    else:
        msg = f"No checkpoint found at {model_path}; starting training from scratch."
        print(msg)
        logging.info(msg)

    msg = f"Training for {config.NUM_EPISODES} episodes on device: {config.DEVICE}..."
    print(msg)
    logging.info(msg)

    win_count = 0
    episode_rewards = []
    episode_losses = []

    with sc2_env.SC2Env(
        map_name=config.MAP_NAME,
        players=[sc2_env.Agent(sc2_env.Race.terran)],
        agent_interface_format=[agent_interface_format],
        step_mul=config.STEP_MUL,
        game_steps_per_episode=0,
        visualize=False
    ) as env:
        training_episodes = tqdm(range(config.START_EPISODE, config.NUM_EPISODES), desc="Train Episodes")
        for ep in training_episodes:
            timesteps = env.reset()
            obs = timesteps[0]
            prev_obs = None
            episode_reward = 0
            episode_loss = 0
            step_count = 0

            while not obs.last():
                s, m, ns = agent._preprocess_state(obs)
                st = agent._state_to_tensors(s, m, ns)
                a_simple, a_xy = agent.select_action(st, obs.observation.available_actions)
                
                pysc2_actions = agent._get_pysc2_action(a_simple, a_xy, obs.observation.available_actions,obs)
                timesteps = env.step(actions=pysc2_actions)
                
                next_obs = timesteps[0]

                r_val = shaped_reward(next_obs, prev_obs, config)
                reward = torch.tensor([r_val], device="cpu", dtype=torch.float32)
                episode_reward += r_val

                done = next_obs.last()
                ns_s, ns_m, ns_ns = agent._preprocess_state(next_obs)

                agent.memory.push(s, m, ns,
                                  a_simple, a_xy, reward,
                                  ns_s, ns_m, ns_ns, done)

                prev_obs = obs
                obs = next_obs
                
                loss = agent.optimize_model()
                if loss is not None:
                    episode_loss += loss
                    step_count += 1

            if obs.reward > 0:
                win_count += 1

            avg_loss = (episode_loss / step_count) if step_count > 0 else 0
            episode_rewards.append(episode_reward)
            episode_losses.append(avg_loss)

            training_episodes.set_postfix({
                'Reward': f"{episode_reward:.2f}",
                'AvgLoss': f"{avg_loss:.4f}",
                'Wins': win_count
            })

            # Periodic summary logging
            if (ep + 1) % 50 == 0:
                logging.info(f"Ep {ep+1}: reward={episode_reward:.2f} avg_loss={avg_loss:.4f} wins={win_count}")

            if (ep + 1) % config.TARGET_UPDATE_FREQ == 0:
                agent.target_net.load_state_dict(agent.policy_net.state_dict())

            # LR scheduler step per episode (Stage E1)
            if agent.scheduler is not None:
                agent.scheduler.step()
                if (ep + 1) % 100 == 0:
                    current_lr = agent.optimizer.param_groups[0]['lr']
                    logging.info(f"LR scheduler step: episode={ep+1}, lr={current_lr:.6e}")

            if (ep + 1) % 100 == 0:
                torch.save(agent.policy_net.state_dict(),
                           os.path.join(config.SAVE_PATH, f"model_ep{ep+1}.pth"))
                plot_training_curves(episode_rewards, episode_losses, config.SAVE_PATH)


    final_model_path = os.path.join(config.SAVE_PATH, f"model_ep{config.NUM_EPISODES}.pth")
    torch.save(agent.policy_net.state_dict(), final_model_path)
    print(f"Final model saved to {final_model_path}")
    
    plot_training_curves(episode_rewards, episode_losses, config.SAVE_PATH)
    test_agent(agent, config)

if __name__ == '__main__':
    app.run(main)
