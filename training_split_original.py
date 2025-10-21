import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

from pysc2.env import sc2_env
from pysc2.lib import features, actions, units
from pysc2.lib.actions import FUNCTIONS

import numpy as np
import random
from collections import namedtuple, deque
import os
import time
import matplotlib.pyplot as plt
from absl import app
from torch.cuda.amp import autocast, GradScaler


# --- Configuration ---
class Config:
    """Configuration class for hyperparameters and settings."""
    # --- General ---
    SAVE_PATH = "/depot/sbagchi/data/preeti/RL/FindAndDefeatZerglings/results"
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Environment ---
    MAP_NAME = "FindAndDefeatZerglings"
    STEP_MUL = 8
    SCREEN_RESOLUTION = 64
    MINIMAP_RESOLUTION = 64

    # --- Training ---
    NUM_EPISODES = 100  # 1000
    BATCH_SIZE = 16  # 32 # Increased for stability with more complex model
    GAMMA = 0.99
    EPS_START = 0.95
    EPS_END = 0.05
    EPS_DECAY = 50000
    TARGET_UPDATE_FREQ = 10  # Update target network less frequently
    LEARNING_RATE = 2e-4
    REPLAY_MEMORY_SIZE = 5000  # 100000 # Increased memory size for a more complex task

    # --- Action Space (with Spatial Actions) ---
    ACTION_NO_OP = 0
    ACTION_SELECT_ARMY = 1
    ACTION_ATTACK_SCREEN = 2
    NUM_ACTIONS = 3  # The number of non-spatial actions


# --- Replay Memory ---
# Stores transitions including the spatial argument for the attack action
Transition = namedtuple('Transition',
                        ('state_screen', 'state_minimap', 'state_non_spatial',
                         'action', 'action_xy', 'reward', 'next_state_screen',
                         'next_state_minimap', 'next_state_non_spatial', 'done'))


class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Saves a transition."""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


# --- Fully Convolutional DQN with Two Heads ---
class DQN(nn.Module):
    """
    A Fully Convolutional DQN with two output heads:
    1.  Non-Spatial Head: For actions like no_op, select_army.
    2.  Spatial Head: A convolutional layer that outputs a Q-value for each pixel on the screen,
        representing the value of attacking that location.
    """

    def __init__(self, screen_channels, minimap_channels, non_spatial_dim, num_actions, resolution):
        super(DQN, self).__init__()
        self.res = resolution

        # Spatial processing
        self.screen_conv = nn.Sequential(
            nn.Conv2d(screen_channels, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        self.minimap_conv = nn.Sequential(
            nn.Conv2d(minimap_channels, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        # Non-spatial processing
        self.non_spatial_fc = nn.Sequential(
            nn.Linear(non_spatial_dim, 64),
            nn.ReLU(),
        )

        # Combined features processing
        # Size = (Screen_conv_out) + (Minimap_conv_out) + (Non-spatial_out)
        combined_features_size = (32 * self.res * self.res) + (32 * self.res * self.res) + 64
        self.combined_fc = nn.Sequential(
            nn.Linear(combined_features_size, 256),
            nn.ReLU()
        )

        # --- Output Heads ---
        # 1. Non-spatial action head
        self.action_head = nn.Linear(256, num_actions)

        # 2. Spatial action head (outputs a Q-map for the screen)
        # We take the combined features (256) and project them back into a spatial format
        self.spatial_head = nn.Sequential(
            nn.Conv2d(32 + 32, 64, kernel_size=1, stride=1),  # Combine conv outputs
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1, stride=1)  # Output one channel (Q-values)
        )

    def forward(self, screen, minimap, non_spatial):
        # Process spatial inputs
        screen_out = self.screen_conv(screen)
        minimap_out = self.minimap_conv(minimap)

        # Flatten for the non-spatial head's logic
        screen_flat = screen_out.view(screen.size(0), -1)
        minimap_flat = minimap_out.view(minimap.size(0), -1)
        non_spatial_out = self.non_spatial_fc(non_spatial)

        # Combine all features for non-spatial action prediction
        combined_flat = torch.cat((screen_flat, minimap_flat, non_spatial_out), dim=1)
        fc_out = self.combined_fc(combined_flat)

        # Get Q-values for non-spatial actions
        action_q_values = self.action_head(fc_out)

        # Get Q-map for spatial action (attack)
        spatial_features = torch.cat((screen_out, minimap_out), dim=1)
        spatial_q_map = self.spatial_head(spatial_features)

        return action_q_values, spatial_q_map.view(screen.size(0), -1)  # Flatten spatial Q-map for easy max()


# --- Agent Class ---
class DQNAgent:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        self.res = config.SCREEN_RESOLUTION

        # Relevant features for combat
        self.feature_screen_channels = [
            features.SCREEN_FEATURES.player_relative.index,
            features.SCREEN_FEATURES.unit_type.index,
            features.SCREEN_FEATURES.unit_hit_points_ratio.index,  # Important for targeting
            features.SCREEN_FEATURES.selected.index
        ]
        self.feature_minimap_channels = [
            features.MINIMAP_FEATURES.player_relative.index,
            features.MINIMAP_FEATURES.camera.index  # To know where we are looking
        ]
        self.non_spatial_dim = 11

        screen_channels = len(self.feature_screen_channels)
        minimap_channels = len(self.feature_minimap_channels)

        self.policy_net = DQN(screen_channels, minimap_channels, self.non_spatial_dim, config.NUM_ACTIONS, self.res).to(
            self.device)
        self.target_net = DQN(screen_channels, minimap_channels, self.non_spatial_dim, config.NUM_ACTIONS, self.res).to(
            self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.LEARNING_RATE)
        self.memory = ReplayMemory(config.REPLAY_MEMORY_SIZE)
        self.steps_done = 0
        self.scaler = GradScaler()

    def _preprocess_state(self, obs):
        """Converts a raw PySC2 observation into preprocessed numpy arrays."""
        if obs is None:  # For terminal states
            screen = np.zeros((len(self.feature_screen_channels), self.res, self.res), dtype=np.float32)
            minimap = np.zeros((len(self.feature_minimap_channels), self.res, self.res), dtype=np.float32)
            non_spatial = np.zeros(self.non_spatial_dim, dtype=np.float32)
        else:
            screen = np.array(obs.observation.feature_screen, dtype=np.float32)[self.feature_screen_channels, :, :]
            minimap = np.array(obs.observation.feature_minimap, dtype=np.float32)[self.feature_minimap_channels, :, :]
            non_spatial = np.array(obs.observation.player, dtype=np.float32)
        return screen, minimap, non_spatial

    def _state_to_tensors(self, screen_np, minimap_np, non_spatial_np):
        """Converts preprocessed numpy arrays to tensors for the network."""
        return {
            'screen': torch.from_numpy(screen_np).unsqueeze(0).to(self.device),
            'minimap': torch.from_numpy(minimap_np).unsqueeze(0).to(self.device),
            'non_spatial': torch.from_numpy(non_spatial_np).unsqueeze(0).to(self.device)
        }

    def select_action(self, state_tensors, available_actions):
        """Selects an action (non-spatial and spatial) using an epsilon-greedy policy."""
        eps_threshold = self.config.EPS_END + (self.config.EPS_START - self.config.EPS_END) * \
                        np.exp(-1. * self.steps_done / self.config.EPS_DECAY)
        self.steps_done += 1

        if random.random() > eps_threshold:
            with torch.no_grad():
                # The FutureWarning recommends using `torch.amp.autocast('cuda')` instead of `autocast()`.
                with torch.amp.autocast('cuda'):
                    action_q, spatial_q = self.policy_net(**state_tensors)

                # Select best non-spatial action
                action = action_q.argmax().view(1, 1)

                # Select best spatial coordinate if the action requires it
                # Mask out invalid spatial actions (e.g., if Attack is not available)
                if self.config.ACTION_ATTACK_SCREEN == action.item() and \
                        actions.FUNCTIONS.Attack_screen.id not in available_actions:
                    # If attack is chosen but not available, fall back to another valid action
                    action_q[0, self.config.ACTION_ATTACK_SCREEN] = -float('inf')  # Mask it
                    action = action_q.argmax().view(1, 1)

                spatial_arg = spatial_q.argmax().view(1, 1)

        else:  # Exploration
            action_id = random.choice(available_actions)

            # Translate pysc2 action id back to our simplified action space
            if action_id == actions.FUNCTIONS.no_op.id:
                action = torch.tensor([[self.config.ACTION_NO_OP]], device=self.device, dtype=torch.long)
            elif action_id == actions.FUNCTIONS.select_army.id:
                action = torch.tensor([[self.config.ACTION_SELECT_ARMY]], device=self.device, dtype=torch.long)
            elif action_id == actions.FUNCTIONS.Attack_screen.id:
                action = torch.tensor([[self.config.ACTION_ATTACK_SCREEN]], device=self.device, dtype=torch.long)
            else:  # Default to no_op if a random action is not in our simplified set
                action = torch.tensor([[self.config.ACTION_NO_OP]], device=self.device, dtype=torch.long)

            # Choose a random spatial location
            spatial_arg = torch.tensor([[random.randint(0, self.res ** 2 - 1)]], device=self.device, dtype=torch.long)

        return action, spatial_arg

    def optimize_model(self):
        """Samples a batch from memory and performs a step of optimization."""
        if len(self.memory) < self.config.BATCH_SIZE:
            return None

        transitions = self.memory.sample(self.config.BATCH_SIZE)
        batch = Transition(*zip(*transitions))

        # --- Prepare batch tensors ---
        state_screen_b = torch.from_numpy(np.array(batch.state_screen)).to(self.device)
        state_minimap_b = torch.from_numpy(np.array(batch.state_minimap)).to(self.device)
        # Corrected the attribute name from 'non_spatial' to 'state_non_spatial'
        state_non_spatial_b = torch.from_numpy(np.array(batch.state_non_spatial)).to(self.device)
        action_b = torch.cat(batch.action).to(self.device)
        action_xy_b = torch.cat(batch.action_xy).to(self.device)

        # Clamp reward to a reasonable range to prevent exploding values
        reward_b = torch.clamp(torch.cat(batch.reward).to(self.device), -5.0, 5.0)

        done_b = torch.tensor(batch.done, device=self.device, dtype=torch.bool)

        next_state_screen_b = torch.from_numpy(np.array(batch.next_state_screen)).to(self.device)
        next_state_minimap_b = torch.from_numpy(np.array(batch.next_state_minimap)).to(self.device)
        next_state_non_spatial_b = torch.from_numpy(np.array(batch.next_state_non_spatial)).to(self.device)

        # The FutureWarning recommends using `torch.amp.autocast('cuda')` instead of `autocast()`.
        with torch.amp.autocast('cuda'):
            # --- Get Q-values from policy network for the actions taken ---
            q_action, q_spatial = self.policy_net(state_screen_b, state_minimap_b, state_non_spatial_b)
            q_action_taken = q_action.gather(1, action_b)
            q_spatial_taken = q_spatial.gather(1, action_xy_b)

            # --- Get max Q-values for the next state from target network ---
            q_action_next, q_spatial_next = self.target_net(next_state_screen_b, next_state_minimap_b,
                                                            next_state_non_spatial_b)

            # For non-spatial part, we take the max over actions
            q_action_next_max = q_action_next.max(1)[0].detach()
            # For spatial part, we take the max over locations
            q_spatial_next_max = q_spatial_next.max(1)[0].detach()

            # The next state's value is the max of the action Q-value OR the spatial Q-value
            # This reflects that the agent can choose either type of action.
            next_state_value = torch.max(q_action_next_max, q_spatial_next_max)

            # Clamp the next state value to prevent instability and NaN propagation
            next_state_value = torch.clamp(next_state_value, -100.0, 100.0)

            # Zero out the values for terminal states
            next_state_value[done_b] = 0.0

            # --- Calculate expected Q-values ---
            expected_q = (next_state_value * self.config.GAMMA) + reward_b

            # --- Calculate loss for non-spatial and spatial heads ---
            # Loss for non-spatial actions is calculated for all transitions
            loss_action = F.smooth_l1_loss(q_action_taken, expected_q.unsqueeze(1))

            # Loss for spatial actions is only calculated for transitions where an attack was made
            is_attack_mask = (action_b.squeeze(1) == self.config.ACTION_ATTACK_SCREEN)

            # Use torch.masked_select to get the relevant Q-values and targets
            if is_attack_mask.any():
                q_spatial_masked = torch.masked_select(q_spatial_taken.squeeze(1), is_attack_mask)
                expected_q_masked = torch.masked_select(expected_q, is_attack_mask)
                loss_spatial = F.smooth_l1_loss(q_spatial_masked, expected_q_masked)
                total_loss = loss_action + loss_spatial
            else:
                loss_spatial = torch.tensor(0.0, device=self.device)
                total_loss = loss_action

        # --- Optimize the model ---
        self.optimizer.zero_grad()
        # The scaler is used to scale the loss before backpropagation
        self.scaler.scale(total_loss).backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return total_loss.item()

    def _get_pysc2_action(self, action_id_tensor, xy_tensor, available_actions):
        """Translates the agent's action choice into a PySC2 action object."""
        action_id = action_id_tensor.item()

        if action_id == self.config.ACTION_NO_OP:
            return actions.FUNCTIONS.no_op()

        elif action_id == self.config.ACTION_SELECT_ARMY:
            if actions.FUNCTIONS.select_army.id in available_actions:
                return actions.FUNCTIONS.select_army("select")

        elif action_id == self.config.ACTION_ATTACK_SCREEN:
            if actions.FUNCTIONS.Attack_screen.id in available_actions:
                # Convert flattened xy index back to (x, y) coordinates
                xy_flat_idx = xy_tensor.item()
                y = xy_flat_idx // self.res
                x = xy_flat_idx % self.res
                return actions.FUNCTIONS.Attack_screen("now", (x, y))

        # Fallback action if the chosen one is not available
        return actions.FUNCTIONS.no_op()


# --- Plotting Function (Unchanged) ---
def plot_training_metrics(metric_values, title, xlabel, ylabel, path):
    plt.figure(figsize=(12, 6))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.plot(metric_values, label=ylabel)

    if len(metric_values) >= 50:
        moving_avg = np.convolve(metric_values, np.ones(50) / 50, mode='valid')
        plt.plot(np.arange(49, len(metric_values)), moving_avg, label="50-Episode Moving Avg", color='orange',
                 linewidth=2)

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# --- Main Training and Evaluation ---
def main(unused_argv):
    config = Config()
    os.makedirs(config.SAVE_PATH, exist_ok=True)

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.SEED)

    agent = DQNAgent(config)

    agent_interface_format = features.AgentInterfaceFormat(
        feature_dimensions=features.Dimensions(screen=config.SCREEN_RESOLUTION, minimap=config.MINIMAP_RESOLUTION),
        use_feature_units=True
    )

    print(f"Starting training for {config.NUM_EPISODES} episodes on device: {config.DEVICE}")
    episode_rewards = []
    episode_losses = []
    episode_outcomes = []
    win_count = 0

    with sc2_env.SC2Env(
            map_name=config.MAP_NAME,
            players=[sc2_env.Agent(sc2_env.Race.terran)],
            agent_interface_format=[agent_interface_format],
            step_mul=config.STEP_MUL,
            game_steps_per_episode=0,  # Let the game run until win/loss
            visualize=False  # Set to True to watch the agent play
    ) as env:

        training_episodes = tqdm(range(config.NUM_EPISODES), desc="Training Episodes")
        for episode in training_episodes:
            timesteps = env.reset()
            obs = timesteps[0]

            episode_reward = 0
            episode_loss = 0
            step_count = 0

            while not obs.last():
                available_actions = obs.observation.available_actions
                state_screen_np, state_minimap_np, state_non_spatial_np = agent._preprocess_state(obs)
                state_tensors = agent._state_to_tensors(state_screen_np, state_minimap_np, state_non_spatial_np)

                action_simple, action_xy = agent.select_action(state_tensors, available_actions)
                pysc2_action = agent._get_pysc2_action(action_simple, action_xy, available_actions)

                last_score = obs.observation.score_cumulative[0]
                timesteps = env.step(actions=[pysc2_action])
                next_obs = timesteps[0]

                current_score = next_obs.observation.score_cumulative[0]
                reward_val = current_score - last_score

                reward = torch.tensor([reward_val], device="cpu", dtype=torch.float32)
                episode_reward += reward_val

                done = next_obs.last()

                # Store preprocessed data in memory
                next_state_screen_np, next_state_minimap_np, next_state_non_spatial_np = agent._preprocess_state(
                    next_obs)
                agent.memory.push(
                    state_screen_np, state_minimap_np, state_non_spatial_np,
                    action_simple.cpu(), action_xy.cpu(), reward,
                    next_state_screen_np, next_state_minimap_np, next_state_non_spatial_np,
                    done
                )

                obs = next_obs

                loss = agent.optimize_model()
                if loss is not None:
                    episode_loss += loss
                    step_count += 1

            # Use the final reward to determine the outcome, as `obs.observation.player.result` may not exist
            if obs.reward > 0:
                outcome = "Win"
                win_count += 1
            elif obs.reward < 0:
                outcome = "Loss"
            else:
                outcome = "Tie"
            episode_outcomes.append(outcome)

            episode_rewards.append(episode_reward)
            avg_loss = (episode_loss / step_count) if step_count > 0 else 0
            episode_losses.append(avg_loss)

            training_episodes.set_postfix({
                'Reward': f'{episode_reward:.2f}',
                'Avg Loss': f'{avg_loss:.4f}',
                'Steps': agent.steps_done,
                'Outcome': outcome,
                'Total Wins': win_count
            })

            if (episode + 1) % config.TARGET_UPDATE_FREQ == 0:
                agent.target_net.load_state_dict(agent.policy_net.state_dict())

            if (episode + 1) % 50 == 0:
                model_path = os.path.join(config.SAVE_PATH, f"model_episode_{episode + 1}.pth")
                torch.save(agent.policy_net.state_dict(), model_path)

                plot_training_metrics(episode_rewards, "Training Episode Rewards", "Episode", "Total Reward",
                                      os.path.join(config.SAVE_PATH, "training_reward_plot.png"))
                plot_training_metrics(episode_losses, "Training Episode Avg Loss", "Episode", "Average Loss",
                                      os.path.join(config.SAVE_PATH, "training_loss_plot.png"))

    print(f"Training finished. Total wins: {win_count}/{config.NUM_EPISODES}")


if __name__ == '__main__':
    app.run(main)
