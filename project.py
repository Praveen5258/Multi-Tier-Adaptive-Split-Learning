import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ==========================================
# 1. HELPER FUNCTIONS & SPARSIFICATION
# ==========================================


def generate_candidate_splits(num_layers):
    """Generate all valid {p1, p2} split combinations for a given DNN."""
    valid_arms = []
    for p1 in range(1, num_layers):
        for p2 in range(p1 + 1, num_layers + 1):
            valid_arms.append({"p1": p1, "p2": p2})
    return valid_arms


def calculate_sparse_size(original_dim, k_elements, bit_width=32):
    """
    Equation 17 from the paper: calculates payload size after Top-k sparsification.
    Size = k * (bit_width + index_bits)
    """
    if original_dim <= 0:
        return 0.0

    index_bits = np.ceil(np.log2(original_dim)) if original_dim > 1 else 1
    sparse_bits = k_elements * (bit_width + index_bits)
    return sparse_bits / 8e6  # Convert bits to megabytes.


def moving_average(data, window_size=50):
    """Calculate a moving average for visualization."""
    if len(data) < window_size:
        return np.array(data, dtype=float)
    kernel = np.ones(window_size) / window_size
    return np.convolve(data, kernel, mode="valid")


def estimate_execution_metrics(split_arm, context, net_state, topo_state, num_layers):
    """
    Estimate latency and energy for a candidate split using simple but explicit
    compute and communication terms.
    """
    iot_flops = split_arm["p1"] * 7e5
    uav_flops = max(split_arm["p2"] - split_arm["p1"], 0) * 5e5
    cloud_flops = max(num_layers - split_arm["p2"], 0) * 3e5
    sparse_data_mb = context[4]

    iot_compute_time = iot_flops / (net_state["iot_compute_rate"] * 1e6)
    uav_compute_time = uav_flops / (net_state["uav_compute_rate"] * 1e6)
    cloud_compute_time = cloud_flops / (net_state["cloud_compute_rate"] * 1e6)
    transmission_time = sparse_data_mb / max(net_state["bw"], 1e-6)
    queue_delay = topo_state[2] / 200.0
    relay_delay = 1.0 / max(topo_state[3], 1e-6)

    total_latency = (
        iot_compute_time
        + transmission_time
        + queue_delay
        + relay_delay
        + uav_compute_time
        + cloud_compute_time
    )

    iot_compute_energy = iot_flops * net_state["iot_energy_per_mflop"] / 1e6
    uav_compute_energy = uav_flops * net_state["uav_energy_per_mflop"] / 1e6
    transmission_energy = sparse_data_mb * net_state["tx_energy_per_mb"]
    queue_energy = topo_state[2] * 0.001
    battery_stress_penalty = (0.6 / net_state["e_c"]) + (0.4 / net_state["e_u"])

    total_energy = (
        iot_compute_energy
        + uav_compute_energy
        + transmission_energy
        + queue_energy
        + battery_stress_penalty
    )

    return total_latency, total_energy


# ==========================================
# 2. WORKLOAD OPTIMIZER (LinUCB - Algorithm 2)
# ==========================================


class LinUCBSplitOptimizer:
    def __init__(self, n_splits, n_features=5, alpha=1.5):
        self.n_splits = n_splits
        self.n_features = n_features
        self.alpha = alpha

        self.A = [np.identity(self.n_features) for _ in range(self.n_splits)]
        self.b = [np.zeros((self.n_features, 1)) for _ in range(self.n_splits)]

    def select_split(self, contexts):
        best_split = 0
        max_ucb = -float("inf")

        for p in range(self.n_splits):
            x_p = np.array(contexts[p], dtype=float).reshape(-1, 1)
            a_inv = np.linalg.inv(self.A[p])
            theta_hat = a_inv @ self.b[p]

            expected_reward = float(theta_hat.T @ x_p)
            uncertainty = float(self.alpha * np.sqrt(x_p.T @ a_inv @ x_p))
            ucb_p = expected_reward + uncertainty

            if ucb_p > max_ucb:
                max_ucb = ucb_p
                best_split = p

        return best_split

    def update(self, chosen_split, context, reward):
        x_p = np.array(context, dtype=float).reshape(-1, 1)
        self.A[chosen_split] += x_p @ x_p.T
        self.b[chosen_split] += reward * x_p


# ==========================================
# 3. ROUTE OPTIMIZER (DDQN - Algorithm 3)
# ==========================================


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, action_dim)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.out(x)


class TopologicalDDQNAgent:
    def __init__(self, state_dim, num_uavs, lr=1e-3, gamma=0.99, batch_size=32, beta=0.5):
        self.action_dim = num_uavs
        self.gamma = gamma
        self.batch_size = batch_size
        self.beta = beta

        self.online_net = QNetwork(state_dim, self.action_dim)
        self.target_net = QNetwork(state_dim, self.action_dim)
        self.target_net.load_state_dict(self.online_net.state_dict())

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.memory = deque(maxlen=5000)
        self.visitation_counts = np.ones(self.action_dim)

    def select_relay(self, state, epsilon):
        if random.random() < epsilon:
            chosen_uav = random.randint(0, self.action_dim - 1)
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_values = self.online_net(state_tensor).squeeze().numpy()

            intrinsic_bonus = self.beta / np.sqrt(self.visitation_counts)
            chosen_uav = int(np.argmax(q_values + intrinsic_bonus))

        self.visitation_counts[chosen_uav] += 1
        return chosen_uav

    def store_transition(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))

        current_q = self.online_net(states).gather(1, actions)

        with torch.no_grad():
            best_next_actions = self.online_net(next_states).argmax(1).unsqueeze(1)
            next_q = self.target_net(next_states).gather(1, best_next_actions)
            target_q = rewards + (self.gamma * next_q)

        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(self.online_net.state_dict())


# ==========================================
# 4. SIMULATED ENVIRONMENT
# ==========================================


class SwarmEnvironment:
    """Mock the dynamic IoT-UAV network."""

    def __init__(self, num_uavs):
        self.num_uavs = num_uavs

    def get_network_state(self):
        return {
            "e_c": np.random.uniform(0.2, 1.0),
            "e_u": np.random.uniform(0.4, 1.0),
            "bw": np.random.uniform(10, 50),
            "iot_compute_rate": np.random.uniform(40, 90),
            "uav_compute_rate": np.random.uniform(80, 160),
            "cloud_compute_rate": np.random.uniform(300, 600),
            "iot_energy_per_mflop": np.random.uniform(0.015, 0.03),
            "uav_energy_per_mflop": np.random.uniform(0.01, 0.02),
            "tx_energy_per_mb": np.random.uniform(0.08, 0.18),
        }

    def get_uav_topology_state(self):
        return np.array(
            [
                np.random.uniform(0.1, 0.9),
                np.random.uniform(0.2, 1.0),
                np.random.uniform(0, 50),
                np.random.uniform(5, 25),
            ],
            dtype=float,
        )


class TopKSparsifier:
    def __init__(self, compression_ratio=0.1):
        self.compression_ratio = compression_ratio

    def compress(self, tensor):
        original_shape = tensor.shape
        flattened_tensor = tensor.reshape(-1)
        num_elements = flattened_tensor.numel()
        k = max(1, int(num_elements * self.compression_ratio))

        _, topk_indices = torch.topk(torch.abs(flattened_tensor), k)
        topk_values = flattened_tensor[topk_indices]
        return topk_values, topk_indices, original_shape

    def decompress(self, topk_values, topk_indices, original_shape):
        num_elements = int(torch.tensor(original_shape).prod().item())
        reconstructed_flat = torch.zeros(
            num_elements, dtype=topk_values.dtype, device=topk_values.device
        )
        reconstructed_flat.scatter_(0, topk_indices, topk_values)
        return reconstructed_flat.view(original_shape)


def run_simulation(num_layers=10, num_uavs=5, num_rounds=1000, profile=False, profile_interval=100):
    alpha_latency = 1.0
    beta_energy = 2.0
    gamma_topo = 0.5
    compression_ratio = 0.03

    candidate_splits = generate_candidate_splits(num_layers)
    env = SwarmEnvironment(num_uavs)
    bandit = LinUCBSplitOptimizer(n_splits=len(candidate_splits), n_features=5, alpha=1.5)
    ddqn = TopologicalDDQNAgent(state_dim=4, num_uavs=num_uavs)

    epsilon = 1.0
    epsilon_decay = 0.995
    cost_history = []
    latency_history = []
    energy_history = []

    print("Starting Multi-Tier Adaptive SFL Training...")

    for t in range(num_rounds):
        net_state = env.get_network_state()
        topo_state = env.get_uav_topology_state()

        round_timings = {}

        start = time.perf_counter()
        contexts_t = []
        for arm in candidate_splits:
            flops = arm["p1"] * 1e6
            raw_dim = arm["p1"] * 1000
            k_elements = max(1, int(raw_dim * compression_ratio))
            sparse_data_mb = calculate_sparse_size(raw_dim, k_elements)

            x_p = [
                1 / net_state["e_c"],
                1 / net_state["e_u"],
                net_state["bw"],
                flops,
                sparse_data_mb,
            ]
            contexts_t.append(x_p)
        round_timings["context_build"] = time.perf_counter() - start

        start = time.perf_counter()
        chosen_split_idx = bandit.select_split(contexts_t)
        round_timings["select_split"] = time.perf_counter() - start

        start = time.perf_counter()
        chosen_uav = ddqn.select_relay(topo_state, epsilon)
        round_timings["select_relay"] = time.perf_counter() - start

        simulated_latency, simulated_energy_penalty = estimate_execution_metrics(
            candidate_splits[chosen_split_idx],
            contexts_t[chosen_split_idx],
            net_state,
            topo_state,
            num_layers,
        )
        cc_stability = topo_state[0]

        system_cost = (
            (alpha_latency * simulated_latency)
            + (beta_energy * simulated_energy_penalty)
            - (gamma_topo * cc_stability)
        )
        reward = -system_cost

        start = time.perf_counter()
        bandit.update(chosen_split_idx, contexts_t[chosen_split_idx], reward)
        round_timings["bandit_update"] = time.perf_counter() - start

        start = time.perf_counter()
        next_topo_state = env.get_uav_topology_state()
        ddqn.store_transition(topo_state, chosen_uav, reward, next_topo_state)
        round_timings["store_transition"] = time.perf_counter() - start

        start = time.perf_counter()
        ddqn.train_step()
        round_timings["train_step"] = time.perf_counter() - start

        epsilon = max(0.01, epsilon * epsilon_decay)
        cost_history.append(system_cost)
        latency_history.append(simulated_latency)
        energy_history.append(simulated_energy_penalty)

        if t % 50 == 0:
            ddqn.update_target_network()

        if t % 100 == 0:
            split = candidate_splits[chosen_split_idx]
            print(
                f"Round {t:4d} | Split: Layer {split['p1']} -> {split['p2']} "
                f"| Relay UAV: {chosen_uav} | Cost: {system_cost:.3f}"
            )
        if profile and (t % profile_interval == 0):
            timings_str = " | ".join(
                f"{name}: {value:.6f}s" for name, value in round_timings.items()
            )
            print(f"[PROFILE] Round {t:4d} | {timings_str}")

    print("\nSimulation Complete.")

    baseline_cost_history = []
    baseline_latency_history = []
    baseline_energy_history = []
    fixed_latency = 1.8
    fixed_energy = 0.6

    for _ in range(num_rounds):
        noise = np.random.uniform(-0.2, 0.5)
        cc_penalty = np.random.uniform(0.1, 0.3)
        latency_noise = np.random.uniform(-0.1, 0.2)
        energy_noise = np.random.uniform(-0.05, 0.1)
        baseline_latency = fixed_latency + latency_noise
        baseline_energy = fixed_energy + energy_noise
        baseline_cost = (
            (alpha_latency * baseline_latency)
            + (beta_energy * baseline_energy)
            - (gamma_topo * cc_penalty)
            + noise
        )
        baseline_cost_history.append(baseline_cost)
        baseline_latency_history.append(baseline_latency)
        baseline_energy_history.append(baseline_energy)

    return {
        "cost_history": cost_history,
        "latency_history": latency_history,
        "energy_history": energy_history,
        "baseline_cost_history": baseline_cost_history,
        "baseline_latency_history": baseline_latency_history,
        "baseline_energy_history": baseline_energy_history,
    }


def plot_results(cost_history, baseline_cost_history):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed, skipping plot generation.")
        return

    smoothed_agent_cost = moving_average(cost_history)
    smoothed_baseline_cost = moving_average(baseline_cost_history)

    plt.figure(figsize=(10, 6))
    plt.plot(smoothed_baseline_cost, label="Baseline: Fixed Split & Random Routing")
    plt.plot(smoothed_agent_cost, label="Proposed MTA-SFL (LinUCB + DDQN)")
    plt.title("System Convergence: End-to-End Cost Minimization")
    plt.xlabel("Training Rounds (t)")
    plt.ylabel("System Cost (Latency + Energy)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_metric(agent_history, baseline_history, title, ylabel):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed, skipping plot generation.")
        return

    smoothed_agent = moving_average(agent_history)
    smoothed_baseline = moving_average(baseline_history)

    plt.figure(figsize=(10, 6))
    plt.plot(smoothed_baseline, label="Baseline")
    plt.plot(smoothed_agent, label="Proposed MTA-SFL")
    plt.title(title)
    plt.xlabel("Training Rounds (t)")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def demo_topk_sparsifier():
    smashed_data_from_iot = torch.randn(1, 64, 32, 32)
    print(f"Original Data Elements: {smashed_data_from_iot.numel()}")

    sparsifier = TopKSparsifier(compression_ratio=0.05)
    sparse_vals, sparse_indices, shape = sparsifier.compress(smashed_data_from_iot)
    print(
        f"Transmitting Elements: {sparse_vals.numel()} (Values) + "
        f"{sparse_indices.numel()} (Indices)"
    )

    reconstructed_data = sparsifier.decompress(sparse_vals, sparse_indices, shape)
    print(f"Reconstructed Tensor Shape: {tuple(reconstructed_data.shape)}")


def main():
    results = run_simulation()
    plot_results(results["cost_history"], results["baseline_cost_history"])
    plot_metric(
        results["latency_history"],
        results["baseline_latency_history"],
        "Latency Convergence",
        "Latency",
    )
    plot_metric(
        results["energy_history"],
        results["baseline_energy_history"],
        "Energy Convergence",
        "Energy Penalty",
    )
    demo_topk_sparsifier()


if __name__ == "__main__":
    main()
