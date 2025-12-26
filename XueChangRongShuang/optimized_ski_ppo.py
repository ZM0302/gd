# """
# 雪场节能减排系统 (优化版) - Multi-Discrete PPO with Smoothness Penalty
# 适配数据: generated_energy_data.json
# 优化点:
# 1. 多离散动作空间 (同时控制4个设备)
# 2. 动作平滑度惩罚 (防止设备频繁启停)
# 3. 历史特征窗口 (感知能耗趋势)
# 4. 学习率衰减
# """
#
# import argparse
# import random
# import os
# import json
# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.distributions import Categorical
# import matplotlib.pyplot as plt
# import matplotlib.dates as mdates
#
# # 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
# plt.rcParams['axes.unicode_minus'] = False
#
#
# class SkiResortEnergyEnv:
#     """
#     优化后的环境：
#     1. 动作空间改为 MultiDiscrete([5, 5, 5, 5])，可同时控制所有设备。
#     2. 状态空间加入历史滑动窗口特征。
#     3. 奖励函数加入平滑度惩罚。
#     """
#
#     def __init__(self, data: pd.DataFrame, window_size: int = 3):
#         self.raw_data = data.reset_index(drop=True)
#         self.window_size = window_size
#         self.current_step = 0
#         self.max_steps = len(data) - 1
#
#         # 场景名称映射
#         self.scenarios = ['cooling_room1', 'ice_storage', 'cooling_room2', 'snowmaking']
#
#         # 动作空间: 4个场景，每个场景5个档位 (0=无节能, 1=10%, 2=20%, 3=30%, 4=40%)
#         # 这是一个 4维 向量
#         self.action_dim = 4
#         self.action_levels = 5
#
#         # 状态空间:
#         # [当前4个设备基准能耗, 过去3天总能耗均值, 节假日, sin_date, cos_date, 模拟温度]
#         # 4 + 1 + 1 + 2 + 1 = 9维
#         self.obs_dim = 9
#
#         # 记录上一步的动作，用于计算平滑度惩罚
#         self.last_actions = np.zeros(self.action_dim, dtype=int)
#
#         self.reset()
#
#     def reset(self):
#         self.current_step = self.window_size  # 从有足够历史数据的地方开始
#         self.last_actions = np.zeros(self.action_dim, dtype=int)
#         return self._get_observation()
#
#     def _simulate_temperature(self, day_of_year):
#         """简单的温度模拟，用于辅助决策状态"""
#         # 假设第20天(1月)最冷 -20度，第200天(7月)最热 30度
#         temp = 5 - 25 * np.cos(2 * np.pi * (day_of_year - 20) / 365)
#         return temp / 30.0  # 归一化
#
#     def _get_observation(self):
#         if self.current_step >= len(self.raw_data):
#             self.current_step = len(self.raw_data) - 1
#
#         row = self.raw_data.iloc[self.current_step]
#
#         # 1. 当前基准能耗 (归一化，假设最大单设备能耗约1500)
#         current_loads = [row[col] / 1500.0 for col in self.scenarios]
#
#         # 2. 历史趋势 (过去 window_size 天的总能耗均值)
#         hist_rows = self.raw_data.iloc[self.current_step - self.window_size: self.current_step]
#         avg_hist_load = hist_rows['total_energy'].mean() / 4000.0  # 归一化
#
#         # 3. 时间特征
#         doy = row['date'].dayofyear
#         sin_date = np.sin(2 * np.pi * doy / 365)
#         cos_date = np.cos(2 * np.pi * doy / 365)
#
#         # 4. 模拟环境特征 (温度)
#         temp_feat = self._simulate_temperature(doy)
#
#         obs = np.array(
#             current_loads + [avg_hist_load, row['is_holiday'], sin_date, cos_date, temp_feat],
#             dtype=np.float32
#         )
#         return obs
#
#     def step(self, actions: np.ndarray):
#         """
#         Args:
#             actions: shape (4,), 内容为 [0-4, 0-4, 0-4, 0-4]
#         """
#         row = self.raw_data.iloc[self.current_step]
#         base_total_energy = row['total_energy']
#
#         total_saved_energy = 0.0
#         current_actual_energy = 0.0
#
#         # 节能比例: 0%, 10%, 20%, 30%, 40%
#         saving_ratios = [0.0, 0.10, 0.20, 0.30, 0.40]
#
#         scenario_logs = {}
#
#         # --- 1. 计算节能效果 ---
#         for idx, col in enumerate(self.scenarios):
#             level = actions[idx]
#             base_val = row[col]
#
#             ratio = saving_ratios[level]
#             saved = base_val * ratio
#             actual = base_val - saved
#
#             total_saved_energy += saved
#             current_actual_energy += actual
#
#             scenario_logs[f"{col}_level"] = level
#             scenario_logs[f"{col}_saved"] = saved
#
#         # --- 2. 奖励函数设计 ---
#
#         # A. 基础节能奖励 (每节约 1 kWh 给 0.01 分)
#         reward = total_saved_energy * 0.01
#
#         # B. 服务质量/风险惩罚 (Service Penalty)
#         # 节假日风险更高，惩罚系数翻倍
#         risk_factor = 2.0 if row['is_holiday'] == 1 else 1.0
#
#         penalty = 0.0
#         for level in actions:
#             # 级别越高，服务风险呈指数级上升
#             penalty += (level ** 1.5) * 0.1 * risk_factor
#
#         reward -= penalty
#
#         # C. 动作平滑度惩罚 (Smoothness Penalty)
#         # 惩罚本次动作与上次动作的差值绝对值
#         smoothness_loss = np.sum(np.abs(actions - self.last_actions)) * 0.05
#         reward -= smoothness_loss
#
#         self.last_actions = actions
#
#         # --- 3. 状态更新 ---
#         self.current_step += 1
#         done = self.current_step >= self.max_steps
#
#         info = {
#             'date': row['date'],
#             'base_total': base_total_energy,
#             'optimized_total': current_actual_energy,
#             'total_saved': total_saved_energy,
#             'is_holiday': row['is_holiday'],
#             **scenario_logs
#         }
#
#         return self._get_observation(), reward, done, info
#
#
# class MultiDiscreteActorCritic(nn.Module):
#     """
#     支持多离散动作空间的 Actor-Critic 网络
#     Actor 输出 4 个独立的 Logits，分别控制 4 个设备
#     """
#
#     def __init__(self, obs_dim, action_dim=4, levels=5):
#         super().__init__()
#         self.action_dim = action_dim
#         self.levels = levels
#
#         # 共享特征提取层
#         self.extractor = nn.Sequential(
#             nn.Linear(obs_dim, 128),
#             nn.Tanh(),  # Tanh 通常在 PPO 中表现更稳定
#             nn.Linear(128, 128),
#             nn.Tanh()
#         )
#
#         # Actor Heads: 4个独立的头，每个头输出5个类别的Logits
#         self.actor_heads = nn.ModuleList([
#             nn.Linear(128, levels) for _ in range(action_dim)
#         ])
#
#         # Critic Head
#         self.value_head = nn.Linear(128, 1)
#
#         # 初始化权重 (Orthogonal Initialization)
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
#             module.bias.data.fill_(0.0)
#
#     def forward(self, obs):
#         feats = self.extractor(obs)
#         # 4个头分别计算
#         action_logits = [head(feats) for head in self.actor_heads]
#         value = self.value_head(feats)
#         return action_logits, value
#
#     def get_action(self, obs, action=None):
#         logits_list, value = self.forward(obs)
#
#         dists = [Categorical(logits=l) for l in logits_list]
#
#         if action is None:
#             # 采样
#             actions = [d.sample() for d in dists]
#             # 堆叠成 tensor [batch, 4] 或 [4]
#             action = torch.stack(actions, dim=-1)
#         else:
#             # 如果提供了 action，我们需要将其拆解用于计算 log_prob
#             # action shape: [batch, 4]
#             if action.dim() > 1:
#                 actions = [action[:, i] for i in range(self.action_dim)]
#             else:
#                 actions = [action[i] for i in range(self.action_dim)]
#
#         # 计算 log_prob: 独立事件的联合概率是概率相乘，即 log_prob 相加
#         log_probs = sum([d.log_prob(a) for d, a in zip(dists, actions)])
#         entropy = sum([d.entropy() for d in dists])
#
#         return action, log_probs, entropy, value
#
#
# class PPOBuffer:
#     def __init__(self, steps, obs_dim, action_dim):
#         self.obs = np.zeros((steps, obs_dim), dtype=np.float32)
#         self.actions = np.zeros((steps, action_dim), dtype=np.int64)  # 存储 4维动作
#         self.log_probs = np.zeros(steps, dtype=np.float32)
#         self.rewards = np.zeros(steps, dtype=np.float32)
#         self.dones = np.zeros(steps, dtype=np.float32)
#         self.values = np.zeros(steps, dtype=np.float32)
#         self.ptr, self.max_size = 0, steps
#
#     def add(self, obs, action, log_prob, reward, done, value):
#         self.obs[self.ptr] = obs
#         self.actions[self.ptr] = action
#         self.log_probs[self.ptr] = log_prob
#         self.rewards[self.ptr] = reward
#         self.dones[self.ptr] = done
#         self.values[self.ptr] = value
#         self.ptr += 1
#
#     def get(self):
#         assert self.ptr == self.max_size
#         self.ptr = 0
#         return (
#             torch.tensor(self.obs, dtype=torch.float32),
#             torch.tensor(self.actions, dtype=torch.long),
#             torch.tensor(self.log_probs, dtype=torch.float32),
#             torch.tensor(self.rewards, dtype=torch.float32),
#             torch.tensor(self.dones, dtype=torch.float32),
#             torch.tensor(self.values, dtype=torch.float32)
#         )
#
#
# def train_ppo(args, data_df):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#     env = SkiResortEnergyEnv(data_df)
#
#     # 初始化网络
#     agent = MultiDiscreteActorCritic(env.obs_dim).to(device)
#     optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
#
#     # 学习率调度器
#     lr_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=args.epochs)
#
#     buffer = PPOBuffer(args.rollout_steps, env.obs_dim, env.action_dim)
#
#     global_step = 0
#     obs = env.reset()
#
#     rewards_history = []
#
#     print(f"🚀 开始训练 (Device: {device})...")
#
#     for epoch in range(args.epochs):
#         # 1. 收集数据 (Rollout)
#         ep_reward = 0
#         for _ in range(args.rollout_steps):
#             with torch.no_grad():
#                 obs_t = torch.as_tensor(obs, dtype=torch.float32).to(device)
#                 action, log_prob, _, value = agent.get_action(obs_t)
#
#             next_obs, reward, done, _ = env.step(action.cpu().numpy())
#
#             buffer.add(obs, action.cpu().numpy(), log_prob.item(), reward, done, value.item())
#
#             obs = next_obs
#             ep_reward += reward
#             global_step += 1
#
#             if done:
#                 obs = env.reset()
#
#         # 2. 计算优势 (GAE)
#         with torch.no_grad():
#             next_obs_t = torch.as_tensor(obs, dtype=torch.float32).to(device)
#             # ================= [修复点] =================
#             # 原代码: _, next_value = agent.get_action(next_obs_t)
#             # 修正为: 接收所有4个返回值，只取最后一个 value
#             _, _, _, next_value = agent.get_action(next_obs_t)
#             # ============================================
#             next_value = next_value.item()
#
#         b_obs, b_acts, b_logprobs, b_rews, b_dones, b_vals = buffer.get()
#         b_obs, b_acts, b_logprobs, b_rews, b_dones, b_vals = [x.to(device) for x in
#                                                               [b_obs, b_acts, b_logprobs, b_rews, b_dones, b_vals]]
#
#         advantages = torch.zeros_like(b_rews).to(device)
#         last_gae_lam = 0
#         for t in reversed(range(args.rollout_steps)):
#             if t == args.rollout_steps - 1:
#                 next_val = next_value
#                 next_non_terminal = 1.0 - 0.0  # 简化处理
#             else:
#                 next_val = b_vals[t + 1]
#                 next_non_terminal = 1.0 - b_dones[t]
#
#             delta = b_rews[t] + args.gamma * next_val * next_non_terminal - b_vals[t]
#             advantages[t] = last_gae_lam = delta + args.gamma * args.gae_lambda * next_non_terminal * last_gae_lam
#
#         returns = advantages + b_vals
#
#         # 3. 更新策略 (Update)
#         b_inds = np.arange(args.rollout_steps)
#
#         for _ in range(args.update_epochs):
#             np.random.shuffle(b_inds)
#             for start in range(0, args.rollout_steps, args.batch_size):
#                 end = start + args.batch_size
#                 mb_inds = b_inds[start:end]
#
#                 _, new_logprob, entropy, new_value = agent.get_action(b_obs[mb_inds], b_acts[mb_inds])
#                 new_value = new_value.flatten()
#
#                 logratio = new_logprob - b_logprobs[mb_inds]
#                 ratio = logratio.exp()
#
#                 mb_advantages = advantages[mb_inds]
#                 # 标准化优势
#                 mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
#
#                 # PPO Loss
#                 pg_loss1 = -mb_advantages * ratio
#                 pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
#                 pg_loss = torch.max(pg_loss1, pg_loss2).mean()
#
#                 # Value Loss
#                 v_loss = 0.5 * ((new_value - returns[mb_inds]) ** 2).mean()
#
#                 entropy_loss = entropy.mean()
#
#                 loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss
#
#                 optimizer.zero_grad()
#                 loss.backward()
#                 nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
#                 optimizer.step()
#
#         lr_scheduler.step()
#         rewards_history.append(ep_reward / args.rollout_steps)
#
#         if (epoch + 1) % 5 == 0:
#             print(
#                 f"Epoch {epoch + 1}/{args.epochs} | Avg Reward: {rewards_history[-1]:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
#
#     return agent, rewards_history
#
#
# def evaluate_and_visualize(agent, data_df, output_dir):
#     """使用训练好的模型在整个数据集上跑一遍，记录结果"""
#     env = SkiResortEnergyEnv(data_df)
#     obs = env.reset()
#     done = False
#
#     results = []
#     agent.eval()
#     device = next(agent.parameters()).device
#
#     while not done:
#         with torch.no_grad():
#             obs_t = torch.as_tensor(obs, dtype=torch.float32).to(device)
#             # 评估时取确定性最大的动作 (Argmax) 而不是采样
#             logits_list, _ = agent(obs_t.unsqueeze(0))
#             actions = [torch.argmax(l, dim=1).item() for l in logits_list]
#             actions_np = np.array(actions)
#
#         next_obs, _, done, info = env.step(actions_np)
#
#         # 记录每一步的详情
#         record = info.copy()
#         record['action_cooling1'] = actions_np[0]
#         record['action_ice'] = actions_np[1]
#         record['action_cooling2'] = actions_np[2]
#         record['action_snow'] = actions_np[3]
#         results.append(record)
#
#         obs = next_obs
#
#     df_res = pd.DataFrame(results)
#     df_res['date'] = pd.to_datetime(df_res['date'])
#
#     # --- 可视化 ---
#     os.makedirs(output_dir, exist_ok=True)
#
#     # 图1: 总能耗对比
#     plt.figure(figsize=(12, 6))
#     plt.plot(df_res['date'], df_res['base_total'], label='原始能耗 (Baseline)', color='gray', alpha=0.5)
#     plt.plot(df_res['date'], df_res['optimized_total'], label='优化后能耗 (PPO)', color='green', linewidth=1.5)
#     plt.title('雪场能耗优化效果对比')
#     plt.ylabel('能耗 (kWh)')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.savefig(f"{output_dir}/comparison_total.png")
#
#     # 图2: 节能动作热力图 (展示Agent什么时候开大节能，什么时候保守)
#     fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
#     scenarios = ['cooling_room1', 'ice_storage', 'cooling_room2', 'snowmaking']
#     cols = ['action_cooling1', 'action_ice', 'action_cooling2', 'action_snow']
#
#     for i, (ax, name, col) in enumerate(zip(axes, scenarios, cols)):
#         ax.plot(df_res['date'], df_res[col], marker='o', markersize=2, linestyle='-', linewidth=0.5)
#         ax.set_ylabel('节能等级 (0-4)')
#         ax.set_title(f'{name} 节能策略')
#         ax.set_yticks(range(5))
#         ax.grid(True, axis='y', alpha=0.3)
#
#         # 标记节假日背景
#         holidays = df_res[df_res['is_holiday'] == 1]['date']
#         for h in holidays:
#             ax.axvline(h, color='red', alpha=0.1)
#
#     plt.xlabel('日期')
#     plt.tight_layout()
#     plt.savefig(f"{output_dir}/strategy_details.png")
#
#     # 保存CSV
#     csv_path = f"{output_dir}/optimized_strategy.csv"
#     df_res.to_csv(csv_path, index=False)
#
#     total_saved = df_res['total_saved'].sum()
#     original_total = df_res['base_total'].sum()
#     save_pct = (total_saved / original_total) * 100
#
#     print(f"\n✅ 评估完成!")
#     print(f"总计节约能耗: {total_saved:.2f} kWh")
#     print(f"总节约比例: {save_pct:.2f}%")
#     print(f"结果已保存至: {output_dir}")
#
#
# def generate_strategy_report(df_res, output_dir):
#     """
#     生成人类可读的节能策略报告
#     """
#     report_path = os.path.join(output_dir, "human_readable_report.txt")
#
#     # 映射动作等级到具体含义
#     level_desc = {0: "全速运行 (0%)", 1: "轻度节能 (10%)", 2: "中度节能 (20%)", 3: "深度节能 (30%)",
#                   4: "极限节能 (40%)"}
#     scenarios = {
#         'action_cooling1': '制冷机房1',
#         'action_ice': '冰蓄冷',
#         'action_cooling2': '制冷机房2',
#         'action_snow': '造雪系统'
#     }
#
#     with open(report_path, "w", encoding="utf-8") as f:
#         f.write("=" * 50 + "\n")
#         f.write("⛄ 雪场 AI 节能策略分析报告 ⛄\n")
#         f.write("=" * 50 + "\n\n")
#
#         # --- 1. 总体概况 ---
#         total_saved = df_res['total_saved'].sum()
#         original_total = df_res['base_total'].sum()
#         save_pct = (total_saved / original_total) * 100
#
#         f.write(f"【总体成效】\n")
#         f.write(f"总原始能耗: {original_total:,.2f} kWh\n")
#         f.write(f"总节约能耗: {total_saved:,.2f} kWh\n")
#         f.write(f"综合节能率: {save_pct:.2f}%\n\n")
#
#         # --- 2. 场景化策略分析 (AI 学到了什么规律?) ---
#         f.write(f"【AI 策略规律总结】\n")
#         f.write("模型根据不同场景制定的平均节能等级 (0-4):\n\n")
#
#         # 对比 工作日 (0) vs 节假日 (1)
#         group_holiday = df_res.groupby('is_holiday')[list(scenarios.keys())].mean()
#
#         for condition, name in [(0, "工作日 (客流低)"), (1, "节假日 (客流高)")]:
#             f.write(f"--- {name} 策略 ---\n")
#             if condition in group_holiday.index:
#                 row = group_holiday.loc[condition]
#                 for col, device_name in scenarios.items():
#                     avg_lvl = row[col]
#                     advice = "建议维持现状"
#                     if avg_lvl > 2.5:
#                         advice = "建议深度节能"
#                     elif avg_lvl > 1.5:
#                         advice = "建议中度节能"
#                     elif avg_lvl < 0.5:
#                         advice = "建议全速保障体验"
#
#                     f.write(f"  • {device_name}: 平均档位 {avg_lvl:.1f} -> {advice}\n")
#             f.write("\n")
#
#         # --- 3. 每日操作建议表 (前10条示例) ---
#         f.write(f"【每日操作建议表 (示例前 10 天)】\n")
#         f.write(f"{'日期':<12} | {'类型':<6} | {'制冷1':<8} | {'冰蓄冷':<8} | {'制冷2':<8} | {'造雪':<8}\n")
#         f.write("-" * 70 + "\n")
#
#         for _, row in df_res.head(10).iterrows():
#             date_str = row['date'].strftime('%Y-%m-%d')
#             type_str = "节假日" if row['is_holiday'] == 1 else "工作日"
#             c1 = row['action_cooling1']
#             ice = row['action_ice']
#             c2 = row['action_cooling2']
#             snow = row['action_snow']
#             f.write(f"{date_str:<12} | {type_str:<6} | 档位 {c1:<3} | 档位 {ice:<3} | 档位 {c2:<3} | 档位 {snow:<3}\n")
#
#         f.write("\n(完整每日策略请查看同目录下的 optimized_strategy.csv 文件)\n")
#
#     print(f"📄 策略报告已生成: {report_path}")
#
#
# def evaluate_and_visualize(agent, data_df, output_dir):
#     """
#     更新后的评估函数，集成了报告生成功能
#     """
#     env = SkiResortEnergyEnv(data_df)
#     obs = env.reset()
#     done = False
#
#     results = []
#     agent.eval()
#     device = next(agent.parameters()).device
#
#     print("正在生成策略...")
#
#     while not done:
#         with torch.no_grad():
#             obs_t = torch.as_tensor(obs, dtype=torch.float32).to(device)
#             # 获取动作 (使用确定性最大的动作)
#             logits_list, _ = agent(obs_t.unsqueeze(0))
#             actions = [torch.argmax(l, dim=1).item() for l in logits_list]
#             actions_np = np.array(actions)
#
#         next_obs, _, done, info = env.step(actions_np)
#
#         record = info.copy()
#         # 记录具体的动作等级 (0-4)
#         record['action_cooling1'] = actions_np[0]
#         record['action_ice'] = actions_np[1]
#         record['action_cooling2'] = actions_np[2]
#         record['action_snow'] = actions_np[3]
#         results.append(record)
#
#         obs = next_obs
#
#     df_res = pd.DataFrame(results)
#     df_res['date'] = pd.to_datetime(df_res['date'])
#
#     # --- 保存和可视化 ---
#     os.makedirs(output_dir, exist_ok=True)
#
#     # 1. 保存原始 CSV (这是最详细的数据源)
#     csv_path = f"{output_dir}/optimized_strategy.csv"
#     df_res.to_csv(csv_path, index=False)
#
#     # 2. 生成图表
#     plt.figure(figsize=(12, 6))
#     plt.plot(df_res['date'], df_res['base_total'], label='原始能耗', color='gray', alpha=0.5)
#     plt.plot(df_res['date'], df_res['optimized_total'], label='AI优化后', color='green', linewidth=1.5)
#     plt.title('能耗优化对比')
#     plt.legend()
#     plt.savefig(f"{output_dir}/comparison.png")
#     plt.close()
#
#     # 3. [新增] 生成人类可读报告
#     generate_strategy_report(df_res, output_dir)
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--data", type=str, default="generated_energy_data.json")
#     parser.add_argument("--epochs", type=int, default=50)  # 训练轮数
#     parser.add_argument("--rollout_steps", type=int, default=1024)  # 每次更新收集的数据量
#     parser.add_argument("--batch_size", type=int, default=64)
#     parser.add_argument("--lr", type=float, default=3e-4)
#     parser.add_argument("--gamma", type=float, default=0.99)
#     parser.add_argument("--gae_lambda", type=float, default=0.95)
#     parser.add_argument("--clip_coef", type=float, default=0.2)
#     parser.add_argument("--ent_coef", type=float, default=0.01)
#     parser.add_argument("--vf_coef", type=float, default=0.5)
#     parser.add_argument("--update_epochs", type=int, default=10)
#     args = parser.parse_args()
#
#     # 1. 加载数据
#     if not os.path.exists(args.data):
#         print(f"❌ 错误: 找不到文件 {args.data}，请确保该文件在当前目录下。")
#         return
#
#     print(f"📂 加载数据: {args.data}")
#     with open(args.data, 'r', encoding='utf-8') as f:
#         json_data = json.load(f)
#
#     df = pd.DataFrame(json_data)
#     df['date'] = pd.to_datetime(df['date'])
#
#     # 2. 训练
#     agent, _ = train_ppo(args, df)
#
#     # 3. 评估与保存
#     evaluate_and_visualize(agent, df, "optimized_results")
#
#
# if __name__ == "__main__":
#     main()
"""
雪场节能 AI 系统 V4 - 智能模拟增强版
功能：
1. 读取少量真实数据作为基准 (Seed Data)。
2. 智能模拟生成 365 天的季节性数据 (Data Augmentation)。
3. 使用 PPO 算法进行长周期训练。
4. 输出年度节能策略和详细图表。
"""

"""
雪场能源系统 V5 - 六维智慧运维策略整合版
功能：
1. DataSimulator: 智能扩充数据至 365 天。
2. AdvancedSkiResortEnv: 升级的环境，状态空间包含预测、天气和设备效率。
3. PPO Agent: 学习基于多维输入的高级节能策略。
4. 修复 Key Error: 确保 step 函数返回正确的日志信息。
5. 详细策略输出: 给出季节性、设备级的策略洞察。
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import seaborn as sns
import random
import math
from datetime import datetime, timedelta

# --- 配置图表字体 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid", {"font.sans-serif": ['SimHei', 'Arial Unicode MS']})


# ==========================================
# 1. 数据模拟器 (Data Simulator)
# ==========================================

class DataSimulator:
    def __init__(self, seed_json_path):
        self.seed_path = seed_json_path
        self.column_mapping = {
            '制冷机房1': 'cooling_room1',
            '制冷机房2': 'cooling_room2',
            '冰蓄冷': 'ice_storage',
            '造雪系统': 'snowmaking'
        }

    def _load_seed_stats(self):
        with open(self.seed_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        df = pd.DataFrame(raw['data'])
        stats = {}
        for cn_name, en_name in self.column_mapping.items():
            device_data = df[df['device_name'] == cn_name]
            avg_val = device_data['daily_energy'].mean() if not device_data.empty else 0.0
            if avg_val < 10:
                if en_name == 'snowmaking':
                    avg_val = 1500.0
                elif en_name == 'ice_storage':
                    avg_val = 800.0
                else:
                    avg_val = 2000.0
            stats[en_name] = avg_val
        return stats

    def generate_yearly_data(self, year=2024):
        print(f"🔄 正在基于基准特征生成 {year} 全年模拟数据...")
        stats = self._load_seed_stats()
        dates = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-31')
        data_list = []

        for date in dates:
            month = date.month
            is_weekend = date.weekday() >= 5
            day_of_year = date.dayofyear

            winter_factor = max(0, np.cos(2 * np.pi * (day_of_year - 15) / 365))
            summer_factor = max(0, -np.cos(2 * np.pi * (day_of_year - 15) / 365))

            noise = random.uniform(0.9, 1.1)
            holiday_load = 1.15 if is_weekend else 1.0

            # 1. 制冷机房
            c1_val = stats['cooling_room1'] * (0.6 + 0.8 * summer_factor) * holiday_load * noise
            c2_val = stats['cooling_room2'] * (0.5 + 0.9 * summer_factor) * holiday_load * noise

            # 2. 冰蓄冷
            ice_val = stats['ice_storage'] * (0.8 + 0.4 * summer_factor) * noise

            # 3. 造雪系统
            snow_val = 0.0
            if month in [11, 12, 1, 2, 3]:
                snow_val = stats['snowmaking'] * (0.5 + 1.0 * winter_factor) * holiday_load * noise

            is_holiday = 1 if is_weekend else 0

            # 模拟温湿度数据 (供环境特征使用)
            temp_dry = 5 - 15 * np.cos(2 * np.pi * (day_of_year - 20) / 365) + random.uniform(-2, 2)
            humidity = 60 + 20 * np.sin(day_of_year / 30) + random.uniform(-5, 5)

            data_list.append({
                'date': date,
                'is_holiday': is_holiday,
                'cooling_room1': max(0, c1_val),
                'cooling_room2': max(0, c2_val),
                'ice_storage': max(0, ice_val),
                'snowmaking': max(0, snow_val),
                'total_energy': max(0, c1_val + c2_val + ice_val + snow_val),
                'temp_dry': temp_dry,  # 新增
                'humidity': humidity  # 新增
            })

        df = pd.DataFrame(data_list)
        print(f"✅ 数据模拟完成: 共 {len(df)} 天记录")
        return df


# ==========================================
# 2. Advanced 强化学习环境 (Environment)
# ==========================================

class AdvancedSkiResortEnv:
    def __init__(self, data_df, window_size=7):
        self.raw_data = data_df.reset_index(drop=True)
        self.window_size = window_size
        self.current_step = window_size
        self.max_steps = len(data_df) - 1 - 24  # 预留24小时用于预测

        self.scenarios = ['cooling_room1', 'ice_storage', 'cooling_room2', 'snowmaking']
        self.action_dim = 4

        # 4(负荷) + 2(时间) + 2(环境) + 1(预测) + 4(状态/COP) = 13
        self.obs_dim = 13

        self.last_cop = np.ones(4) * 3.5

        self.max_load = self.raw_data[self.scenarios].max().max() + 1e-5
        self.max_total = self.raw_data['total_energy'].max() + 1e-5

    def reset(self):
        self.current_step = self.window_size
        self.last_cop = np.ones(4) * 3.5
        return self._get_observation()

    def _calculate_wet_bulb(self, dry_bulb, humidity):
        """简化湿球温度估算"""
        # 实际更复杂，这里用简化公式体现湿球温度
        return dry_bulb * math.atan(0.15 * (humidity / 10 + 8) ** 0.5) - 4

    def _get_observation(self):
        row = self.raw_data.iloc[self.current_step]

        # 1. 基础设备能耗归一化
        loads = [row[col] / self.max_load for col in self.scenarios]

        # 2. 时间特征 (使用日期的 sin/cos)
        doy = row['date'].dayofyear
        time_feat = [np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)]

        # 3. 环境参数 (来自模拟数据)
        wet_bulb = self._calculate_wet_bulb(row['temp_dry'], row['humidity'])
        env_feat = [row['temp_dry'] / 30.0, wet_bulb / 20.0]

        # 4. 负荷预测 (未来24小时/下一天)
        future_window = self.raw_data.iloc[self.current_step + 1: self.current_step + 25]
        future_load_trend = future_window['total_energy'].mean() / self.max_total
        if np.isnan(future_load_trend): future_load_trend = row['total_energy'] / self.max_total

        # 5. 设备状态 (上一时刻的COP/效率反馈)
        status_feat = self.last_cop / 5.0

        return np.array(loads + time_feat + env_feat + [future_load_trend] + list(status_feat), dtype=np.float32)

    def step(self, actions):
        row = self.raw_data.iloc[self.current_step]

        # 解析动作 (0-4档位 -> 0%-100%功率)
        # 节能档位: 0%, 15%, 25%, 35%, 45% (对应 action 0, 1, 2, 3, 4)
        ratios = [0.0, 0.15, 0.25, 0.35, 0.45]
        energy_saved = [row[self.scenarios[i]] * ratios[actions[i]] for i in range(self.action_dim)]
        total_saved = sum(energy_saved)

        # 模拟环境参数
        wet_bulb = self._calculate_wet_bulb(row['temp_dry'], row['humidity'])

        # --- 动态COP模拟 (为下一时刻的观测提供反馈) ---
        current_cops = []
        temp_dry = row['temp_dry']

        # C1/C2/ICE (制冷和蓄冷)
        for i in [0, 1, 2]:
            base_cop = 4.0 + (5 - temp_dry) * 0.1  # 气温越低，COP越高
            load_factor_eff = 1.0 - 2.0 * ((actions[i] * 0.25) - 0.75) ** 2  # 偏离 75% 负荷则效率低
            current_cops.append(base_cop * max(0.5, load_factor_eff))

        # SNOW (造雪机)
        if wet_bulb > -2:
            cop_snow = 0.1  # 极低效率
        elif wet_bulb > -5:
            cop_snow = 1.5
        else:
            cop_snow = 2.5
        current_cops.append(cop_snow)

        # --- 奖励计算 ---
        # 1. 节能奖励
        reward = (total_saved / self.max_total) * 10.0

        # 2. 造雪机违规惩罚 (环境参数策略)
        penalty_env = 0
        if wet_bulb > -2 and actions[3] > 0:
            penalty_env = actions[3] * 5.0  # 严厉惩罚

        # 3. 需求满足惩罚 (假设总能耗是需求量，节能后不能低于某阈值)
        # 简化：如果总节省比例超过 30%，给予惩罚
        if total_saved / row['total_energy'] > 0.30:
            penalty_env += 1.0

        reward -= penalty_env

        # --- 更新和返回 ---
        self.last_cop = np.array(current_cops)
        self.current_step += 1
        done = self.current_step >= self.max_steps

        # =========== 【关键修复点】返回完整的 info 字典 ===========
        optimized_total = row['total_energy'] - total_saved
        info = {
            'date': row['date'],
            'base_total': row['total_energy'],
            'optimized_total': optimized_total,
            'total_saved': total_saved,
            'is_holiday': row['is_holiday'],
        }
        for i, col in enumerate(self.scenarios):
            info[f"{col}_opt"] = row[col] - energy_saved[i]
        # =======================================================

        return self._get_observation(), reward, done, info


# ==========================================
# 3. PPO 模型 & 训练 (Trained to match OBS_DIM=13)
# ==========================================

class MultiDiscreteActorCritic(nn.Module):
    # OBS_DIM 更改为 13
    def __init__(self, obs_dim=13, action_dim=4, levels=5):
        super().__init__()
        self.action_dim = action_dim
        self.extractor = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.Tanh(),  # 维度增加
            nn.Linear(256, 128), nn.Tanh()
        )
        self.actor_heads = nn.ModuleList([nn.Linear(128, levels) for _ in range(action_dim)])
        self.value_head = nn.Linear(128, 1)

    # (get_action 方法保持不变)
    def forward(self, obs):
        feats = self.extractor(obs)
        logits = [head(feats) for head in self.actor_heads]
        value = self.value_head(feats)
        return logits, value

    def get_action(self, obs, action=None):
        logits_list, value = self.forward(obs)
        dists = [Categorical(logits=l) for l in logits_list]
        if action is None:
            actions = [d.sample() for d in dists]
            action = torch.stack(actions, dim=-1)
        else:
            if action.dim() > 1:
                actions = [action[:, i] for i in range(self.action_dim)]
            else:
                actions = [action[i] for i in range(self.action_dim)]
        log_probs = sum([d.log_prob(a) for d, a in zip(dists, actions)])
        entropy = sum([d.entropy() for d in dists])
        return action, log_probs, entropy, value


def train_ppo(args, data_df):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 使用 Advanced 环境
    env = AdvancedSkiResortEnv(data_df)
    # OBS_DIM 更改为 13
    agent = MultiDiscreteActorCritic(obs_dim=env.obs_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr)

    class Buffer:
        def __init__(self): self.clear()

        def clear(self): self.obs, self.acts, self.logprobs, self.rews, self.vals = [], [], [], [], []

        def add(self, o, a, lp, r, v):
            self.obs.append(o);
            self.acts.append(a);
            self.logprobs.append(lp);
            self.rews.append(r);
            self.vals.append(v)

    buffer = Buffer()
    obs = env.reset()

    print(f"🚀 开始训练 (模拟数据量: {len(data_df)} 天, 状态维度: {env.obs_dim})...")

    for epoch in range(args.epochs):
        ep_reward = 0
        steps = 0
        for _ in range(args.rollout_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32).to(device)
            with torch.no_grad():
                action, log_prob, _, value = agent.get_action(obs_t)

            next_obs, reward, done, _ = env.step(action.cpu().numpy())
            buffer.add(obs, action.cpu().numpy(), log_prob.item(), reward, value.item())

            obs = next_obs
            ep_reward += reward
            steps += 1
            if done: obs = env.reset()

        # PPO Update (保持不变)
        b_obs = torch.tensor(np.array(buffer.obs), dtype=torch.float32).to(device)
        b_acts = torch.tensor(np.array(buffer.acts), dtype=torch.long).to(device)
        b_logprobs = torch.tensor(np.array(buffer.logprobs), dtype=torch.float32).to(device)
        b_vals = torch.tensor(np.array(buffer.vals), dtype=torch.float32).to(device)
        b_rews = torch.tensor(np.array(buffer.rews), dtype=torch.float32).to(device)

        returns = torch.zeros_like(b_rews)
        R = 0
        for t in reversed(range(len(b_rews))):
            R = b_rews[t] + 0.95 * R
            returns[t] = R
        advantages = returns - b_vals

        for _ in range(3):
            _, new_logprob, entropy, new_vals = agent.get_action(b_obs, b_acts)
            ratio = (new_logprob - b_logprobs).exp()
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages
            loss = -torch.min(surr1, surr2).mean() + 0.5 * (
                        (new_vals.squeeze() - returns) ** 2).mean() - 0.01 * entropy.mean()

            optimizer.zero_grad();
            loss.backward();
            optimizer.step()

        buffer.clear()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{args.epochs} | Avg Reward/Step: {ep_reward / steps:.4f}")

    return agent


# ==========================================
# 4. 可视化与报告
# ==========================================

def visualize_and_report(agent, data_df, output_dir):
    # 使用 Advanced 环境
    env = AdvancedSkiResortEnv(data_df)
    obs = env.reset()
    done = False
    results = []
    agent.eval()
    device = next(agent.parameters()).device

    scenarios = ['cooling_room1', 'ice_storage', 'cooling_room2', 'snowmaking']
    cn_names = ['制冷机房1', '冰蓄冷', '制冷机房2', '造雪系统']

    print("📈 正在生成全年策略评估...")
    while not done:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).to(device)
            logits, _ = agent(obs_t.unsqueeze(0))
            actions = [torch.argmax(l, dim=1).item() for l in logits]

        # 确保 step 返回 info
        next_obs, _, done, info = env.step(np.array(actions))

        record = info.copy()
        for i, name in enumerate(scenarios): record[f'action_{name}'] = actions[i]
        results.append(record)
        obs = next_obs

    df_res = pd.DataFrame(results)
    if df_res.empty: return

    os.makedirs(output_dir, exist_ok=True)
    df_res.to_csv(f"{output_dir}/yearly_strategy.csv", index=False)

    # --- 图表 1: 全年能耗概览 ---
    plt.figure(figsize=(12, 6))
    plt.plot(df_res['date'], df_res['base_total'], color='gray', alpha=0.3, label='原始模拟能耗')
    plt.plot(df_res['date'], df_res['optimized_total'], color='#2ca02c', linewidth=1.5, label='AI优化后能耗')
    plt.title('2024年 全年能耗优化预测 (模拟)')
    plt.legend()
    plt.savefig(f"{output_dir}/1_yearly_overview.png")

    # --- 图表 2: 分设备动作热力图 ---
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    for i, (en, cn) in enumerate(zip(scenarios, cn_names)):
        ax = axes[i]
        ax.plot(df_res['date'], df_res[f'action_{en}'], color='#1f77b4', linewidth=1)
        ax.fill_between(df_res['date'], df_res[f'action_{en}'], 0, alpha=0.3, color='#1f77b4')
        ax.set_ylabel('节能档位 (0-4)')
        ax.set_title(f"{cn} - 智能控制策略")
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.grid(True, axis='y', alpha=0.3)
    plt.xlabel('日期')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/2_device_strategy.png")

    # --- 报告生成 ---
    with open(f"{output_dir}/strategy_report.txt", "w", encoding="utf-8") as f:
        total_saved = df_res['total_saved'].sum()
        total_base = df_res['base_total'].sum()
        f.write("=== 🎿 雪场年度节能 AI 最终策略报告 ===\n\n")
        f.write(f"【年度总成效预测】\n")
        f.write(f"原始预估总能耗: {total_base:,.0f} kWh\n")
        f.write(f"AI优化后总能耗: {(total_base - total_saved):,.0f} kWh\n")
        f.write(f"年度预计节约:   {total_saved:,.0f} kWh ({(total_saved / total_base) * 100:.1f}%)\n\n")

        f.write("【基于人工智能的智慧运维策略洞察】\n")
        f.write("模型通过感知 (负荷、温湿度、设备效率) 和预测 (未来负荷)，学习到以下高级策略：\n\n")

        winter_data = df_res[df_res['date'].dt.month == 1]
        summer_data = df_res[df_res['date'].dt.month == 7]

        f.write("❄️ **冬季 (1月) 典型策略** (侧重造雪效率):\n")
        for en, cn in zip(scenarios, cn_names):
            lvl = winter_data[f'action_{en}'].mean()
            advice = "低负荷运行以平衡"
            if cn == '造雪系统' and lvl > 2:
                advice = "仅在湿球温度低于 -5℃ 时开启高档位"
            elif cn.startswith('制冷'):
                advice = "尽量关闭，或低负荷运行在 75% 最佳效率点"
            f.write(f"  - {cn}: 平均档位 {lvl:.1f} -> {advice}\n")

        f.write("\n☀️ **夏季 (7月) 典型策略** (侧重制冷保障):\n")
        for en, cn in zip(scenarios, cn_names):
            lvl = summer_data[f'action_{en}'].mean()
            advice = "极少运行或关闭"
            if cn.startswith('制冷') and lvl > 2:
                advice = "高峰期避免全开，利用冰蓄冷在谷电时段制冷"
            elif cn == '冰蓄冷':
                advice = "优先在夜间谷电时段 (COP高) 储存冷量"
            f.write(f"  - {cn}: 平均档位 {lvl:.1f} -> {advice}\n")

        f.write("\n[详细每日执行计划已导出至 yearly_strategy.csv]\n")


# ==========================================
# 主程序
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 保持默认文件名，你需要确保 JSON 文件名一致
    parser.add_argument("--data", type=str, default="energy_data_export_20251214_163709.json")
    parser.add_argument("--epochs", type=int, default=150)  # 增加训练轮次
    parser.add_argument("--rollout_steps", type=int, default=365)  # 适配一年数据
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"❌ 找不到文件: {args.data}，请确认文件名。")
    else:
        # 1. 模拟生成数据
        simulator = DataSimulator(args.data)
        simulated_df = simulator.generate_yearly_data(year=2024)

        # 2. 训练 (使用 Advanced 环境和 13 维状态)
        agent = train_ppo(args, simulated_df)

        # 3. 展示
        visualize_and_report(agent, simulated_df, "simulated_results_advanced")
        print(f"\n✨ 所有工作已完成！请查看文件夹: simulated_results_advanced")