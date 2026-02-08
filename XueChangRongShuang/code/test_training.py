"""快速测试训练是否能正常运行"""
import sys
import torch
from hybrid_network import HybridActorCritic

# 创建模型
model = HybridActorCritic(obs_dim=11, hidden_size=384)
model.train()

# 测试单个样本的前向传播（模拟collect_rollout中的情况）
obs = torch.randn(1, 11)  # batch_size=1

try:
    outputs = model.forward(obs, mode='rl')
    print("[OK] Forward pass successful!")
    print("Output keys:", list(outputs.keys()))
    
    # 测试act方法
    actions, log_prob, value = model.act(obs, mode='rl')
    print("[OK] Act method successful!")
    print("Actions:", {k: v.item() if torch.is_tensor(v) else v for k, v in actions.items()})
    
    print("\n[OK] All tests passed! Training should work now.")
except Exception as e:
    print(f"[ERROR] Error: {e}")
    import traceback
    traceback.print_exc()

