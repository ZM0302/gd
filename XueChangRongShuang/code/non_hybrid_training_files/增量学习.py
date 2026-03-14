from XueChangRongShuang import incremental_learning
import torch

# 增量学习
updated_policy = incremental_learning(
    model_path="../ppo_energy_saving.pt",
    new_data_file="../energy_data_export_20251229_151112.json",
    learning_rate=1e-4,  # 建议使用较小的学习率
    epochs=5
)

# 保存更新后的模型
torch.save(updated_policy.state_dict(), "../ppo_energy_saving.pt")