# 混合训练系统使用说明

## 文件说明

1. **generate_training_data.py**: 生成训练数据脚本
   - 生成11维输入特征和4维标签
   - 365天数据，考虑季节性变化
   - 输出JSON格式

2. **hybrid_network.py**: 混合网络架构
   - 共享特征提取器
   - 4个监督学习分支
   - 强化学习分支

3. **simulated_env.py**: 模拟环境
   - 基于训练数据，不需要真实环境交互
   - 基于业务规则计算奖励

4. **hybrid_loss.py**: 混合损失函数
   - 监督学习损失
   - 强化学习损失（PPO）
   - 一致性损失

5. **hybrid_training.py**: 完整训练脚本
   - 渐进式训练流程
   - 预训练 → 混合训练 → 微调

## 使用方法

### 步骤1：生成训练数据

```bash
cd gd/XueChangRongShuang/code
python generate_training_data.py
```

这将生成 `training_data_365days.json` 文件。

### 步骤2：开始训练

```bash
python hybrid_training.py
```

训练流程：
1. 监督学习预训练（50 epochs）
2. 混合训练（100 epochs）
3. 强化学习微调（50 epochs）

### 步骤3：查看结果

训练完成后，模型将保存在 `results/hybrid_model.pt`

## 配置说明

可以在 `hybrid_training.py` 中的 `TrainingConfig` 类中修改配置：

- `pretrain_epochs`: 监督学习预训练轮数
- `mixed_epochs`: 混合训练轮数
- `fine_tune_epochs`: 微调轮数
- `alpha_supervised`: 监督学习权重（默认0.3）
- `beta_rl`: 强化学习权重（默认0.7）
- `gamma_consistency`: 一致性权重（默认0.0）

## 注意事项

1. 确保已安装所需依赖：torch, numpy, pandas
2. 训练数据会自动生成，如果文件已存在则直接加载
3. 训练过程会显示每个阶段的损失和奖励信息

