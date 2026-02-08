"""
推理函数：确保模型输出的4个值强制落在对应范围内
"""

import torch
import numpy as np
from typing import Dict
from hybrid_network import HybridActorCritic


def predict_with_constraints(model: HybridActorCritic, state: np.ndarray, device: torch.device, mode='rl') -> Dict:
    """
    使用模型预测，并强制约束输出值在范围内
    
    Args:
        model: 训练好的模型
        state: 输入状态（11维特征）
        device: 设备
        mode: 'supervised' 或 'rl'
    
    Returns:
        约束后的4个输出值
    """
    model.eval()
    
    # 转换为tensor
    state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    
    with torch.no_grad():
        if mode == 'supervised':
            # 监督学习预测
            outputs = model(state_tensor, mode='supervised')
            
            # 1. 冷风机数（Normal分布，回归任务，使用mean并取整）
            fcu_pred = outputs['fcu_mean'].item()
            fcu_pred = int(np.clip(np.round(fcu_pred), 0, 82))  # 取整并强制约束
            
            # 2. 制冷主机数（Normal分布，回归任务，使用mean并取整）
            chiller_pred = outputs['chiller_mean'].item()
            chiller_pred = int(np.clip(np.round(chiller_pred), 0, 5))  # 取整并强制约束
            
            # 3. 温度（Normal，使用均值）
            temp_pred = outputs['temp_mean'].item()
            temp_pred = float(np.clip(temp_pred, -8.0, -2.0))  # 强制约束
            
            # 4. COP（Normal，使用均值）
            cop_pred = outputs['cop_mean'].item()
            cop_pred = float(np.clip(cop_pred, 2.1, 100.0))  # 强制约束
            
        else:  # mode == 'rl'
            # 强化学习预测（采样）
            actions, _, _ = model.act(state_tensor, mode='rl')
            
            # 约束动作值（act方法内部已经约束，这里再次确保）
            fcu_pred = actions['fcu_count'].cpu().item() if torch.is_tensor(actions['fcu_count']) else actions['fcu_count']
            chiller_pred = actions['chiller_count'].cpu().item() if torch.is_tensor(actions['chiller_count']) else actions['chiller_count']
            temp_pred = actions['temp'].cpu().item() if torch.is_tensor(actions['temp']) else actions['temp']
            cop_pred = actions['cop'].cpu().item() if torch.is_tensor(actions['cop']) else actions['cop']
            
            # 强制约束（双重保险）
            fcu_pred = int(np.clip(fcu_pred, 0, 82))
            chiller_pred = int(np.clip(chiller_pred, 0, 82))
            temp_pred = float(np.clip(temp_pred, -8.0, -2.0))
            cop_pred = float(np.clip(cop_pred, 2.1, 100.0))
    
    return {
        'fcu_count': fcu_pred,
        'chiller_count': chiller_pred,
        'temp': temp_pred,
        'cop': cop_pred
    }


def batch_predict_with_constraints(model: HybridActorCritic, states: np.ndarray, device: torch.device, mode='rl') -> Dict:
    """
    批量预测，并强制约束输出值在范围内
    
    Args:
        model: 训练好的模型
        states: 输入状态批次 (batch_size, 11)
        device: 设备
        mode: 'supervised' 或 'rl'
    
    Returns:
        约束后的4个输出值批次
    """
    model.eval()
    
    # 转换为tensor
    states_tensor = torch.tensor(states, dtype=torch.float32, device=device)
    batch_size = states_tensor.shape[0]
    
    with torch.no_grad():
        if mode == 'supervised':
            # 监督学习预测
            outputs = model(states_tensor, mode='supervised')
            
            # 1. 冷风机数（Normal分布，回归任务，使用mean并取整）
            fcu_preds = outputs['fcu_mean'].cpu().numpy()
            fcu_preds = np.clip(np.round(fcu_preds), 0, 82).astype(int)  # 取整并强制约束
            
            # 2. 制冷主机数（Normal分布，回归任务，使用mean并取整）
            chiller_preds = outputs['chiller_mean'].cpu().numpy()
            chiller_preds = np.clip(np.round(chiller_preds), 0, 5).astype(int)  # 取整并强制约束
            
            # 3. 温度
            temp_preds = outputs['temp_mean'].cpu().numpy()
            temp_preds = np.clip(temp_preds, -8.0, -2.0).astype(float)  # 强制约束
            
            # 4. COP
            cop_preds = outputs['cop_mean'].cpu().numpy()
            cop_preds = np.clip(cop_preds, 2.1, 100.0).astype(float)  # 强制约束
            
        else:  # mode == 'rl'
            # 强化学习预测（逐个样本采样，因为act方法只支持单样本）
            fcu_preds = []
            chiller_preds = []
            temp_preds = []
            cop_preds = []
            
            for i in range(batch_size):
                state_single = states_tensor[i:i+1]
                actions, _, _ = model.act(state_single, mode='rl')
                
                fcu_val = actions['fcu_count'].cpu().item() if torch.is_tensor(actions['fcu_count']) else actions['fcu_count']
                chiller_val = actions['chiller_count'].cpu().item() if torch.is_tensor(actions['chiller_count']) else actions['chiller_count']
                temp_val = actions['temp'].cpu().item() if torch.is_tensor(actions['temp']) else actions['temp']
                cop_val = actions['cop'].cpu().item() if torch.is_tensor(actions['cop']) else actions['cop']
                
                # 强制约束
                fcu_preds.append(int(np.clip(fcu_val, 0, 82)))
                chiller_preds.append(int(np.clip(chiller_val, 0, 5)))
                temp_preds.append(float(np.clip(temp_val, -8.0, -2.0)))
                cop_preds.append(float(np.clip(cop_val, 2.1, 100.0)))
            
            fcu_preds = np.array(fcu_preds)
            chiller_preds = np.array(chiller_preds)
            temp_preds = np.array(temp_preds)
            cop_preds = np.array(cop_preds)
    
    return {
        'fcu_count': fcu_preds,
        'chiller_count': chiller_preds,
        'temp': temp_preds,
        'cop': cop_preds
    }

