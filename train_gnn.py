import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import os
import math

def load_data(file_path="/home/yeguangyang/homework/DGraph/data/phase1_gdata.npz"):
    """
    加载NPZ文件并将其转换为PyTorch Geometric Data对象，同时加载边类型信息。
    【关键修复和调试】：确保大规模索引使用 np.int64，并添加调试信息。
    """
    if not os.path.exists(file_path):
        print(f"错误: 找不到数据文件 '{file_path}'。请确保文件路径正确。")
        return None

    print("--- DEBUG: 正在加载 NPZ 文件 ---")
    data = np.load(file_path, allow_pickle=True)
    print("--- DEBUG: NPZ 文件加载成功 ---")

    # 提取核心数据
    print("--- DEBUG: 提取 X (节点特征) ---")
    x = torch.tensor(data['x'], dtype=torch.float) 
    print(f"--- DEBUG: X 形状: {x.shape}, Dtype: {x.dtype}")
    
    # ============== 关键修复 1: 修复 Y 的形状 ==============
    print("--- DEBUG: 提取 Y (节点标签) ---")
    y_raw = torch.tensor(data['y'], dtype=torch.long)
    y = y_raw.squeeze()
    if y.dim() > 1:
        y = y.reshape(-1)
        print(f"--- DEBUG: Y (Reshaped): {y.shape}")
    print(f"--- DEBUG: Y 形状 (原始): {y_raw.shape}, Y 形状 (Squeezed): {y.shape}")
    
    # 2. 边索引：保证使用 torch.long (64位)
    print("--- DEBUG: 提取 Edge_Index (边信息) 并强制 int64 ---")
    edge_index_np = data['edge_index'].astype(np.int64)
    edge_index = torch.tensor(edge_index_np, dtype=torch.long).t().contiguous()
    print(f"--- DEBUG: Edge_Index 形状: {edge_index.shape}, Dtype: {edge_index.dtype}")
    
    # ============== 关键修复 2: 修复 Edge_Type 的形状 ==============
    print("--- DEBUG: 提取 Edge_Type (边类型) ---")
    edge_type_raw = torch.tensor(data['edge_type'], dtype=torch.long)
    # 使用 .squeeze() 确保 edge_type 是 1D 的 [N_edge]
    edge_type = edge_type_raw.squeeze()
    if edge_type.dim() > 1:
        edge_type = edge_type.reshape(-1)
    print(f"--- DEBUG: Edge_Type 形状 (原始): {edge_type_raw.shape}, Edge_Type 形状 (Squeezed): {edge_type.shape}")
    # ============== 关键修复 END ==============
    
    # 3. 掩码索引：确保使用 np.int64
    print("--- DEBUG: 提取 Train/Test Mask 索引并强制 int64 ---")
    train_mask_indices = data['train_mask'].astype(np.int64)
    test_mask_indices = data['test_mask'].astype(np.int64)
    print(f"--- DEBUG: Train Mask 索引数量: {train_mask_indices.size}, Test Mask 索引数量: {test_mask_indices.size}")
    
    N_node = x.size(0)
    
    # 4. 安全地在 NumPy 中创建布尔掩码
    print(f"--- DEBUG: 正在创建大小为 {N_node} 的 NumPy 布尔掩码 ---")
    train_mask_np = np.zeros(N_node, dtype=bool)
    test_mask_np = np.zeros(N_node, dtype=bool)
    
    print("--- DEBUG: 正在执行 NumPy 训练集索引赋值 ---")
    train_mask_np[train_mask_indices] = True
    
    print("--- DEBUG: 正在执行 NumPy 测试集索引赋值 ---")
    test_mask_np[test_mask_indices] = True

    # 5. 将最终的布尔 NumPy 数组转换为 PyTorch 张量
    print("--- DEBUG: 正在将 NumPy 布尔数组转换为 PyTorch 张量 ---")
    train_mask = torch.tensor(train_mask_np)
    test_mask = torch.tensor(test_mask_np)
    
    print("--- DEBUG: 布尔张量转换完成 ---")

    # 构造PyG Data对象
    pyg_data = Data(x=x, edge_index=edge_index, y=y, 
                    edge_type=edge_type, # 添加边类型
                    train_mask=train_mask, test_mask=test_mask)
    
    print("--- DEBUG: PyG Data 对象创建完成 ---")

    print(f"图数据加载完成: 节点数={N_node}, 边数={edge_index.size(1)}, 边类型数量={edge_type.max().item() + 1}")
    return pyg_data

def prepare_masks_and_weights(data, val_ratio=0.2):
    """
    准备训练、验证和损失掩码，并计算加权损失所需的权重。
    """
    print("--- DEBUG: 进入 prepare_masks_and_weights ---")
    # 1. 确定前景训练节点 (Class 0, 1) 的有效索引
    # loss_mask: 针对原始训练集中所有前景节点 (0或1)
    
    # (由于 Y 现在是 1D，此操作现在是安全的)
    print("--- DEBUG: 正在创建 train_foreground_mask ---")
    train_foreground_mask = data.train_mask & (data.y != 2) & (data.y != 3) & (data.y != -100)
    
    print("--- DEBUG: 正在执行 torch.where 查找前景索引 ---")
    train_indices_fg = torch.where(train_foreground_mask)[0].cpu().numpy()
    
    # 2. 从前景训练节点中划分训练集和验证集
    # 使用分层抽样 (stratify) 确保训练集和验证集的类别比例一致
    print("--- DEBUG: 正在执行 train_test_split ---")
    train_indices, val_indices = train_test_split(
        train_indices_fg, 
        test_size=val_ratio, 
        # (由于 Y 现在是 1D，此操作现在是安全的)
        stratify=data.y[train_indices_fg].cpu().numpy(),
        random_state=42 # 确保结果可复现
    )
    
    # 创建最终的布尔掩码
    N_node = data.x.size(0)
    train_mask_final = torch.zeros(N_node, dtype=torch.bool)
    val_mask = torch.zeros(N_node, dtype=torch.bool)
    
    train_mask_final[train_indices] = True
    val_mask[val_indices] = True

    # 3. 计算用于损失的权重 (基于最终训练集)
    train_y_valid = data.y[train_mask_final]
    
    count_c0 = (train_y_valid == 0).sum().item()
    count_c1 = (train_y_valid == 1).sum().item()
    total_count = count_c0 + count_c1

    print(f"最终训练集前景节点: 正常(0)={count_c0}, 欺诈(1)={count_c1}")
    print(f"验证集前景节点: {len(val_indices)}")
    
    # 设定权重: 反比于类别频率
    weight_c0 = total_count / count_c0
    weight_c1 = total_count / count_c1
    
    # 归一化权重
    max_w = max(weight_c0, weight_c1)
    weight_c0 /= max_w
    weight_c1 /= max_w
    
    class_weights = torch.tensor([weight_c0, weight_c1], dtype=torch.float)
    print(f"加权损失权重 (C0, C1): {class_weights.tolist()}")
    
    return train_mask_final, val_mask, class_weights

# ----------------- 2. GNN 模型定义 (RGAT-like) -----------------

class RelationalGAT(torch.nn.Module):
    """
    关系图注意力网络 (RGAT) 简化版。
    为每种边类型创建子图，并在每个子图上运行独立的GAT，最后将结果聚合。
    """
    def __init__(self, in_channels, hidden_channels, out_channels, edge_types_count, heads=4, dropout_rate=0.5):
        super(RelationalGAT, self).__init__()
        
        self.edge_types_count = edge_types_count
        
        # 为每种边类型创建独立 GAT 层 (RGAT核心思想)
        self.convs1 = torch.nn.ModuleList([
            GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout_rate, add_self_loops=True)
            for _ in range(edge_types_count)
        ])
        
        # 聚合后的第二层 GAT (共享权重)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, dropout=dropout_rate, add_self_loops=True)

        self.dropout_rate = dropout_rate

    def forward(self, x, edge_index, edge_type):
        
        # 1. 关系特定的消息传递 (Relational Message Passing)
        # 初始化聚合特征
        h = x.new_zeros(x.size(0), self.convs1[0].out_channels) 
        
        # 遍历每种边类型
        for i, conv in enumerate(self.convs1):
            # 过滤出当前边类型的边索引
            type_mask = (edge_type == i)
            edge_index_type = edge_index[:, type_mask]
            
            # 在该子图上运行 GAT，并累加结果
            # 注意：这里的GATConv内部默认使用注意力进行聚合
            h += conv(x, edge_index_type)
            
        # 2. 共享层处理 (Aggregation and Final Classification)
        x = F.relu(h)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        
        # 第二层 GAT (使用所有边进行聚合)
        x = self.conv2(x, edge_index)
        
        return x

# ----------------- 3. 训练和评估函数 -----------------

def train(model, data, optimizer, criterion, train_mask_final):
    """
    训练模型一个Epoch。
    """
    model.train()
    optimizer.zero_grad()
    
    # 前向传播 (需要 edge_type)
    out = model(data.x, data.edge_index, data.edge_type)
    
    # 仅在最终训练集前景节点上计算损失
    loss = criterion(out[train_mask_final], data.y[train_mask_final])
    
    # 反向传播与优化
    loss.backward()
    optimizer.step()
    
    return loss.item()

@torch.no_grad()
def evaluate(model, data, mask):
    """
    在给定掩码上进行评估，返回 AUC 值。
    """
    model.eval()
    
    # 前向传播 (需要 edge_type)
    out = model(data.x, data.edge_index, data.edge_type)
    
    # 提取前景节点 (Class 0, 1) 的真实标签
    valid_mask = mask & (data.y != 2) & (data.y != 3) & (data.y != -100)
    
    if valid_mask.sum().item() == 0:
        return 0.0 # 无有效样本
        
    probs = F.softmax(out[valid_mask], dim=1)
    
    probs_c1 = probs[:, 1].cpu().numpy()
    true_labels = data.y[valid_mask].cpu().numpy()
    
    # 检查是否可以计算 AUC
    if len(np.unique(true_labels)) < 2:
        return 0.0 # 标签不足两类，无法计算AUC
        
    return roc_auc_score(true_labels, probs_c1)

@torch.no_grad()
def inference(model, data, mask):
    """
    在测试集上进行推理，返回预测概率 P(C1)。
    """
    model.eval()
    
    # 前向传播 (需要 edge_type)
    out = model(data.x, data.edge_index, data.edge_type)
    
    # 应用 Softmax 得到概率分布
    probs = F.softmax(out[mask], dim=1)
    
    # 返回 Class 1 的概率
    probs_c1 = probs[:, 1].cpu().numpy()
    
    return probs_c1

# ----------------- 4. 主执行逻辑 -----------------

def run_challenge():
    """
    执行挑战赛的完整流程。
    """
    # 1. 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 2. 加载数据
    data = load_data()
    if data is None:
        return

    # 3. 准备掩码和损失权重
    train_mask_final, val_mask, class_weights = prepare_masks_and_weights(data)
    
    # 4. 将数据和权重移动到设备上 (这是下一步可能的大内存操作)
    print(f"--- DEBUG: 正在将 Data 对象移动到 {device} ---")
    data = data.to(device)
    class_weights = class_weights.to(device)
    print(f"--- DEBUG: Data 对象移动完成 ---")

    # 5. 初始化模型
    IN_CHANNELS = data.x.size(1) 
    HIDDEN_CHANNELS = 128 # 增大隐藏层，适应更复杂的 RGAT 模型
    OUT_CHANNELS = 2 
    HEADS = 4
    DROPOUT = 0.5
    EDGE_TYPES_COUNT = data.edge_type.max().item() + 1
    
    print("--- DEBUG: 正在初始化模型 ---")
    model = RelationalGAT(
        in_channels=IN_CHANNELS, 
        hidden_channels=HIDDEN_CHANNELS, 
        out_channels=OUT_CHANNELS, 
        edge_types_count=EDGE_TYPES_COUNT,
        heads=HEADS, 
        dropout_rate=DROPOUT
    ).to(device)
    
    # 6. 定义优化器和损失函数 (使用更小的学习率和早停)
    LEARNING_RATE = 0.005 # 降低学习率以提高稳定性
    WEIGHT_DECAY = 5e-4
    EPOCHS = 300 # 增加 Epochs 配合早停
    PATIENCE = 30 # 早停容忍度
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights) 

    # 7. 训练循环 (引入早停)
    best_val_auc = 0.0
    patience_counter = 0
    best_model_state = None
    
    print("\n开始训练 (启用早停机制)...")
    for epoch in tqdm(range(1, EPOCHS + 1), desc="训练进度"):
        loss = train(model, data, optimizer, criterion, train_mask_final)
        
        if epoch % 5 == 0 or epoch == EPOCHS:
            # 评估在验证集上的性能
            val_auc = evaluate(model, data, val_mask)
            
            # 早停逻辑
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                best_model_state = model.state_dict()
                # print(f" [Epoch {epoch:03d}] New best Val AUC: {best_val_auc:.4f}, Loss: {loss:.4f}")
            else:
                patience_counter += 1
                # print(f" [Epoch {epoch:03d}] Val AUC: {val_auc:.4f}, Loss: {loss:.4f}, Patience: {patience_counter}/{PATIENCE}")
                
            if patience_counter >= PATIENCE:
                print(f"\n早停触发！在 Epoch {epoch} 停止训练。")
                break 
    
    print(f"\n训练完成。最佳验证集 AUC: {best_val_auc:.4f}")
    
    # 7. 加载最佳模型进行推理
    if best_model_state:
        model.load_state_dict(best_model_state)
    else:
        print("警告：未保存最佳模型状态，使用当前模型进行推理。")

    # 8. 生成提交结果
    # 提取测试掩码，但仅限于标签为 -100 的节点
    test_mask_final = data.test_mask & (data.y == -100)
    
    if test_mask_final.sum().item() == 0:
         print("警告: 最终测试集为空，无法生成提交文件。请检查数据加载和掩码逻辑。")
         return
         
    # 在最终测试集上进行推理
    print(f"在 {test_mask_final.sum().item()} 个测试节点上进行推理...")
    probs_c1_test = inference(model, data, test_mask_final)
    
    # 格式化提交结果
    probs_c0_test = 1.0 - probs_c1_test
    submission_array = np.stack([probs_c0_test, probs_c1_test], axis=1).astype(np.float32)

    # 打印前几行示例
    print("\n--- 提交结果示例 (前5行) ---")
    print(submission_array[:5])
    print(f"结果数组 Shape: {submission_array.shape}")
    
    # 9. 存储结果 (在实际环境中需要保存为.npy文件)
    output_filename = "submission_results.npy"
    np.save(output_filename, submission_array)
    print(f"\n结果已成功保存到文件: '{output_filename}'，可以直接提交。")


if __name__ == '__main__':
    # ----------------- 依赖检查和提示 -----------------
    try:
        # 运行主逻辑
        run_challenge()

    except ImportError as e:
        print("\n--- 依赖库缺失 ---")
        print(f"请安装以下必需的Python库: {e.name}")
        print("建议使用以下命令安装:")
        print("pip install torch numpy scikit-learn tqdm")
        print("pip install torch-geometric")
        print("注意: PyTorch Geometric (torch-geometric) 的安装可能需要根据您的CUDA版本进行调整。")
    except Exception as e:
        print(f"\n--- 运行过程中发生错误 ---")
        print(f"错误信息: {e}")