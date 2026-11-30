# 数据集（2025dai）：设备状态分类

标签：`0` 正常、`1` 预警、`2` 严重。共 30 个预测字段（不含 sample_id 与 label）。

## 文件说明
- `train.csv`：训练集，含标签。
- `validation.csv`：验证集，含标签。
- `hidden_test_features.csv`：隐藏测试特征。
- `hidden_test_labels.csv`：教师私有标签，不发给学生。
- `dataset_spec.md`：字段说明。

## 字段
| 字段 | 类型 | 说明 |
|---|---|---|
| `temperature` | 连续数值 | 设备运行温度 |
| `vibration` | 连续数值 | 振动强度 |
| `pressure` | 连续数值 | 运行压力 |
| `current` | 连续数值 | 工作电流 |
| `humidity` | 连续数值 | 环境湿度 |
| `load` | 连续数值 | 设备负载 |
| `runtime` | 整数 | 连续运行时间 |
| `maintenance_count` | 整数 | 历史维护次数 |
| `sensor_type` | 多值类别 | 传感器类型 A/B/C |
| `operating_mode` | 多值类别 | 工作模式 eco/normal/boost |
| `oil_temperature` | 连续数值 | 润滑油温度 |
| `acoustic_level` | 连续数值 | 声学强度 |
| `shift_code` | 多值类别 | 班次 day/swing/night |
| `voltage` | 连续数值 | 供电电压 |
| `cooling_efficiency` | 连续数值 | 冷却效率 |
| `manufacturer` | 多值类别 | 厂家类别 |
| `bearing_wear_index` | 连续数值 | 轴承磨损综合指标 |
| `thermal_stress_index` | 连续数值 | 热应力指标 |
| `pressure_fluctuation` | 连续数值 | 压力波动指标 |
| `condensation_index` | 连续数值 | 凝露风险指标 |
| `maintenance_risk` | 连续数值 | 维护与运行综合指标 |
| `torque_load_interaction` | 连续数值 | 扭矩代理与负载综合指标 |
| `coolant_degradation` | 连续数值 | 冷却液老化代理指标 |
| `flow_rate` | 连续数值 | 流量估计值 |
| `lubricant_viscosity` | 连续数值 | 润滑油黏度估计值 |
| `ambient_temperature` | 连续数值 | 环境温度 |
| `vibration_frequency` | 连续数值 | 振动频率指标 |
| `region_code` | 多值类别 | 区域编码 |
| `sensor_calibration_offset` | 连续数值 | 传感器校准偏移量 |
| `power_factor` | 连续数值 | 功率因数估计值 |

## 数据划分
总样本数：9120；训练/验证/隐藏测试比例：60%/22%/18%。实际行数以 CSV 为准。

## 使用规范
- `sample_id` 仅用于对齐，不得作为模型输入。
- 数值字段可按模型需要进行缩放或变换；多值类别字段应使用合适的编码方式。
- 允许并鼓励进行相关性分析、特征消融、特征组合、异常/边界样本分析和模型调参。
- 使用验证集调参，不得利用隐藏测试标签选模型。
- 数据为教学模拟数据，不用于真实设备安全判断。
