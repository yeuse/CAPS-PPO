# CAPS-PPO 开源说明

CAPS-PPO：Condition-aware PPO with Predictive Screening，即具有预测筛选的工况条件化 PPO。

本仓库包含网络结构、独立的 BC/PPO 训练核心、训练后的纯张量权重、训练指令和架构图片。**不包含真实铁路线路数据、站点与里程映射、时刻表、临时限速位置、专家轨迹、实验记录和私有仿真环境。** 因此，它不是可直接复现论文全部实验的完整数据包。

## 问题设定与方法框架

![图1：列车控制问题设定](docs/Figure_1.jpg)

图 1 为途中临时限速控制示意图。站点、坡度条、速度及档位曲线均为示意，照片用于说明，不包含实验线路的实际几何数据。

![图2：CAPS-PPO控制框架](docs/Figure_2.jpg)

图 2 展示状态输入、离线训练和在线预测筛选；具体分支结构见模型卡。

![训练架构图](docs/architecture.jpg)

## 临时限速实验汇总

![图5：临时限速下的方法对比](docs/Figure_5.jpg)

在图中对应的测试设置下，CAPS-PPO、PSO、DP 的策略或规划方案成功执行数分别为 38/45、34/45、0/45。没有返回方案的系统执行不计作规划器成功。

CAPS-PPO 相对 PSO 在 34 个共同成功任务上的总牵引能耗降低 5.64%；其中 9 个名义任务能耗增加 1.32%，25 个附加工况任务降低 9.50%。DP 没有可用于配对能耗比较的共同成功任务。

计算时间是通知后的平均累计计算时间，不是单次网络推理延迟。统计不含仿真推进和共同通知前过程。结果来自复用的开发工况，每个任务仅有一次记录，不能作为独立泛化或重复计时验证。仓库仅展示这张汇总图，不公开底层任务记录与线路数据。

## 快速检查

在仓库根目录执行，Python 版本需为 3.10 及以上：

```bash
python -m pip install -e .
python -m caps_ppo.cli verify --checkpoint weights/caps_ppo.pt
python -m unittest discover -s tests -v
python -m caps_ppo.cli smoke --output runs/smoke
```

`smoke` 使用人工构造的数值状态检查训练、选模和保存流程，不模拟列车物理过程，也不能用于证明节能或可行性。每次运行请使用新的输出目录。

## 使用自己的数据训练

按照 [接口说明](docs/interface.md) 实现 `your_adapter:build_provider(config)`，提供自己的仿真环境、可行示范和固定开发任务。环境负责计算预测动作掩码，以及速度、换挡间隔、力变化、分相和到达要求等约束。

无事件策略训练：

```bash
python -m caps_ppo.cli train --stage normal --adapter your_adapter:build_provider --adapter-config private/normal.json --output runs/normal --seed 9321 --threads 2 --bc-steps 1200 --ppo-updates 64
```

从无事件策略初始化事件策略：

```bash
python -m caps_ppo.cli train --stage event --checkpoint runs/normal/selected.pt --adapter your_adapter:build_provider --adapter-config private/event.json --output runs/event --seed 9321 --threads 2 --bc-steps 1200 --ppo-updates 64
```

继续训练已发布权重的事件分支：

```bash
python -m caps_ppo.cli train --stage event --checkpoint weights/caps_ppo.pt --adapter your_adapter:build_provider --adapter-config private/event.json --output runs/event_refinement --seed 9321 --threads 2 --bc-steps 1200 --ppo-updates 64
```

可加入 `--device cuda` 使用 GPU。仿真是否能并行取决于使用者的环境实现。上述指令用于公开训练核心，不等同于从头复现已发布权重的全部历史训练阶段；早期策略训练、后续无事件修复和私有教师搜索没有完整移植。

## 权重与适用范围

- 输入为 114 维；动作是 181 个档位，范围 −9.0 至 +9.0，步长 0.1。
- 神经网络主体使用两层 256 单元的 Tanh MLP，并保留条件残差、通知前/后分支和无事件修复分支。
- 权重包含 48 个张量，共 852,036 个参数。已去除优化器、轨迹和实验元数据，张量值与源检查点一致。
- 五个线路槽位只保留匿名编码，不提供对应的真实线路名称或里程。新线路需要自行适配和验证，不能通过随意更换编号获得原模型的适用性。
- 选模保护的是固定开发任务上的可行性，不能保证任意新工况都可行。独立测试与计入计算延迟的评估需要另外实施。

完整训练参数见 [英文 README](README.md)，输入定义见 [接口说明](docs/interface.md)，模型边界见 [模型卡](docs/model_card.md)。代码、权重和架构图采用 [MIT 许可](LICENSE)；保密数据不在发布范围内。
