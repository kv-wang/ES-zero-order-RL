ES toy — 放宽lambda判断的最新实际实验

打开 START_HERE.html 或 batch_ellipsoid_results/relaxed_optimizer/report.html。

放宽判断后，预先提名的“cos＋负证据否决”在三组全任务总体指标上都超过独立调参的λ=1。最终regret比值依次为0.802 [0.776,0.829]、0.916 [0.882,0.951]、0.571 [0.528,0.614]，约降低20%、8%、43%。这是对8个固定toy的几何平均改善，不是奖励准确率提升，也不是每个任务都获胜。

仅将κ从.5降到0，三组比值为0.995、0.968、0.920；缓慢回退为0.934、0.937、0.840；固定轴8步积累为0.929、0.947、0.670。主要进展来自允许椭球持续发挥作用，而不是每个新batch都必须重新证明强对齐。8步积累在长预算的最终值较好，但全程几何曲线比值1.014，不意味着全程都比球形更快。

与原cos相比，新方案在64组改善约11.3%（比值0.887 [0.859,0.916]）；256短组差异不明确（0.974 [0.940,1.008]）；长预算反而差约4.7%（1.047 [1.016,1.081]）。因此这不是全面超越原cos的方案。

同参数关闭椭球后，新方案／λ=1比值为0.569、0.915、0.377，三个区间均低于1，支持形状在这些参数下确有收益。但否决器本身尚无额外收益证据：保持时序与参数、仅关闭否决，新方案／无否决版本为1.002 [0.999,1.005]、1.005 [0.995,1.016]、0.997 [0.983,1.012]。不能把全部改善归功于负证据检验；相同延迟的cos也达到相近效果。

反例仍保留：64组随机回答子集比值1.021 [0.971,1.074]，没有改善；其中80维随机回答为1.035 [1.006,1.064]，略差于球形。256短、长组随机回答子集分别为0.918 [0.875,0.964]、0.713 [0.681,0.747]。长组全任务均值λ约2.20，严格版约1.01，放宽后不再长期停留在球形附近。

当前可采用的判断是：cos提出有界λ，信息不足时允许继续探索；可选地用新样本的负证据压低λ。已有实验支持“避免过度保守”，尚不支持“否决器比不否决更优”。零信号下新方案仍有约78%的更新满足λ>1.1；这是放宽后的代价，不是准确识别梯度的保证。全部方法、反例和配对区间均在下文保留。


当前综合排序（3个预算组等权，8个任务等权；每组先相对λ=1归一化）：
1. guard4: 0.749 [0.725, 0.772]
2. cos4: 0.774 [0.747, 0.801]
3. window8: 0.839 [0.817, 0.860]
4. hold0: 0.903 [0.881, 0.925]
5. fresh4: 0.911 [0.886, 0.935]
6. loose0: 0.961 [0.939, 0.983]
7. validated4: 0.973 [0.953, 0.993]
8. iso: 1.000 [1.000, 1.000]
名次按点估计排列，不表示相邻名次均显著不同。区间按种子成簇，同时
保留三个预算之间的种子相关性。分预算结果见主报告，不能只看综合数。

实验规模：12,288次主测试、9,216次同参数消融，8类toy、64个全新测试种子。
3组：64/步与32,768总量；256/步与32,768总量；256/步与131,072总量。
主方法：lambda=1、原cos、旧fresh、严格验证、零门槛、缓慢回退、8步积累、
cos加负证据否决。全部获得210候选×4校准种子的相同搜索预算。
四个未改动对照仅复用此前相同的校准数据；所有测试均重新运行新种子。
每个固定算法搜索预算相同；在四个新算法间提名还包含额外的算法筛选，
不能把整个新算法家族的总搜索费用说成与单个基线相同。
负证据否决另与同延迟的无否决版比较，分离时序变化与否决作用。
每个单元中的所有方法有相同方向数、题目数、步数与总rollout。

测试前由校准提名的放宽方案：guard4
提名和超参数冻结在 frozen.json、settings.json；测试种子117000–117063。
区间为20,000次配对种子bootstrap，8任务固定；多重比较未校正。
在线自适应的是lambda；beta、学习率、sigma校准后固定。
所有决策只读取奖励，解析梯度仅用于离线诊断，不是LLM实验。

只保留本轮最新结果与必要源码。以前优化结果、报告和压缩包已删除。
一些旧命名源码（study_validated_optimizer.py等）是检查或导入依赖；
它们的旧结果目录没有保留。本轮校准原始数据属于必要复现材料。
control_calibration_provenance.json记录复用校准文件的原配置和SHA256。
临时预计算仅重复相同种子的同一候选，不增加校准样本或测试信息。

安装、核对（在本文件夹执行）：
python -m pip install -r requirements.txt
python -B check_relaxed_optimizer.py
python -B check_current_delivery.py
node check_relaxed_report.js

完整复现（交付物已包含所有原始数据，--resume可复用）：
python -B study_relaxed_optimizer.py --phase init
python -B study_relaxed_optimizer.py --phase calibration --regime b64 --resume
python -B study_relaxed_optimizer.py --phase calibration --regime b256_long --resume
python -B study_relaxed_optimizer.py --phase freeze
python -B study_relaxed_optimizer.py --phase test --regime b64 --resume
python -B study_relaxed_optimizer.py --phase test --regime b256 --resume
python -B study_relaxed_optimizer.py --phase test --regime b256_long --resume
python -B study_relaxed_optimizer.py --phase matched --regime b64 --resume
python -B study_relaxed_optimizer.py --phase matched --regime b256 --resume
python -B study_relaxed_optimizer.py --phase matched --regime b256_long --resume
python -B null_relaxed_optimizer.py
python -B analyze_relaxed_optimizer.py
python -B rank_relaxed_optimizer.py
python -B plot_relaxed_optimizer.py

短256组仅用长校准前128步，另行选择参数。运行器的前缀一致性已检查。
若删除校准NPZ后重跑，运行器会重新计算所有方法，仍使用同样预算。
API：relaxed_alignment_es.maximize_relaxed_reward，mode=hold/window/guard。
回调返回2B×N奖励矩阵；每个元素算一次rollout，没有额外验证调用。
统计量的门槛和合并误差均为工程规则，不是严格置信界。

维护全部文件压缩包（新增/复现文件后执行）：
python -B update_es_toy_archive.py
python -B verify_es_toy_archive.py
ZIP包括文件夹全部普通文件及SHA256清单，排除ZIP本身。
