# run_har_experiment.py

## 使用说明

### 第一步：安装依赖

```bash
pip install numpy pandas scikit-learn faiss-cpu sentence-transformers openai tqdm
```

### 第二步：下载UCI HAR数据集

1. 访问：https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones
2. 下载 `UCI HAR Dataset.zip`
3. 解压到 `./UCI_HAR_Dataset/` 文件夹
4. 确保文件夹内包含 `train/` 和 `test/` 子目录

### 第三步：配置API密钥（可选）

如果使用OpenAI，将 `OPENAI_API_KEY` 替换为您的密钥，`USE_OPENAI` 设为 `True`

如果不使用，`USE_OPENAI` 保持 `False`，脚本将使用模拟结果

### 第四步：运行脚本

```bash
python run_har_experiment.py
```

## 预期输出

脚本将输出：

- 数据加载信息
- 索引构建进度
- 各模型运行进度条
- 最终结果表格（带标准差）
- 保存 `kpc_traces.json`（知识溯源链记录）
- 保存 `experiment_results.json`（完整实验结果）

## 注意事项

1. 首次运行时会下载嵌入模型（约80MB），需要网络连接。
2. 不使用OpenAI时，GPT-4结果使用文献基准值；建议实际调用以获得真实数据。
3. 测试样本数默认设为200个以加快速度；完整实验请将 `SAMPLE_SIZE = len(X_test)`。
4. 多次运行次数默认设为3次；建议设为5次以获得更稳定的统计结果。
