# 本地运行与人工反馈

默认安装使用 RapidOCR 自带的中文检测和识别模型。安装完成后基础流程无需网络。可选组件请使用单独的虚拟环境。

## 选择 OCR

在另一套 Python 3.12 环境安装原生引擎。初次使用需要下载官方 PP-OCRv5 mobile 检测、识别权重。

```bash
python -m pip install -r requirements.txt paddleocr==3.8.0 paddlepaddle==3.3.1
python audit.py demo --ocr paddle --out runs/paddle
AUDIT_TEST_OCR=paddle python -m unittest discover -v
```

每个文字框独立保留识别置信度与坐标。低置信命中只能送审。高置信命中也要经过语境判断。单张图片解码失败或推理时服务异常会标记复核，生成报告后命令以 2 退出。模型初始化失败会在批次开始前报错。

## 开启语义审核

默认不开启。选择已下载且可信的本地 MLX 模型，或预先启动兼容 OpenAI Chat Completions 的本地多模态服务。两种后端二选一。

```bash
# Apple Silicon。将路径替换为已有的模型目录。
python -m pip install -r requirements.txt mlx-vlm==0.8.6
HF_HUB_OFFLINE=1 python audit.py demo --mlx /path/to/mlx-model \
  --feedback examples/corrections.ndjson --out runs/semantic

# 使用本机服务。请先确认服务本身也只在本地处理图片。
python audit.py demo --port 8080 --model local-vlm \
  --feedback examples/corrections.ndjson --out runs/chat
```

HTTP 适配器只连接 127.0.0.1，不跟随重定向。两次推理分别做图像描述和意图判断。模型输出为 `intent` 和 `reason`。意图只允许 risk、warning、benign、uncertain。模型的解释不作为新的关键词输入。规则仍会单独检查 OCR、标题和文案。

## 纠错与重放

```bash
python audit.py demo
python audit.py correct notice review "海报中有劝阻词，需要结合语境" --feedback runs/feedback.jsonl
python audit.py scan next.jpg --group campaign-b --model-dir runs \
  --feedback runs/feedback.jsonl --port 8080 --model local-vlm --out runs/next
```

也可以在报告里选中样本，填写人工依据并导出 JSONL。纠错记录留在本地，只有启用语义后端时才会检索。默认用图片指纹分组。对同一活动的多张变体，传相同的 `--group`。检索前排除同组和规范化文本完全相同的记录，按中文双字片段做 BM25 排序，最多取 3 条。相同文本的多次纠错优先使用最后一条。仅凭文本无法识别所有近重复，正式评估仍需独立分组留出集。

## 策略版本和文件

```bash
python audit.py catalog --policy guard/policies.json --previous previous.json
python audit.py scan one.jpg two.jpg --confidence 0.85 --policy guard/policies.json --out runs/new
```

每个策略项都有唯一 ID、三级分类路径、动作和字面量词表。演示配置里的 allow 表示语境线索，不会覆盖正向命中并强制放行。同一版本的 ID 应保持稳定。

| 输出 | 用途 |
| --- | --- |
| visual.onnx、visual.json | 本地生成的图形分类器、阈值和校验值 |
| trace.jsonl | 每张图片的文本框、候选、规则、失败阶段、最终原因 |
| report.html | 内嵌缩略图和本次审核数据，自包含静态页面 |
| benchmark.json | 固定合成挑战集的报告，独立于本次输入和自定义策略 |

同一输出目录会替换上一次的追踪文件与页面。使用 `--out` 隔离批次。自有图片、反馈、检查结果请保存在受控目录。
