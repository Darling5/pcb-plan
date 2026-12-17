# PCB Plan

PCB 原理图图像解析。输入原理图图片，输出器件、引脚、导线和网络的 JSON。

- [器件识别](pcb_plan1/segment.py)使用形态学操作与 OCR 位号定位器件。
- [导线提取](pcb_plan1/wire.py)从像素中提取导线并在引脚、交点和拐角处切分。
- [拓扑恢复](pcb_plan1/topology.py)构建连通关系。
- [单图处理流程](pcb_plan1/pipeline.py)串联检测、OCR、导线提取和拓扑恢复。

## 运行

在 Python 3.13 环境中安装依赖。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

准备自己的原理图图片，在同一目录创建 `inputs.json`。图片路径相对于清单。

```json
[
  {"id": "example", "image": "schematic.png"}
]
```

从仓库根目录运行以下命令，结果写入 `out/example.json`。

```sh
python infer_batch.py --manifest inputs.json --config configs/morph.json --out out
```

OCR 使用 [RapidOCR](https://github.com/RapidAI/RapidOCR) 依赖包提供的模型。公开配置默认使用通用形态学检测和 OCR，无需赛事器件库或评测数据。已有合法可用的料号库时，可用 `detector.part_library` 配置其路径。

## 测试

```sh
python -m unittest discover -s tests -q
```
