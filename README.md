智慧交通道路垃圾检测数据集

| 项目         | 详情                          |
|--------------|-------------------------------|
| 数据集名称   | Litter Street Images Dataset  |
| 数据类型     | 街道垃圾图像检测数据集（目标检测用）    |
| 图像数量     | 4511张（4.5k张）              |
| 关联模型数量 | 1个                           |
| 类别数量     | 7类                           |
| 具体类别     | 烟蒂、玻璃、垃圾、有机物、其他/未知、纸张、塑料 |
 |
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d8a5b1a9cb8c478a9c5757a290bb8da3.png)
、



![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7d4170adbe06405e806c560f352909f7.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3d0341b698074505a9f579eeb296f8d0.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/70ba83a7625d400a80eb1d507d0ea8d8.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d574354e0c66489a86ecd4577087aa7e.png)


### 📊 数据集概览表

| 项目 | 详情 |
|------|------|
| **数据集名称** | Litter Street Images Dataset |
| **任务类型** | 目标检测（Object Detection） |
| **图像总数** | 4,511 张 |
| **类别数量** | 7 类 |
| **具体类别** | `Cigarette`（烟蒂）、`Glass`（玻璃）、`Litter`（垃圾）、`Organic`（有机物）、`Other`（其他/未知）、`Paper`（纸张）、`Plastic`（塑料） |
| **标注格式** | YOLO `.txt` 格式（每张图对应一个标签文件） |
| **推荐划分** | - 训练集：3,609 张（80%）- 验证集：451 张（10%）- 测试集：451 张（10%） |
| **适用模型** | YOLOv5 / YOLOv8 / YOLOv9 / YOLOv10 / YOLOv11 等 |

---

### 📁 推荐目录结构（YOLO 格式）

```bash
litter_street_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

---

### 📄 `dataset.yaml` 配置文件

```yaml
# litter_street_dataset/dataset.yaml
path: ./litter_street_dataset
train: images/train
val: images/val
test: images/test

nc: 7
names: ['Cigarette', 'Glass', 'Litter', 'Organic', 'Other', 'Paper', 'Plastic']
```

> ✅ 类别顺序必须与标签文件中的 class_id 严格对应（0~6）。

---

## ✅ YOLOv8 训练代码（`train_litter.py`）

```python
# train_litter.py
from ultralytics import YOLO

def main():
    # 加载预训练模型（支持 yolov8n/s/m/l/x）
    model = YOLO('yolov8n.pt')  # 可替换为 yolov8s.pt 等

    # 开始训练
    results = model.train(
        data='litter_street_dataset/dataset.yaml',
        epochs=100,
        imgsz=640,
        batch=32,               # 根据 GPU 显存调整（RTX 3060 建议 16~32）
        name='litter_yolov8n',
        cache=True,             # 缓存图像加速训练
        device=0,               # 使用 GPU 0（可设为 'cpu'）
        workers=8,
        patience=20,            # 验证损失不再下降 20 轮后早停
        hsv_h=0.015,            # 色调增强（应对不同光照）
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,           # 旋转增强（±10°）
        translate=0.1,
        scale=0.5,
        mosaic=1.0,             # Mosaic 增强（提升小目标如烟蒂的检测）
        flipud=0.0,
        fliplr=0.5,             # 左右翻转
        save=True,
        exist_ok=False
    )

    print(f"✅ 训练完成！最佳模型路径：{results.save_dir}/weights/best.pt")

if __name__ == '__main__':
    main()
```

---

### 🔧 命令行训练（替代方式）

```bash
yolo detect train \
  data=litter_street_dataset/dataset.yaml \
  model=yolov8n.pt \
  epochs=100 \
  imgsz=640 \
  batch=32 \
  name=litter_yolov8n \
  cache=True \
  device=0
```

---

### 🔍 小目标优化建议（针对“烟蒂”等）

- 启用 `mosaic=1.0`（默认已开启）
- 使用更高分辨率（如 `imgsz=1280`），但需更大显存
- 添加更多近景样本（若数据集中烟蒂数量少，可做复制增强）
- 考虑使用 `yolov8m` 或 `yolov8l` 提升小目标召回率

---

### 🧪 推理测试示例

```python
from ultralytics import YOLO
model = YOLO('runs/detect/litter_yolov8n/weights/best.pt')
results = model('street_litter.jpg')
results[0].show()  # 显示结果
```

---

### 📦 依赖安装

```bash
pip install ultralytics opencv-python numpy
```

> ✅ 支持 Python 3.8+，PyTorch 1.10+

---


