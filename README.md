# 交互式二手房数据分析系统

基于 Flask + 机器学习的二手房价格分析与预测平台。

## 功能

### 数据管理
- 支持 CSV/Excel 文件上传
- 自动数据清洗（缺失值处理、异常值检测）
- 智能特征工程（自动提取卧室数、楼层编码等）

### 可视化分析
- 多种图表类型（柱状图、散点图、箱线图、热力图）
- 一键生成常见图表
- 自定义图表配置

### 机器学习
- **随机森林回归** — 高精度房价预测（R² ≈ 0.85）
- **线性回归** — 基础预测模型
- **K-Means 聚类** — 子市场划分

### 智能房价估算器
- 表单输入（户型、楼层、面积、梯户比）
- 实时价格预测
- 自动房屋等级分类

## 快速开始

### 环境要求
- Python 3.8+
- pip

### 安装

```bash
# 安装依赖
pip install -r requirements.txt

# macOS (Homebrew Python)
pip3 install --break-system-packages -r requirements.txt

# 启动
python run.py
```

打开浏览器访问 http://127.0.0.1:5000

## 项目结构

```
PyHomework_Test1 2/
├── app.py                      # Flask 主应用
├── run.py                      # 启动脚本
├── config.py                   # 配置
├── requirements.txt            # 依赖
├── modules/                    # 核心模块
│   ├── analyzer.py            # 机器学习算法
│   ├── data_cleaner.py        # 数据清洗
│   ├── data_loader.py         # 数据加载
│   ├── feature_engineering.py # 特征工程
│   └── visualizer.py          # 可视化
├── templates/                  # HTML 模板
├── static/                     # 静态资源
├── datasets/                   # 示例数据
├── docs/                       # 文档
└── test_predictor.py          # 测试脚本
```

## 详细文档

- [随机森林使用说明](docs/随机森林使用说明.md)
- [项目结构说明](docs/项目结构说明.md)

## 技术栈

### 后端
- Flask 3.1.3
- pandas 2.0+
- numpy 1.24+
- scikit-learn 1.3+

### 前端
- Bootstrap 5
- ECharts

## 算法性能

| 算法 | R² 分数 | RMSE |
|------|---------|------|
| 线性回归 | ~0.65 | ~42万 |
| 随机森林 | ~0.85 | ~26万 |

## 数据格式

### 支持的列名

| 必需列 | 说明 | 示例 |
|--------|------|------|
| 成交价格 | 房屋成交总价（万元） | 251 |
| 房屋户型 | 房屋格局 | 3室2厅1厨1卫 |
| 所在楼层 | 楼层信息 | 中楼层 (共6层) |
| 建筑面积 | 建筑面积（平方米） | 106.85 |
| 梯户比例 | 电梯与住户比例 | 一梯两户 |
| 建成年代 | 建造年份 | 2002 |

### CSV 示例

```csv
小区,成交时间,成交价格,房屋户型,所在楼层,建筑面积,梯户比例,建成年代,装修情况
阳光城,2021-01-01,251,3室2厅1厨1卫,中楼层 (共6层),106.85,一梯两户,2002,精装
```

## API 接口

### 页面路由

| 路由 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 首页 |
| `/clean` | GET | 数据清洗页 |
| `/analysis_center` | GET | 分析中心 |

### 数据上传

```
POST /upload
Content-Type: multipart/form-data
参数: file (CSV 或 Excel)
```

```
GET /use_sample_data
```

### 数据查询

```
GET /api/data/preview?page=1&per_page=50
GET /api/data/info
GET /api/data/price_distribution
```

### 数据清洗

```
POST /api/clean/missing     # 处理缺失值
POST /api/clean/outliers    # 移除异常值
POST /api/clean/auto        # 自动清洗
```

### 可视化

```
POST /api/visualize/chart   # 获取图表数据
GET /api/visualize/columns  # 获取可用列
```

### 机器学习

```
POST /api/analyze/cluster        # K-Means 聚类
POST /api/analyze/elbow          # 肘部法则
POST /api/analyze/regression     # 线性回归
POST /api/analyze/random_forest  # 随机森林
GET  /api/recommend_features     # 推荐特征
POST /api/submarket_clustering   # 子市场划分
POST /api/predict_price          # 房价预测
```

### 导出

```
GET /export/data
```

## 常见问题

### 安装问题

**pip 安装失败**
```bash
# macOS
pip3 install --break-system-packages -r requirements.txt

# 国内镜像
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

**缺少 openpyxl**
```bash
pip install openpyxl>=3.1.0
```

### 数据上传问题

- 确保文件是 .csv、.xlsx 或 .xls 格式
- CSV 文件建议用 UTF-8-SIG 编码
- 检查列名是否符合要求

### 预测问题

**预测结果为 0 或接近 0**
- 检查是否已上传数据
- 数据量至少需要 10 条
- 检查特征列名是否匹配
- 检查是否有"总价_万"或"单价"列

**调试方法**
```bash
python test_predictor.py
```

### 可视化问题

- 检查浏览器控制台是否有 JS 错误
- 确认选择的列存在且有数据
- 热力图只支持数值型列

## 更新日志

### v2.0
- 添加随机森林回归算法
- 重构智能房价估算器
- 修复梯户比例解析问题
- 完善错误处理

### v1.0
- 基础数据上传和清洗
- 线性回归预测
- K-Means 聚类
- 可视化分析
