import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, r2_score, mean_squared_error
from sklearn.decomposition import PCA


def perform_clustering(df, columns, n_clusters=3, scale=True):
    """
    K-Means聚类分析
    columns: 用于聚类的数值列名列表
    n_clusters: 聚类数
    scale: 是否标准化数据
    返回聚类结果和评估指标
    """
    '''
    K-Means 聚类：把无标签数据自动分成 K 组，组内相似、组间不同

    例子：选「销售额」「利润」两列，设 K=3，
    聚类数 K=3：把所有房屋分成 3 组，所以结果里有 3 种颜色的点
      原始数据 → K-Means 自动分成：
        - 聚类 0（120行）：销售额中等，利润中等 → 普通产品
        - 聚类 1（45行） ：销售额高，利润高   → 明星产品
        - 聚类 2（35行） ：销售额低，利润低   → 滞销产品

    关键输出：
        轮廓系数 (silhouette_score)	衡量聚类质量：>0.5 表示分得不错；越接近 1 越好；负数表示分错了
        聚类中心	每个簇在各个特征上的平均值（如“聚类1的平均销售额=8500，平均利润=2600”）
        聚类大小	每个簇有多少条数据
    '''
    # 提取数据并去除缺失值.从 DataFrame 中提取用户选择的列，自动删除含缺失值的行
    data = df[columns].dropna()
    X = data.values

    if scale:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X

    # 聚类,创建并训练 KMeans 模型
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # 添加聚类标签到数据
    result_df = data.copy()
    result_df['聚类标签'] = labels

    # 计算轮廓系数（仅当聚类数>1且<样本数时有效）
    if n_clusters > 1 and n_clusters < len(X_scaled):
        sil_score = silhouette_score(X_scaled, labels)
    else:
        sil_score = None

    # 聚类中心（原始尺度）,将聚类中心逆变换回原始尺度
    if scale:
        centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    else:
        centers_original = kmeans.cluster_centers_

    # 每个聚类的样本数
    cluster_counts = pd.Series(labels).value_counts().sort_index()

    # 如果用于可视化的列多于2个，用PCA降维到2D
    if len(columns) >= 2:
        viz_x_col, viz_y_col = columns[0], columns[1]
    else:
        viz_x_col, viz_y_col = columns[0], columns[0]

    # 准备可视化数据
    viz_data = []
    for i in range(n_clusters):
        cluster_data = result_df[result_df['聚类标签'] == i]
        viz_data.append({
            'label': f'聚类{i}',
            'x': cluster_data[viz_x_col].tolist(),
            'y': cluster_data[viz_y_col].tolist()
        })

    return {
        'success': True,
        'labels': labels.tolist(),
        'cluster_counts': cluster_counts.to_dict(),
        'centers': {f'聚类{i}': {columns[j]: round(centers_original[i][j], 3)
                                 for j in range(len(columns))}
                    for i in range(n_clusters)},
        'silhouette_score': round(sil_score, 4) if sil_score else None,
        'viz_data': viz_data,
        'viz_x_col': viz_x_col,
        'viz_y_col': viz_y_col,
        'n_samples': len(data)
    }


def elbow_method(df, columns, max_k=10):
    """
    肘部法则：计算不同K值的惯性，帮助选择最佳聚类数
    """
    '''例如
    纵轴惯性(Inertia)：代表每个簇内数据点的 “紧密程度”，值越小说明簇内数据越像。
    曲线趋势：K 从 1 增加到 3 时，惯性快速下降；K=3 之后，下降幅度明显变缓（像胳膊肘一样拐了个弯）。
    结论：K=3 是 “性价比最高” 的分组数 —— 再增加分组（比如 K=4、5），惯性下降很少，只会让分组变碎、失去实际意义，所以你选的 K=3 是合理的。
    '''
    # 从 DataFrame 中提取指定列，并删除含缺失值的行
    data = df[columns].dropna()
    # 将 DataFrame 转为 NumPy 数组，供 sklearn 使用
    X = data.values
    # 标准化：使每个特征的均值为0、标准差为1，消除量纲影响
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    inertias = []  # 用于存储每个 K 值对应的惯性（簇内平方和）
    # 生成 K 值序列：从 1 到 max_k，但不能超过样本总数
    k_values = list(range(1, min(max_k + 1, len(X_scaled) + 1)))
    for k in k_values:
        # 创建 KMeans 模型，固定随机种子确保结果可复现
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)  # 在标准化后的数据上训练
        # inertia_ 是簇内样本到质心的距离平方和，越小表示簇内越紧凑
        inertias.append(round(kmeans.inertia_, 2))

    # 返回 K 值列表和对应的惯性值列表，用于绘制肘部图
    return {'k_values': k_values, 'inertias': inertias}


def perform_regression(df, feature_cols, target_col):
    """
    线性回归分析
    feature_cols: 特征列名列表
    target_col: 目标列名
    """
    '''
    线性回归：用特征 X 预测目标 y，找到最佳拟合直线 y = ax + b

    例子：用「折扣率」预测「销售额」
      拟合结果：y = 5000 + 12000x
      折扣率每增加 1%，销售额平均增加 120

    关键输出：
        R² 分数	    决定系数，范围 0~1。0.72 表示折扣率能解释 72% 的销售额变化
        RMSE	    平均预测误差。RMSE=500 表示预测平均偏差约 ±500 元
        方程	    展示变量间的定量关系
    '''
    # 提取特征矩阵 X 和目标向量 y，去除缺失值数据
    data = df[feature_cols + [target_col]].dropna()
    X = data[feature_cols].values
    y = data[target_col].values

    # 创建并训练线性回归模型
    model = LinearRegression()
    model.fit(X, y)

    # 在训练集上预测（这里为演示方便，实际应划分训练 / 测试集）
    y_pred = model.predict(X)

    # 评估指标
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)

    # 提取模型系数和截距
    coefficients = {feature_cols[i]: round(model.coef_[i], 4) for i in range(len(feature_cols))}
    intercept = round(model.intercept_, 4)

    # 可视化数据（实际值 vs 预测值）
    scatter_data = {
        'actual': y.tolist(),
        'predicted': y_pred.round(2).tolist(),
        'min_val': float(min(y.min(), y_pred.min())),
        'max_val': float(max(y.max(), y_pred.max()))
    }

    return {
        'success': True,
        'r2_score': round(r2, 4),
        'mse': round(mse, 4),
        'rmse': round(rmse, 4),
        'coefficients': coefficients,
        'intercept': intercept,
        'scatter_data': scatter_data,
        'n_samples': len(data),
        'equation': f"y = {intercept} + " + " + ".join(
            [f"({v})×{k}" for k, v in coefficients.items()]
        )
    }
