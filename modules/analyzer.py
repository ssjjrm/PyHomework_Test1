import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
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
    coefficients = {feature_cols[i]: round(
        model.coef_[i], 4) for i in range(len(feature_cols))}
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


# analyzer.py 新增内容

def auto_clean_data(df):
    """
    一键自动清洗：
      - 缺失值：数值列用中位数填充，类别列用众数填充
      - 异常值：对每个数值列用 IQR 方法移除极端异常值（移除比例 > 5% 则保留）
    返回清洗后的 DataFrame 和清洗报告
    """
    import pandas as pd
    df_clean = df.copy()
    report = {"missing_filled": {}, "outliers_removed": {}}

    # 1. 缺失值处理
    numeric_cols = df_clean.select_dtypes(include=['number']).columns
    categorical_cols = df_clean.select_dtypes(
        include=['object', 'category']).columns

    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            report["missing_filled"][col] = f"用中位数 {median_val:.2f} 填充"
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode(
            )[0] if not df_clean[col].mode().empty else "Unknown"
            df_clean[col].fillna(mode_val, inplace=True)
            report["missing_filled"][col] = f"用众数 '{mode_val}' 填充"

    # 2. 异常值处理（IQR 方法，只处理数值列）
    for col in numeric_cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = (df_clean[col] < lower) | (df_clean[col] > upper)
        outlier_count = outliers.sum()
        # 只移除少于5%的异常值
        if outlier_count > 0 and outlier_count / len(df_clean) <= 0.05:
            df_clean = df_clean[~outliers]
            report["outliers_removed"][col] = f"移除了 {outlier_count} 个异常值"
    return df_clean, report


def recommend_features_for_price(df, target='Price', top_k=5):
    """
    推荐与价格最相关的特征（基于 Pearson 相关系数绝对值）
    返回推荐的特征列名列表及相关系数
    """
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if target not in numeric_cols:
        return [], {}
    corr = df[numeric_cols].corr()[target].abs().sort_values(ascending=False)
    # 排除目标自身
    corr = corr[corr.index != target]
    top_features = corr.head(top_k).index.tolist()
    return top_features, corr.to_dict()


def predict_price(df, feature_cols, target='总价_万', input_values=None):
    """
    训练随机森林模型并预测单个房屋的价格
    feature_cols: 特征列名列表
    target: 目标列名（默认'总价_万'）
    input_values: dict, 键为特征名，值为数值
    返回模型和预测值
    """
    print(f"[DEBUG] 预测房价 - 目标列: {target}, 请求特征: {feature_cols}")
    print(f"[DEBUG] 数据框列: {df.columns.tolist()}")

    # 确保目标列存在
    if target not in df.columns:
        print(f"[WARNING] 目标列 '{target}' 不存在，尝试其他列名")
        # 尝试其他可能的目标列名
        for alt_target in ['Price', '成交价格', '单价']:
            if alt_target in df.columns:
                target = alt_target
                print(f"[INFO] 使用替代目标列: {target}")
                break
        else:
            print(f"[ERROR] 未找到任何价格列")
            return None, 0

    # 过滤出可用的特征列
    available_features = [f for f in feature_cols if f in df.columns]
    print(f"[DEBUG] 可用特征: {available_features}")

    if len(available_features) == 0:
        print(f"[ERROR] 没有可用的特征列")
        return None, 0

    # 提取数据并去除缺失值
    cols_needed = available_features + [target]
    data = df[cols_needed].dropna()

    print(f"[DEBUG] 原始数据行数: {len(df)}, 清洗后行数: {len(data)}")

    if len(data) < 10:
        print(f"[ERROR] 数据量不足: {len(data)} 条，需要至少 10 条")
        return None, 0

    X = data[available_features].values
    y = data[target].values

    print(
        f"[DEBUG] 目标变量统计 - 均值: {y.mean():.2f}, 范围: [{y.min():.2f}, {y.max():.2f}]")

    # 使用随机森林模型（更准确）
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)

    if input_values:
        # 确保输入值顺序与特征列一致，只使用可用的特征
        try:
            input_arr = [[input_values.get(col, 0)
                          for col in available_features]]
            print(f"[DEBUG] 输入值: {input_values}")
            print(f"[DEBUG] 转换后的输入数组: {input_arr}")

            pred = model.predict(input_arr)[0]
            print(f"[INFO] 预测结果: {pred:.2f} 万元")

            # 检查预测值是否合理
            if pred <= 0:
                print(f"[WARNING] 预测值为非正数: {pred}")
                return model, 0

            return model, round(pred, 2)
        except Exception as e:
            print(f"[ERROR] 预测错误: {e}")
            import traceback
            traceback.print_exc()
            return model, 0
    return model, None


def submarket_clustering(df, n_clusters=4):
    """
    专门用于子市场划分的聚类：
    自动选择特征：总价_万, 建筑面积, 卧室数, 房龄, 有电梯等（支持宁波二手房数据）
    返回聚类结果及每个簇的业务解释
    """
    # 选择房屋核心特征（优先使用中文列名）
    core_features = ['总价_万', '建筑面积', '卧室数', '房龄', '有电梯']
    available = [f for f in core_features if f in df.columns]

    # 如果中文列名不够，尝试英文列名作为备选
    if len(available) < 2:
        en_features = ['Price', 'Area', 'Bedrooms', 'Bathrooms', 'Age']
        available = [f for f in en_features if f in df.columns]

    if len(available) < 2:
        # 降级方案：使用所有数值列
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        exclude_cols = ['百度经', '百度纬', '成交年份', '成交周期_天', '调价_次',
                        '带看_次', '关注_人', '浏览_次', '子市场', '聚类标签']
        available = [c for c in numeric_cols if c not in exclude_cols][:5]

    if len(available) < 2:
        return {'success': False, 'error': '缺少必要的数值列，无法划分子市场'}

    data = df[available].dropna()
    if len(data) == 0:
        return {'success': False, 'error': '数据为空，无法聚类'}

    try:
        # 标准化并聚类
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        # 将聚类结果添加回原数据
        result_df = df.copy()
        result_df['子市场'] = labels

        # 确定价格列和面积列用于业务解释
        price_col = '总价_万' if '总价_万' in df.columns else (
            'Price' if 'Price' in df.columns else available[0])
        area_col = '建筑面积' if '建筑面积' in df.columns else ('Area' if 'Area' in df.columns else (
            available[1] if len(available) > 1 else available[0]))
        bedroom_col = '卧室数' if '卧室数' in df.columns else (
            'Bedrooms' if 'Bedrooms' in df.columns else None)

        # 计算每个簇的统计描述及业务解释
        cluster_profiles = []
        for i in range(n_clusters):
            cluster_data = result_df[result_df['子市场'] == i]
            mean_price = cluster_data[price_col].mean()
            mean_area = cluster_data[area_col].mean()
            mean_bedrooms = cluster_data[bedroom_col].mean(
            ) if bedroom_col and bedroom_col in cluster_data else 0
            count = len(cluster_data)

            # 业务标签生成规则
            avg_price_all = df[price_col].mean()
            avg_area_all = df[area_col].mean()

            if mean_price > avg_price_all * 1.2 and mean_area > avg_area_all:
                label = "高端豪宅区"
            elif mean_price < avg_price_all * 0.8 and mean_area < avg_area_all:
                label = "经济紧凑区"
            elif mean_price > avg_price_all and mean_area < avg_area_all:
                label = "城市中心精品区"
            else:
                label = "标准宜居区"

            cluster_profiles.append({
                "cluster_id": i,
                "business_label": label,
                "count": count,
                "avg_price": round(mean_price, 2),
                "avg_area": round(mean_area, 2),
                "avg_bedrooms": round(mean_bedrooms, 2),
                "interpretation": f"{label}：均价{round(mean_price, 0)}万，面积{round(mean_area, 0)}㎡，卧室数{mean_bedrooms:.1f}。"
            })

        # 降维可视化数据（取前两个主要特征）
        viz_x = available[0]
        viz_y = available[1] if len(available) > 1 else available[0]
        viz_data = []
        for i in range(n_clusters):
            cluster = result_df[result_df['子市场'] == i]
            viz_data.append({
                'label': f'子市场{i}: {cluster_profiles[i]["business_label"]}',
                'x': cluster[viz_x].tolist(),
                'y': cluster[viz_y].tolist()
            })

        return {
            'success': True,
            'clusters': labels.tolist(),
            'profiles': cluster_profiles,
            'viz_data': viz_data,
            'viz_x': viz_x,
            'viz_y': viz_y,
            'n_clusters': n_clusters
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': f'聚类失败: {str(e)}'}


def get_default_cluster_features(df):
    """返回用于聚类的默认特征列表（基于宁波数据）"""
    candidates = ['总价_万', '单价', '建筑面积', '卧室数', '房龄', '有电梯', '总楼层', '装修编码']
    available = [c for c in candidates if c in df.columns]
    if len(available) < 2:
        # 降级：使用所有数值列
        numeric = df.select_dtypes(include=['number']).columns.tolist()
        # 排除ID、经纬度等
        exclude = ['百度经', '百度纬', '成交年份', '成交周期_天',
                   '调价_次', '带看_次', '关注_人', '浏览_次']
        available = [c for c in numeric if c not in exclude][:5]
    return available


def get_default_regression_features(df, target='总价_万'):
    """返回与目标最相关的特征（基于相关系数）"""
    numeric = df.select_dtypes(include=['number']).columns.tolist()
    if target not in numeric:
        return []
    corr = df[numeric].corr()[target].abs().sort_values(ascending=False)
    # 排除目标自身和明显无关列
    exclude = [target, '成交年份', '百度经', '百度纬']
    features = [c for c in corr.index if c not in exclude][:5]
    return features


def perform_random_forest(df, feature_cols, target_col, n_estimators=100):
    """
    随机森林回归分析
    feature_cols: 特征列名列表
    target_col: 目标列名
    n_estimators: 树的数量（默认100）

    返回模型结果、评估指标和特征重要性
    """
    '''
    随机森林回归：集成学习算法，通过多棵决策树的投票来提高预测精度
    
    例子：用「建筑面积」「卧室数」「房龄」预测房价
      训练100棵决策树，每棵树看到不同的数据子集和特征子集
      最终预测 = 100棵树预测结果的平均值
    
    关键优势：
        更高的准确率    通常比线性回归 R² 高 10-30%
        自动捕捉非线性  不需要手动构造交互项
        抗过拟合        通过多棵树平均降低方差
        特征重要性      自动计算每个特征对预测的贡献度
    
    关键输出：
        R² 分数          决定系数，越接近1越好
        RMSE            均方根误差，预测的平均偏差
        特征重要性       每个特征的重要性百分比（总和=100%）
        OOB 分数        袋外误差估计，无需单独验证集
    '''
    # 定义需要排除的特征（与目标变量直接相关或会导致数据泄露）
    price_related_keywords = ['价格', '单价', '总价',
                              '成交', '挂牌', '元/平', 'Price', 'price']

    def is_price_related(col_name, target):
        """检查特征是否与价格直接相关"""
        if col_name == target:
            return True
        for keyword in price_related_keywords:
            if keyword in col_name:
                return True
        return False

    # 过滤掉与价格直接相关的特征
    filtered_features = [
        f for f in feature_cols if not is_price_related(f, target_col)]

    if len(filtered_features) < len(feature_cols):
        removed = [f for f in feature_cols if f not in filtered_features]
        print(f"[INFO] 自动排除价格相关特征: {removed}")

    if len(filtered_features) == 0:
        return {
            'success': False,
            'error': '没有可用的特征列。请选择不包含价格信息的特征（如：面积、卧室数、楼层等）'
        }

    # 使用过滤后的特征
    feature_cols = filtered_features

    # 提取特征矩阵 X 和目标向量 y，去除缺失值数据
    data = df[feature_cols + [target_col]].dropna()
    X = data[feature_cols].values
    y = data[target_col].values

    if len(data) < 10:
        return {
            'success': False,
            'error': f'数据量不足（仅{len(data)}条），需要至少10条完整数据'
        }

    # 创建并训练随机森林模型
    model = RandomForestRegressor(
        n_estimators=n_estimators,  # 树的数量
        random_state=42,            # 固定随机种子
        n_jobs=-1,                  # 使用所有CPU核心
        oob_score=True              # 启用袋外评分
    )
    model.fit(X, y)

    # 在训练集上预测
    y_pred = model.predict(X)

    # 评估指标
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    oob_score = model.oob_score_

    # 特征重要性（归一化到百分比）
    importances = model.feature_importances_
    feature_importance = {
        feature_cols[i]: round(float(importances[i] * 100), 2)
        for i in range(len(feature_cols))
    }

    # 按重要性排序
    feature_importance_sorted = dict(
        sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    )

    # 可视化数据（实际值 vs 预测值）
    scatter_data = {
        'actual': y.tolist(),
        'predicted': y_pred.round(2).tolist(),
        'min_val': float(min(y.min(), y_pred.min())),
        'max_val': float(max(y.max(), y_pred.max()))
    }

    # 生成模型描述
    top_3_features = list(feature_importance_sorted.keys())[:3]
    description = f"随机森林模型使用了{n_estimators}棵决策树。"
    if top_3_features:
        description += f"最重要的3个特征是：{', '.join(top_3_features)}。"
    else:
        description += "特征重要性分布均匀。"

    return {
        'success': True,
        'r2_score': round(r2, 4),
        'mse': round(mse, 4),
        'rmse': round(rmse, 4),
        'oob_score': round(oob_score, 4),
        'feature_importance': feature_importance_sorted,
        'scatter_data': scatter_data,
        'n_samples': len(data),
        'n_estimators': n_estimators,
        'description': description,
        'equation': f"随机森林集成模型（{n_estimators}棵决策树）",
        'filtered_features': filtered_features
    }
