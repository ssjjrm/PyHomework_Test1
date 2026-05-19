import pandas as pd
import numpy as np

"""
数据清洗模块 —— 处理缺失值与异常值
操作流程：
  1. 进入「数据清洗」页面，页面自动显示当前数据的异常值摘要（IQR 方法）
  2. 缺失值处理：
     - 选择策略（均值/中位数/众数/删除/指定值）
     - 选择要处理的列（可多选或不选，不选则处理全部）
     - 点击「执行缺失值处理」，页面自动刷新
  3. 异常值处理：
     - 选择要处理的列
     - 选择检测方法（IQR / Z-Score）
     - 点击「移除异常值」，页面自动刷新
"""


def handle_missing_values(df, strategy='mean', columns=None, fill_value=None):
    """
    处理缺失值
    strategy: 'mean'/'median'/'mode'/'drop'/'fill_value'
    columns: 要处理的列名列表，None表示所有列
    fill_value: 当strategy='fill_value'时使用的填充值
    """
    df_clean = df.copy()
    # 未指定列时默认处理所有列
    if columns is None:
        columns = df.columns.tolist()

    for col in columns:
        # 该列无缺失值则跳过
        if df_clean[col].isnull().sum() == 0:
            continue

        if strategy == 'drop':
            # 删除该列含缺失值的行
            df_clean = df_clean.dropna(subset=[col])
        elif strategy == 'mean' and df_clean[col].dtype in ['int64', 'float64']:
            # 用均值填充（仅数值列）
            df_clean[col].fillna(df_clean[col].mean(), inplace=True)
        elif strategy == 'median' and df_clean[col].dtype in ['int64', 'float64']:
            # 用中位数填充（仅数值列）
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
        elif strategy == 'mode':
            # 用众数填充（数值/类别列均可）
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0:
                df_clean[col].fillna(mode_val[0], inplace=True)
        elif strategy == 'fill_value' and fill_value is not None:
            # 用指定固定值填充
            df_clean[col].fillna(fill_value, inplace=True)

    return df_clean


def detect_outliers_iqr(df, column):
    """
    使用IQR方法检测异常值
    返回: (异常值布尔掩码, 下界, 上界)
    """
    # 计算四分位数和四分位距
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    # 异常值定义为低于 Q1-1.5IQR 或高于 Q3+1.5IQR 的点
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    return outliers, lower_bound, upper_bound


def detect_outliers_zscore(df, column, threshold=3):
    """
    使用Z-score方法检测异常值

    Z = (x - μ) / σ，表示数据点偏离均值多少个标准差
    通常 |Z| > 3 视为异常值（正态分布下约 99.7% 数据在 ±3σ 内）
    """
    from scipy import stats
    # 计算 Z 分数（标准化后的值），取绝对值
    z_scores = np.abs(stats.zscore(df[column].dropna()))
    # 将 Z 分数映射回原始索引，保持与 df 对齐
    z_series = pd.Series(index=df[column].index, dtype=float)
    z_series[df[column].notna()] = z_scores
    # Z 分数超过阈值（默认3）视为异常值
    outliers = z_series > threshold
    return outliers


def remove_outliers(df, column, method='iqr'):
    """移除异常值行"""
    if method == 'iqr':
        outliers, _, _ = detect_outliers_iqr(df, column)
    else:
        outliers = detect_outliers_zscore(df, column)
    # 取反筛选：保留非异常值行，同时返回被移除的数量
    return df[~outliers], outliers.sum()


def get_outlier_summary(df, numeric_columns):
    """
    获取所有数值列的异常值摘要
    """
    summary = {}
    for col in numeric_columns:
        # 仅处理数值列且非空行数 > 0 的列
        if df[col].dtype in ['int64', 'float64'] and df[col].notna().sum() > 0:
            outliers, lb, ub = detect_outliers_iqr(df, col)
            summary[col] = {
                'count': int(outliers.sum()),                    # 异常值数量
                'percent': round(outliers.sum() / len(df) * 100, 2),  # 异常值占比
                'lower_bound': round(lb, 2),                     # IQR 下界
                'upper_bound': round(ub, 2)                      # IQR 上界
            }
    return summary
