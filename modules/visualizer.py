import pandas as pd
import numpy as np


def get_chart_data_bar(df, x_col, y_col, agg_func='sum'):
    """
    柱状图数据：对x_col分组，对y_col聚合
    """
    # 按 x 列分组，对 y 列执行聚合（求和/均值/计数）
    if agg_func == 'sum':
        grouped = df.groupby(x_col)[y_col].sum().reset_index()
    elif agg_func == 'mean':
        grouped = df.groupby(x_col)[y_col].mean().reset_index()
    elif agg_func == 'count':
        grouped = df.groupby(x_col)[y_col].count().reset_index()
    else:
        grouped = df.groupby(x_col)[y_col].sum().reset_index()

    return {
        'x': grouped[x_col].tolist(),
        'y': grouped[y_col].round(2).tolist(),
        'x_name': x_col,
        'y_name': y_col
    }


def get_chart_data_scatter(df, x_col, y_col):
    """散点图数据：直接返回两列的数值对，不聚合"""
    return {
        'x': df[x_col].dropna().tolist(),
        'y': df[y_col].dropna().tolist(),
        'x_name': x_col,
        'y_name': y_col
    }


def get_chart_data_line(df, x_col, y_col):
    """折线图数据：按 x 列排序后返回，确保线条从左到右连续"""
    df_sorted = df.sort_values(by=x_col)
    return {
        'x': df_sorted[x_col].tolist(),
        'y': df_sorted[y_col].tolist(),
        'x_name': x_col,
        'y_name': y_col
    }


def get_chart_data_pie(df, label_col, value_col):
    """饼图数据：按标签分组求和，展示各部分占比"""
    grouped = df.groupby(label_col)[value_col].sum().reset_index()
    return {
        'labels': grouped[label_col].tolist(),
        'values': grouped[value_col].round(2).tolist(),
        'label_name': label_col,
        'value_name': value_col
    }


def _boxplot_stats(values):
    """
    计算箱线图五数概括统计量（min, q1, median, q3, max）和异常值

    箱线图（盒须图）用五个数描述数据分布：
      最小值 → Q1(下四分位) → 中位数 → Q3(上四分位) → 最大值
      盒子高度 = IQR（Q3 - Q1），代表中间 50% 数据的集中范围
      须的端点 = 正常范围边界（Q1-1.5IQR ~ Q3+1.5IQR）
      超出须的点 = 异常值（离群点）

    例子：销售额数据 [100, 200, 300, 400, 500, 600, 700, 800, 900, 10000]
      Q1=325, 中位数=550, Q3=775, IQR=450
      正常范围：325-675=-350 ~ 775+675=1450
      10000 > 1450 → 异常值
    """
    import numpy as np
    arr = np.array(values)
    # 计算四分位数和四分位距
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    # 须的端点：取须范围内最远的实际数据点
    lower_whisker = float(np.min(arr[arr >= q1 - 1.5 * iqr]))
    upper_whisker = float(np.max(arr[arr <= q3 + 1.5 * iqr]))
    median = float(np.median(arr))
    # 超出须范围的点即为异常值
    outliers = arr[(arr < lower_whisker) | (arr > upper_whisker)].tolist()
    return {
        'min': round(lower_whisker, 2),
        'q1': round(q1, 2),
        'median': round(median, 2),
        'q3': round(q3, 2),
        'max': round(upper_whisker, 2),
        'outliers': [round(o, 2) for o in outliers]
    }


def get_chart_data_box(df, column, group_col=None):
    """
    获取箱线图数据
    如果指定group_col，则按组分别计算
    返回五数概括统计量（min, q1, median, q3, max）和异常值
    """
    if group_col:
        # 按分组列分别计算每组箱线图
        groups = df[group_col].unique()
        data = []
        for g in groups:
            values = df[df[group_col] == g][column].dropna()
            if len(values) > 0:
                stats = _boxplot_stats(values)
                stats['name'] = str(g)
                data.append(stats)
        return {'type': 'grouped', 'data': data, 'groups': [str(g) for g in groups]}
    else:
        # 不分组，直接计算整列的箱线图
        values = df[column].dropna()
        if len(values) > 0:
            stats = _boxplot_stats(values)
            stats['name'] = column
            return {'type': 'single', 'data': stats, 'column': column}
        return {'type': 'single', 'data': None, 'column': column}


def get_correlation_matrix(df, numeric_columns):
    """
    相关系数矩阵（用于热力图）
    计算各数值列两两之间的 Pearson 相关系数，范围 [-1, 1]

    相关系数衡量两个变量的线性相关程度：
      +1 → 完全正相关（一个涨，另一个也涨）
       0 → 无线性关系
      -1 → 完全负相关（一个涨，另一个跌）
    """
    # 计算相关系数矩阵，保留两位小数
    corr = df[numeric_columns].corr().round(2)

    # 处理NaN值：将NaN替换为0（当某列标准差为0时会出现NaN）
    corr = corr.fillna(0)

    # 确保对角线为1.0
    import numpy as np
    np.fill_diagonal(corr.values, 1.0)

    return {
        'columns': numeric_columns,
        'matrix': corr.values.tolist(),
        'labels': [[c, i] for i, c in enumerate(numeric_columns)]
    }
