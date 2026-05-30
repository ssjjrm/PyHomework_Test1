from flask import Flask, render_template, request, jsonify, session, send_file, redirect, url_for
from flask.json.provider import DefaultJSONProvider
import os
import uuid
import math
import pandas as pd
import numpy as np
from config import Config
from modules.data_loader import load_data, get_data_info
from modules.data_cleaner import handle_missing_values, remove_outliers, auto_clean_data, get_outlier_summary
from modules.visualizer import (get_chart_data_bar, get_chart_data_scatter,
                                get_chart_data_line, get_chart_data_pie,
                                get_chart_data_box, get_correlation_matrix)
from modules.analyzer import (perform_clustering, elbow_method, perform_regression,
                              submarket_clustering, predict_price, perform_random_forest,
                              get_default_regression_features)
from modules.feature_engineering import preprocess_house_data


class CustomJSONProvider(DefaultJSONProvider):
    @staticmethod
    def default(o):
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        if isinstance(o, np.floating):
            return None if (np.isnan(o) or np.isinf(o)) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, pd.Series):
            return o.tolist()
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient='records')
        return super().default(o)


app = Flask(__name__)
app.json = CustomJSONProvider(app)
app.config.from_object(Config)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ---------- 辅助函数 ----------


def get_task_folder():
    """获取当前session的任务文件夹"""
    if 'task_id' not in session:
        session['task_id'] = str(uuid.uuid4())
    task_folder = os.path.join(app.config['UPLOAD_FOLDER'], session['task_id'])
    os.makedirs(task_folder, exist_ok=True)
    return task_folder


def get_current_data_path():
    """获取当前工作数据文件路径"""
    return os.path.join(get_task_folder(), 'working_data.csv')


def load_current_data():
    """加载当前工作数据"""
    path = get_current_data_path()
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def save_current_data(df):
    """保存当前工作数据"""
    df.to_csv(get_current_data_path(), index=False, encoding='utf-8-sig')


def get_original_filename():
    """获取原始文件名"""
    return session.get('original_filename', '未知文件')


def set_original_filename(filename):
    """设置原始文件名到session"""
    session['original_filename'] = filename


def get_dataset_name():
    """获取数据集名称（去掉扩展名和后缀）"""
    name = get_original_filename()
    if '.' in name:
        name = name.rsplit('.', 1)[0]
    for suffix in ['_cleaned', '_processed', '_data']:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name

# ---------- 页面路由 ----------


@app.route('/')
def index():
    df = load_current_data()
    info = None
    dataset_name = get_dataset_name() if df is not None else None
    if df is not None:
        info = get_data_info(df)
    return render_template('index.html', data_info=info, has_data=df is not None, dataset_name=dataset_name)


@app.route('/clean')
def clean_page():
    df = load_current_data()
    if df is None:
        return redirect(url_for('index'))
    info = get_data_info(df)
    outlier_summary = get_outlier_summary(df, info['numeric_columns'])
    dataset_name = get_dataset_name()
    return render_template('clean.html', data_info=info, outlier_summary=outlier_summary, dataset_name=dataset_name)


@app.route('/analysis_center')
def analysis_center():
    df = load_current_data()
    info = get_data_info(df) if df is not None else None
    dataset_name = get_dataset_name() if df is not None else None
    return render_template('analysis_center.html', data_info=info, has_data=df is not None, dataset_name=dataset_name)


# ---------- API路由：数据上传 ----------


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    # 从原始文件名提取扩展名
    original_filename = file.filename
    if '.' in original_filename:
        ext = original_filename.rsplit('.', 1)[-1].lower()
    else:
        ext = ''

    # 检查扩展名是否允许
    if ext not in app.config['ALLOWED_EXTENSIONS']:
        return f"不支持的文件格式: {ext}。允许的格式: {', '.join(app.config['ALLOWED_EXTENSIONS'])}", 400

    # 生成唯一文件名（避免中文和特殊字符问题）
    new_filename = f"{uuid.uuid4().hex}.{ext}"
    task_folder = get_task_folder()
    file_path = os.path.join(task_folder, new_filename)
    file.save(file_path)

    # 加载数据
    df, error = load_data(file_path)
    if error:
        # 删除已保存的错误文件
        if os.path.exists(file_path):
            os.remove(file_path)
        return error, 400

    # 应用特征工程
    try:
        df = preprocess_house_data(df)
    except Exception as e:
        return f"数据预处理失败: {str(e)}", 400

    save_current_data(df)
    # 保存原始文件名到session
    set_original_filename(original_filename)
    return redirect(url_for('index'))


@app.route('/use_sample_data')
def use_sample_data():
    """加载宁波二手房示例数据"""
    sample_path = os.path.join(
        app.config['UPLOAD_FOLDER'], 'sample_nb_house.csv')
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path)
    else:
        from io import StringIO
        sample_csv = """小区,成交时间,成交价格,元/平,挂牌价格（万）,成交周期（天）,调价（次）,带看（次）,关注（人）,浏览（次）,房屋户型,所在楼层,建筑面积,户型结构,套内面积,建筑类型,房屋朝向,建成年代,装修情况,建筑结构,供暖方式,梯户比例,配备电梯,交易权属,挂牌时间,房屋用途,房屋年限,房权所属,百度经纬,区,街道,城市
阳光城,2021.01.01 成交,251,23416,256,44,5,7,9,1547,3室2厅1厨1卫,中楼层 (共6层),106.85㎡,平层,暂无数据,板楼,南,2002,精装,混合结构,暂无数据,一梯两户,无,商品房,2020-11-19,普通住宅,满五年,非共有,121.52728055569,29.870241828326,海曙区,白云,宁波
宁兴小区,2021.01.01 成交,210,28966,210,69,0,3,1,827,3室1厅1厨1卫,中楼层 (共6层),72.5㎡,平层,暂无数据,板楼,南,2007,精装,混合结构,暂无数据,一梯两户,无,商品房,2020-10-25,普通住宅,暂无数据,非共有,121.531141,29.864805,海曙区,段塘,宁波"""
        df = pd.read_csv(StringIO(sample_csv))
    df = preprocess_house_data(df)
    save_current_data(df)
    return redirect(url_for('index'))

# ---------- API路由：数据预览、清洗、可视化、分析等 ----------


@app.route('/api/data/preview')
def api_data_preview():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 50))

    # 限制每页最大数量为100，防止传输过大
    per_page = min(per_page, 100)

    start = (page - 1) * per_page
    end = start + per_page
    total = len(df)

    # 优化：只选择需要的列，减少数据传输量
    data_slice = df.iloc[start:end]
    data = []
    for _, row in data_slice.iterrows():
        record = {}
        for col in df.columns:
            val = row[col]
            # 处理NaN值
            if pd.isna(val):
                record[col] = ''
            else:
                record[col] = val
        data.append(record)

    return jsonify({
        'data': data,
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page
    })


@app.route('/api/data/info')
def api_data_info():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    return jsonify(get_data_info(df))


@app.route('/api/data/price_distribution')
def api_price_distribution():
    """获取价格分布统计（优化版：不传输原始数据）"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    # 尝试获取价格列
    price_col = '总价_万' if '总价_万' in df.columns else (
        '单价' if '单价' in df.columns else None)
    if not price_col:
        return jsonify({'error': '未找到价格列'}), 404

    prices = df[price_col].dropna()
    if len(prices) == 0:
        return jsonify({'error': '价格数据为空'}), 404

    # 计算直方图统计
    import numpy as np
    min_val = float(prices.min())
    max_val = float(prices.max())

    # 生成20个bin
    bins_count = 20
    hist, bin_edges = np.histogram(prices, bins=bins_count)

    # 生成x轴标签（区间中点）
    x_labels = []
    for i in range(len(bin_edges) - 1):
        mid = (bin_edges[i] + bin_edges[i+1]) / 2
        x_labels.append(f"{mid:.0f}")

    return jsonify({
        'success': True,
        'x': x_labels,
        'y': hist.tolist(),
        'x_name': '价格区间',
        'y_name': '频数',
        'min': min_val,
        'max': max_val,
        'count': len(prices)
    })


@app.route('/api/clean/missing', methods=['POST'])
def api_clean_missing():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    strategy = data.get('strategy', 'mean')
    columns = data.get('columns', None)
    fill_value = data.get('fill_value', None)
    df_clean, report = handle_missing_values(
        df, strategy=strategy, columns=columns, fill_value=fill_value)
    save_current_data(df_clean)
    info = get_data_info(df_clean)
    return jsonify({
        'success': True,
        'message': f'缺失值处理完成（策略：{strategy}）',
        'report': report,
        'new_missing': info['missing']
    })


@app.route('/api/clean/outliers', methods=['POST'])
def api_clean_outliers():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    column = data.get('column')
    method = data.get('method', 'iqr')
    if column not in df.columns:
        return jsonify({'error': f'列 {column} 不存在'}), 400
    df_clean, removed_count = remove_outliers(df, column, method)
    save_current_data(df_clean)
    return jsonify({'success': True, 'message': f'已移除 {removed_count} 条异常值', 'remaining_rows': len(df_clean)})


@app.route('/api/clean/auto', methods=['POST'])
def api_auto_clean():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    df_clean, report = auto_clean_data(df)
    save_current_data(df_clean)
    return jsonify({'success': True, 'message': '自动清洗完成', 'report': report})


@app.route('/api/visualize/chart', methods=['POST'])
def api_get_chart_data():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    chart_type = data.get('chart_type', 'bar')
    print(f"[DEBUG] 图表请求: {chart_type}, 参数: {data}")
    try:
        if chart_type == 'bar':
            result = get_chart_data_bar(
                df, data['x_col'], data['y_col'], data.get('agg_func', 'sum'))
        elif chart_type == 'scatter':
            result = get_chart_data_scatter(df, data['x_col'], data['y_col'])
        elif chart_type == 'line':
            result = get_chart_data_line(df, data['x_col'], data['y_col'])
        elif chart_type == 'pie':
            result = get_chart_data_pie(
                df, data['label_col'], data['value_col'])
        elif chart_type == 'box':
            result = get_chart_data_box(
                df, data['column'], data.get('group_col'))
        elif chart_type == 'heatmap':
            numeric = data.get('numeric_columns', df.select_dtypes(
                include=['number']).columns.tolist())
            print(f"[DEBUG] 热力图 - 数值列: {numeric}")
            result = get_correlation_matrix(df, numeric)
            print(
                f"[DEBUG] 热力图 - 返回列数: {len(result['columns'])}, 矩阵大小: {len(result['matrix'])}x{len(result['matrix'][0]) if result['matrix'] else 0}")
        else:
            return jsonify({'error': f'不支持的图表类型: {chart_type}'}), 400
        print(f"[DEBUG] 图表生成成功")
        return jsonify({'success': True, 'chart_type': chart_type, 'data': result})
    except Exception as e:
        import traceback
        print(f"[ERROR] 图表生成失败: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/visualize/columns')
def api_get_columns():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    info = get_data_info(df)
    return jsonify({'all': info['columns'], 'numeric': info['numeric_columns'], 'categorical': info['categorical_columns']})

# ---------- 分析API（聚类、回归、肘部、推荐特征等） ----------


@app.route('/api/analyze/cluster', methods=['POST'])
def api_clustering():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    columns = data.get('columns', [])
    n_clusters = int(data.get('n_clusters', 3))
    if len(columns) < 1:
        return jsonify({'error': '请至少选择1个数值列'}), 400
    result = perform_clustering(df, columns, n_clusters)
    return jsonify(result)


@app.route('/api/analyze/elbow', methods=['POST'])
def api_elbow():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    columns = data.get('columns', [])
    max_k = int(data.get('max_k', 10))
    result = elbow_method(df, columns, max_k)
    return jsonify({'success': True, 'data': result})


@app.route('/api/analyze/regression', methods=['POST'])
def api_regression():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    feature_cols = data.get('feature_cols', [])
    target_col = data.get('target_col', '')
    if len(feature_cols) < 1 or not target_col:
        return jsonify({'error': '请选择特征列和目标列'}), 400
    result = perform_regression(df, feature_cols, target_col)
    return jsonify(result)


@app.route('/api/analyze/random_forest', methods=['POST'])
def api_random_forest():
    """随机森林回归分析 API"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    feature_cols = data.get('feature_cols', [])
    target_col = data.get('target_col', '')
    n_estimators = int(data.get('n_estimators', 100))
    if len(feature_cols) < 1 or not target_col:
        return jsonify({'error': '请选择特征列和目标列'}), 400
    result = perform_random_forest(df, feature_cols, target_col, n_estimators)
    return jsonify(result)


@app.route('/api/recommend_features', methods=['GET'])
def api_recommend_features():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    target = '总价_万' if '总价_万' in df.columns else '单价' if '单价' in df.columns else None
    if not target:
        return jsonify({'success': False, 'error': '无价格列'})
    features = get_default_regression_features(df, target)
    all_numeric = df.select_dtypes(include=['number']).columns.tolist()
    return jsonify({'success': True, 'features': features, 'all_numeric': all_numeric, 'target': target})


@app.route('/api/submarket_clustering', methods=['POST'])
def api_submarket_clustering():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    data = request.json
    n_clusters = int(data.get('n_clusters', 4))
    result = submarket_clustering(df, n_clusters=n_clusters)
    if result is None:
        return jsonify({'error': '子市场划分失败'}), 500
    return jsonify(result)


@app.route('/api/predict_price', methods=['POST'])
def api_predict_price():
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据，请先上传数据'}), 404

    data = request.json
    feature_cols = data.get('features', [])
    input_values = data.get('input_values', {})

    if not feature_cols or not input_values:
        return jsonify({'error': '请提供特征列和输入值'}), 400

    # 确定目标列
    target = '总价_万' if '总价_万' in df.columns else '单价'
    if target not in df.columns:
        return jsonify({'error': f'数据中无价格列（需要"总价_万"或"单价"）'}), 400

    from modules.analyzer import predict_price
    model, pred = predict_price(
        df, feature_cols, target=target, input_values=input_values)

    # 检查预测结果
    if model is None or pred == 0:
        return jsonify({
            'success': False,
            'error': '预测失败，可能原因：\n1. 数据量不足（需要至少10条完整数据）\n2. 特征列不匹配\n3. 数据质量问题'
        }), 500

    return jsonify({'success': True, 'predicted_price': round(pred, 2)})

# ---------- 导出 ----------


@app.route('/export/data')
def export_data():
    df = load_current_data()
    if df is None:
        return "没有数据可导出", 404
    export_path = os.path.join(get_task_folder(), 'exported_data.csv')
    df.to_csv(export_path, index=False, encoding='utf-8-sig')
    return send_file(export_path, as_attachment=True, download_name='cleaned_data.csv')


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
