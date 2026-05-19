from flask import Flask, render_template, request, jsonify, session, send_file, redirect, url_for
import os
import uuid
import pandas as pd
from werkzeug.utils import secure_filename
from config import Config
from database import init_db, save_upload_record, save_analysis_record
from modules.data_loader import load_data, get_data_info, generate_sample_data
from modules.data_cleaner import handle_missing_values, remove_outliers, get_outlier_summary
from modules.visualizer import (get_chart_data_bar, get_chart_data_scatter,
                                get_chart_data_line, get_chart_data_pie,
                                get_chart_data_box, get_correlation_matrix)
from modules.analyzer import perform_clustering, elbow_method, perform_regression

app = Flask(__name__)
app.config.from_object(Config)

# 确保上传目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 初始化数据库
with app.app_context():
    try:
        init_db()
        print("MySQL 数据库连接成功，表已就绪")
    except Exception as e:
        print(f"MySQL 数据库连接失败: {e}")
        print("请检查：1) MySQL 服务是否启动  2) config.py 中的连接参数是否正确")
        # 不退出，系统仍可使用核心功能（数据上传/清洗/可视化/分析），只是元数据记录功能不可用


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
    path = get_current_data_path()
    df.to_csv(path, index=False, encoding='utf-8-sig')


# ---------- 页面路由 ----------
@app.route('/')
def index():
    """首页：数据上传与预览"""
    df = load_current_data()
    info = None
    if df is not None:
        info = get_data_info(df)
    return render_template('index.html', data_info=info, has_data=df is not None)


@app.route('/clean')
def clean_page():
    """数据清洗页面"""
    df = load_current_data()
    if df is None:
        return redirect(url_for('index'))
    info = get_data_info(df)
    outlier_summary = get_outlier_summary(df, info['numeric_columns'])
    return render_template('clean.html', data_info=info, outlier_summary=outlier_summary)


@app.route('/visualize')
def visualize_page():
    """可视化页面"""
    df = load_current_data()
    if df is None:
        return redirect(url_for('index'))
    info = get_data_info(df)
    return render_template('visualize.html', data_info=info)


@app.route('/analyze')
def analyze_page():
    """机器学习分析页面"""
    df = load_current_data()
    if df is None:
        return redirect(url_for('index'))
    info = get_data_info(df)
    return render_template('analyze.html', data_info=info)


# ---------- API路由：数据上传 ----------
@app.route('/upload', methods=['POST'])
def upload_file():
    """处理文件上传"""
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    # 验证文件扩展名
    ext = os.path.splitext(file.filename)[1].lower().lstrip('.')
    if ext not in app.config['ALLOWED_EXTENSIONS']:
        return "不支持的文件格式，请上传CSV或Excel文件", 400

    # 保存文件
    filename = secure_filename(file.filename)
    task_folder = get_task_folder()
    file_path = os.path.join(task_folder, filename)
    file.save(file_path)

    # 加载并保存为工作数据
    df, error = load_data(file_path)
    if error:
        return error, 400

    save_current_data(df)
    save_upload_record(filename, file.filename, len(df), len(df.columns), session['task_id'])

    return redirect(url_for('index'))


@app.route('/use_sample_data')
def use_sample_data():
    """加载示例数据"""
    df = generate_sample_data()
    save_current_data(df)
    return redirect(url_for('index'))


# ---------- API路由：数据预览 ----------
@app.route('/api/data/preview')
def api_data_preview():
    """获取数据预览（分页）"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 50))
    start = (page - 1) * per_page
    end = start + per_page

    total = len(df)
    data = df.iloc[start:end].fillna('').to_dict(orient='records')

    return jsonify({
        'data': data,
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page
    })


@app.route('/api/data/info')
def api_data_info():
    """获取数据信息"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404
    return jsonify(get_data_info(df))


# ---------- API路由：数据清洗 ----------
@app.route('/api/clean/missing', methods=['POST'])
def api_clean_missing():
    """处理缺失值"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    data = request.json
    strategy = data.get('strategy', 'mean')
    columns = data.get('columns', None)
    fill_value = data.get('fill_value', None)

    df_clean = handle_missing_values(df, strategy=strategy, columns=columns, fill_value=fill_value)
    save_current_data(df_clean)

    info = get_data_info(df_clean)
    return jsonify({
        'success': True,
        'message': f'缺失值处理完成（策略：{strategy}）',
        'new_missing': info['missing']
    })


@app.route('/api/clean/outliers', methods=['POST'])
def api_clean_outliers():
    """处理异常值"""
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

    return jsonify({
        'success': True,
        'message': f'已移除 {removed_count} 条异常值',
        'remaining_rows': len(df_clean)
    })


# ---------- API路由：可视化 ----------
@app.route('/api/visualize/chart', methods=['POST'])
def api_get_chart_data():
    """生成图表数据"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    data = request.json
    chart_type = data.get('chart_type', 'bar')

    try:
        if chart_type == 'bar':
            result = get_chart_data_bar(df, data['x_col'], data['y_col'],
                                        data.get('agg_func', 'sum'))
        elif chart_type == 'scatter':
            result = get_chart_data_scatter(df, data['x_col'], data['y_col'])
        elif chart_type == 'line':
            result = get_chart_data_line(df, data['x_col'], data['y_col'])
        elif chart_type == 'pie':
            result = get_chart_data_pie(df, data['label_col'], data['value_col'])
        elif chart_type == 'box':
            result = get_chart_data_box(df, data['column'], data.get('group_col'))
        elif chart_type == 'heatmap':
            result = get_correlation_matrix(df, data.get('numeric_columns',
                                                         df.select_dtypes(include=['number']).columns.tolist()))
        else:
            return jsonify({'error': f'不支持的图表类型: {chart_type}'}), 400

        return jsonify({'success': True, 'chart_type': chart_type, 'data': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/visualize/columns')
def api_get_columns():
    """获取可用于可视化的列信息"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    info = get_data_info(df)
    return jsonify({
        'all': info['columns'],
        'numeric': info['numeric_columns'],
        'categorical': info['categorical_columns']
    })


# ---------- API路由：机器学习分析 ----------
@app.route('/api/analyze/cluster', methods=['POST'])
def api_clustering():
    """执行K-Means聚类"""
    # 加载当前工作数据（CSV文件）
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    # 解析前端传来的参数
    data = request.json
    columns = data.get('columns', [])
    n_clusters = int(data.get('n_clusters', 3))

    if len(columns) < 1:
        return jsonify({'error': '请至少选择1个数值列'}), 400

    # 调用机器学习模块
    result = perform_clustering(df, columns, n_clusters)
    # 记录分析历史到数据库
    save_analysis_record(session['task_id'], 'clustering',
                         {'columns': columns, 'n_clusters': n_clusters},
                         f"轮廓系数: {result.get('silhouette_score')}")
    # 返回 JSON 给前端
    return jsonify(result)


@app.route('/api/analyze/elbow', methods=['POST'])
def api_elbow():
    """肘部法则"""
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
    """执行线性回归"""
    df = load_current_data()
    if df is None:
        return jsonify({'error': '没有数据'}), 404

    data = request.json
    feature_cols = data.get('feature_cols', [])
    target_col = data.get('target_col', '')

    if len(feature_cols) < 1 or not target_col:
        return jsonify({'error': '请选择特征列和目标列'}), 400

    result = perform_regression(df, feature_cols, target_col)
    save_analysis_record(session['task_id'], 'regression',
                         {'features': feature_cols, 'target': target_col},
                         f"R²: {result.get('r2_score')}")
    return jsonify(result)


# ---------- API路由：数据导出 ----------
@app.route('/export/data')
def export_data():
    """导出清洗后的数据为CSV"""
    df = load_current_data()
    if df is None:
        return "没有数据可导出", 404

    export_path = os.path.join(get_task_folder(), 'exported_data.csv')
    df.to_csv(export_path, index=False, encoding='utf-8-sig')
    return send_file(export_path, as_attachment=True, download_name='cleaned_data.csv')


@app.route('/export/chart')
def export_chart():
    """导出图表（占位，实际由前端导出图片）"""
    return "图表导出请使用浏览器的截图功能或前端导出按钮", 200


# ---------- 启动 ----------
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)