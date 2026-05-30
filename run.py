from app import app

if __name__ == '__main__':
    print("=" * 50)
    print("交互式数据分析系统启动中...")
    print("访问地址: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, host='127.0.0.1', port=5000)