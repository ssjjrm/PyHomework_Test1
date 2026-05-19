"""
MySQL 数据库操作模块
用于存储上传记录、分析任务历史等元数据
"""
import pymysql
from pymysql.cursors import DictCursor
from datetime import datetime


def _get_connection():
    """获取 MySQL 数据库连接"""
    from config import Config
    conn = pymysql.connect(
        host=Config.MYSQL_HOST,
        port=Config.MYSQL_PORT,
        user=Config.MYSQL_USER,
        password=Config.MYSQL_PASSWORD,
        database=Config.MYSQL_DATABASE,
        charset=Config.MYSQL_CHARSET,
        cursorclass=DictCursor      # 返回字典格式，方便模板渲染
    )
    return conn


def init_db():
    """
    初始化数据库表（仅在首次运行时调用）
    """
    conn = _get_connection()
    try:
        with conn.cursor() as c:
            # 上传文件历史表
            c.execute('''
                CREATE TABLE IF NOT EXISTS uploads (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    filename VARCHAR(255) NOT NULL,
                    original_name VARCHAR(255) NOT NULL,
                    upload_time DATETIME NOT NULL,
                    row_count INT DEFAULT 0,
                    col_count INT DEFAULT 0,
                    task_id VARCHAR(36) NOT NULL,
                    INDEX idx_task_id (task_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            ''')

            '''表 1：uploads —— 上传文件的历史记录
                字段	类型	说明
                id	INT	自增主键
                filename	VARCHAR	保存在服务器上的文件名（UUID 重命名后）
                original_name	VARCHAR	用户上传时的原始文件名
                upload_time	DATETIME	上传时间
                row_count	INT	数据有多少行
                col_count	INT	数据有多少列
                task_id	VARCHAR	当前会话的任务 ID（用于区分不同用户 / 不同时期的工作）'''

            # 分析任务历史表
            c.execute('''
                CREATE TABLE IF NOT EXISTS analysis_tasks (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    task_id VARCHAR(36) NOT NULL,
                    task_type VARCHAR(50) NOT NULL,
                    params TEXT,
                    result_summary TEXT,
                    created_time DATETIME NOT NULL,
                    INDEX idx_task_id (task_id),
                    INDEX idx_created (created_time)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            ''')

            '''表 2：analysis_tasks —— 分析任务历史
            字段	类型	说明
            id	INT	自增主键
            task_id	VARCHAR	关联的上传会话 ID
            task_type	VARCHAR	分析类型（clustering 或 regression）
            params	TEXT	分析参数（如选了哪几列、K 值是多少）
            result_summary	TEXT	分析结果摘要（如轮廓系数、R²）
            created_time	DATETIME	分析时间'''

        conn.commit()
    finally:
        conn.close()


def save_upload_record(filename, original_name, row_count, col_count, task_id):
    """保存上传记录"""
    conn = _get_connection()
    try:
        with conn.cursor() as c:
            c.execute(
                'INSERT INTO uploads (filename, original_name, upload_time, row_count, col_count, task_id) '
                'VALUES (%s, %s, %s, %s, %s, %s)',
                (filename, original_name, datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                 row_count, col_count, task_id)
            )
        conn.commit()
    finally:
        conn.close()


def save_analysis_record(task_id, task_type, params, result_summary):
    """保存分析任务记录"""
    conn = _get_connection()
    try:
        with conn.cursor() as c:
            c.execute(
                'INSERT INTO analysis_tasks (task_id, task_type, params, result_summary, created_time) '
                'VALUES (%s, %s, %s, %s, %s)',
                (task_id, task_type, str(params), str(result_summary),
                 datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            )
        conn.commit()
    finally:
        conn.close()


def get_upload_history(task_id):
    """获取某个任务的上传历史"""
    conn = _get_connection()
    try:
        with conn.cursor() as c:
            c.execute(
                'SELECT * FROM uploads WHERE task_id = %s ORDER BY upload_time DESC',
                (task_id,)
            )
            rows = c.fetchall()
        return rows  # DictCursor 已经返回字典列表
    finally:
        conn.close()


def get_analysis_history(task_id):
    """获取某个任务的分析历史（新增，便于管理功能）"""
    conn = _get_connection()
    try:
        with conn.cursor() as c:
            c.execute(
                'SELECT * FROM analysis_tasks WHERE task_id = %s ORDER BY created_time DESC',
                (task_id,)
            )
            rows = c.fetchall()
        return rows
    finally:
        conn.close()


def get_all_uploads(limit=50):
    """获取所有上传记录（管理功能）"""
    conn = _get_connection()
    try:
        with conn.cursor() as c:
            c.execute('SELECT * FROM uploads ORDER BY upload_time DESC LIMIT %s', (limit,))
            rows = c.fetchall()
        return rows
    finally:
        conn.close()