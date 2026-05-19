import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    SECRET_KEY = os.urandom(24)           # Flask session加密
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024 # 上传限制16MB
    ALLOWED_EXTENSIONS = {'csv', 'xls', 'xlsx'}

    # ========== MySQL 数据库配置 ==========
    MYSQL_HOST = os.environ.get('MYSQL_HOST', 'localhost')
    MYSQL_PORT = int(os.environ.get('MYSQL_PORT', 3306))
    MYSQL_USER = os.environ.get('MYSQL_USER', 'root')  # 改成你的用户名
    MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', '123456')  # 改成你的密码
    MYSQL_DATABASE = os.environ.get('MYSQL_DATABASE', 'data_analysis')
    MYSQL_CHARSET = 'utf8mb4'