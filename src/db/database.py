import atexit
import os
import tempfile

from sqlalchemy import create_engine, event, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from src.core.config import Settings, get_settings
from src.db.models import Base, MenuItem, Rider, Store


class DatabaseManager:
    """数据库引擎管理器：支持 MySQL 8 自动连接与 SQLite 离线平滑降级。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        prefer_sqlite_memory: bool = False,
        sqlite_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine, self.db_mode = self._init_engine(
            prefer_sqlite_memory=prefer_sqlite_memory,
            sqlite_path=sqlite_path,
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        Base.metadata.create_all(self.engine)

    def _init_engine(
        self,
        *,
        prefer_sqlite_memory: bool,
        sqlite_path: str | None,
    ) -> tuple[Engine, str]:
        if sqlite_path:
            eng = create_engine(
                f"sqlite:///{sqlite_path}",
                connect_args={"check_same_thread": False},
            )
            return eng, "sqlite_file"

        if not prefer_sqlite_memory:
            try:
                mysql_eng = create_engine(
                    self.settings.database_url,
                    pool_size=20,
                    max_overflow=30,
                    pool_pre_ping=True,
                    connect_args={"connect_timeout": 2},
                )
                with mysql_eng.connect() as conn:
                    conn.execute(text("SELECT 1"))
                return mysql_eng, "mysql"
            except Exception:
                pass

        # 离线或未启 MySQL 容器时的 SQLite 降级库。
        # 设计要点：
        #   1) 采用临时文件 + WAL 模式：允许多线程各持独立连接并发读、单写；
        #      :memory:/StaticPool 只有一条连接，并发游标会互相踩踏；而
        #      "cache=shared" 内存库是表级锁，读者会阻塞写者（database table is locked）。
        #   2) NullPool：每个 Session 用完即关连接，彻底避免跨线程复用同一连接。
        #   3) busy_timeout：写冲突时自旋等待而非立即抛锁错误。
        fd, self._sqlite_temp_path = tempfile.mkstemp(prefix="swifteats_", suffix=".db")
        os.close(fd)
        atexit.register(self._cleanup_sqlite_temp)

        sqlite_eng = create_engine(
            f"sqlite:///{self._sqlite_temp_path}",
            connect_args={"check_same_thread": False, "timeout": 10},
            poolclass=NullPool,
        )

        @event.listens_for(sqlite_eng, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # noqa: ANN001
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=10000")
            cur.close()

        return sqlite_eng, "sqlite_memory"

    def _cleanup_sqlite_temp(self) -> None:
        path = getattr(self, "_sqlite_temp_path", None)
        if not path:
            return
        for suffix in ("", "-wal", "-shm"):
            try:
                os.remove(path + suffix)
            except OSError:
                pass
        self._sqlite_temp_path = None

    def get_session(self) -> Session:
        return self.SessionLocal()

    def seed_sample_data(self) -> int:
        """幂等初始化 10 家热门外卖门店、30 款菜品（含限量午高峰爆品）及 6 名骑手。"""
        with self.get_session() as db:
            existing = db.scalar(select(Store.id).limit(1))
            if existing is not None:
                return db.query(Store).count()

            stores_seed = [
                ("蜀香麻辣烫（前湖旗舰店）", "川湘简餐", 4.9, 300, 12, 115.8021, 28.6612),
                ("岭南烧腊饭（学府大道店）", "粤式快餐", 4.8, 250, 10, 115.8054, 28.6640),
                ("轻食沙拉工坊（红谷滩店）", "健康轻食", 4.7, 400, 8, 115.8582, 28.6881),
                ("老长沙臭豆腐与炸串", "小吃夜宵", 4.9, 200, 15, 115.8110, 28.6590),
                ("瑞意手冲咖啡烘焙", "咖啡甜点", 4.8, 350, 7, 115.8495, 28.6815),
                ("金汤酸菜鱼单人餐", "川菜鱼馆", 4.9, 300, 18, 115.8190, 28.6705),
                ("兰州手工牛肉拉面", "面食粉面", 4.6, 200, 9, 115.8005, 28.6688),
                ("韩式脆皮炸鸡专门店", "炸鸡汉堡", 4.8, 350, 16, 115.8350, 28.6752),
                ("江南现包小笼包粥铺", "早餐粥品", 4.9, 150, 8, 115.7980, 28.6625),
                ("炭火烤肉拌饭研究所", "烤肉拌饭", 4.7, 300, 14, 115.8260, 28.6790),
            ]

            for idx, (name, cat, rating, fee, prep, lng, lat) in enumerate(stores_seed, start=1):
                store = Store(
                    name=name,
                    category=cat,
                    rating=rating,
                    delivery_fee_cents=fee,
                    avg_prep_minutes=prep,
                    longitude=lng,
                    latitude=lat,
                )
                db.add(store)
                db.flush()

                db.add_all(
                    [
                        MenuItem(
                            store_id=store.id,
                            name=f"{name[:4]}午市秒杀招牌套餐",
                            price_cents=1590,
                            stock=50,
                            is_flash_sale=True,
                            per_user_limit=1,
                            description="午高峰限量秒杀单品，每人限购1份",
                        ),
                        MenuItem(
                            store_id=store.id,
                            name=f"{name[:4]}经典双拼主食",
                            price_cents=2490,
                            stock=200,
                            is_flash_sale=False,
                            per_user_limit=5,
                            description="店内常销主食套餐，附赠例汤",
                        ),
                        MenuItem(
                            store_id=store.id,
                            name="冰爽乌龙解腻饮品",
                            price_cents=690,
                            stock=500,
                            is_flash_sale=False,
                            per_user_limit=10,
                            description="0糖冷泡乌龙茶 500ml",
                        ),
                    ]
                )

            riders_seed = [
                ("陈明", "13800001001", "IDLE", 4.95),
                ("李强", "13800001002", "IDLE", 4.92),
                ("周浩", "13800001003", "IDLE", 4.88),
                ("王磊", "13800001004", "IDLE", 4.97),
                ("赵敏", "13800001005", "IDLE", 4.90),
                ("林峰", "13800001006", "BUSY", 4.85),
            ]
            for r_name, phone, st, r_rating in riders_seed:
                db.add(Rider(name=r_name, phone=phone, status=st, rating=r_rating))

            db.commit()
            return len(stores_seed)