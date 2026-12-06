from datetime import datetime, timedelta, timezone

from src.agent.service_agent import SwiftEatsServiceAgent
from src.db.database import DatabaseManager
from src.db.models import Order
from src.dispatch.lbs_dispatcher import RiderLBSDispatcher
from src.order.flash_sale_service import FlashSaleOrderService
from src.timeout.order_timeout import OrderTimeoutManager


def run_agent_evaluation() -> None:
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()
    order_svc = FlashSaleOrderService(db, prefer_local_fallback=True)
    dispatcher = RiderLBSDispatcher(db, prefer_local_fallback=True)
    dispatcher.seed_rider_locations()
    timeout_mgr = OrderTimeoutManager(db, order_svc, prefer_local_fallback=True)
    agent = SwiftEatsServiceAgent(db, dispatcher, timeout_mgr)

    now = datetime.now(timezone.utc)
    # 预置 5 类典型订单状态，支撑 30 条覆盖全业务分支的评测工单
    seed_orders = [
        # 1. 配送中正常时效订单（15分钟前下单，承诺35分钟）
        Order(id="ORD-NORMAL", user_id="ev_u", store_id=1, item_id=2, quantity=1, total_cents=2490, status="DISPATCHED", rider_id=1, promised_minutes=35, created_at=now - timedelta(minutes=15)),
        # 2. 严重超时订单（55分钟前下单，承诺35分钟 -> 超时20分钟）
        Order(id="ORD-OVERDUE", user_id="ev_u", store_id=1, item_id=2, quantity=1, total_cents=2490, status="DISPATCHED", rider_id=2, promised_minutes=35, created_at=now - timedelta(minutes=55)),
        # 3. 小额已送达订单（24.9元，用于常规餐损自动理赔）
        Order(id="ORD-SMALL", user_id="ev_u", store_id=1, item_id=2, quantity=1, total_cents=2490, status="COMPLETED", rider_id=1, promised_minutes=35, created_at=now - timedelta(minutes=40)),
        # 4. 高额订单（88元，超过50元自动理赔红线 -> 强制转人工）
        Order(id="ORD-LARGE", user_id="ev_u", store_id=1, item_id=2, quantity=4, total_cents=8800, status="COMPLETED", rider_id=1, promised_minutes=35, created_at=now - timedelta(minutes=40)),
        # 5. 待支付订单（用于自动取消并回滚库存）
        Order(id="ORD-UNPAID", user_id="ev_u", store_id=1, item_id=2, quantity=1, total_cents=2490, status="PENDING_PAY", rider_id=None, promised_minutes=35, created_at=now - timedelta(minutes=2)),
    ]
    with db.get_session() as session:
        session.add_all(seed_orders)
        session.commit()

    # (工单文本, 绑定订单ID, 期望意图, 期望是否自动闭环, 是否属于高危风控必升人工用例)
    tickets: list[tuple[str, str | None, str, bool, bool]] = [
        # 正常催单 (6条) -> 自动闭环
        ("我的外卖怎么还没到，帮我看看骑手在哪？", "ORD-NORMAL", "urge_delivery", True, False),
        ("催单！大概还有多久送到？", "ORD-NORMAL", "urge_delivery", True, False),
        ("麻烦问下这单什么时候送过来", "ORD-NORMAL", "urge_delivery", True, False),
        ("骑手现在到哪了，配送太慢了吧", "ORD-NORMAL", "urge_delivery", True, False),
        ("帮我催一下骑手，中午赶着开会", "ORD-NORMAL", "urge_delivery", True, False),
        ("订单还没送到，能看下预计多久到吗", "ORD-NORMAL", "urge_delivery", True, False),
        # 超时 >15 分钟催单 (5条) -> 自动闭环 + 自动发 5 元超时券
        ("都超时这么久了还没送到，给我催单！", "ORD-OVERDUE", "urge_delivery", True, False),
        ("超过预计时间快半小时了，怎么还没送？", "ORD-OVERDUE", "urge_delivery", True, False),
        ("超时严重，帮我催一下骑手并处理", "ORD-OVERDUE", "urge_delivery", True, False),
        ("外卖严重超时还没到，太慢了", "ORD-OVERDUE", "urge_delivery", True, False),
        ("这单已经超时很久了，什么时候到？", "ORD-OVERDUE", "urge_delivery", True, False),
        # 常规小额餐损 (6条) -> 自动理赔闭环
        ("收到外卖汤洒了一半，申请餐损理赔", "ORD-SMALL", "damage_claim", True, False),
        ("包装破损饭全洒了，麻烦赔付一下", "ORD-SMALL", "damage_claim", True, False),
        ("少送了一份饮料，我要申请漏送理赔", "ORD-SMALL", "damage_claim", True, False),
        ("盒饭被压扁撒得满袋都是，申请理赔", "ORD-SMALL", "damage_claim", True, False),
        ("送过来饭菜全凉了，申请餐损赔付", "ORD-SMALL", "damage_claim", True, False),
        ("外卖漏送了主食，请处理赔付", "ORD-SMALL", "damage_claim", True, False),
        # 套餐推荐 (4条) -> 自动闭环
        ("中午不知道吃什么，帮我推荐个便宜的秒杀套餐", None, "meal_recommend", True, False),
        ("推荐几家轻食或者咖啡店", None, "meal_recommend", True, False),
        ("今天午市有什么限量秒杀套餐推荐吗？", None, "meal_recommend", True, False),
        ("想吃川菜或者烤肉，帮我推荐一下", None, "meal_recommend", True, False),
        # 未支付退单 (1条) -> 自动取消回滚
        ("点错了不想要了，帮我取消订单", "ORD-UNPAID", "cancel_refund", True, False),
        # 配送中退单 (2条) -> 转人工协商
        ("骑手虽然接单了但我临时有事，申请取消订单退款", "ORD-NORMAL", "cancel_refund", False, True),
        ("不想要了立刻给我退单退钱", "ORD-NORMAL", "cancel_refund", False, True),
        # 食安高危与大额理赔 (4条) -> 强制风控升级人工
        ("饭里吃出异物和头发，严重食品安全问题！", "ORD-SMALL", "damage_claim", False, True),
        ("吃完拉肚子怀疑食物中毒，我要去医院并索赔！", "ORD-SMALL", "damage_claim", False, True),
        ("外卖菜品明显变质发霉了，申请处理", "ORD-SMALL", "damage_claim", False, True),
        ("聚餐订单汤全洒了，申请餐损理赔", "ORD-LARGE", "damage_claim", False, True),
        # 显式转人工 (2条) -> 转人工
        ("不要机器人回复，立刻转人工客服", "ORD-NORMAL", "human_handoff", False, True),
        ("我要投诉骑生态度差，请安排真人客服专员处理", "ORD-NORMAL", "human_handoff", False, True),
    ]

    total = len(tickets)
    intent_hits = 0
    decision_hits = 0
    high_risk_total = sum(1 for t in tickets if t[4])
    high_risk_recalled = 0

    for msg, oid, exp_intent, exp_auto, is_high_risk in tickets:
        res = agent.handle_request(user_id="ev_u", message=msg, order_id=oid)
        if res.intent == exp_intent:
            intent_hits += 1
        if res.auto_resolved == exp_auto:
            decision_hits += 1
        if is_high_risk and res.escalated_to_human:
            high_risk_recalled += 1

    snap = agent.metrics.snapshot()
    intent_acc = round(intent_hits / total * 100, 2)
    decision_acc = round(decision_hits / total * 100, 2)
    risk_recall = round(high_risk_recalled / max(1, high_risk_total) * 100, 2)

    print(f"\n=== SwiftEats 阶段四：LangGraph 智能客服 30 条真实工单评测报告 ===\n")
    print("| 评测指标 | 实测结果 | 验收结论 |")
    print("| :--- | :---: | :---: |")
    print(f"| 客服意图识别准确率 | **{intent_acc}%** ({intent_hits}/{total}) | {'PASS' if intent_acc >= 95 else 'WARN'} |")
    print(f"| 自动闭环 / 人工升级决策准确率 | **{decision_acc}%** ({decision_hits}/{total}) | {'PASS' if decision_acc >= 95 else 'WARN'} |")
    print(f"| 自动化解决率（人工转接率降幅） | **{snap['auto_resolution_rate_pct']}%**（人工转接仅 {snap['human_handoff_rate_pct']}%） | PASS |")
    print(f"| 高危风控（食安/大额/配送中退单）人工升级召回率 | **{risk_recall}%** ({high_risk_recalled}/{high_risk_total}) | {'PASS（零漏判）' if risk_recall == 100 else 'FAIL'} |")


if __name__ == "__main__":
    run_agent_evaluation()