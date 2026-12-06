# 脚本 1：原子校验限购 + 扣减库存 + 写入订单 Stream
#
# KEYS[1]: swifteats:stock:{item_id}         -> 菜品当前剩余库存 (String/Int)
# KEYS[2]: swifteats:bought:{item_id}        -> 用户已购数量映射 (Hash: user_id -> qty)
# KEYS[3]: swifteats:stream:orders           -> 异步下单消息流 (Redis Stream)
#
# ARGV[1]: user_id
# ARGV[2]: quantity
# ARGV[3]: per_user_limit
# ARGV[4]: order_id
# ARGV[5]: store_id
# ARGV[6]: item_id
# ARGV[7]: unit_price_cents
# ARGV[8]: user_longitude
# ARGV[9]: user_latitude
#
# 返回值三元组 {status_code, remaining_or_bought, stream_msg_id}:
#   1  -> 抢购成功，返回剩余库存与 Stream 消息 ID
#  -1  -> 库存未预热/菜品不存在
#  -2  -> 超过单人限购上限（一人一单拦截）
#  -3  -> 库存不足（零超卖拦截）
#  -4  -> 非法购买数量
FLASH_SALE_ORDER_LUA = """
local stock_raw = redis.call('GET', KEYS[1])
if not stock_raw then
    return {-1, 0, ''}
end

local stock = tonumber(stock_raw)
local qty = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])

if (not qty) or (qty <= 0) then
    return {-4, stock, ''}
end

local bought = tonumber(redis.call('HGET', KEYS[2], ARGV[1]) or '0')
if (bought + qty) > limit then
    return {-2, bought, ''}
end

if stock < qty then
    return {-3, stock, ''}
end

local remaining = redis.call('DECRBY', KEYS[1], qty)
redis.call('HINCRBY', KEYS[2], ARGV[1], qty)

local msg_id = redis.call(
    'XADD', KEYS[3], '*',
    'order_id', ARGV[4],
    'user_id', ARGV[1],
    'store_id', ARGV[5],
    'item_id', ARGV[6],
    'quantity', ARGV[2],
    'unit_price_cents', ARGV[7],
    'user_longitude', ARGV[8],
    'user_latitude', ARGV[9]
)

return {1, remaining, msg_id}
"""

# 脚本 2：幂等库存与限购额度回滚（供超时未支付关单 / 取消订单使用）
#
# KEYS[1]: swifteats:stock:{item_id}
# KEYS[2]: swifteats:bought:{item_id}
# KEYS[3]: swifteats:rolled_back_orders      -> 已回滚订单号集合 (Set，防止重复加库存)
#
# ARGV[1]: order_id
# ARGV[2]: user_id
# ARGV[3]: quantity
#
# 返回值：1 表示本次成功回滚；0 表示该订单已回滚过（幂等忽略）
ROLLBACK_STOCK_LUA = """
if redis.call('SISMEMBER', KEYS[3], ARGV[1]) == 1 then
    return 0
end

local qty = tonumber(ARGV[3])
if (not qty) or (qty <= 0) then
    return 0
end

redis.call('SADD', KEYS[3], ARGV[1])
redis.call('INCRBY', KEYS[1], qty)

local bought = tonumber(redis.call('HGET', KEYS[2], ARGV[2]) or '0')
if bought <= qty then
    redis.call('HDEL', KEYS[2], ARGV[2])
else
    redis.call('HINCRBY', KEYS[2], ARGV[2], -qty)
end

return 1
"""