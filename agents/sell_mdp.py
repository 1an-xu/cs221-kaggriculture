import time
from kaggle_environments.envs.kaggriculture.kaggriculture import CROPS, market_price

MARKET_I0 = 10000
STEP_SIZE = 5
MAX_SHED = 100
MIN_INV_OFFSET = -35
MAX_INV_OFFSET = 165

 # Precompute prefix sums of sequential unit sale prices for O(1) R(I, n) lookup.
def _build_revenue_lookup():
    min_i = MARKET_I0 + MIN_INV_OFFSET
    max_i = MARKET_I0 + MAX_INV_OFFSET + MAX_SHED + 20
    prefix = [0.0] * (max_i - min_i + 2)
    for idx, inv in enumerate(range(min_i, max_i + 1)):
        prefix[idx + 1] = prefix[idx] + market_price("MELON", inv)
    return min_i, max_i, prefix

# Return total revenue from sequentially selling n melons starting at absolute inventory inv.
def _get_revenue(inv, n, min_i, max_i, prefix):
    if n <= 0:
        return 0.0
    start_idx = max(0, min(inv - min_i, max_i - min_i))
    end_idx = max(0, min(inv + n - min_i, max_i - min_i))
    return prefix[end_idx] - prefix[start_idx]

# Compute deterministic future melon arrivals h_d into the shed for d in [current_day + 1, 29].
# Plants with shed_day <= current_day are ignored (either already in shed or overdue).
def _get_future_harvests(farm, current_day, early_harvest=False):
    h = {d: 0 for d in range(current_day + 1, 30)}
    if not farm:
        return h

    cd = CROPS["MELON"]
    grow_days = cd["first_yield_day"] if early_harvest else cd["max_yield_day"]

    for row in farm.get("tiles", []):
        for tile in row:
            if isinstance(tile, dict) and tile.get("kind") == "PLANT" and tile.get("crop") == "MELON":
                # Harvested crops enter farmer inventory and auto-transfer to shed next morning
                shed_day = tile["planted_day"] + grow_days + 1
                if current_day + 1 <= shed_day <= 29:
                    h[shed_day] += cd["max_yield"]
    return h

# Clamp shed inventory to [0, MAX_SHED] and snap to nearest multiple of STEP_SIZE.
def _snap_k(val):
    val = max(0, min(MAX_SHED, val))
    return int(round(val / STEP_SIZE)) * STEP_SIZE

# 1D linear interpolation over market inventory I so sub-step changes (-1/day town center
# consumption or small opponent sales) are never lost to grid rounding.
def _interp_v(V_table, k_grid_val, inv_exact, min_i, max_i):
    inv_clamped = max(float(min_i), min(float(max_i), float(inv_exact)))
    offset = inv_clamped - min_i
    low_idx = int(offset // STEP_SIZE)
    i_low = min_i + low_idx * STEP_SIZE
    i_high = min(max_i, i_low + STEP_SIZE)

    if i_low == i_high:
        return V_table[(k_grid_val, i_low)]

    weight = (inv_clamped - i_low) / STEP_SIZE
    v_low = V_table[(k_grid_val, i_low)]
    v_high = V_table[(k_grid_val, i_high)]
    return (1.0 - weight) * v_low + weight * v_high

# Solve a stochastic finite-horizon selling MDP via backward induction on the first turn
# of each day, accounting for opponent standing crop schedules and sub-grid inventory drift.
def get_mdp_sell_qty(
    step,
    day,
    shed_melon,
    cur_market_inv,
    farm,
    opp_farm,
    chance_outcomes,
    early_harvest=False,
    daily_consumption=1,
):
    # Make selling decisions once per day (first turn of the day)
    if step % 24 != 0 or shed_melon <= 0:
        return 0
    if day == 29:
        return shed_melon

    min_i = MARKET_I0 + MIN_INV_OFFSET
    max_i = MARKET_I0 + MAX_INV_OFFSET
    prefix_min, prefix_max, prefix = _build_revenue_lookup()

    # Future shed arrivals on days [day + 1 .. 29]
    my_h = _get_future_harvests(farm, day, early_harvest=early_harvest)
    # Use early_harvest=False to match standard 12-day melon maturity cycle
    opp_h = _get_future_harvests(opp_farm, day, early_harvest=False)

    k_grid = list(range(0, MAX_SHED + 1, STEP_SIZE))
    i_grid = list(range(min_i, max_i + 1, STEP_SIZE))

    # Terminal value V_30(k, I) = 0
    V_next = {(k, i): 0.0 for k in k_grid for i in i_grid}
    policy_today = {}

    for d in range(29, day - 1, -1):
        V_curr = {}
        # Melons arriving on morning of d + 1
        next_day_arrival = my_h.get(d + 1, 0)
        # price pressure before day d+1's crops disappear from the opponent's visible field ===
        opp_next_day_arrival = opp_h.get(d + 1, 0)

        for k in k_grid:
            actions = list(range(0, k + 1, STEP_SIZE))
            if k not in actions:
                actions.append(k)
            # Iterate from largest to smallest so ties break in favor of selling earlier
            actions.reverse()

            for i in i_grid:
                best_q = float("-inf")
                best_n = 0

                for n in actions:
                    reward = _get_revenue(i, n, prefix_min, prefix_max, prefix)

                    if d == 29:
                        q_val = reward
                    else:
                        next_k = _snap_k(k - n + next_day_arrival)
                        expected_future = 0.0
                        for sell_pct, prob in chance_outcomes:
                            opp_sell = sell_pct * opp_next_day_arrival
                            next_i_exact = i + n + opp_sell - daily_consumption
                            expected_future += prob * _interp_v(V_next, next_k, next_i_exact, min_i, max_i)
                        q_val = reward + expected_future

                    if q_val > best_q:
                        best_q = q_val
                        best_n = n

                V_curr[(k, i)] = best_q
                if d == day:
                    policy_today[(k, i)] = best_n

        V_next = V_curr

    # Snap current shed inventory and market inventory to query today's optimal action
    k_snapped = _snap_k(shed_melon)
    i_snapped = max(min_i, min(max_i, int(round((cur_market_inv - min_i) / STEP_SIZE)) * STEP_SIZE + min_i))
    rec_n = policy_today.get((k_snapped, i_snapped), 0)
    return min(shed_melon, rec_n)


if __name__ == "__main__":
    outcomes = [(0.0, 0.2), (0.5, 0.3), (1.0, 0.5)]
    empty_farm = {"tiles": [[None] * 10 for _ in range(10)]}

    # Farm with 5 melons planted on day 4 -> opponent sheds 30 melons on day 17 (4 + 12 + 1)
    opp_surge_farm = {"tiles": [[None] * 10 for _ in range(10)]}
    for col in range(5):
        opp_surge_farm["tiles"][0][col] = {"kind": "PLANT", "crop": "MELON", "planted_day": 4}

    t0 = time.time()
    qty_front_run = get_mdp_sell_qty(
        step=16 * 24, day=16, shed_melon=30, cur_market_inv=10000,
        farm=empty_farm, opp_farm=opp_surge_farm, chance_outcomes=outcomes
    )
    dt = time.time() - t0
    print(f"Test 1 (Opp dumps 30 tomorrow, I=10000, k=30) -> sell today: {qty_front_run} (time: {dt:.4f}s)")

    qty_no_opp_low_price = get_mdp_sell_qty(
        step=14 * 24, day=14, shed_melon=30, cur_market_inv=10120,
        farm=empty_farm, opp_farm=empty_farm, chance_outcomes=outcomes
    )
    print(f"Test 2 (No opp supply, depressed I=10120, k=30) -> sell today: {qty_no_opp_low_price}")