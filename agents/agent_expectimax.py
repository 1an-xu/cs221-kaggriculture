from kaggle_environments.envs.kaggriculture.kaggriculture import CROPS, market_price
import math
from agents.sell_mdp import MARKET_I0, get_mdp_sell_qty

SELL_THRESHOLD = 200

DEFAULT_CHANCE_OUTCOMES = [
    (0.0, 0.2), # Opponent holds all crops (no market impact)
    (0.5, 0.3), # Opponent sells half of their crops
    (1.0, 0.5), # Opponent sells all of their crops 
]

def _step_toward(fx, fy, tx, ty):
    if fx > tx:
        return "WEST"
    if fx < tx:
        return "EAST"
    if fy > ty:
        return "NORTH"
    if fy < ty:
        return "SOUTH"
    return None

# Sum expected yield already growing on any given farm
def _tally_farm_yield(farm):
    growing_yields = {crop: 0 for crop in CROPS}
    if not farm:
        return growing_yields
    
    for row in farm.get("tiles", []):
        for tile in row:
            if isinstance(tile, dict) and tile.get("kind") == "PLANT":
                c = tile.get("crop")
                if c in growing_yields:
                    growing_yields[c] += max(tile.get("yield_units", 0), CROPS[c]["max_yield"])
    return growing_yields

# Leaf node evaluation function in the Expectimax tree.
# Compute expected daily net profit for a single crop given a specific opponent sell strategy
def _leaf_value(crop, max_yield, seed_cost, max_yield_day, shed, growing_yield, market_inv, opp_sell):
    # Total projected supply = shed inventory + current growing plants + this prospective plant
    projected_supply = shed.get(crop, 0) + growing_yield[crop] + max_yield
    est_market_inv = market_inv.get(crop, 0) + projected_supply + opp_sell
    expected_price = market_price(crop, est_market_inv)     
    return (expected_price * max_yield - seed_cost) / max_yield_day

def _find_target_tile(farm, board_size, have_seed, day, early_harvest=False):
    fx, fy = farm["farmer"]
    candidates = []
    for y in range(board_size):
        for x in range(board_size):
            tile = farm["tiles"][y][x]
            if isinstance(tile, dict) and tile.get("kind") == "PLANT":
                crop_name = tile["crop"]
                purpose = None
                # Harvest if ripe.
                if _is_ripe(tile, day, crop_name, early_harvest):
                    purpose = "harvest"
                if not tile["watered_today"]:
                    purpose = "water" if purpose is None else purpose
                if purpose:
                    candidates.append((x, y, purpose))
            elif tile is None and have_seed:
                candidates.append((x, y, "plant"))

    if not candidates:
        return None

    priority = {"harvest": 0, "water": 1, "plant": 2}
    candidates.sort(key=lambda c: (priority[c[2]], abs(c[0] - fx) + abs(c[1] - fy)))
    return candidates[0]

def _is_ripe(tile, day, crop, early_harvest=False):
    if tile["yield_units"] <= 0:
        return False
    cd = CROPS[crop]
    age = day - tile["planted_day"]
    if age >= cd["max_yield_day"]:
        return True
    # Early harvest: once a one-time crop has hit max_yield there is nothing left to gain by waiting
    if early_harvest:
        return age >= cd["first_yield_day"] and tile["yield_units"] >= cd["max_yield"]
    return False

# Evaluate all available crops and return the crop with the highest expected net profit per day.
# Two-layer depth-1 Expectimax decision:
# Outer loop (Max Node): maximizes over available crop choices
# Inner loop (Chance Node): takes expectation over opponent sell scenarios
def choose_crop(farm, opp_farm, day, seeds, shed, market_inv, chance_outcomes):
    money = farm.get("money", 0)
    # Days are 0-indexed (0..29), so day 29 is the last day.
    remaining_days = 29 - day

    # Step 1: estimate expected yield already growing on both our own farm and opponent's farm
    my_growing_yield = _tally_farm_yield(farm)
    opp_growing_yield = _tally_farm_yield(opp_farm)

    best_crop = None  
    best_expected_value = float("-inf")

    # Step 2: outer Max Node: evaluate expected daily net profit for each candidate crop
    for crop, cd in CROPS.items():
        seed_cost = cd["seed"]
        max_yield = cd["max_yield"]
        first_yield_day = cd["first_yield_day"]
        max_yield_day = max(cd["max_yield_day"], 1)

        # Skip crops we don't own seeds and no enough cash to buy
        if seeds.get(crop, 0) == 0 and money < seed_cost:
            continue

        # Skip crops that won't be harvested before the season ends.
        if remaining_days < cd["max_yield_day"]:
            continue

        # Step 3: inner Chance Node: compute expected value across opponent sell probabilities
        expected_value = 0.0
        for sell_percentage, prob in chance_outcomes:
            opp_sell = sell_percentage * opp_growing_yield[crop]
            expected_value += prob * _leaf_value(crop, max_yield, seed_cost, max_yield_day, shed, my_growing_yield, market_inv, opp_sell)

        if expected_value > best_expected_value:
            best_expected_value = expected_value
            best_crop = crop

    return best_crop

# Assume opponent doesn't sell
def expectimax_no_opp(obs):
    return _expectimax(obs, early_harvest=False, chance_outcome=[(0.0, 1.0)])  

# Heuristic liquidation baseline
def expectimax_liquidate(obs):
    return _expectimax(obs, early_harvest=False, chance_outcome=DEFAULT_CHANCE_OUTCOMES, sell_policy="liquidate") 

def expectimax_mdp(obs):
    return _expectimax(obs, early_harvest=False, chance_outcome=DEFAULT_CHANCE_OUTCOMES, sell_policy="mdp")

def expectimax_agent(obs):
    return _expectimax(obs, early_harvest=False, chance_outcome=DEFAULT_CHANCE_OUTCOMES)

def _expectimax(obs, early_harvest=False, chance_outcome=DEFAULT_CHANCE_OUTCOMES, sell_policy="threshold"):
    farms = obs.get("farms", [])
    player = obs.get("player", 0)
    private = obs.get("private", {}) or {}
    if not farms or player >= len(farms):
        return {"farmer": ["PASS"], "hands": [], "market": []}

    farm = farms[player]
    opp_farm = farms[1 - player] if len(farms) > 1 else None
    board_size = len(farm["tiles"])
    fx, fy = farm["farmer"]
    tile = farm["tiles"][fy][fx]
    day = obs.get("day", 0)
    step = obs.get("step", 0)
    turn_in_day = step % 24

    seeds = private.get("seeds", {})
    shed = private.get("shed", {})
    market_obs = obs.get("market", {}) or {}
    market_prices = (obs.get("market", {}) or {}).get("prices", {})
    market_inv = market_obs.get("inventory", {})

    # choose the optimal crop to plan for this turn 
    crop_to_plant = choose_crop(farm, opp_farm, day, seeds, shed, market_inv, chance_outcome)

    # Phase 1: market orders
    market = []

    # Sell harvested crop from the shed if quantity > 0, melons are held until price >= SELL_THRESHOLD
    for crop_name in CROPS.keys():
        qty = shed.get(crop_name, 0)
        if qty > 0:
            if crop_name == "MELON":
                if sell_policy == "threshold":
                    # Original baseline: sell melons only when the market is paying enough.
                    if market_prices.get("MELON", 0) >= SELL_THRESHOLD:
                        market.append(["SELL", "MELON", qty])
                elif sell_policy == "liquidate":
                    # Heuristic baseline: sell all if price >= $200; otherwise spread sales evenly 
                    # over the final 5 days (days 25..29) on the first turn of each day
                    if market_prices.get("MELON", 0) >= SELL_THRESHOLD:
                        market.append(["SELL", "MELON", qty])
                    elif day >= 25 and turn_in_day == 0:
                        remaining_days = 30 - day
                        sell_qty = math.ceil(qty / remaining_days)
                        market.append(["SELL", "MELON", sell_qty])
                elif sell_policy == "mdp":
                    sell_qty = get_mdp_sell_qty(
                        step=step,
                        day=day,
                        shed_melon=qty,
                        cur_market_inv=market_inv.get("MELON", MARKET_I0),
                        farm=farm,
                        opp_farm=opp_farm,
                        chance_outcomes=chance_outcome,
                        early_harvest=early_harvest,
                    )
                    if sell_qty > 0:
                        market.append(["SELL", "MELON", sell_qty])
            else:
                market.append(["SELL", crop_name, qty])

    # Maintain a buffer of 1 seed for the chosen crop if we have sufficent cash
    if crop_to_plant is not None and seeds.get(crop_to_plant, 0) == 0 and farm["money"] >= CROPS[crop_to_plant]["seed"]:
        market.append(["BUY_SEED", crop_to_plant, 1])

    # Phase 2: decide farmer tile action.
    farmer = ["PASS"]
    have_target_seed = crop_to_plant is not None and seeds.get(crop_to_plant, 0) > 0

    # Farmer is currently standing on a planted crop
    if isinstance(tile, dict) and tile.get("kind") == "PLANT":
        current_crop = tile['crop']
        if _is_ripe(tile, day, current_crop, early_harvest):
            farmer = ["HARVEST"]
        elif not tile["watered_today"]:
            farmer = ["WATER"]
        else:
            # Move toward next highest-priority tile
            target = _find_target_tile(farm, board_size, have_target_seed, day, early_harvest)
            if target:
                step = _step_toward(fx, fy, target[0], target[1])
                if step:
                    farmer = [step]

    # Farmer is standing on an empty tile and holds a target seed
    elif tile is None and have_target_seed:
        farmer = ["PLANT", crop_to_plant]

    # Farmer needs to navigate to an actionable tile
    else:
        target = _find_target_tile(farm, board_size, have_target_seed, day, early_harvest)
        if target:
            step = _step_toward(fx, fy, target[0], target[1])
            if step:
                farmer = [step]

    return {"farmer": farmer, "hands": [], "market": market}
