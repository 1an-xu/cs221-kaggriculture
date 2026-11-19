from kaggle_environments.envs.kaggriculture.kaggriculture import CROPS, market_price

SELL_THRESHOLD = 200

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

# Evaluate all available crops using a deterministic value function (opp_sell=0 by default)
# and return the crop with the highest expected net profit per day.
def choose_crop(farm, day, seeds, shed, market_inv, opp_sell=0):
    money = farm.get("money", 0)
    # Days are 0-indexed (0..29), so day 29 is the last day.
    remaining_days = 29 - day

    # Step 1: count expected yield already growing on the farm per crop
    # This prevents overestimating future market prices when we already have high supply in the pipeline
    growing_yield = {crop: 0 for crop in CROPS}
    for row in farm.get("tiles", []):
        for tile in row:
            if isinstance(tile, dict) and tile.get("kind") == "PLANT":
                c = tile.get("crop")
                if c in growing_yield:
                    growing_yield[c] += max(tile.get("yield_units", 0), CROPS[c]["max_yield"])

    best_crop = None  
    best_value = float("-inf")

    # Step 2: evaluate expected daily ROI for each candidate crop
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

        # Step 3: estimate post-sale market inventory and resulting selling price
        # Total projected supply = shed inventory + current growing plants + this prospective plant
        projected_supply = shed.get(crop, 0) + growing_yield[crop] + max_yield
        est_market_inv = market_inv.get(crop, 0) + projected_supply + opp_sell
        expected_price = market_price(crop, est_market_inv)     

        # Step 4: calculate expected net profit per day
        net_profit_per_day = (expected_price * max_yield - seed_cost) / max_yield_day

        if net_profit_per_day > best_value:
            best_value = net_profit_per_day
            best_crop = crop

    return best_crop   

def expectimax_agent(obs):
    return _expectimax(obs, early_harvest=False)

def _expectimax(obs, early_harvest=False):
    farms = obs.get("farms", [])
    player = obs.get("player", 0)
    private = obs.get("private", {}) or {}
    if not farms or player >= len(farms):
        return {"farmer": ["PASS"], "hands": [], "market": []}

    farm = farms[player]
    board_size = len(farm["tiles"])
    fx, fy = farm["farmer"]
    tile = farm["tiles"][fy][fx]
    day = obs.get("day", 0)

    seeds = private.get("seeds", {})
    shed = private.get("shed", {})
    market_obs = obs.get("market", {}) or {}
    market_prices = (obs.get("market", {}) or {}).get("prices", {})
    market_inv = market_obs.get("inventory", {})

    # choose the optimal crop to plan for this turn 
    crop_to_plant = choose_crop(farm, day, seeds, shed, market_inv, opp_sell=0)

    # Phase 1: market orders
    market = []

    # Sell harvested crop from the shed if quantity > 0, melons are held until price >= SELL_THRESHOLD
    for crop_name in CROPS.keys():
        qty = shed.get(crop_name, 0)
        if qty > 0:
            if crop_name == "MELON":
                # Sell melons only when the market is paying enough.
                if market_prices.get("MELON", 0) >= SELL_THRESHOLD:
                    market.append(["SELL", "MELON", qty])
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
